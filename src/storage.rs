//! Compatibility facade for bounded immutable object access.
//! The implementation lives in `s3v-objstore`; this adapter preserves root errors and composition.
use crate::{
    Error, Result,
    crypto::EnvelopeCodec,
    model::{IndexId, ObjectRef},
};
use async_trait::async_trait;
use bytes::Bytes;
use object_store::{ObjectStore, path::Path};
use std::{sync::Arc, time::Duration};

#[cfg(test)]
mod compat_tests;
pub(crate) mod conditional {
    //! Conditional key-context validation; CAS and reconciliation live in the core crate.
}
pub(crate) mod deletion_guard;
#[cfg(test)]
mod progress_tests;
pub(crate) mod query;
pub mod striped;
pub use striped::StripedObjectStore;

pub use s3v_format::layout::{
    ENVELOPE_HEADER_BYTES, MAX_OBJECT_BYTES, MAX_PLAINTEXT_OBJECT_BYTES, checksum,
};
pub use s3v_objstore::{
    ImmutableIoBudget, ORPHAN_GRACE, ORPHAN_GRACE_MS, PlaintextRangeTarget, PreparedBlob,
    RangeDescriptorProvenance, S3Config, UploadedObject, VerifiedOrphanProof,
};

/// One bounded page of objects under a prefix, with lookahead indicator.
#[derive(Clone, Debug)]
pub struct PrefixListingPage {
    pub entries: Vec<object_store::ObjectMeta>,
    pub has_more: bool,
}

#[async_trait]
pub trait BlobStore: Send + Sync {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef>;
    /// Upload an immutable object and capture its detached `S3SE` range descriptor when
    /// encrypted storage is active.
    async fn put_with_range_descriptor(&self, key: &str, bytes: Bytes) -> Result<UploadedObject> {
        let reference = self.put(key, bytes).await?;
        Ok(UploadedObject {
            reference,
            range_descriptor: None,
        })
    }
    async fn get(&self, reference: &ObjectRef) -> Result<Bytes>;
    /// Read validated plaintext slices for the requested byte `ranges` within `reference`.
    ///
    /// Whole-object [`BlobStore::get`] verifies full ciphertext `reference.sha256`.
    /// `get_plaintext_ranges` verifies local NVMe residents against their recorded
    /// `stored_bytes` and `header_sha256` (or full-blob checksum on legacy fallback); on
    /// cold remote sparse reads, it authenticates `(tenant, index, reference.key,
    /// reference.bytes)` via `S3SE` wrapped-key AAD, encoded size validation, and
    /// per-chunk AES-256-GCM MACs without downloading the full object to recompute
    /// `reference.sha256`.
    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        s3v_format::layout::validate_plaintext_ranges(ranges)?;
        let plaintext = self.get(reference).await?;
        s3v_format::layout::slice_plaintext_ranges(&plaintext, ranges).map_err(Error::from)
    }
    /// Read validated plaintext slices using an optional persisted `S3SE` range descriptor.
    ///
    /// Fails closed when a descriptor is supplied for a store that does not support
    /// descriptor verification; delegates to [`Self::get_plaintext_ranges`] when
    /// `target.descriptor` is `None`.
    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        if target.descriptor.is_some() {
            return Err(Error::Corrupt(
                "range descriptor supplied for unsupported blob store".into(),
            ));
        }
        self.get_plaintext_ranges(target.reference, ranges).await
    }
    /// Maximum concurrent `get_plaintext_ranges` batches safe for a single caller to
    /// run in parallel without self-exhausting configured I/O or cipher admission limits.
    fn max_concurrent_range_batches(&self) -> usize {
        4
    }
    /// Prepare one exact immutable representation before reserving physical bytes.
    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        checked_path(key)?;
        let encoded = encode_envelope(&payload)?;
        Ok(PreparedBlob::new(key, payload, encoded))
    }
    /// Legacy adapters retain their put contract; encrypted adapters override this.
    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        let expected = encode_envelope(prepared.payload())?;
        if expected != *prepared.encoded()
            || prepared.reference().sha256 != checksum(&expected)
            || prepared.reference().bytes != expected.len() as u64
        {
            return Err(Error::Invalid(
                "prepared object is incompatible with this adapter".into(),
            ));
        }
        let actual = self
            .put(&prepared.reference().key, prepared.payload().clone())
            .await?;
        if actual != *prepared.reference() {
            return Err(Error::Corrupt("prepared upload identity changed".into()));
        }
        Ok(actual)
    }
    /// Publish a prepared object and capture its detached `S3SE` range descriptor when
    /// encrypted storage is active.
    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        let reference = self.put_prepared(prepared).await?;
        Ok(UploadedObject {
            reference,
            range_descriptor: None,
        })
    }
    /// Only an authoritative retirement ticket may authorize this operation.
    /// Missing objects reconcile a prior successful deletion.
    async fn delete(&self, _id: &IndexId, _reference: &ObjectRef) -> Result<()> {
        Err(Error::Invalid(
            "deletion unsupported by this storage adapter".into(),
        ))
    }

    /// Evict any cached unwrapped cipher keys scoped to `tenant`.
    fn evict_tenant_cipher_cache(&self, _tenant: &str) {}

    /// Reads an optional mutable global read tree head payload plus its current provider ETag.
    async fn read_global_tree_head(&self, _key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        Ok(None)
    }

    /// Atomically publishes `bytes` to a global read tree head key using ETag compare-and-swap.
    async fn cas_put_global_tree_head(
        &self,
        key: &str,
        bytes: Bytes,
        _expected_etag: Option<&str>,
    ) -> Result<ObjectRef> {
        self.put(key, bytes).await
    }

    /// Reads a CAS-managed scoped control object (`v1/tenants/{t}/indexes/{i}/...`) plus its ETag.
    async fn read_cas_bytes(&self, _key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        Err(Error::Unsupported(
            "conditional CAS read is unsupported by this BlobStore",
        ))
    }

    /// Atomically publishes `bytes` to a scoped control object using ETag compare-and-swap.
    async fn cas_put_bytes(
        &self,
        _key: &str,
        _bytes: Bytes,
        _expected_etag: Option<&str>,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "conditional CAS write is unsupported by this BlobStore",
        ))
    }

    /// List one bounded page of snapshot freshness bitmap objects under `prefix`.
    async fn list_freshness_bitmaps(
        &self,
        _prefix: &str,
        _after: Option<&str>,
        _max_entries: usize,
    ) -> Result<PrefixListingPage> {
        Ok(PrefixListingPage {
            entries: Vec::new(),
            has_more: false,
        })
    }

    /// Reclaim one aged, unreferenced snapshot freshness bitmap after verifying
    /// canonical key layout, logical-index scope, non-`/head` target, and `ORPHAN_GRACE`.
    async fn delete_freshness_bitmap_orphan(
        &self,
        _tenant: &str,
        _logical_index: &str,
        _key: &str,
        _now_ms: u64,
        _last_modified_ms: u64,
    ) -> Result<()> {
        Err(Error::Unsupported(
            "freshness bitmap orphan deletion is unsupported by this BlobStore",
        ))
    }
}

/// Root-error adapter for the actual object-core implementation. It performs no raw object I/O.
pub struct ObjectStoreBlob {
    inner: s3v_objstore::ObjectStoreBlob,
}

impl ObjectStoreBlob {
    fn compatible(inner: s3v_objstore::ObjectStoreBlob) -> Self {
        Self {
            inner: inner.with_ciphertext_inspection::<EnvelopeCodec>(),
        }
    }

    pub fn new(backend: Arc<dyn ObjectStore>) -> Self {
        Self::compatible(s3v_objstore::ObjectStoreBlob::new(backend))
    }

    pub fn with_limits(
        backend: Arc<dyn ObjectStore>,
        concurrency: usize,
        timeout: Duration,
    ) -> Result<Self> {
        Ok(Self::compatible(
            s3v_objstore::ObjectStoreBlob::with_limits(backend, concurrency, timeout)?,
        ))
    }

    pub fn local(root: impl AsRef<std::path::Path>) -> Result<Self> {
        Ok(Self::compatible(s3v_objstore::ObjectStoreBlob::local(
            root,
        )?))
    }

    pub fn s3(config: S3Config) -> Result<Self> {
        Ok(Self::compatible(s3v_objstore::ObjectStoreBlob::s3(config)?))
    }

    pub(crate) fn s3_with_pool_options(
        config: S3Config,
        pool_max_idle_per_host: Option<usize>,
        pool_idle_timeout: Option<Duration>,
    ) -> Result<Self> {
        Ok(Self::compatible(
            s3v_objstore::ObjectStoreBlob::s3_with_pool_options(
                config,
                pool_max_idle_per_host,
                pool_idle_timeout,
            )?,
        ))
    }

    pub(crate) async fn probe(&self, key: &Path) -> Result<()> {
        Ok(self.inner.probe(key).await?)
    }

    /// Inspect current local checkpoint ciphertext residency.
    pub fn checkpoint_cached_on_disk(&self, reference: &ObjectRef) -> bool {
        self.inner.checkpoint_cached_on_disk(reference)
    }

    /// Attach a shared immutable-I/O owner to this store.
    pub fn with_shared_io_budget(mut self, budget: &ImmutableIoBudget) -> Self {
        self.inner = self.inner.with_shared_io_budget(budget);
        self
    }

    #[cfg(test)]
    pub(crate) fn shares_io_budget(&self, budget: &ImmutableIoBudget) -> bool {
        self.inner.shares_io_budget(budget)
    }

    #[cfg(test)]
    pub(crate) fn io_budget(&self) -> ImmutableIoBudget {
        self.inner.io_budget()
    }

    #[cfg(test)]
    pub(crate) fn for_inventory(&self) -> Self {
        Self {
            inner: self.inner.for_inventory(),
        }
    }

    pub(crate) fn read_backend(&self) -> Arc<dyn ObjectStore> {
        self.inner.read_backend()
    }

    pub(crate) fn with_routed_backends(
        mut self,
        reads: Arc<dyn ObjectStore>,
        conditional: Arc<dyn ObjectStore>,
    ) -> Self {
        self.inner = self.inner.with_routed_backends(reads, conditional);
        self
    }

    pub(crate) fn conditional_backend(&self) -> Arc<dyn ObjectStore> {
        self.inner.conditional_backend()
    }

    pub(crate) fn uses_spaces_etags(&self) -> bool {
        self.inner.uses_spaces_etags()
    }

    /// Upload immutable data objects with provider-side create conditions.
    pub fn with_conditional_blobs(self) -> Self {
        Self {
            inner: self.inner.with_conditional_blobs(),
        }
    }

    /// Issue a speculative backup GET after `delay` when an immutable GET hits tail latency.
    pub fn with_immutable_get_hedge(mut self, delay: Option<Duration>) -> Self {
        self.inner = self.inner.with_immutable_get_hedge(delay);
        self
    }

    pub fn with_encryption(self, codec: Arc<EnvelopeCodec>) -> Self {
        Self {
            inner: self.inner.with_encryption(codec),
        }
    }

    /// Attach an observer for checkpoint reads and disk cache activity.
    pub fn with_metrics<M: s3v_objstore::StorageObserver + 'static>(self, metrics: Arc<M>) -> Self {
        Self {
            inner: self.inner.with_metrics(metrics),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_checkpoint_disk_cache(self, root: &std::path::Path) -> Result<Self> {
        self.with_checkpoint_disk_cache_limits(
            root,
            s3v_objstore::CheckpointDiskCacheLimits::default(),
        )
    }

    /// Enable the verified ciphertext cache with explicit local disk limits.
    pub fn with_checkpoint_disk_cache_limits(
        mut self,
        root: &std::path::Path,
        limits: s3v_objstore::CheckpointDiskCacheLimits,
    ) -> Result<Self> {
        self.inner = self.inner.with_checkpoint_disk_cache_limits(root, limits)?;
        Ok(self)
    }

    pub fn with_checkpoint_disk_cache_concurrency(mut self, concurrency: usize) -> Self {
        self.inner = self
            .inner
            .with_checkpoint_disk_cache_concurrency(concurrency);
        self
    }

    pub fn with_checkpoint_disk_cache_persistent(mut self, persistent: bool) -> Self {
        self.inner = self.inner.with_checkpoint_disk_cache_persistent(persistent);
        self
    }

    pub fn with_shared_checkpoint_disk_cache(mut self, owner: &Self) -> Result<Self> {
        self.inner = self.inner.with_shared_checkpoint_disk_cache(&owner.inner)?;
        Ok(self)
    }

    /// Wait for occupied disk-cache permits after the caller stops issuing reads.
    pub async fn checkpoint_disk_cache_idle(&self) {
        self.inner.checkpoint_disk_cache_idle().await;
    }

    /// Read-only ciphertext recovery; it never creates mutation or copy authority.
    pub async fn read_encrypted_ciphertext(
        &self,
        id: &IndexId,
        reference: &ObjectRef,
    ) -> Result<Bytes> {
        Ok(self.inner.read_encrypted_ciphertext(id, reference).await?)
    }

    pub async fn list_prefix_complete(
        &self,
        prefix: &Path,
        max_entries: usize,
    ) -> Result<Option<Vec<object_store::ObjectMeta>>> {
        Ok(self.inner.list_prefix_complete(prefix, max_entries).await?)
    }

    pub async fn list_prefix_page(
        &self,
        prefix: &Path,
        after: Option<&Path>,
        max_entries: usize,
    ) -> Result<PrefixListingPage> {
        let page = self
            .inner
            .list_prefix_page(prefix, after, max_entries)
            .await?;
        Ok(PrefixListingPage {
            entries: page.entries,
            has_more: page.has_more,
        })
    }

    pub async fn delete_global_tree_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        Ok(self
            .inner
            .delete_global_tree_orphan(tenant, logical_index, key, now_ms, last_modified_ms)
            .await?)
    }

    pub async fn delete_freshness_bitmap_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        Ok(self
            .inner
            .delete_freshness_bitmap_orphan(tenant, logical_index, key, now_ms, last_modified_ms)
            .await?)
    }

    pub async fn read_coordination_bytes(
        &self,
        id: &IndexId,
        namespace: &str,
        key: &str,
    ) -> Result<Option<Bytes>> {
        Ok(self
            .inner
            .read_coordination_bytes(id, namespace, key)
            .await?)
    }

    pub async fn delete_orphan(&self, id: &IndexId, proof: &VerifiedOrphanProof) -> Result<()> {
        Ok(self.inner.delete_orphan(id, proof).await?)
    }
}

#[async_trait]
impl BlobStore for ObjectStoreBlob {
    fn evict_tenant_cipher_cache(&self, tenant: &str) {
        self.inner.evict_tenant_cipher_cache(tenant);
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        Ok(s3v_objstore::BlobStore::put(&self.inner, key, bytes).await?)
    }

    async fn put_with_range_descriptor(&self, key: &str, bytes: Bytes) -> Result<UploadedObject> {
        Ok(s3v_objstore::BlobStore::put_with_range_descriptor(&self.inner, key, bytes).await?)
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        Ok(s3v_objstore::BlobStore::get(&self.inner, reference).await?)
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        Ok(s3v_objstore::BlobStore::get_plaintext_ranges(&self.inner, reference, ranges).await?)
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        Ok(
            s3v_objstore::BlobStore::get_plaintext_ranges_with_descriptor(
                &self.inner,
                target,
                ranges,
            )
            .await?,
        )
    }

    fn max_concurrent_range_batches(&self) -> usize {
        s3v_objstore::BlobStore::max_concurrent_range_batches(&self.inner)
    }

    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        Ok(s3v_objstore::BlobStore::prepare_put(&self.inner, key, payload).await?)
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        Ok(s3v_objstore::BlobStore::put_prepared(&self.inner, prepared).await?)
    }

    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        Ok(
            s3v_objstore::BlobStore::put_prepared_with_range_descriptor(&self.inner, prepared)
                .await?,
        )
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        Ok(s3v_objstore::BlobStore::delete(&self.inner, id, reference).await?)
    }

    async fn read_global_tree_head(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        s3v_format::layout::validate_global_read_tree_key(key).map_err(Error::from)?;
        if !key.ends_with("/head") {
            return Err(Error::Invalid(
                "global read tree head read requires a /head key".into(),
            ));
        }
        self.read_cas_object_inner(key).await
    }

    async fn cas_put_global_tree_head(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<ObjectRef> {
        s3v_format::layout::validate_global_read_tree_key(key).map_err(Error::from)?;
        if !key.ends_with("/head") {
            return Err(Error::Invalid(
                "global read tree CAS requires a /head key".into(),
            ));
        }
        self.cas_put_object_inner(key, bytes, expected_etag).await
    }

    async fn read_cas_bytes(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        s3v_format::layout::encryption_context(key).map_err(Error::from)?;
        self.read_cas_object_inner(key).await
    }

    async fn cas_put_bytes(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<()> {
        s3v_format::layout::encryption_context(key).map_err(Error::from)?;
        self.cas_put_object_inner(key, bytes, expected_etag)
            .await
            .map(|_| ())
    }

    async fn list_freshness_bitmaps(
        &self,
        prefix: &str,
        after: Option<&str>,
        max_entries: usize,
    ) -> Result<PrefixListingPage> {
        let trimmed = prefix.strip_suffix('/').unwrap_or(prefix);
        let parts: Vec<&str> = trimmed.split('/').collect();
        if parts.len() != 7
            || parts[0] != "v1"
            || parts[1] != "tenants"
            || parts[3] != "indexes"
            || parts[5] != "snapshot-freshness"
            || parts[6] != "bitmaps"
        {
            return Err(Error::Invalid(
                "freshness bitmap listing prefix outside snapshot-freshness/bitmaps scope".into(),
            ));
        }
        s3v_format::layout::validate_resource_id(parts[2])?;
        s3v_format::layout::validate_resource_id(parts[4])?;
        let prefix_path = checked_path(trimmed)?;
        let after_path = after.map(checked_path).transpose()?;
        self.list_prefix_page(&prefix_path, after_path.as_ref(), max_entries)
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
        ObjectStoreBlob::delete_freshness_bitmap_orphan(
            self,
            tenant,
            logical_index,
            key,
            now_ms,
            last_modified_ms,
        )
        .await
    }
}

impl ObjectStoreBlob {
    async fn read_cas_object_inner(&self, key: &str) -> Result<Option<(Bytes, Option<String>)>> {
        use object_store::ObjectStoreExt as _;
        let path = checked_path(key)?;
        let backend = self.read_backend();
        let timeout = self.inner.operation_timeout();
        let response = match tokio::time::timeout(timeout, backend.get(&path)).await {
            Ok(Ok(response)) => response,
            Ok(Err(object_store::Error::NotFound { .. })) => return Ok(None),
            Ok(Err(error)) => {
                return Err(Error::Dependency(format!(
                    "conditional object get failed: {error}"
                )));
            }
            Err(_) => {
                return Err(Error::Dependency("conditional object get timed out".into()));
            }
        };
        let declared_len = usize::try_from(response.meta.size)
            .ok()
            .filter(|&size| size <= MAX_OBJECT_BYTES)
            .ok_or_else(|| {
                Error::Corrupt("conditional object exceeds maximum object bytes".into())
            })?;
        let etag = response.meta.e_tag.clone().map(|tag| {
            if self.uses_spaces_etags() {
                tag.strip_prefix('"')
                    .and_then(|t| t.strip_suffix('"'))
                    .unwrap_or(&tag)
                    .to_owned()
            } else {
                tag
            }
        });
        let encoded = {
            use futures::TryStreamExt as _;
            let mut data = bytes::BytesMut::with_capacity(declared_len);
            let mut stream = response.into_stream();
            tokio::time::timeout(timeout, async {
                while let Some(chunk) = stream.try_next().await.map_err(|error| {
                    Error::Dependency(format!("conditional object body failed: {error}"))
                })? {
                    if chunk.len() > MAX_OBJECT_BYTES.saturating_sub(data.len())
                        || chunk.len() > declared_len.saturating_sub(data.len())
                    {
                        return Err(Error::Corrupt(
                            "conditional object exceeds maximum object bytes".into(),
                        ));
                    }
                    data.extend_from_slice(&chunk);
                }
                Ok::<_, Error>(())
            })
            .await
            .map_err(|_| Error::Dependency("conditional object body timed out".into()))??;
            if data.len() != declared_len {
                return Err(Error::Corrupt("truncated conditional object body".into()));
            }
            data.freeze()
        };
        let payload = if let Some(cipher) = self.inner.inventory_cipher() {
            let context = s3v_format::layout::encryption_context(key)?;
            cipher.decrypt(&context, encoded).await?
        } else {
            decode_envelope(encoded)?
        };
        Ok(Some((payload, etag)))
    }

    async fn cas_put_object_inner(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<ObjectRef> {
        let path = checked_path(key)?;
        let encoded = if let Some(cipher) = self.inner.inventory_cipher() {
            let context = s3v_format::layout::encryption_context(key)?;
            cipher.encrypt(&context, &bytes).await?
        } else {
            encode_envelope(&bytes)?
        };
        if encoded.len() > MAX_OBJECT_BYTES {
            return Err(Error::Capacity(
                "conditional object exceeds maximum object bytes".into(),
            ));
        }
        let mode = match expected_etag {
            Some(e_tag) => object_store::PutMode::Update(object_store::UpdateVersion {
                e_tag: Some(e_tag.to_owned()),
                version: None,
            }),
            None => object_store::PutMode::Create,
        };
        let options = object_store::PutOptions {
            mode,
            ..Default::default()
        };
        let timeout = self.inner.operation_timeout();
        match tokio::time::timeout(
            timeout,
            self.conditional_backend()
                .put_opts(&path, encoded.clone().into(), options),
        )
        .await
        {
            Ok(Ok(_)) => Ok(ObjectRef {
                key: key.to_owned(),
                sha256: checksum(&encoded),
                bytes: encoded.len() as u64,
            }),
            Ok(Err(
                object_store::Error::AlreadyExists { .. }
                | object_store::Error::Precondition { .. },
            )) => Err(Error::GenerationConflict),
            Ok(Err(error)) => Err(Error::Dependency(format!(
                "conditional object CAS put failed: {error}"
            ))),
            Err(_) => Err(Error::UnknownOutcome),
        }
    }
}

pub(crate) fn deletion_path(id: &IndexId, reference: &ObjectRef) -> Result<Path> {
    s3v_format::layout::scoped_retirement_path(id, reference).map_err(Error::from)
}

pub(crate) fn checked_path(key: &str) -> Result<Path> {
    s3v_format::layout::checked_path(key).map_err(Error::from)
}

pub fn encode_envelope(payload: &[u8]) -> Result<Bytes> {
    s3v_format::layout::encode_envelope(payload).map_err(Error::from)
}

pub fn decode_envelope(encoded: Bytes) -> Result<Bytes> {
    s3v_format::layout::decode_envelope(encoded).map_err(Error::from)
}

#[cfg(test)]
mod cas_storage_contract_tests {
    use super::*;
    use crate::metadata::memory::MemoryMetadata;
    use futures::stream::BoxStream;
    use object_store::{
        CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload,
        ObjectMeta, PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::sync::Barrier;

    struct DefaultCasBlob;

    #[async_trait]
    impl BlobStore for DefaultCasBlob {
        async fn put(&self, _key: &str, _bytes: Bytes) -> Result<ObjectRef> {
            unreachable!("default CAS path must fail closed before put")
        }

        async fn get(&self, _reference: &ObjectRef) -> Result<Bytes> {
            unreachable!()
        }

        async fn prepare_put(&self, _key: &str, _payload: Bytes) -> Result<PreparedBlob> {
            unreachable!()
        }

        async fn put_prepared(&self, _prepared: PreparedBlob) -> Result<ObjectRef> {
            unreachable!()
        }

        async fn delete(&self, _id: &IndexId, _reference: &ObjectRef) -> Result<()> {
            unreachable!()
        }
    }

    #[derive(Debug)]
    struct SyntheticCasReadStore {
        claimed_size: u64,
        chunk: Bytes,
        polled: Arc<AtomicBool>,
    }

    impl std::fmt::Display for SyntheticCasReadStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("synthetic-cas-read-store")
        }
    }

    #[async_trait]
    impl ObjectStore for SyntheticCasReadStore {
        async fn put_opts(
            &self,
            _location: &Path,
            _payload: PutPayload,
            _options: PutOptions,
        ) -> object_store::Result<PutResult> {
            unreachable!()
        }

        async fn put_multipart_opts(
            &self,
            _location: &Path,
            _options: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unreachable!()
        }

        async fn get_opts(
            &self,
            location: &Path,
            _options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let len = usize::try_from(self.claimed_size).unwrap_or(usize::MAX);
            let meta = ObjectMeta {
                location: location.clone(),
                last_modified: Default::default(),
                size: self.claimed_size,
                e_tag: Some("etag-0".into()),
                version: None,
            };
            let chunk = self.chunk.clone();
            let polled = Arc::clone(&self.polled);
            let stream = futures::stream::once(async move {
                polled.store(true, Ordering::SeqCst);
                Ok(chunk)
            });
            Ok(GetResult {
                payload: GetResultPayload::Stream(Box::pin(stream)),
                meta,
                range: 0..(len as u64),
                attributes: Default::default(),
                extensions: Default::default(),
            })
        }

        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            unreachable!()
        }

        fn list(
            &self,
            _prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            unreachable!()
        }

        async fn list_with_delimiter(
            &self,
            _prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            unreachable!()
        }

        async fn copy_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _options: CopyOptions,
        ) -> object_store::Result<()> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn cas_storage_contract_and_bounds() {
        // 1. Default BlobStore impl must fail closed instead of faking None/unconditional put.
        let default_blob = DefaultCasBlob;
        let key = "v1/tenants/tenant-cas/indexes/idx-0/rebalance-idempotency/req-1";
        assert!(matches!(
            default_blob.read_cas_bytes(key).await,
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            default_blob
                .cas_put_bytes(key, Bytes::from_static(b"{}"), None)
                .await,
            Err(Error::Unsupported(_))
        ));

        // 2. Concurrent CAS create and update races through DeleteGuard preserve single winner + ETag.
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let raw_blob: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let meta: Arc<dyn crate::metadata::Metadata> = Arc::new(MemoryMetadata::default());
        let guarded = deletion_guard::with_guard(&meta, raw_blob);

        let barrier_create = Arc::new(Barrier::new(2));
        let (r1, r2) = tokio::join!(
            {
                let g = Arc::clone(&guarded);
                let b = Arc::clone(&barrier_create);
                async move {
                    b.wait().await;
                    g.cas_put_bytes(key, Bytes::from_static(b"v1-a"), None)
                        .await
                }
            },
            {
                let g = Arc::clone(&guarded);
                let b = Arc::clone(&barrier_create);
                async move {
                    b.wait().await;
                    g.cas_put_bytes(key, Bytes::from_static(b"v1-b"), None)
                        .await
                }
            }
        );
        let create_ok = [r1.is_ok(), r2.is_ok()]
            .into_iter()
            .filter(|&ok| ok)
            .count();
        let create_conflict = [r1, r2]
            .into_iter()
            .filter(|r| matches!(r, Err(Error::GenerationConflict)))
            .count();
        assert_eq!(create_ok, 1);
        assert_eq!(create_conflict, 1);

        let (val, etag) = guarded.read_cas_bytes(key).await.unwrap().unwrap();
        let etag = etag.expect("InMemory CAS read must return etag");
        assert!(val == Bytes::from_static(b"v1-a") || val == Bytes::from_static(b"v1-b"));

        let barrier_upd = Arc::new(Barrier::new(2));
        let (u1, u2) = tokio::join!(
            {
                let g = Arc::clone(&guarded);
                let b = Arc::clone(&barrier_upd);
                let t = etag.clone();
                async move {
                    b.wait().await;
                    g.cas_put_bytes(key, Bytes::from_static(b"v2-a"), Some(&t))
                        .await
                }
            },
            {
                let g = Arc::clone(&guarded);
                let b = Arc::clone(&barrier_upd);
                let t = etag.clone();
                async move {
                    b.wait().await;
                    g.cas_put_bytes(key, Bytes::from_static(b"v2-b"), Some(&t))
                        .await
                }
            }
        );
        assert_eq!(
            [u1.is_ok(), u2.is_ok()]
                .into_iter()
                .filter(|&ok| ok)
                .count(),
            1
        );
        assert_eq!(
            [u1, u2]
                .into_iter()
                .filter(|r| matches!(r, Err(Error::GenerationConflict)))
                .count(),
            1
        );

        // 3. Oversized declared size is rejected BEFORE polling stream; mismatch chunk exceeds declared.
        let polled_oversized = Arc::new(AtomicBool::new(false));
        let oversized_blob = ObjectStoreBlob::new(Arc::new(SyntheticCasReadStore {
            claimed_size: (MAX_OBJECT_BYTES + 1) as u64,
            chunk: Bytes::from_static(b"never-polled"),
            polled: Arc::clone(&polled_oversized),
        }));
        assert!(matches!(
            oversized_blob.read_cas_bytes(key).await,
            Err(Error::Corrupt(_))
        ));
        assert!(
            !polled_oversized.load(Ordering::SeqCst),
            "oversized CAS object must be rejected before polling body stream"
        );

        let polled_overflow = Arc::new(AtomicBool::new(false));
        let overflow_blob = ObjectStoreBlob::new(Arc::new(SyntheticCasReadStore {
            claimed_size: 4,
            chunk: Bytes::from_static(b"excessive-payload-bytes"),
            polled: Arc::clone(&polled_overflow),
        }));
        assert!(matches!(
            overflow_blob.read_cas_bytes(key).await,
            Err(Error::Corrupt(_))
        ));
        assert!(polled_overflow.load(Ordering::SeqCst));
    }
}
