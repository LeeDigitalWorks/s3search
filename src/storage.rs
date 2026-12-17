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
        use object_store::ObjectStoreExt as _;
        s3v_format::layout::validate_global_read_tree_key(key).map_err(Error::from)?;
        if !key.ends_with("/head") {
            return Err(Error::Invalid(
                "global read tree head read requires a /head key".into(),
            ));
        }
        let path = checked_path(key)?;
        let backend = self.read_backend();
        let timeout = self.inner.operation_timeout();
        let response = match tokio::time::timeout(timeout, backend.get(&path)).await {
            Ok(Ok(response)) => response,
            Ok(Err(object_store::Error::NotFound { .. })) => return Ok(None),
            Ok(Err(error)) => {
                return Err(Error::Dependency(format!(
                    "global read tree head get failed: {error}"
                )));
            }
            Err(_) => {
                return Err(Error::Dependency(
                    "global read tree head get timed out".into(),
                ));
            }
        };
        let etag = response.meta.e_tag.clone();
        let encoded = tokio::time::timeout(timeout, response.bytes())
            .await
            .map_err(|_| Error::Dependency("global read tree head body timed out".into()))?
            .map_err(|error| {
                Error::Dependency(format!("global read tree head body failed: {error}"))
            })?;
        if encoded.len() > MAX_OBJECT_BYTES {
            return Err(Error::Corrupt(
                "global read tree head exceeds maximum object bytes".into(),
            ));
        }
        let payload = if let Some(cipher) = self.inner.inventory_cipher() {
            let context = s3v_format::layout::encryption_context(key)?;
            cipher.decrypt(&context, encoded).await?
        } else {
            decode_envelope(encoded)?
        };
        Ok(Some((payload, etag)))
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
        let path = checked_path(key)?;
        let encoded = if let Some(cipher) = self.inner.inventory_cipher() {
            let context = s3v_format::layout::encryption_context(key)?;
            cipher.encrypt(&context, &bytes).await?
        } else {
            encode_envelope(&bytes)?
        };
        if encoded.len() > MAX_OBJECT_BYTES {
            return Err(Error::Capacity(
                "global read tree head exceeds maximum object bytes".into(),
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
                "global read tree head CAS put failed: {error}"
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
