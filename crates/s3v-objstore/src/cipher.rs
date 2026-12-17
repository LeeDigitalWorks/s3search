use crate::Result;
use async_trait::async_trait;
use bytes::Bytes;
use s3v_format::layout::ScopedContext;
use s3v_proto::IndexId;

/// Structural identity from an encrypted header. This grants no key or retirement authority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CipherIdentity {
    pub index: IndexId,
    pub object_key: String,
}

/// Provenance of a detached `S3SE` range descriptor supplied for range decryption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeDescriptorProvenance {
    /// Descriptor was read from authenticated, validated checkpoint metadata
    /// (such as an encrypted `L1PartitionDir`) for a protected checkpoint object key.
    AuthenticatedCheckpoint,
    /// Descriptor was supplied without checkpoint-directory authentication; requires
    /// an independently trusted `expected_header_sha256` before any KMS unwrap or I/O.
    UnverifiedCaller,
}

/// Classifies range-decryption failures across the `ObjectCipher` boundary so local
/// ciphertext disk caches only evict and fall back on confirmed ciphertext corruption,
/// never on caller bounds errors, key-unwrap/KEK mismatches, or KMS/dependency failures.
#[derive(Debug)]
pub enum RangeDecryptError {
    /// Ciphertext header, digest, or chunk bytes read from `store` failed framing or
    /// authentication checks; evict a cached local resident and fall back to remote storage.
    CiphertextCorrupt(crate::Error),
    /// Request validation/bounds, key-unwrapping/KEK authentication, authorization,
    /// capacity, dependency, or transport failure not attributable to local ciphertext
    /// corruption; propagate directly without evicting a healthy resident.
    Other(crate::Error),
}

impl RangeDecryptError {
    pub fn into_error(self) -> crate::Error {
        match self {
            Self::CiphertextCorrupt(err) | Self::Other(err) => err,
        }
    }
}

/// Encryption consumer boundary; the concrete provider remains in the composing application.
#[async_trait]
pub trait ObjectCipher: Send + Sync {
    async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> Result<Bytes>;
    async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> Result<Bytes>;

    /// Authenticate and decrypt an object payload bounded by the caller's deadline.
    ///
    /// Compatibility default delegates to [`Self::decrypt`], ignoring `_deadline`, and relies on
    /// an enclosing caller timeout. Implementations with local queues or admission budgets should
    /// override this to preserve local capacity error classification at deadline expiry.
    async fn decrypt_with_deadline(
        &self,
        context: &ScopedContext,
        encoded: Bytes,
        _deadline: tokio::time::Instant,
    ) -> Result<Bytes> {
        self.decrypt(context, encoded).await
    }

    /// Optionally authenticate and decrypt plaintext byte ranges directly from `store`
    /// without downloading the full object. Returns `Ok(None)` to fall back to full `decrypt`.
    async fn decrypt_ranges(
        &self,
        _context: &ScopedContext,
        _store: &dyn object_store::ObjectStore,
        _path: &object_store::path::Path,
        _expected_bytes: u64,
        _expected_header_sha256: Option<[u8; 32]>,
        _ranges: &[std::ops::Range<u64>],
    ) -> std::result::Result<Option<Vec<Bytes>>, RangeDecryptError> {
        Ok(None)
    }

    /// Authenticate and decrypt plaintext byte ranges bounded by the caller's deadline.
    ///
    /// Compatibility default delegates to [`Self::decrypt_ranges`], ignoring `_deadline`, and
    /// relies on an enclosing caller timeout. Implementations with local queues or admission
    /// budgets should override this to preserve local capacity error classification.
    #[allow(clippy::too_many_arguments)]
    async fn decrypt_ranges_with_deadline(
        &self,
        context: &ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
        _deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<Bytes>>, RangeDecryptError> {
        self.decrypt_ranges(
            context,
            store,
            path,
            expected_bytes,
            expected_header_sha256,
            ranges,
        )
        .await
    }

    /// Extract a detached range descriptor from verified encoded ciphertext bytes.
    ///
    /// Returns `Ok(None)` when the cipher or object format does not emit range descriptors.
    fn extract_range_descriptor(
        &self,
        _reference: &s3v_proto::ObjectRef,
        _plaintext_bytes: u64,
        _encoded: &[u8],
    ) -> Result<Option<s3v_format::EnvelopeRangeDescriptor>> {
        Ok(None)
    }

    /// Authenticate and decrypt plaintext byte ranges using an optional persisted range
    /// descriptor, bounded by the caller's deadline.
    ///
    /// Default fails closed when a descriptor is supplied for an unsupported cipher, and
    /// delegates to [`Self::decrypt_ranges_with_deadline`] when `descriptor` is `None`.
    #[allow(clippy::too_many_arguments)]
    async fn decrypt_ranges_with_descriptor_and_deadline(
        &self,
        context: &ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        _expected_object_sha256: Option<[u8; 32]>,
        expected_header_sha256: Option<[u8; 32]>,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        _descriptor_provenance: RangeDescriptorProvenance,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<Bytes>>, RangeDecryptError> {
        if descriptor.is_some() {
            return Err(RangeDecryptError::Other(crate::Error::Corrupt(
                "range descriptor supplied for unsupported cipher".into(),
            )));
        }
        self.decrypt_ranges_with_deadline(
            context,
            store,
            path,
            expected_bytes,
            expected_header_sha256,
            ranges,
            deadline,
        )
        .await
    }

    /// Compute an authenticated header digest from verified immutable ciphertext bytes
    /// before inserting into the local ciphertext disk cache.
    fn verified_header_sha256(&self, _encoded: &[u8]) -> Option<[u8; 32]> {
        None
    }

    /// Whether sparse range reads from the local ciphertext disk cache require
    /// a persisted verified header digest before invoking `decrypt_ranges`.
    fn requires_verified_header_for_disk_ranges(&self) -> bool {
        false
    }

    /// Maximum concurrent operations safely admitted by this cipher.
    fn max_concurrent_operations(&self) -> usize {
        usize::MAX
    }

    /// Evict any cached unwrapped key material scoped to `tenant`.
    fn evict_tenant(&self, _tenant: &str) {}

    /// Inspect only structural identity, without key access or mutation authorization.
    /// The static entry point permits read-only inspection without an encryption profile.
    fn inspect(encoded: &[u8]) -> Result<CipherIdentity>
    where
        Self: Sized;
}
