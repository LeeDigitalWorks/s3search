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

/// Encryption consumer boundary; the concrete provider remains in the composing application.
#[async_trait]
pub trait ObjectCipher: Send + Sync {
    async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> Result<Bytes>;
    async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> Result<Bytes>;

    /// Optionally authenticate and decrypt plaintext byte ranges directly from `store`
    /// without downloading the full object. Returns `Ok(None)` to fall back to full `decrypt`.
    async fn decrypt_ranges(
        &self,
        _context: &ScopedContext,
        _store: &dyn object_store::ObjectStore,
        _path: &object_store::path::Path,
        _expected_bytes: u64,
        _ranges: &[std::ops::Range<u64>],
    ) -> Result<Option<Vec<Bytes>>> {
        Ok(None)
    }

    /// Evict any cached unwrapped key material scoped to `tenant`.
    fn evict_tenant(&self, _tenant: &str) {}

    /// Inspect only structural identity, without key access or mutation authorization.
    /// The static entry point permits read-only inspection without an encryption profile.
    fn inspect(encoded: &[u8]) -> Result<CipherIdentity>
    where
        Self: Sized;
}
