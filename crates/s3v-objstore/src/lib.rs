#![forbid(unsafe_code)]
//! Bounded immutable objects and single-object conditional coordination.
//! Encryption and observability remain consumer-owned at the composition boundary.

mod cipher;
mod conditional;
mod error;
pub mod provider_timing;
mod storage;

pub use cipher::{CipherIdentity, ObjectCipher, RangeDecryptError};
pub use conditional::{
    ConditionalAdmissionRejection, ConditionalOperation, ConditionalOperationBudget,
    ConditionalOperationObserver, ConditionalState, Versioned,
};
pub use error::{Error, Result};
pub use storage::{
    AdmissionRefusal, BlobStore, CheckpointDiskCacheLimits, HedgeOutcome, ImmutableIoBudget,
    ImmutableIoWaitOutcome, IoContext, IoOwner, ORPHAN_GRACE, ORPHAN_GRACE_MS, ObjectStoreBlob,
    PreparedBlob, S3Config, StorageObserver, StorageReadObserver, VerifiedOrphanProof,
    bounded_wal_retirement, building_checkpoint_for, cpu_owner_label, current_io_owner,
    fenced_retirement_release, retirement_visit_id, trace_retirement_visit,
    with_checkpoint_build_index, with_fenced_retirement_release, with_io_owner, with_read_io_scope,
    with_snapshot_pending_wait, with_wal_retirement_index,
};

/// Sized adapter forwarding an `Arc<dyn ObjectCipher>` without changing key or mode binding.
pub struct SharedObjectCipher(pub std::sync::Arc<dyn ObjectCipher>);

#[async_trait::async_trait]
impl ObjectCipher for SharedObjectCipher {
    async fn encrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        plaintext: &[u8],
    ) -> Result<bytes::Bytes> {
        self.0.encrypt(context, plaintext).await
    }

    async fn decrypt(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: bytes::Bytes,
    ) -> Result<bytes::Bytes> {
        self.0.decrypt(context, encoded).await
    }

    async fn decrypt_with_deadline(
        &self,
        context: &s3v_format::layout::ScopedContext,
        encoded: bytes::Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<bytes::Bytes> {
        self.0
            .decrypt_with_deadline(context, encoded, deadline)
            .await
    }

    async fn decrypt_ranges(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
    ) -> std::result::Result<Option<Vec<bytes::Bytes>>, RangeDecryptError> {
        self.0
            .decrypt_ranges(
                context,
                store,
                path,
                expected_bytes,
                expected_header_sha256,
                ranges,
            )
            .await
    }

    async fn decrypt_ranges_with_deadline(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<bytes::Bytes>>, RangeDecryptError> {
        self.0
            .decrypt_ranges_with_deadline(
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

    fn verified_header_sha256(&self, encoded: &[u8]) -> Option<[u8; 32]> {
        self.0.verified_header_sha256(encoded)
    }

    fn requires_verified_header_for_disk_ranges(&self) -> bool {
        self.0.requires_verified_header_for_disk_ranges()
    }

    fn max_concurrent_operations(&self) -> usize {
        self.0.max_concurrent_operations()
    }

    fn evict_tenant(&self, tenant: &str) {
        self.0.evict_tenant(tenant);
    }

    fn inspect(_encoded: &[u8]) -> Result<CipherIdentity> {
        Err(Error::Invalid(
            "dynamic cipher inspection unavailable".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct StubCipher {
        evicted: AtomicBool,
    }

    #[async_trait::async_trait]
    impl ObjectCipher for StubCipher {
        async fn encrypt(
            &self,
            _context: &s3v_format::layout::ScopedContext,
            plaintext: &[u8],
        ) -> Result<bytes::Bytes> {
            Ok(bytes::Bytes::copy_from_slice(plaintext))
        }

        async fn decrypt(
            &self,
            _context: &s3v_format::layout::ScopedContext,
            encoded: bytes::Bytes,
        ) -> Result<bytes::Bytes> {
            Ok(encoded)
        }

        fn verified_header_sha256(&self, encoded: &[u8]) -> Option<[u8; 32]> {
            (!encoded.is_empty()).then_some([0xAA; 32])
        }

        fn requires_verified_header_for_disk_ranges(&self) -> bool {
            true
        }

        fn max_concurrent_operations(&self) -> usize {
            7
        }

        fn evict_tenant(&self, tenant: &str) {
            if tenant == "tenant-a" {
                self.evicted.store(true, Ordering::Release);
            }
        }

        fn inspect(_encoded: &[u8]) -> Result<CipherIdentity> {
            Err(Error::Invalid("stub inspect".into()))
        }
    }

    #[test]
    fn shared_object_cipher_forwards_metadata_and_control_methods() {
        let inner = Arc::new(StubCipher {
            evicted: AtomicBool::new(false),
        });
        let shared = SharedObjectCipher(inner.clone());

        assert_eq!(shared.verified_header_sha256(b"hdr"), Some([0xAA; 32]));
        assert_eq!(shared.verified_header_sha256(b""), None);
        assert!(shared.requires_verified_header_for_disk_ranges());
        assert_eq!(shared.max_concurrent_operations(), 7);

        shared.evict_tenant("tenant-a");
        assert!(inner.evicted.load(Ordering::Acquire));

        assert!(matches!(
            SharedObjectCipher::inspect(b"hdr"),
            Err(Error::Invalid(_))
        ));
    }
}
