#![forbid(unsafe_code)]
//! Bounded immutable objects and single-object conditional coordination.
//! Encryption and observability remain consumer-owned at the composition boundary.

mod cipher;
mod conditional;
mod error;
pub mod provider_timing;
mod storage;

pub use cipher::{CipherIdentity, ObjectCipher, RangeDecryptError, RangeDescriptorProvenance};
pub use conditional::{
    ConditionalAdmissionRejection, ConditionalOperation, ConditionalOperationBudget,
    ConditionalOperationObserver, ConditionalState, Versioned,
};
pub use error::{Error, Result};
pub use storage::{
    AdmissionRefusal, BlobStore, CheckpointDiskCacheLimits, HedgeOutcome, ImmutableIoBudget,
    ImmutableIoWaitOutcome, IoContext, IoOwner, ORPHAN_GRACE, ORPHAN_GRACE_MS, ObjectStoreBlob,
    PhysicalIoObserver, PlaintextRangeTarget, PreparedBlob, S3Config, StorageObserver,
    StorageReadObserver, UploadedObject, VerifiedOrphanProof, bounded_wal_retirement,
    building_checkpoint_for, cpu_owner_label, current_io_contention_tracker, current_io_owner,
    current_io_tenant, fenced_retirement_release, is_physical_io_observer_active,
    retirement_visit_id, trace_retirement_visit, with_checkpoint_build_index,
    with_fenced_retirement_release, with_io_contention_tracker, with_io_owner, with_io_tenant,
    with_optional_io_contention_tracker, with_physical_io_observer, with_read_io_scope,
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

    fn extract_range_descriptor(
        &self,
        reference: &s3v_proto::ObjectRef,
        plaintext_bytes: u64,
        encoded: &[u8],
    ) -> Result<Option<s3v_format::EnvelopeRangeDescriptor>> {
        self.0
            .extract_range_descriptor(reference, plaintext_bytes, encoded)
    }

    async fn decrypt_ranges_with_descriptor_and_deadline(
        &self,
        context: &s3v_format::layout::ScopedContext,
        store: &dyn object_store::ObjectStore,
        path: &object_store::path::Path,
        expected_bytes: u64,
        expected_object_sha256: Option<[u8; 32]>,
        expected_header_sha256: Option<[u8; 32]>,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        descriptor_provenance: RangeDescriptorProvenance,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<bytes::Bytes>>, RangeDecryptError> {
        self.0
            .decrypt_ranges_with_descriptor_and_deadline(
                context,
                store,
                path,
                expected_bytes,
                expected_object_sha256,
                expected_header_sha256,
                descriptor,
                descriptor_provenance,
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
        descriptor_extracted: AtomicBool,
        descriptor_range_called: AtomicBool,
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

        fn extract_range_descriptor(
            &self,
            reference: &s3v_proto::ObjectRef,
            plaintext_bytes: u64,
            encoded: &[u8],
        ) -> Result<Option<s3v_format::EnvelopeRangeDescriptor>> {
            self.descriptor_extracted.store(true, Ordering::Release);
            let sha = s3v_format::decode_hex_sha256(&reference.sha256)
                .ok_or_else(|| Error::Corrupt("invalid test sha".into()))?;
            let desc = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
                reference.bytes,
                plaintext_bytes,
                sha,
                bytes::Bytes::copy_from_slice(encoded),
            )
            .map_err(|_| Error::Corrupt("invalid test descriptor".into()))?;
            Ok(Some(desc))
        }

        async fn decrypt_ranges_with_descriptor_and_deadline(
            &self,
            _context: &s3v_format::layout::ScopedContext,
            _store: &dyn object_store::ObjectStore,
            _path: &object_store::path::Path,
            _expected_bytes: u64,
            _expected_object_sha256: Option<[u8; 32]>,
            _expected_header_sha256: Option<[u8; 32]>,
            _descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
            _descriptor_provenance: RangeDescriptorProvenance,
            _ranges: &[std::ops::Range<u64>],
            _deadline: tokio::time::Instant,
        ) -> std::result::Result<Option<Vec<bytes::Bytes>>, RangeDecryptError> {
            self.descriptor_range_called.store(true, Ordering::Release);
            Ok(Some(vec![bytes::Bytes::from_static(b"ok")]))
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

    struct UnsupportedDescriptorCipher;

    #[async_trait::async_trait]
    impl ObjectCipher for UnsupportedDescriptorCipher {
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

        fn inspect(_encoded: &[u8]) -> Result<CipherIdentity> {
            Err(Error::Invalid("unsupported inspect".into()))
        }
    }

    #[tokio::test]
    async fn shared_object_cipher_forwards_metadata_descriptor_and_control_methods() {
        let inner = Arc::new(StubCipher {
            evicted: AtomicBool::new(false),
            descriptor_extracted: AtomicBool::new(false),
            descriptor_range_called: AtomicBool::new(false),
        });
        let shared = SharedObjectCipher(inner.clone());

        assert_eq!(shared.verified_header_sha256(b"hdr"), Some([0xAA; 32]));
        assert_eq!(shared.verified_header_sha256(b""), None);
        assert!(shared.requires_verified_header_for_disk_ranges());
        assert_eq!(shared.max_concurrent_operations(), 7);

        shared.evict_tenant("tenant-a");
        assert!(inner.evicted.load(Ordering::Acquire));

        let reference = s3v_proto::ObjectRef {
            key: "v1/tenants/t/indexes/i/checkpoints/c/page".into(),
            sha256: s3v_format::encode_hex_32(&[0x11; 32]),
            bytes: 16,
        };
        let desc = shared
            .extract_range_descriptor(&reference, 8, b"hdr-bytes")
            .unwrap()
            .expect("forwarded descriptor");
        assert!(inner.descriptor_extracted.load(Ordering::Acquire));

        let ctx = s3v_format::layout::encryption_context(&reference.key).unwrap();
        let mem = object_store::memory::InMemory::new();
        let path = object_store::path::Path::from(reference.key.as_str());
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        let slices = shared
            .decrypt_ranges_with_descriptor_and_deadline(
                &ctx,
                &mem,
                &path,
                reference.bytes,
                Some([0x11; 32]),
                None,
                Some(&desc),
                RangeDescriptorProvenance::AuthenticatedCheckpoint,
                std::slice::from_ref(&(0..2)),
                deadline,
            )
            .await
            .unwrap();
        assert_eq!(slices, Some(vec![bytes::Bytes::from_static(b"ok")]));
        assert!(inner.descriptor_range_called.load(Ordering::Acquire));

        // Unsupported cipher fails closed when a descriptor is provided.
        let unsupported = SharedObjectCipher(Arc::new(UnsupportedDescriptorCipher));
        assert!(
            unsupported
                .extract_range_descriptor(&reference, 8, b"hdr-bytes")
                .unwrap()
                .is_none()
        );
        let err = unsupported
            .decrypt_ranges_with_descriptor_and_deadline(
                &ctx,
                &mem,
                &path,
                reference.bytes,
                Some([0x11; 32]),
                None,
                Some(&desc),
                RangeDescriptorProvenance::AuthenticatedCheckpoint,
                std::slice::from_ref(&(0..2)),
                deadline,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, RangeDecryptError::Other(Error::Corrupt(_))));

        assert!(matches!(
            SharedObjectCipher::inspect(b"hdr"),
            Err(Error::Invalid(_))
        ));
    }
}
