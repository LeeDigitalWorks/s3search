//! Object-core adapters. Encryption and metrics implementations remain in root.
use super::{EnvelopeCodec, KeyContext};
use crate::Error;
use async_trait::async_trait;
use bytes::Bytes;
use s3v_format::layout::ScopedContext;
use s3v_objstore::{CipherIdentity, Error as ObjectError, ObjectCipher, Result as ObjectResult};

fn key_context(context: &ScopedContext) -> KeyContext {
    KeyContext {
        index: context.index.clone(),
        object_key: context.object_key.clone(),
    }
}

fn cipher(error: Error) -> ObjectError {
    match error {
        Error::Unauthorized => ObjectError::Unauthorized,
        Error::Invalid(message) => ObjectError::Invalid(message),
        Error::Capacity(message) => ObjectError::Capacity(message),
        Error::Corrupt(message) => ObjectError::Corrupt(message),
        Error::Dependency(message) => ObjectError::Dependency(message),
        Error::ObjectStorage { category, source } => {
            ObjectError::ObjectStorage { category, source }
        }
        error => ObjectError::Cipher(Box::new(error)),
    }
}

fn convert_u64_ranges(
    ranges: &[std::ops::Range<u64>],
) -> std::result::Result<Vec<std::ops::Range<usize>>, s3v_objstore::RangeDecryptError> {
    let mut usize_ranges = Vec::with_capacity(ranges.len());
    for range in ranges {
        let start = usize::try_from(range.start).map_err(|_| {
            s3v_objstore::RangeDecryptError::Other(cipher(Error::Corrupt(
                "plaintext range offset overflow".into(),
            )))
        })?;
        let end = usize::try_from(range.end).map_err(|_| {
            s3v_objstore::RangeDecryptError::Other(cipher(Error::Corrupt(
                "plaintext range offset overflow".into(),
            )))
        })?;
        usize_ranges.push(start..end);
    }
    Ok(usize_ranges)
}

fn map_range_decrypt_error(err: super::ClassifiedRangeError) -> s3v_objstore::RangeDecryptError {
    match err {
        super::ClassifiedRangeError::CiphertextCorrupt(err) => {
            s3v_objstore::RangeDecryptError::CiphertextCorrupt(cipher(err))
        }
        super::ClassifiedRangeError::Other(err) => {
            s3v_objstore::RangeDecryptError::Other(cipher(err))
        }
    }
}

#[async_trait]
impl ObjectCipher for EnvelopeCodec {
    async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> ObjectResult<Bytes> {
        EnvelopeCodec::encrypt(self, &key_context(context), plaintext)
            .await
            .map_err(cipher)
    }

    async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> ObjectResult<Bytes> {
        EnvelopeCodec::decrypt_bytes(self, &key_context(context), encoded)
            .await
            .map_err(cipher)
    }

    async fn decrypt_with_deadline(
        &self,
        context: &ScopedContext,
        encoded: Bytes,
        deadline: tokio::time::Instant,
    ) -> ObjectResult<Bytes> {
        EnvelopeCodec::decrypt_bytes_until(self, &key_context(context), encoded, deadline)
            .await
            .map_err(cipher)
    }

    async fn decrypt_ranges(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
    ) -> std::result::Result<Option<Vec<Bytes>>, s3v_objstore::RangeDecryptError> {
        let usize_ranges = convert_u64_ranges(ranges)?;
        let target = super::VerifiedRangeTarget {
            expected_bytes,
            expected_header_sha256,
        };
        EnvelopeCodec::open_plaintext_ranges_verified_classified(
            self,
            context,
            store,
            path,
            &target,
            &usize_ranges,
        )
        .await
        .map(Some)
        .map_err(map_range_decrypt_error)
    }

    async fn decrypt_ranges_with_deadline(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        expected_bytes: u64,
        expected_header_sha256: Option<[u8; 32]>,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<Bytes>>, s3v_objstore::RangeDecryptError> {
        let usize_ranges = convert_u64_ranges(ranges)?;
        let target = super::VerifiedRangeTarget {
            expected_bytes,
            expected_header_sha256,
        };
        EnvelopeCodec::open_plaintext_ranges_verified_classified_until(
            self,
            context,
            store,
            path,
            &target,
            &usize_ranges,
            deadline,
        )
        .await
        .map(Some)
        .map_err(map_range_decrypt_error)
    }

    fn extract_range_descriptor(
        &self,
        reference: &s3v_proto::ObjectRef,
        plaintext_bytes: u64,
        encoded: &[u8],
    ) -> ObjectResult<Option<s3v_format::EnvelopeRangeDescriptor>> {
        EnvelopeCodec::extract_range_descriptor(self, reference, plaintext_bytes, encoded)
            .map_err(cipher)
    }

    async fn decrypt_ranges_with_descriptor_and_deadline(
        &self,
        context: &ScopedContext,
        store: &dyn ::object_store::ObjectStore,
        path: &::object_store::path::Path,
        expected_bytes: u64,
        expected_object_sha256: Option<[u8; 32]>,
        expected_header_sha256: Option<[u8; 32]>,
        descriptor: Option<&s3v_format::EnvelopeRangeDescriptor>,
        descriptor_provenance: s3v_objstore::RangeDescriptorProvenance,
        ranges: &[std::ops::Range<u64>],
        deadline: tokio::time::Instant,
    ) -> std::result::Result<Option<Vec<Bytes>>, s3v_objstore::RangeDecryptError> {
        let usize_ranges = convert_u64_ranges(ranges)?;
        let target = super::DescriptorRangeTarget {
            expected_bytes,
            expected_object_sha256,
            expected_header_sha256,
            descriptor,
            descriptor_provenance,
        };
        EnvelopeCodec::open_plaintext_ranges_with_descriptor_classified_until(
            self,
            context,
            store,
            path,
            &target,
            &usize_ranges,
            deadline,
        )
        .await
        .map(Some)
        .map_err(map_range_decrypt_error)
    }

    fn verified_header_sha256(&self, encoded: &[u8]) -> Option<[u8; 32]> {
        super::envelope_header_sha256(encoded)
    }

    fn requires_verified_header_for_disk_ranges(&self) -> bool {
        true
    }

    fn max_concurrent_operations(&self) -> usize {
        EnvelopeCodec::max_concurrent_operations(self)
    }

    fn evict_tenant(&self, tenant: &str) {
        let _ = EnvelopeCodec::evict_tenant(self, tenant);
    }

    fn inspect(encoded: &[u8]) -> ObjectResult<CipherIdentity> {
        super::inspect_envelope(encoded)
            .map(|info| CipherIdentity {
                index: info.index,
                object_key: info.object_key,
            })
            .map_err(cipher)
    }
}

impl s3v_objstore::StorageObserver for crate::metrics::Metrics {
    fn observe_checkpoint_upload(&self, bytes: u64) {
        crate::metrics::Metrics::observe_checkpoint_upload(self, bytes);
    }

    fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64) {
        crate::metrics::Metrics::observe_checkpoint_storage_read(self, source, bytes);
    }

    fn observe_checkpoint_disk_cache(&self, operation: &'static str, outcome: &'static str) {
        crate::metrics::Metrics::observe_checkpoint_disk_cache(self, operation, outcome);
    }

    fn set_checkpoint_disk_cache_gauge(&self, kind: &'static str, value: u64) {
        crate::metrics::Metrics::set_checkpoint_disk_cache_gauge(self, kind, value);
    }

    fn observe_disk_cache_write(
        &self,
        mode: &'static str,
        bytes: u64,
        writeback: std::time::Duration,
    ) {
        crate::metrics::Metrics::observe_disk_cache_write(self, mode, bytes, writeback);
    }

    fn set_disk_cache_dirty_bytes(&self, bytes: u64) {
        crate::metrics::Metrics::set_disk_cache_dirty_bytes(self, bytes);
    }

    fn observe_disk_cache_fadvise(&self, operation: &'static str, bytes: u64, ok: bool) {
        crate::metrics::Metrics::observe_disk_cache_fadvise(self, operation, bytes, ok);
    }

    fn observe_disk_cache_insert_bypass(&self, reason: &'static str) {
        crate::metrics::Metrics::observe_disk_cache_insert_bypass(self, reason);
    }

    fn observe_immutable_hedge(&self, outcome: s3v_objstore::HedgeOutcome) {
        crate::metrics::Metrics::observe_immutable_hedge(self, outcome);
    }
}

/// Preserve root errors and exact provider/key-manager sources across the crate boundary.
impl From<ObjectError> for Error {
    fn from(error: ObjectError) -> Self {
        match error {
            ObjectError::Invalid(message) => Self::Invalid(message),
            ObjectError::Unauthorized => Self::Unauthorized,
            ObjectError::Capacity(message) => Self::Capacity(message),
            ObjectError::Corrupt(message) => Self::Corrupt(message),
            ObjectError::Dependency(message) => Self::Dependency(message),
            ObjectError::IdempotencyConflict => Self::IdempotencyConflict,
            ObjectError::UnknownOutcome => Self::UnknownOutcome,
            ObjectError::ObjectStorage { category, source } => {
                Self::ObjectStorage { category, source }
            }
            ObjectError::Cipher(source) => match source.downcast::<Error>() {
                Ok(source) => *source,
                Err(_) => Self::Dependency("object cipher operation failed".into()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        crypto::{LocalKeyManager, SecretKey},
        model::{CommitToken, Document, FORMAT_VERSION, IndexId, IndexSchema, Metric, Mutation},
    };
    use object_store::memory::InMemory;
    use s3v_commit::{CommitError, ObjectMetadata};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use tokio::sync::Semaphore;

    #[derive(Clone, Copy, Debug)]
    enum CutFailure {
        Capacity,
        CapacityAfterWait,
        Dependency,
        ObjectStorage,
    }

    struct CutFailureCipher {
        codec: EnvelopeCodec,
        cpu: Arc<Semaphore>,
        failure: CutFailure,
        armed: AtomicBool,
    }

    #[async_trait]
    impl ObjectCipher for CutFailureCipher {
        async fn encrypt(&self, context: &ScopedContext, plaintext: &[u8]) -> ObjectResult<Bytes> {
            // The append writes and verifies its immutable data slot before
            // trying to prepare the sealed cut.
            if !context.object_key.contains("/slot-cuts/")
                || !self.armed.swap(false, Ordering::SeqCst)
            {
                return ObjectCipher::encrypt(&self.codec, context, plaintext).await;
            }
            match self.failure {
                CutFailure::Capacity | CutFailure::CapacityAfterWait => {
                    let _permit = self.cpu.clone().try_acquire_owned().unwrap();
                    ObjectCipher::encrypt(&self.codec, context, plaintext).await
                }
                CutFailure::Dependency => Err(cipher(Error::Dependency(
                    "key manager deadline exceeded".into(),
                ))),
                CutFailure::ObjectStorage => Err(cipher(Error::ObjectStorage {
                    category: "synthetic key store",
                    source: object_store::Error::Generic {
                        store: "synthetic key store",
                        source: std::io::Error::other("injected transport error").into(),
                    },
                })),
            }
        }

        async fn decrypt(&self, context: &ScopedContext, encoded: Bytes) -> ObjectResult<Bytes> {
            ObjectCipher::decrypt(&self.codec, context, encoded).await
        }

        fn inspect(encoded: &[u8]) -> ObjectResult<CipherIdentity> {
            <EnvelopeCodec as ObjectCipher>::inspect(encoded)
        }
    }

    async fn post_slot_failure_reconciles_the_original_request(failure: CutFailure) {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let cpu = Arc::new(Semaphore::new(1));
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "key".into(), SecretKey::new([9; 32])).unwrap(),
        );
        let wait = match failure {
            CutFailure::CapacityAfterWait => std::time::Duration::from_millis(10),
            _ => std::time::Duration::ZERO,
        };
        let cipher = Arc::new(CutFailureCipher {
            codec: EnvelopeCodec::with_cpu_budget(keys, cpu.clone()).with_encryption_cpu_wait(wait),
            cpu,
            failure,
            armed: AtomicBool::new(false),
        });
        let metadata = ObjectMetadata::new(
            Arc::new(InMemory::new()),
            "crypto-capacity",
            Some(cipher.clone()),
        )
        .unwrap();
        metadata.create_index(&id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();
        let batch = |request: &str| {
            s3v_ingest::prepare_batch(
                &id,
                &schema,
                request,
                vec![Mutation::Upsert {
                    document: Document {
                        key: request.into(),
                        vector: vec![1.0, 0.0],
                        metadata: Default::default(),
                        text: None,
                    },
                }],
            )
            .unwrap()
            .into_parts()
        };
        let (first, _, digest) = batch("first");
        cipher.armed.store(true, Ordering::SeqCst);
        let interrupted = metadata.commit_slot(&id, &writer, &first, &digest).await;
        assert!(
            matches!(interrupted, Err(CommitError::UnknownOutcome)),
            "{failure:?}: {interrupted:?}"
        );
        assert!(!cipher.armed.load(Ordering::SeqCst));
        assert_eq!(metadata.snapshot(&id).await.unwrap().cursor, 0);
        assert_eq!(
            metadata
                .lookup_request(&id, "first", &digest)
                .await
                .unwrap(),
            None
        );

        let (next, _, next_digest) = batch("next");
        let next = metadata
            .commit_slot(&id, &writer, &next, &next_digest)
            .await
            .unwrap();
        assert_eq!((next.first_sequence, next.last_sequence), (2, 2));
        let replay = metadata
            .commit_slot(&id, &writer, &first, &digest)
            .await
            .unwrap();
        assert_eq!((replay.first_sequence, replay.last_sequence), (1, 1));
        let recovered = metadata.snapshot(&id).await.unwrap();
        assert_eq!(recovered.cursor, 2);
        assert_eq!(recovered.wal.len(), 2);
        assert_eq!(recovered.wal[0].request_id, "first");
        assert_eq!(recovered.wal[1].request_id, "next");
    }

    #[tokio::test]
    async fn post_slot_cipher_failures_reconcile_the_original_request() {
        for failure in [
            CutFailure::Capacity,
            CutFailure::CapacityAfterWait,
            CutFailure::Dependency,
            CutFailure::ObjectStorage,
        ] {
            post_slot_failure_reconciles_the_original_request(failure).await;
        }
    }

    #[tokio::test]
    async fn grouped_32_members_commit_cleanly_under_default_envelope_codec_budget() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let keys = Arc::new(
            LocalKeyManager::new(id.tenant.clone(), "key".into(), SecretKey::new([7; 32])).unwrap(),
        );
        // Uses EnvelopeCodec::new defaults (ENVELOPE_CPU_CONCURRENCY = 4,
        // operations = 16, encryption_cpu_wait = Duration::ZERO).
        let codec: Arc<dyn ObjectCipher> = Arc::new(EnvelopeCodec::new(keys));
        let metadata =
            ObjectMetadata::new(Arc::new(InMemory::new()), "grouped-32-crypto", Some(codec))
                .unwrap()
                .with_create_first_publication(true);
        metadata.create_index(&id, &schema).await.unwrap();
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();

        let member_batches: Vec<(String, s3v_proto::model::WalBatch, String)> = (0..32)
            .map(|i| {
                let request_id = uuid::Uuid::new_v4().to_string();
                let (batch, _, digest) = s3v_ingest::prepare_batch(
                    &id,
                    &schema,
                    &request_id,
                    vec![Mutation::Upsert {
                        document: Document {
                            key: format!("doc-{i}"),
                            vector: vec![i as f32, 1.0],
                            metadata: Default::default(),
                            text: None,
                        },
                    }],
                )
                .unwrap()
                .into_parts();
                (request_id, batch, digest)
            })
            .collect();
        let group_id = format!("g4_{}", uuid::Uuid::new_v4());
        let group_mutations: Vec<Mutation> = member_batches
            .iter()
            .flat_map(|(_, batch, _)| batch.mutations.iter().cloned())
            .collect();
        let (group_batch, _, group_digest) =
            s3v_ingest::prepare_batch(&id, &schema, &group_id, group_mutations)
                .unwrap()
                .into_parts();
        let members: Vec<(&str, usize)> = member_batches
            .iter()
            .map(|(request_id, batch, _)| (request_id.as_str(), batch.mutations.len()))
            .collect();

        let token = metadata
            .commit_grouped_manifest_slot(&id, &writer, &group_batch, &group_digest, &members)
            .await
            .expect("32-member g4_ slot commit must not hit encryption CPU capacity");
        assert_eq!((token.first_sequence, token.last_sequence), (1, 32));

        for (i, (request_id, _, digest)) in member_batches.iter().enumerate() {
            let expected_seq = (i + 1) as u64;
            assert_eq!(
                metadata
                    .lookup_request(&id, request_id, digest)
                    .await
                    .unwrap(),
                Some(CommitToken {
                    first_sequence: expected_seq,
                    last_sequence: expected_seq,
                })
            );
        }
    }

    #[derive(Debug)]
    struct RangeCountingStore {
        inner: Arc<InMemory>,
        get_calls: std::sync::atomic::AtomicUsize,
        get_ranges_calls: std::sync::atomic::AtomicUsize,
        bytes_read: std::sync::atomic::AtomicUsize,
    }

    impl RangeCountingStore {
        fn new(inner: Arc<InMemory>) -> Self {
            Self {
                inner,
                get_calls: std::sync::atomic::AtomicUsize::new(0),
                get_ranges_calls: std::sync::atomic::AtomicUsize::new(0),
                bytes_read: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn reset_counts(&self) {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_calls.store(0, SeqCst);
            self.get_ranges_calls.store(0, SeqCst);
            self.bytes_read.store(0, SeqCst);
        }
    }

    impl std::fmt::Display for RangeCountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RangeCountingStore")
        }
    }

    #[async_trait]
    impl object_store::ObjectStore for RangeCountingStore {
        async fn put_opts(
            &self,
            l: &object_store::path::Path,
            p: object_store::PutPayload,
            o: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }

        async fn put_multipart_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }

        async fn get_opts(
            &self,
            l: &object_store::path::Path,
            o: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use std::sync::atomic::Ordering::SeqCst;
            let is_head = o.head;
            let res = self.inner.get_opts(l, o).await?;
            if !is_head {
                self.get_calls.fetch_add(1, SeqCst);
                self.bytes_read
                    .fetch_add((res.range.end - res.range.start) as usize, SeqCst);
            }
            Ok(res)
        }

        async fn get_ranges(
            &self,
            l: &object_store::path::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            use std::sync::atomic::Ordering::SeqCst;
            self.get_ranges_calls.fetch_add(1, SeqCst);
            let chunks = self.inner.get_ranges(l, ranges).await?;
            let bytes: usize = chunks.iter().map(Bytes::len).sum();
            self.bytes_read.fetch_add(bytes, SeqCst);
            Ok(chunks)
        }

        fn delete_stream(
            &self,
            locs: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locs)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            p: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(p).await
        }

        async fn copy_opts(
            &self,
            f: &object_store::path::Path,
            t: &object_store::path::Path,
            o: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(f, t, o).await
        }
    }

    #[tokio::test]
    async fn object_store_blob_get_plaintext_ranges_uses_s3se_disk_cache_and_plaintext_fallback() {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([9; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let disk_dir = tempfile::tempdir().unwrap();
        let enc_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut payload = Vec::with_capacity(512 * 1024);
        while payload.len() < 512 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            payload.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload_bytes = Bytes::from(payload);
        let ckpt_key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000001/l1-rerank/0/0/0";
        let reference = enc_store
            .put(ckpt_key, payload_bytes.clone())
            .await
            .unwrap();

        let ranges = [0..1024_u64, 200_000..204_096_u64];
        counting.reset_counts();
        let slices = enc_store
            .get_plaintext_ranges(&reference, &ranges)
            .await
            .unwrap();
        assert_eq!(slices[0].as_ref(), &payload_bytes[0..1024]);
        assert_eq!(slices[1].as_ref(), &payload_bytes[200_000..204_096]);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);
        assert!(
            counting.bytes_read.load(SeqCst) < reference.bytes as usize / 2,
            "expected S3SE range read to transfer far less than full object ({} vs {})",
            counting.bytes_read.load(SeqCst),
            reference.bytes
        );

        // Full get populates S3-FIFO disk cache; subsequent range read performs 0 remote S3 I/O.
        let full = enc_store.get(&reference).await.unwrap();
        assert_eq!(full, payload_bytes);
        enc_store.checkpoint_disk_cache_idle().await;
        counting.reset_counts();
        let cached_slices = enc_store
            .get_plaintext_ranges(&reference, &ranges)
            .await
            .unwrap();
        assert_eq!(cached_slices, slices);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert_eq!(counting.bytes_read.load(SeqCst), 0);

        // Plaintext ObjectStoreBlob (codec == None) falls back cleanly to verified full get + slice.
        let plain_store = ObjectStoreBlob::new(counting.clone());
        let plain_ref = plain_store
            .put(
                "v1/tenants/tenant/indexes/index/checkpoints/plain",
                payload_bytes.clone(),
            )
            .await
            .unwrap();
        counting.reset_counts();
        let plain_slices = plain_store
            .get_plaintext_ranges(&plain_ref, &ranges)
            .await
            .unwrap();
        assert_eq!(plain_slices, slices);
        assert_eq!(counting.get_calls.load(SeqCst), 1);
        assert!(matches!(
            plain_store
                .get_plaintext_ranges(
                    &plain_ref,
                    std::slice::from_ref(&(0..(payload_bytes.len() as u64 + 1))),
                )
                .await,
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn cipher_and_object_error_round_trip_preserves_domain_variants() {
        assert!(matches!(
            Error::from(cipher(Error::Unauthorized)),
            Error::Unauthorized
        ));
        assert!(matches!(
            Error::from(cipher(Error::Invalid("bad key context".into()))),
            Error::Invalid(msg) if msg == "bad key context"
        ));
        assert!(matches!(
            Error::from(cipher(Error::Capacity("cpu saturated".into()))),
            Error::Capacity(msg) if msg == "cpu saturated"
        ));
        assert!(matches!(
            Error::from(cipher(Error::Corrupt("plaintext byte range out of bounds".into()))),
            Error::Corrupt(msg) if msg == "plaintext byte range out of bounds"
        ));
        assert!(matches!(
            Error::from(cipher(Error::Dependency("kms timeout".into()))),
            Error::Dependency(msg) if msg == "kms timeout"
        ));
        assert!(matches!(
            Error::from(cipher(Error::ObjectStorage {
                category: "range read",
                source: object_store::Error::Generic {
                    store: "test",
                    source: std::io::Error::other("io err").into(),
                },
            })),
            Error::ObjectStorage {
                category: "range read",
                ..
            }
        ));
        assert!(matches!(
            Error::from(cipher(Error::NotFound)),
            Error::NotFound
        ));
    }

    #[tokio::test]
    async fn production_adapter_preserves_nvme_cache_on_auth_capacity_dependency_and_oob_and_evicts_on_tamper()
     {
        use crate::{
            crypto::{DataKey, KeyManager, WrappedKey},
            storage::{BlobStore, ObjectStoreBlob},
        };
        use std::sync::{Mutex as StdMutex, atomic::Ordering::SeqCst};

        #[derive(Clone, Copy)]
        enum UnwrapFault {
            None,
            Unauthorized,
            Capacity,
            Dependency,
        }

        struct FaultableKeyManager {
            inner: LocalKeyManager,
            fault: StdMutex<UnwrapFault>,
        }

        #[async_trait]
        impl KeyManager for FaultableKeyManager {
            async fn generate_data_key(&self, context: &KeyContext) -> crate::Result<DataKey> {
                self.inner.generate_data_key(context).await
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> crate::Result<SecretKey> {
                let fault = *self.fault.lock().unwrap();
                match fault {
                    UnwrapFault::None => self.inner.unwrap_data_key(context, wrapped).await,
                    UnwrapFault::Unauthorized => Err(Error::Unauthorized),
                    UnwrapFault::Capacity => Err(Error::Capacity("kms throttled".into())),
                    UnwrapFault::Dependency => Err(Error::Dependency("kms unavailable".into())),
                }
            }
        }

        fn find_cached_blob(dir: &std::path::Path, expected_len: u64) -> std::path::PathBuf {
            let mut stack = vec![dir.to_path_buf()];
            while let Some(cur) = stack.pop() {
                for entry in std::fs::read_dir(&cur).unwrap() {
                    let entry = entry.unwrap();
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.is_file() && entry.metadata().unwrap().len() == expected_len {
                        return path;
                    }
                }
            }
            panic!(
                "cached blob of {expected_len} bytes not found under {}",
                dir.display()
            );
        }

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let keys = Arc::new(FaultableKeyManager {
            inner: LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([9; 32]))
                .unwrap(),
            fault: StdMutex::new(UnwrapFault::None),
        });
        let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let disk_dir = tempfile::tempdir().unwrap();
        let enc_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let payload_bytes = Bytes::from(
            (0..256 * 1024)
                .map(|i| ((i * 17 + 3) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let ckpt_key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000002/l1-rerank/0/0/0";
        let reference = enc_store
            .put(ckpt_key, payload_bytes.clone())
            .await
            .unwrap();

        // Populate NVMe disk cache with a full get().
        assert_eq!(enc_store.get(&reference).await.unwrap(), payload_bytes);
        enc_store.checkpoint_disk_cache_idle().await;
        assert!(enc_store.checkpoint_cached_on_disk(&reference));

        // 1. Unauthorized, Capacity, and Dependency from EnvelopeCodec/KMS return immediately
        //    with zero remote S3 I/O and MUST preserve the healthy NVMe cache entry.
        for (fault, check) in [
            (
                UnwrapFault::Unauthorized,
                Box::new(|err: &Error| matches!(err, Error::Unauthorized))
                    as Box<dyn Fn(&Error) -> bool>,
            ),
            (
                UnwrapFault::Capacity,
                Box::new(|err: &Error| matches!(err, Error::Capacity(_))),
            ),
            (
                UnwrapFault::Dependency,
                Box::new(|err: &Error| matches!(err, Error::Dependency(_))),
            ),
        ] {
            counting.reset_counts();
            enc_store.evict_tenant_cipher_cache("tenant");
            *keys.fault.lock().unwrap() = fault;
            let err = enc_store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..1024)))
                .await
                .unwrap_err();
            assert!(check(&err), "unexpected error variant: {err:?}");
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
            assert!(
                enc_store.checkpoint_cached_on_disk(&reference),
                "non-corruption cipher error must preserve NVMe cache entry"
            );
        }

        // Clear fault and verify NVMe disk cache still serves ranges with 0 remote S3 I/O.
        *keys.fault.lock().unwrap() = UnwrapFault::None;
        counting.reset_counts();
        let ok_slices = enc_store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..1024)))
            .await
            .unwrap();
        assert_eq!(ok_slices[0].as_ref(), &payload_bytes[0..1024]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        // 2. Out-of-bounds plaintext range (even with cold header cache) returns immediately
        //    with zero remote S3 I/O and preserves the healthy NVMe cache entry.
        counting.reset_counts();
        enc_store.evict_tenant_cipher_cache("tenant");
        let oob_err = enc_store
            .get_plaintext_ranges(
                &reference,
                std::slice::from_ref(&(0..(payload_bytes.len() as u64 + 1))),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(&oob_err, Error::Corrupt(msg) if msg == "plaintext byte range out of bounds"),
            "unexpected OOB error: {oob_err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(enc_store.checkpoint_cached_on_disk(&reference));

        counting.reset_counts();
        let still_cached = enc_store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..1024)))
            .await
            .unwrap();
        assert_eq!(still_cached[0].as_ref(), &payload_bytes[0..1024]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        // 3. Tampered cached ciphertext invalidates the NVMe cache entry and recovers from S3.
        let cached_blob = find_cached_blob(disk_dir.path(), reference.bytes);
        {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&cached_blob)
                .unwrap();
            let tamper_offset = reference.bytes - 20;
            file.seek(SeekFrom::Start(tamper_offset)).unwrap();
            let mut b = [0u8; 1];
            file.read_exact(&mut b).unwrap();
            b[0] ^= 0xff;
            file.seek(SeekFrom::Start(tamper_offset)).unwrap();
            file.write_all(&b).unwrap();
            file.flush().unwrap();
        }

        counting.reset_counts();
        let tail_start = payload_bytes.len() as u64 - 1024;
        let tail_end = payload_bytes.len() as u64;
        let recovered = enc_store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(tail_start..tail_end)))
            .await
            .unwrap();
        assert_eq!(
            recovered[0].as_ref(),
            &payload_bytes[tail_start as usize..tail_end as usize]
        );
        assert!(
            counting.get_calls.load(SeqCst) > 0 || counting.get_ranges_calls.load(SeqCst) > 0,
            "expected remote S3 fallback after tampered NVMe chunk"
        );
        assert!(
            !enc_store.checkpoint_cached_on_disk(&reference),
            "tampered cached ciphertext must evict the NVMe cache entry"
        );
    }

    #[tokio::test]
    async fn cold_header_key_id_corruption_in_nvme_recovers_while_genuine_missing_key_propagates() {
        use crate::{
            crypto::{DataKey, KeyManager, WrappedKey},
            storage::{BlobStore, ObjectStoreBlob},
        };
        use std::sync::{Mutex as StdMutex, atomic::Ordering::SeqCst};

        struct RecordingKeyManager {
            inner: LocalKeyManager,
            unwrap_key_ids: Arc<StdMutex<Vec<String>>>,
        }

        #[async_trait]
        impl KeyManager for RecordingKeyManager {
            async fn generate_data_key(&self, context: &KeyContext) -> crate::Result<DataKey> {
                self.inner.generate_data_key(context).await
            }

            async fn unwrap_data_key(
                &self,
                context: &KeyContext,
                wrapped: &WrappedKey,
            ) -> crate::Result<SecretKey> {
                self.unwrap_key_ids
                    .lock()
                    .unwrap()
                    .push(wrapped.key_id.clone());
                self.inner.unwrap_data_key(context, wrapped).await
            }
        }

        fn find_blob(dir: &std::path::Path, expected_len: u64) -> std::path::PathBuf {
            let mut stack = vec![dir.to_path_buf()];
            while let Some(cur) = stack.pop() {
                for entry in std::fs::read_dir(&cur).unwrap() {
                    let entry = entry.unwrap();
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.is_file() && entry.metadata().unwrap().len() == expected_len {
                        return path;
                    }
                }
            }
            panic!("expected cached blob of length {expected_len}");
        }

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let disk_dir = tempfile::tempdir().unwrap();
        let persistent_dir = disk_dir.path().to_path_buf();

        // Register ONLY `"key"` (unregistered `"zey"` must never reach KMS unwrap).
        let keys_v1 =
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([9; 32])).unwrap();
        let recorded_unwraps = Arc::new(StdMutex::new(Vec::new()));
        let recording_keys = Arc::new(RecordingKeyManager {
            inner: keys_v1,
            unwrap_key_ids: Arc::clone(&recorded_unwraps),
        });

        let ckpt_key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000003/l1-rerank/0/0/0";
        let payload_bytes = Bytes::from(
            (0..128 * 1024)
                .map(|i| ((i * 29 + 5) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );

        let reference = {
            let codec = Arc::new(EnvelopeCodec::new(recording_keys.clone()));
            let store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(codec)
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    &persistent_dir,
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            let reference = store.put(ckpt_key, payload_bytes.clone()).await.unwrap();
            assert_eq!(store.get(&reference).await.unwrap(), payload_bytes);
            store.checkpoint_disk_cache_idle().await;
            assert!(store.checkpoint_cached_on_disk(&reference));
            reference
        };

        // 1. Mutate the exact wrapped key_id field (`FIXED_HEADER..FIXED_HEADER + key_len`)
        //    from `"key"` -> unregistered `"zey"` (same length, syntactically valid) using
        //    the S3SE header layout rather than scanning random nonce prefix bytes.
        //    Reopen with a completely fresh EnvelopeCodec (cold verified-header and DEK caches).
        //    Must reject header digest BEFORE KMS unwrap (zero `unwrap_data_key` calls with
        //    `"zey"`), evict the damaged NVMe entry, and recover exact plaintext from remote S3.
        {
            use crate::crypto::{FIXED_HEADER, parse_header_prefix};
            let blob_path = find_blob(&persistent_dir, reference.bytes);
            let mut raw = std::fs::read(&blob_path).unwrap();
            let key_len = u16::from_le_bytes([raw[40], raw[41]]) as usize;
            let key_end = FIXED_HEADER + key_len;
            assert_eq!(&raw[FIXED_HEADER..key_end], b"key");
            raw[FIXED_HEADER..key_end].copy_from_slice(b"zey");
            assert_eq!(parse_header_prefix(&raw).unwrap().wrapped.key_id, "zey");
            std::fs::write(&blob_path, &raw).unwrap();
        }

        {
            let cold_codec = Arc::new(EnvelopeCodec::new(recording_keys.clone()));
            let store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(cold_codec)
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    &persistent_dir,
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            assert!(store.checkpoint_cached_on_disk(&reference));

            counting.reset_counts();
            recorded_unwraps.lock().unwrap().clear();
            let recovered = store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(recovered[0].as_ref(), &payload_bytes[0..2048]);
            assert!(
                counting.get_calls.load(SeqCst) > 0 || counting.get_ranges_calls.load(SeqCst) > 0,
                "expected remote S3 recovery after cold header key_id tamper"
            );
            let unwraps = recorded_unwraps.lock().unwrap().clone();
            assert!(
                !unwraps.iter().any(|id| id == "zey"),
                "tampered key_id 'zey' must be rejected BEFORE KMS unwrap: {unwraps:?}"
            );
            assert!(
                !unwraps.is_empty() && unwraps.iter().all(|id| id == "key"),
                "remote S3 recovery must unwrap only 'key': {unwraps:?}"
            );
            store.checkpoint_disk_cache_idle().await;
            assert!(
                store.checkpoint_cached_on_disk(&reference),
                "restart SHA-256 rejection must fall back to authoritative remote GET and repair NVMe"
            );

            // Clean post-repair read must hit repaired NVMe locally with 0 remote S3 GETs.
            counting.reset_counts();
            let post_repair = store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(post_repair[0].as_ref(), &payload_bytes[0..2048]);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

            // Clear in-memory header/DEK caches while keeping the verified NVMe resident
            // (`digest_verified == true`) so the next sparse read must parse NVMe's header.
            store.evict_tenant_cipher_cache("tenant");

            // In-process post-verification tamper (`digest_verified == true`): sparse NVMe
            // header_sha256 catches `'zey'` before KMS unwrap, evicts the damaged resident,
            // and recovers exact plaintext from remote S3.
            {
                use crate::crypto::{FIXED_HEADER, parse_header_prefix};
                let blob_path = find_blob(&persistent_dir, reference.bytes);
                let mut raw = std::fs::read(&blob_path).unwrap();
                let key_len = u16::from_le_bytes([raw[40], raw[41]]) as usize;
                let key_end = FIXED_HEADER + key_len;
                assert_eq!(&raw[FIXED_HEADER..key_end], b"key");
                raw[FIXED_HEADER..key_end].copy_from_slice(b"zey");
                assert_eq!(parse_header_prefix(&raw).unwrap().wrapped.key_id, "zey");
                std::fs::write(&blob_path, &raw).unwrap();
            }
            counting.reset_counts();
            recorded_unwraps.lock().unwrap().clear();
            let sparse_recovered = store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(sparse_recovered[0].as_ref(), &payload_bytes[0..2048]);
            assert!(
                counting.get_calls.load(SeqCst) > 0 || counting.get_ranges_calls.load(SeqCst) > 0,
                "expected remote S3 recovery after post-verification key_id tamper"
            );
            let sparse_unwraps = recorded_unwraps.lock().unwrap().clone();
            assert!(
                !sparse_unwraps.iter().any(|id| id == "zey"),
                "post-verification tampered key_id 'zey' must be rejected BEFORE KMS unwrap: {sparse_unwraps:?}"
            );
            assert!(
                !sparse_unwraps.is_empty() && sparse_unwraps.iter().all(|id| id == "key"),
                "sparse remote recovery must unwrap only 'key': {sparse_unwraps:?}"
            );
            store.checkpoint_disk_cache_idle().await;
            assert!(
                !store.checkpoint_cached_on_disk(&reference),
                "corrupted sparse NVMe header must evict damaged resident"
            );

            // Re-warm healthy entry for the genuine KMS missing-key check below.
            assert_eq!(store.get(&reference).await.unwrap(), payload_bytes);
            store.checkpoint_disk_cache_idle().await;
            assert!(store.checkpoint_cached_on_disk(&reference));
        }

        // 2. With an uncorrupted persisted NVMe resident + valid persisted header_sha256,
        //    a genuine missing key version in KMS must propagate `Error::Dependency` unchanged,
        //    perform 0 remote S3 GETs, and preserve the healthy NVMe entry.
        let missing_keys = Arc::new(
            LocalKeyManager::new(
                "tenant".into(),
                "other-key".into(),
                SecretKey::new([11; 32]),
            )
            .unwrap(),
        );
        let cold_missing_codec = Arc::new(EnvelopeCodec::new(missing_keys));
        let missing_key_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(cold_missing_codec)
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(
                &persistent_dir,
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();
        assert!(missing_key_store.checkpoint_cached_on_disk(&reference));

        counting.reset_counts();
        let dep_err = missing_key_store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(dep_err, Error::Dependency(_)),
            "expected genuine missing key error Error::Dependency, got {dep_err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(
            missing_key_store.checkpoint_cached_on_disk(&reference),
            "genuine KMS Dependency failure must preserve healthy NVMe entry"
        );
        drop(missing_key_store);

        // 3. With an uncorrupted persisted NVMe resident + valid persisted header_sha256,
        //    reopening with the SAME key ID `"key"` but a DIFFERENT KEK produces
        //    `Error::Corrupt("wrapped key authentication")` AFTER header digest validation.
        //    Provenance classification (`RangeDecryptError::Other`) must propagate it directly
        //    with ZERO remote GETs and preserve the healthy NVMe entry.
        let wrong_kek_mgr = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([42; 32])).unwrap(),
        );
        let wrong_kek_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(wrong_kek_mgr)))
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(
                &persistent_dir,
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();
        assert!(wrong_kek_store.checkpoint_cached_on_disk(&reference));

        counting.reset_counts();
        let wrong_kek_err = wrong_kek_store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(&wrong_kek_err, Error::Corrupt(msg) if msg == "wrapped key authentication"),
            "expected 'wrapped key authentication' error, got {wrong_kek_err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(
            wrong_kek_store.checkpoint_cached_on_disk(&reference),
            "same-ID wrong-KEK unwrap failure must preserve healthy NVMe entry"
        );
        drop(wrong_kek_store);

        // 4. A malformed ObjectRef keeping the healthy resident's sha256 + bytes while
        //    supplying a different valid checkpoint key on a cold header read must authenticate the
        //    header digest first, return `Error::Corrupt("encrypted object identity mismatch")`
        //    with ZERO remote S3 GETs, and preserve the original healthy resident.
        {
            let mismatch_codec = Arc::new(EnvelopeCodec::new(recording_keys.clone()));
            let mismatch_store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(mismatch_codec)
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    &persistent_dir,
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            assert!(mismatch_store.checkpoint_cached_on_disk(&reference));

            let inconsistent_ref = s3v_proto::ObjectRef {
                key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000003/l1-rerank/0/0/1".into(),
                bytes: reference.bytes,
                sha256: reference.sha256.clone(),
            };
            counting.reset_counts();
            let id_err = mismatch_store
                .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap_err();
            assert!(
                matches!(&id_err, Error::Corrupt(msg) if msg == "encrypted object identity mismatch"),
                "expected 'encrypted object identity mismatch', got {id_err:?}"
            );
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
            assert!(
                mismatch_store.checkpoint_cached_on_disk(&reference),
                "inconsistent caller ObjectRef key must not evict healthy NVMe resident"
            );

            // Original valid ObjectRef still hits NVMe locally with 0 remote S3 GETs.
            counting.reset_counts();
            let ok_slices = mismatch_store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(ok_slices[0].as_ref(), &payload_bytes[0..2048]);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        }

        // 5. An intact legacy 5-column manifest entry (lacking persisted stored_bytes and
        //    header_sha256) serves range reads locally via checksum-verified whole-object NVMe
        //    fallback with ZERO remote S3 GETs instead of bypassing local cache.
        {
            let cache_dir = persistent_dir.join("ciphertext");
            let blob_path = find_blob(&persistent_dir, reference.bytes);
            let blob_name = blob_path.file_name().unwrap().to_str().unwrap();
            let generation: u64 = blob_name
                .rsplit_once('-')
                .and_then(|(_, rest)| rest.strip_suffix(".blob"))
                .unwrap()
                .parse()
                .unwrap();
            let charge = reference.bytes.next_multiple_of(4096);
            let mut legacy_manifest = format!(
                "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\nS\t1\t{}\t{charge}\t{generation}\n",
                reference.sha256
            );
            let manifest_digest = s3v_format::layout::checksum(legacy_manifest.as_bytes());
            legacy_manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
            std::fs::write(cache_dir.join("manifest.v1"), legacy_manifest).unwrap();
            let _ = std::fs::remove_file(cache_dir.join("manifest.wal"));

            let legacy_store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(Arc::new(EnvelopeCodec::new(recording_keys)))
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    &persistent_dir,
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            assert!(legacy_store.checkpoint_cached_on_disk(&reference));

            counting.reset_counts();
            let legacy_slices = legacy_store
                .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(legacy_slices[0].as_ref(), &payload_bytes[0..2048]);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        }
    }

    #[derive(Default)]
    struct RecordingStorageObserver {
        reads: std::sync::Mutex<Vec<(&'static str, u64)>>,
    }

    impl s3v_objstore::StorageObserver for RecordingStorageObserver {
        fn observe_checkpoint_upload(&self, _: u64) {}

        fn observe_checkpoint_storage_read(&self, source: &'static str, bytes: u64) {
            self.reads.lock().unwrap().push((source, bytes));
        }
    }

    fn find_cached_blob_by_len(dir: &std::path::Path, expected_len: u64) -> std::path::PathBuf {
        let mut stack = vec![dir.to_path_buf()];
        while let Some(cur) = stack.pop() {
            for entry in std::fs::read_dir(&cur).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.is_file() && entry.metadata().unwrap().len() == expected_len {
                    return path;
                }
            }
        }
        panic!("expected cached blob of length {expected_len}");
    }

    fn rewrite_single_legacy_manifest(
        persistent_dir: &std::path::Path,
        reference: &s3v_proto::ObjectRef,
    ) {
        let cache_dir = persistent_dir.join("ciphertext");
        let blob_path = find_cached_blob_by_len(persistent_dir, reference.bytes);
        let blob_name = blob_path.file_name().unwrap().to_str().unwrap();
        let generation: u64 = blob_name
            .rsplit_once('-')
            .and_then(|(_, rest)| rest.strip_suffix(".blob"))
            .unwrap()
            .parse()
            .unwrap();
        let charge = reference.bytes.next_multiple_of(4096);
        let mut legacy_manifest = format!(
            "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\nS\t1\t{}\t{charge}\t{generation}\n",
            reference.sha256
        );
        let manifest_digest = s3v_format::layout::checksum(legacy_manifest.as_bytes());
        legacy_manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
        std::fs::write(cache_dir.join("manifest.v1"), legacy_manifest).unwrap();
        let _ = std::fs::remove_file(cache_dir.join("manifest.wal"));
    }

    #[tokio::test]
    async fn warm_verified_header_cache_conflict_on_inconsistent_ref_preserves_nvme_and_rejects_with_zero_gets()
     {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let disk_dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([13; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let payload_a = Bytes::from(
            (0..128 * 1024)
                .map(|i| ((i * 19 + 1) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let payload_b = Bytes::from(
            (0..128 * 1024)
                .map(|i| ((i * 31 + 7) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let key_a = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000004/l1-rerank/0/0/0";
        let key_b = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000004/l1-rerank/0/0/1";
        let ref_a = store.put(key_a, payload_a.clone()).await.unwrap();
        let ref_b = store.put(key_b, payload_b.clone()).await.unwrap();
        assert_eq!(ref_a.bytes, ref_b.bytes);
        assert_ne!(ref_a.sha256, ref_b.sha256);

        // 1. Populate A's NVMe resident via get().
        assert_eq!(store.get(&ref_a).await.unwrap(), payload_a);
        store.checkpoint_disk_cache_idle().await;
        assert!(store.checkpoint_cached_on_disk(&ref_a));
        assert!(!store.checkpoint_cached_on_disk(&ref_b));

        // 2. Warm B's verified_header_cache entry on the SAME EnvelopeCodec without populating
        //    B in NVMe.
        let slices_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(slices_b[0].as_ref(), &payload_b[0..2048]);
        assert!(!store.checkpoint_cached_on_disk(&ref_b));

        // 3. Submit inconsistent reference with B's key and A's sha256 + bytes:
        //    Must NOT evict A, fall back to remote S3, or return B's plaintext. Must verify A's
        //    local header digest and fail with `encrypted object identity mismatch` and 0 GETs.
        let inconsistent_ref = s3v_proto::ObjectRef {
            key: ref_b.key.clone(),
            bytes: ref_a.bytes,
            sha256: ref_a.sha256.clone(),
        };
        counting.reset_counts();
        let err = store
            .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Corrupt(msg) if msg == "encrypted object identity mismatch"),
            "expected 'encrypted object identity mismatch', got {err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(
            store.checkpoint_cached_on_disk(&ref_a),
            "warm header conflict must preserve healthy NVMe resident A"
        );

        // 4. Both healthy A (from NVMe with 0 remote GETs) and healthy B (warm header hit:
        //    0 header get_calls, 1 chunk get_ranges_calls) still read exact bytes cleanly.
        counting.reset_counts();
        let got_a = store
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(got_a[0].as_ref(), &payload_a[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        counting.reset_counts();
        let got_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(got_b[0].as_ref(), &payload_b[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);

        // 5. If A's local NVMe file goes missing between lookup and fallback
        //    while B is warm in verified_header_cache, submitting inconsistent reference
        //    (key_B, sha_A, bytes_A) must carry A's header_sha256 into remote fallback, probe the
        //    remote header directly (1 header probe, 0 chunk range GETs) to reject B's mismatched
        //    header digest instead of returning B's plaintext, retain A's header binding across
        //    eviction so repeating the same inconsistent request also rejects with 0 chunk GETs,
        //    and keep B's warm cache entry and healthy A intact.
        let blob_a = find_cached_blob_by_len(disk_dir.path(), ref_a.bytes);
        std::fs::remove_file(&blob_a).unwrap();

        for attempt in 1..=2 {
            counting.reset_counts();
            let fallback_err = store
                .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap_err();
            assert!(
                matches!(&fallback_err, Error::Corrupt(msg) if msg == "encrypted envelope header sha256 mismatch"),
                "expected 'encrypted envelope header sha256 mismatch' on attempt {attempt}, got {fallback_err:?}"
            );
            assert_eq!(counting.get_calls.load(SeqCst), 1);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
            assert!(!store.checkpoint_cached_on_disk(&ref_a));
        }

        counting.reset_counts();
        let still_warm_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(still_warm_b[0].as_ref(), &payload_b[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);

        let recovered_a = store
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(recovered_a[0].as_ref(), &payload_a[0..2048]);
    }

    #[tokio::test]
    async fn missing_legacy_resident_inconsistent_ref_fails_closed_via_authoritative_read_and_on_retry()
     {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let persistent_dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([23; 32])).unwrap(),
        );

        let payload_a = Bytes::from(
            (0..128 * 1024)
                .map(|i| ((i * 11 + 5) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let payload_b = Bytes::from(
            (0..128 * 1024)
                .map(|i| ((i * 23 + 9) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let key_a = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000006/l1-rerank/0/0/0";
        let key_b = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000006/l1-rerank/0/0/1";

        let (ref_a, ref_b) = {
            let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(codec)
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    persistent_dir.path(),
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            let ref_a = store.put(key_a, payload_a.clone()).await.unwrap();
            let ref_b = store.put(key_b, payload_b.clone()).await.unwrap();
            assert_eq!(ref_a.bytes, ref_b.bytes);
            assert_ne!(ref_a.sha256, ref_b.sha256);

            assert_eq!(store.get(&ref_a).await.unwrap(), payload_a);
            store.checkpoint_disk_cache_idle().await;
            assert!(store.checkpoint_cached_on_disk(&ref_a));
            (ref_a, ref_b)
        };

        rewrite_single_legacy_manifest(persistent_dir.path(), &ref_a);

        let store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys)))
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(
                persistent_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();
        assert!(store.checkpoint_cached_on_disk(&ref_a));

        // Warm B in verified_header_cache on the same EnvelopeCodec without caching B on NVMe.
        let warm_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(warm_b[0].as_ref(), &payload_b[0..2048]);
        assert!(!store.checkpoint_cached_on_disk(&ref_b));

        // Remove A's local blob so legacy lookup returns Missing, then submit inconsistent ref
        // `{ key: B.key, bytes: A.bytes, sha256: A.sha256 }` twice.
        let blob_a = find_cached_blob_by_len(persistent_dir.path(), ref_a.bytes);
        std::fs::remove_file(&blob_a).unwrap();

        let inconsistent_ref = s3v_proto::ObjectRef {
            key: ref_b.key.clone(),
            bytes: ref_a.bytes,
            sha256: ref_a.sha256.clone(),
        };
        for attempt in 1..=2 {
            let err = store
                .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap_err();
            assert!(
                matches!(&err, Error::Corrupt(msg) if msg == "object length or checksum mismatch"),
                "expected authoritative whole-object checksum rejection on attempt {attempt}, got {err:?}"
            );
        }

        counting.reset_counts();
        let still_warm_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(still_warm_b[0].as_ref(), &payload_b[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);

        // Legitimate A read repairs A into modern NVMe (with header_sha256) and hits locally after.
        let repaired_a = store
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(repaired_a[0].as_ref(), &payload_a[0..2048]);
        store.checkpoint_disk_cache_idle().await;
        assert!(store.checkpoint_cached_on_disk(&ref_a));

        counting.reset_counts();
        let local_a = store
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(local_a[0].as_ref(), &payload_a[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
    }

    #[tokio::test]
    async fn unequal_length_inconsistent_ref_fails_closed_without_evicting_or_decrypting_other_object()
     {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let disk_dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([17; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys));
        let store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec)
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let payload_a = Bytes::from(
            (0..96 * 1024)
                .map(|i| ((i * 17 + 3) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let payload_b = Bytes::from(
            (0..160 * 1024)
                .map(|i| ((i * 29 + 11) & 0xff) as u8)
                .collect::<Vec<_>>(),
        );
        let key_a = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000005/l1-rerank/0/0/0";
        let key_b = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000005/l1-rerank/0/0/1";
        let ref_a = store.put(key_a, payload_a.clone()).await.unwrap();
        let ref_b = store.put(key_b, payload_b.clone()).await.unwrap();
        assert_ne!(ref_a.bytes, ref_b.bytes);
        assert_ne!(ref_a.sha256, ref_b.sha256);

        // 1. Populate A's NVMe resident via get(). Leave B off NVMe.
        assert_eq!(store.get(&ref_a).await.unwrap(), payload_a);
        store.checkpoint_disk_cache_idle().await;
        assert!(store.checkpoint_cached_on_disk(&ref_a));
        assert!(!store.checkpoint_cached_on_disk(&ref_b));

        // 2. Cold B header: inconsistent ref { key: B.key, bytes: B.bytes, sha256: A.sha256 }
        //    must fail closed with 0 remote calls and preserve NVMe resident A.
        let inconsistent_ref = s3v_proto::ObjectRef {
            key: ref_b.key.clone(),
            bytes: ref_b.bytes,
            sha256: ref_a.sha256.clone(),
        };
        counting.reset_counts();
        let cold_err = store
            .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(&cold_err, Error::Corrupt(msg) if msg == "object reference length mismatch"),
            "expected 'object reference length mismatch' when B header cold, got {cold_err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(store.checkpoint_cached_on_disk(&ref_a));

        // 3. Warm B's verified_header_cache entry on the SAME EnvelopeCodec without caching B on NVMe.
        let slices_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(slices_b[0].as_ref(), &payload_b[0..2048]);
        assert!(!store.checkpoint_cached_on_disk(&ref_b));

        // 4. Warm B header: same unequal-length inconsistent ref must still fail closed with
        //    `object reference length mismatch`, 0 remote calls, and preserve NVMe resident A.
        counting.reset_counts();
        let warm_err = store
            .get_plaintext_ranges(&inconsistent_ref, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(&warm_err, Error::Corrupt(msg) if msg == "object reference length mismatch"),
            "expected 'object reference length mismatch' when B header warm, got {warm_err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(store.checkpoint_cached_on_disk(&ref_a));

        // 5. Healthy reads of A (NVMe, 0 remote GETs) and B (warm header, 0 header GETs / 1 range GET) succeed.
        counting.reset_counts();
        let got_a = store
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(got_a[0].as_ref(), &payload_a[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        counting.reset_counts();
        let got_b = store
            .get_plaintext_ranges(&ref_b, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(got_b[0].as_ref(), &payload_b[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);
    }

    #[tokio::test]
    async fn restarted_persistent_cache_rejects_swapped_blob_and_forged_manifest_metadata() {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        fn prng_payload(mut state: u64, len: usize) -> Bytes {
            let mut raw = Vec::with_capacity(len);
            while raw.len() < len {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                raw.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
            }
            raw.truncate(len);
            Bytes::from(raw)
        }

        fn hex_lower(bytes: &[u8; 32]) -> String {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut out = String::with_capacity(64);
            for &b in bytes {
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0f) as usize] as char);
            }
            out
        }

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let persistent_dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([51; 32])).unwrap(),
        );

        let payload_a = prng_payload(0x1111_2222_3333_4444, 256 * 1024);
        let payload_b = prng_payload(0x5555_6666_7777_8888, 256 * 1024);
        let key_a = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-00000000000a/l1-rerank/0/0/0";

        let ref_a = {
            let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
            let store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(codec)
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    persistent_dir.path(),
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            let ref_a = store.put(key_a, payload_a.clone()).await.unwrap();
            assert_eq!(store.get(&ref_a).await.unwrap(), payload_a);
            store.checkpoint_disk_cache_idle().await;
            assert!(store.checkpoint_cached_on_disk(&ref_a));
            ref_a
        };

        // Create authentic equal-length envelope B under the SAME encryption context (key_a),
        // then cleanly test:
        // (a) clean restart of unmodified A verifies once locally (0 remote GETs, full `ref_a.bytes`
        //     physical disk read) then serves sparse NVMe (`< ref_a.bytes` physical disk read, 0 remote GETs);
        // (b) leaving A's intact blob and rewriting manifest.v1 with `stored_bytes = -`
        //     paired with B's `header_sha256` rejects the forged row at reload so A falls back to
        //     S3 cleanly without carrying B's forged digest;
        // (c) overwriting A's .blob with B's ciphertext AND forging manifest.v1's header_sha256 +
        //     unkeyed manifest checksum fails full-object digest check on reload, recovers A from
        //     S3 (1 GET), and repairs NVMe.
        {
            let observer = Arc::new(RecordingStorageObserver::default());
            let restarted_clean = ObjectStoreBlob::new(counting.clone())
                .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())))
                .with_metrics(observer.clone())
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    persistent_dir.path(),
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            counting.reset_counts();
            observer.reads.lock().unwrap().clear();
            let first = restarted_clean
                .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(first[0].as_ref(), &payload_a[0..2048]);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
            assert_eq!(
                observer.reads.lock().unwrap().as_slice(),
                &[("disk", ref_a.bytes)]
            );

            counting.reset_counts();
            observer.reads.lock().unwrap().clear();
            let second = restarted_clean
                .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(65_536..67_584)))
                .await
                .unwrap();
            assert_eq!(second[0].as_ref(), &payload_a[65_536..67_584]);
            assert_eq!(counting.get_calls.load(SeqCst), 0);
            assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
            let sparse_reads = observer.reads.lock().unwrap().clone();
            assert_eq!(sparse_reads.len(), 1);
            assert_eq!(sparse_reads[0].0, "disk");
            assert!(
                sparse_reads[0].1 > 0 && sparse_reads[0].1 < ref_a.bytes,
                "expected second read after restart to run sparse NVMe range I/O (< {}), got {}",
                ref_a.bytes,
                sparse_reads[0].1
            );
        }

        let codec_b = EnvelopeCodec::new(keys.clone());
        let ctx_a = KeyContext {
            index: crate::model::IndexId {
                tenant: "tenant".into(),
                index: "index".into(),
            },
            object_key: key_a.to_string(),
        };
        let ciphertext_b = codec_b.encrypt(&ctx_a, &payload_b).await.unwrap();
        assert_eq!(ciphertext_b.len() as u64, ref_a.bytes);
        assert_ne!(s3v_format::layout::checksum(&ciphertext_b), ref_a.sha256);

        let hdr_b_sha = s3v_objstore::ObjectCipher::verified_header_sha256(&codec_b, &ciphertext_b)
            .expect("valid S3SE header digest for B");
        let hdr_b_hex = hex_lower(&hdr_b_sha);

        let blob_path = find_cached_blob_by_len(persistent_dir.path(), ref_a.bytes);
        let blob_name = blob_path.file_name().unwrap().to_str().unwrap();
        let generation: u64 = blob_name
            .rsplit_once('-')
            .and_then(|(_, rest)| rest.strip_suffix(".blob"))
            .unwrap()
            .parse()
            .unwrap();
        let cache_dir = persistent_dir.path().join("ciphertext");
        let charge = ref_a.bytes.next_multiple_of(4096);

        // Mixed legacy `stored_bytes = -` with forged `header_sha256` on intact blob A:
        // manifest row is rejected at reload instead of trusting forged header digest after legacy pass.
        {
            let mut mixed_manifest = format!(
                "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\nS\t1\t{}\t{charge}\t{generation}\t-\t{hdr_b_hex}\n",
                ref_a.sha256
            );
            let mixed_sha = s3v_format::layout::checksum(mixed_manifest.as_bytes());
            mixed_manifest.push_str(&format!("SHA256\t{mixed_sha}\n"));
            std::fs::write(cache_dir.join("manifest.v1"), mixed_manifest).unwrap();
            let _ = std::fs::remove_file(cache_dir.join("manifest.wal"));

            let mixed_store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())))
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    persistent_dir.path(),
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            assert!(!mixed_store.checkpoint_cached_on_disk(&ref_a));
            let recovered_mixed = mixed_store
                .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
                .await
                .unwrap();
            assert_eq!(recovered_mixed[0].as_ref(), &payload_a[0..2048]);
            assert_eq!(mixed_store.get(&ref_a).await.unwrap(), payload_a);
            mixed_store.checkpoint_disk_cache_idle().await;
            assert!(mixed_store.checkpoint_cached_on_disk(&ref_a));
        }

        let blob_path = find_cached_blob_by_len(persistent_dir.path(), ref_a.bytes);
        let blob_name = blob_path.file_name().unwrap().to_str().unwrap();
        let generation: u64 = blob_name
            .rsplit_once('-')
            .and_then(|(_, rest)| rest.strip_suffix(".blob"))
            .unwrap()
            .parse()
            .unwrap();
        std::fs::write(&blob_path, &ciphertext_b).unwrap();

        let mut forged_manifest = format!(
            "S3SEARCH_DISK_CACHE_MANIFEST\tv1\t1\nS\t1\t{}\t{charge}\t{generation}\t{}\t{hdr_b_hex}\n",
            ref_a.sha256, ref_a.bytes
        );
        let manifest_digest = s3v_format::layout::checksum(forged_manifest.as_bytes());
        forged_manifest.push_str(&format!("SHA256\t{manifest_digest}\n"));
        std::fs::write(cache_dir.join("manifest.v1"), forged_manifest).unwrap();
        let _ = std::fs::remove_file(cache_dir.join("manifest.wal"));

        let restarted = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys)))
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(
                persistent_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();
        assert!(restarted.checkpoint_cached_on_disk(&ref_a));

        counting.reset_counts();
        let recovered = restarted
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(
            recovered[0].as_ref(),
            &payload_a[0..2048],
            "restarted persistent cache must reject swapped blob + forged manifest and recover A"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 1);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        restarted.checkpoint_disk_cache_idle().await;
        assert!(restarted.checkpoint_cached_on_disk(&ref_a));

        counting.reset_counts();
        let post_repair_sparse = restarted
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(65_536..67_584)))
            .await
            .unwrap();
        assert_eq!(post_repair_sparse[0].as_ref(), &payload_a[65_536..67_584]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
    }

    #[tokio::test]
    async fn restarted_unverified_resident_rejects_bad_ref_length_without_eviction_or_remote_io() {
        use crate::storage::{BlobStore, ObjectStoreBlob};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let persistent_dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([53; 32])).unwrap(),
        );

        let mut state = 0x9988_7766_5544_3322_u64;
        let mut raw = Vec::with_capacity(128 * 1024);
        while raw.len() < 128 * 1024 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            raw.extend_from_slice(&(z ^ (z >> 31)).to_le_bytes());
        }
        let payload = Bytes::from(raw);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-00000000000b/l1-rerank/0/0/0";

        let ref_a = {
            let store = ObjectStoreBlob::new(counting.clone())
                .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())))
                .with_checkpoint_disk_cache_persistent(true)
                .with_checkpoint_disk_cache_limits(
                    persistent_dir.path(),
                    s3v_objstore::CheckpointDiskCacheLimits::default(),
                )
                .unwrap();
            let ref_a = store.put(key, payload.clone()).await.unwrap();
            assert_eq!(store.get(&ref_a).await.unwrap(), payload);
            store.checkpoint_disk_cache_idle().await;
            assert!(store.checkpoint_cached_on_disk(&ref_a));
            ref_a
        };

        let observer = Arc::new(RecordingStorageObserver::default());
        let restarted = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys)))
            .with_metrics(observer.clone())
            .with_checkpoint_disk_cache_persistent(true)
            .with_checkpoint_disk_cache_limits(
                persistent_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();
        assert!(restarted.checkpoint_cached_on_disk(&ref_a));

        // Submit malformed reference length on restarted (unverified) resident: must verify
        // physical blob digest, preserve healthy resident A, promote it, and fail closed with
        // zero remote S3 I/O.
        let bad_ref = s3v_proto::ObjectRef {
            key: ref_a.key.clone(),
            bytes: ref_a.bytes - 1,
            sha256: ref_a.sha256.clone(),
        };
        counting.reset_counts();
        observer.reads.lock().unwrap().clear();
        let err = restarted
            .get_plaintext_ranges(&bad_ref, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, Error::Corrupt(msg) if msg == "object reference length mismatch"),
            "expected 'object reference length mismatch', got {err:?}"
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(
            restarted.checkpoint_cached_on_disk(&ref_a),
            "bad caller length must NOT evict healthy restarted resident"
        );

        // Subsequent valid read uses promoted sparse NVMe directly (< ref_a.bytes) with 0 remote GETs.
        counting.reset_counts();
        observer.reads.lock().unwrap().clear();
        let ok = restarted
            .get_plaintext_ranges(&ref_a, std::slice::from_ref(&(0..2048)))
            .await
            .unwrap();
        assert_eq!(ok[0].as_ref(), &payload[0..2048]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        let sparse_reads = observer.reads.lock().unwrap().clone();
        assert_eq!(sparse_reads.len(), 1);
        assert_eq!(sparse_reads[0].0, "disk");
        assert!(sparse_reads[0].1 > 0 && sparse_reads[0].1 < ref_a.bytes);
    }

    #[tokio::test(start_paused = true)]
    async fn object_store_blob_decrypt_cpu_saturation_preserves_capacity_under_outer_deadline() {
        use crate::storage::{BlobStore, ObjectStoreBlob};

        #[derive(Debug)]
        struct DelayedReadStore {
            inner: Arc<InMemory>,
            read_delay: std::time::Duration,
        }

        impl std::fmt::Display for DelayedReadStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "DelayedReadStore")
            }
        }

        #[async_trait]
        impl object_store::ObjectStore for DelayedReadStore {
            async fn put_opts(
                &self,
                l: &object_store::path::Path,
                p: object_store::PutPayload,
                o: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(l, p, o).await
            }

            async fn put_multipart_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(l, o).await
            }

            async fn get_opts(
                &self,
                l: &object_store::path::Path,
                o: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                if !o.head && !self.read_delay.is_zero() {
                    tokio::time::sleep(self.read_delay).await;
                }
                self.inner.get_opts(l, o).await
            }

            async fn get_ranges(
                &self,
                l: &object_store::path::Path,
                ranges: &[std::ops::Range<u64>],
            ) -> object_store::Result<Vec<Bytes>> {
                if !self.read_delay.is_zero() {
                    tokio::time::sleep(self.read_delay).await;
                }
                self.inner.get_ranges(l, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<
                    'static,
                    object_store::Result<object_store::path::Path>,
                >,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
            {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&object_store::path::Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            fn list_with_offset(
                &self,
                prefix: Option<&object_store::path::Path>,
                offset: &object_store::path::Path,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list_with_offset(prefix, offset)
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
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &object_store::path::Path,
                to: &object_store::path::Path,
                options: object_store::RenameOptions,
            ) -> object_store::Result<()> {
                self.inner.rename_opts(from, to, options).await
            }
        }

        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([61; 32])).unwrap(),
        );
        let cpu = Arc::new(Semaphore::new(1));
        let codec = Arc::new(EnvelopeCodec::with_cpu_budget(keys, cpu.clone()));
        let delayed_backend = Arc::new(DelayedReadStore {
            inner: Arc::new(InMemory::new()),
            read_delay: std::time::Duration::from_secs(3),
        });
        let storage_timeout = std::time::Duration::from_secs(10);
        let store = ObjectStoreBlob::with_limits(delayed_backend, 8, storage_timeout)
            .unwrap()
            .with_encryption(codec);

        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-00000000000c/l1-rerank/0/0/0";
        let payload = Bytes::from(vec![0xAB; 72 * 1024]);
        let reference = store.put(key, payload).await.unwrap();

        let _occupied_cpu = cpu.clone().try_acquire_owned().unwrap();

        // Both whole-object get and range decrypt lose 3s to remote reads inside the 10s storage
        // budget before attempting decrypt CPU admission. The propagated deadline must expire
        // with Error::Capacity("decryption CPU tasks"), never outer Error::Dependency.
        let get_started = tokio::time::Instant::now();
        let get_err = store.get(&reference).await.unwrap_err();
        assert!(
            matches!(get_err, Error::Capacity(ref msg) if msg == "decryption CPU tasks"),
            "ObjectStoreBlob::get with exhausted decrypt CPU must return Capacity, got {get_err:?}"
        );
        assert_eq!(get_started.elapsed(), storage_timeout);

        let ranges_started = tokio::time::Instant::now();
        let range_err = store
            .get_plaintext_ranges(&reference, std::slice::from_ref(&(0..64)))
            .await
            .unwrap_err();
        assert!(
            matches!(range_err, Error::Capacity(ref msg) if msg == "decryption CPU tasks"),
            "ObjectStoreBlob::get_plaintext_ranges with exhausted decrypt CPU must return Capacity, got {range_err:?}"
        );
        assert_eq!(ranges_started.elapsed(), storage_timeout);
    }

    struct CountingUnwrapKeyManager {
        inner: LocalKeyManager,
        unwraps: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl crate::crypto::KeyManager for CountingUnwrapKeyManager {
        async fn generate_data_key(
            &self,
            context: &KeyContext,
        ) -> crate::Result<crate::crypto::DataKey> {
            self.inner.generate_data_key(context).await
        }

        async fn unwrap_data_key(
            &self,
            context: &KeyContext,
            wrapped: &crate::crypto::WrappedKey,
        ) -> crate::Result<SecretKey> {
            self.unwraps
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.unwrap_data_key(context, wrapped).await
        }
    }

    #[tokio::test]
    async fn object_store_blob_descriptor_capture_idempotent_reuse_nvme_hit_and_conflict_preservation()
     {
        use crate::storage::{BlobStore, ObjectStoreBlob, PlaintextRangeTarget};
        use std::sync::atomic::Ordering::SeqCst;

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let keys = Arc::new(CountingUnwrapKeyManager {
            inner: LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([55; 32]))
                .unwrap(),
            unwraps: std::sync::atomic::AtomicUsize::new(0),
        });
        let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let disk_dir = tempfile::tempdir().unwrap();
        let store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(codec.clone())
            .with_checkpoint_disk_cache_limits(
                disk_dir.path(),
                s3v_objstore::CheckpointDiskCacheLimits::default(),
            )
            .unwrap();

        let payload: Vec<u8> = (0usize..(192 * 1024))
            .map(|i| ((i.wrapping_mul(31)) ^ (i >> 7)) as u8)
            .collect();
        let payload_bytes = Bytes::from(payload);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000055/l1-rerank/0/0/0";

        // 1. put_with_range_descriptor captures descriptor; idempotent retry reuses winning ciphertext.
        let first = store
            .put_with_range_descriptor(key, payload_bytes.clone())
            .await
            .unwrap();
        let first_desc = first
            .range_descriptor
            .clone()
            .expect("encrypted upload must capture descriptor");
        let retry = store
            .put_with_range_descriptor(key, payload_bytes.clone())
            .await
            .unwrap();
        assert_eq!(retry.reference, first.reference);
        assert_eq!(retry.range_descriptor, first.range_descriptor);

        // 2. Cold descriptor read strictly past chunk 0: 0 prefix GETs, 1 range GET.
        let fresh_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())));
        let range_span = 80 * 1024_u64..82 * 1024_u64;
        let range = std::slice::from_ref(&range_span);
        counting.reset_counts();
        let cold_slices = fresh_store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(
                    &first.reference,
                    Some(&first_desc),
                ),
                range,
            )
            .await
            .unwrap();
        assert_eq!(
            cold_slices[0].as_ref(),
            &payload_bytes[80 * 1024..82 * 1024]
        );
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);

        // 2b. Cold read with an unverified caller descriptor fails closed before KMS unwrap or I/O.
        let unverified_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())));
        keys.unwraps.store(0, SeqCst);
        counting.reset_counts();
        let unverified_err = unverified_store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_unverified_descriptor(&first.reference, &first_desc),
                range,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(unverified_err, Error::Corrupt(_)),
            "got {unverified_err:?}"
        );
        assert_eq!(keys.unwraps.load(SeqCst), 0);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);

        // 3. Populate NVMe disk cache, then verify descriptor + sparse NVMe hit does 0 remote I/O.
        let full = store.get(&first.reference).await.unwrap();
        assert_eq!(full, payload_bytes);
        store.checkpoint_disk_cache_idle().await;
        assert!(store.checkpoint_cached_on_disk(&first.reference));

        counting.reset_counts();
        let nvme_slices = store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(
                    &first.reference,
                    Some(&first_desc),
                ),
                range,
            )
            .await
            .unwrap();
        assert_eq!(nvme_slices, cold_slices);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert_eq!(counting.bytes_read.load(SeqCst), 0);

        // 4. Conflicting descriptor header_sha256 (same encoded length & object_sha256 but
        // different header bytes from a fresh encryption) fails closed with 0 KMS unwraps and
        // MUST NOT evict the healthy NVMe resident.
        let other_enc = codec
            .encrypt(
                &KeyContext {
                    index: IndexId {
                        tenant: "tenant".into(),
                        index: "index".into(),
                    },
                    object_key: key.into(),
                },
                &payload_bytes,
            )
            .await
            .unwrap();
        let other_info = crate::crypto::inspect_envelope(&other_enc).unwrap();
        let obj_sha = s3v_format::decode_hex_sha256(&first.reference.sha256).unwrap();
        let conflicting_desc = s3v_format::EnvelopeRangeDescriptor::from_verified_header(
            first.reference.bytes,
            payload_bytes.len() as u64,
            obj_sha,
            Bytes::copy_from_slice(&other_enc[..other_info.header_bytes as usize]),
        )
        .unwrap();
        assert_ne!(conflicting_desc.header_sha256(), first_desc.header_sha256());

        // Clear DEK cache by using a fresh codec on a store sharing the same NVMe disk cache.
        let verify_store = ObjectStoreBlob::new(counting.clone())
            .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())))
            .with_shared_checkpoint_disk_cache(&store)
            .unwrap();
        keys.unwraps.store(0, SeqCst);
        counting.reset_counts();
        let conflict_err = verify_store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(
                    &first.reference,
                    Some(&conflicting_desc),
                ),
                range,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(conflict_err, Error::Corrupt(_)),
            "got {conflict_err:?}"
        );
        assert_eq!(keys.unwraps.load(SeqCst), 0);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert!(
            verify_store.checkpoint_cached_on_disk(&first.reference),
            "conflicting descriptor must not evict healthy NVMe resident"
        );

        // Confirm healthy NVMe resident still serves a valid descriptor read with 0 remote GETs.
        counting.reset_counts();
        let after_slices = verify_store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(
                    &first.reference,
                    Some(&first_desc),
                ),
                range,
            )
            .await
            .unwrap();
        assert_eq!(after_slices, cold_slices);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 0);
        assert_eq!(counting.bytes_read.load(SeqCst), 0);
    }

    #[tokio::test]
    async fn reserved_blob_store_delete_guard_and_deadline_query_store_forward_range_descriptors() {
        use crate::{
            metadata::{Metadata, memory::MemoryMetadata},
            policy::{
                AdminActor, AdminChange, Limits, PolicyAuthority, TenantPolicy, TenantStatus,
                TierDefinition, TierRef, memory::MemoryPolicy,
            },
            quota::{ReservedBlobStore, UploadClass},
            storage::{
                BlobStore, ObjectStoreBlob, PlaintextRangeTarget, deletion_guard,
                query::DeadlineQueryStore,
            },
        };
        use std::sync::atomic::Ordering::SeqCst;

        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let policy = Arc::new(MemoryPolicy::new());
        let tier = TierRef {
            tenant: None,
            id: "test_tier".into(),
            version: 1,
        };
        let admin = AdminChange {
            operation_id: "descriptor_quota_setup".into(),
            actor: AdminActor {
                id: "test_admin".into(),
                tenant: None,
            },
            reason: "descriptor quota reservation test".into(),
        };
        policy
            .publish_tier(
                &admin,
                &TierDefinition {
                    tier: tier.clone(),
                    limits: Limits::development(),
                },
            )
            .await
            .unwrap();
        policy
            .set_policy(
                &AdminChange {
                    operation_id: "descriptor_quota_tenant".into(),
                    ..admin
                },
                &id.tenant,
                0,
                &TenantPolicy {
                    tier,
                    status: TenantStatus::Active,
                    override_limits: None,
                    revoked_access_keys: Vec::new(),
                },
            )
            .await
            .unwrap();
        let metadata: Arc<dyn Metadata> = Arc::new(MemoryMetadata::new().with_quota_policy(policy));
        metadata.create_index(&id, &schema).await.unwrap();

        let mem = Arc::new(InMemory::new());
        let counting = Arc::new(RangeCountingStore::new(Arc::clone(&mem)));
        let keys = Arc::new(
            LocalKeyManager::new("tenant".into(), "key".into(), SecretKey::new([56; 32])).unwrap(),
        );
        let codec = Arc::new(EnvelopeCodec::new(keys.clone()));
        let base: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(counting.clone()).with_encryption(codec));
        let guarded = deletion_guard::with_guard(&metadata, base);
        let reserved =
            ReservedBlobStore::new(guarded, metadata.clone(), id.clone(), UploadClass::Write);

        let payload = Bytes::from(vec![0x7Du8; 160 * 1024]);
        let key = "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-4000-8000-000000000056/l1-rerank/0/0/0";
        let uploaded = reserved
            .put_with_range_descriptor(key, payload.clone())
            .await
            .unwrap();
        let desc = uploaded
            .range_descriptor
            .expect("ReservedBlobStore::put_with_range_descriptor must return descriptor");

        let usage = metadata.quota_usage(&id.tenant).await.unwrap();
        assert_eq!(
            usage.reserved_physical_bytes, uploaded.reference.bytes,
            "ReservedBlobStore must charge exact physical envelope bytes"
        );

        // Cold descriptor range read through DeadlineQueryStore -> ReservedBlobStore -> DeleteGuard -> ObjectStoreBlob.
        let cold_base: Arc<dyn BlobStore> = Arc::new(
            ObjectStoreBlob::new(counting.clone())
                .with_encryption(Arc::new(EnvelopeCodec::new(keys))),
        );
        let cold_guarded = deletion_guard::with_guard(&metadata, cold_base);
        let cold_reserved =
            ReservedBlobStore::new(cold_guarded, metadata.clone(), id, UploadClass::Write);
        let query_store = DeadlineQueryStore {
            store: &cold_reserved,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(5),
            posting_wait: std::time::Duration::ZERO,
        };
        counting.reset_counts();
        let slices = query_store
            .get_plaintext_ranges_with_descriptor(
                PlaintextRangeTarget::with_checkpoint_descriptor(&uploaded.reference, Some(&desc)),
                std::slice::from_ref(&(80 * 1024..82 * 1024)),
            )
            .await
            .unwrap();
        assert_eq!(slices[0].as_ref(), &payload[80 * 1024..82 * 1024]);
        assert_eq!(counting.get_calls.load(SeqCst), 0);
        assert_eq!(counting.get_ranges_calls.load(SeqCst), 1);
    }
}
