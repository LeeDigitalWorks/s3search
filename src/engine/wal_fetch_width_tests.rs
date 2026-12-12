//! Verified WAL fetch-width and key-summary unit tests.
use super::*;
use crate::{
    crypto::{EnvelopeCodec, LocalKeyManager, SecretKey},
    metadata::object::ObjectMetadata,
    storage::{ImmutableIoBudget, ObjectStoreBlob},
};
use bytes::Bytes;
use object_store::{ObjectStore, memory::InMemory};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Meter {
    blobs: ObjectStoreBlob,
    count: AtomicUsize,
}
#[async_trait::async_trait]
impl BlobStore for Meter {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.blobs.put(key, bytes).await
    }
    async fn get(&self, object: &ObjectRef) -> Result<Bytes> {
        if object.key.contains("/slots/") {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
        self.blobs.get(object).await
    }
}

struct Tenant {
    id: IndexId,
    principal: Principal,
    metadata: Arc<ObjectMetadata>,
    meter: Arc<Meter>,
    writer: Engine,
    token: WriterToken,
}

fn document(i: usize) -> Document {
    Document {
        key: format!("r{i:04}"),
        vector: vec![i as f32; 128],
        text: None,
        metadata: BTreeMap::new(),
    }
}

impl Tenant {
    async fn new(name: &str, io: &ImmutableIoBudget, cpu: &Arc<Semaphore>, base: usize) -> Self {
        let id = IndexId {
            tenant: name.into(),
            index: "vectors".into(),
        };
        let principal = Principal::local(name.into()).unwrap();
        let keys = LocalKeyManager::new(name.into(), "v1".into(), SecretKey::new([7; 32])).unwrap();
        let codec = Arc::new(EnvelopeCodec::with_cpu_budget(Arc::new(keys), cpu.clone()));
        let backend: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let metadata = Arc::new(
            ObjectMetadata::new(backend.clone(), "walwidth", Some(codec.clone()))
                .unwrap()
                .with_shared_immutable_io_budget(io),
        );
        let blob = || {
            ObjectStoreBlob::new(backend.clone())
                .with_encryption(codec.clone())
                .with_shared_io_budget(io)
        };
        let writer = Engine::new(metadata.clone(), Arc::new(blob()))
            .with_shared_cpu(cpu.clone())
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true);
        writer
            .create_index(
                &principal,
                &id,
                &IndexSchema {
                    version: FORMAT_VERSION,
                    dimension: 128,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        let token = writer.claim_writer(&principal, &id, "owner").await.unwrap();
        let meter = Arc::new(Meter {
            blobs: blob(),
            count: 0.into(),
        });
        let tenant = Self {
            id,
            principal,
            metadata,
            meter,
            writer,
            token,
        };
        for first in (0..base).step_by(4) {
            tenant.put(first, (base - first).min(4)).await;
        }
        tenant
            .writer
            .checkpoint(&tenant.principal, &tenant.id, &tenant.token, 0)
            .await
            .unwrap();
        tenant
    }
    async fn put(&self, first: usize, count: usize) {
        let receipt = self
            .writer
            .apply(
                &self.principal,
                &self.id,
                &self.token,
                &format!("put-{first}"),
                (first..first + count)
                    .map(|i| Mutation::Upsert {
                        document: document(i),
                    })
                    .collect(),
            )
            .await
            .unwrap();
        assert_eq!(receipt.last_sequence, (first + count) as u64);
    }
    fn reader(&self, width: usize, cpu: &Arc<Semaphore>) -> Engine {
        let mut reader = Engine::new(self.metadata.clone(), self.meter.clone())
            .with_shared_cpu(cpu.clone())
            .with_uncached_centroid_reads(8, 4);
        reader.decoded_wal_batch_budget = reader
            .decoded_wal_batch_budget
            .with_fetch_width(width)
            .unwrap();
        reader
    }
}

#[tokio::test]
async fn newest_first_keys_match_full_replay_and_verify_the_selected_reads() {
    let io = ImmutableIoBudget::default();
    let cpu = Arc::new(Semaphore::new(4));
    let t = Tenant::new("newest", &io, &cpu, 4).await;
    let upsert = |key: usize, value: usize| {
        let mut d = document(value);
        d.key = document(key).key;
        Mutation::Upsert { document: d }
    };
    let delete = |key| Mutation::Delete {
        key: document(key).key,
    };
    for (i, mutations) in [
        vec![upsert(4, 4)],
        vec![upsert(5, 5)],
        vec![upsert(4, 8), delete(0)],
        vec![delete(1), upsert(1, 9), upsert(3, 7), delete(3)],
    ]
    .into_iter()
    .enumerate()
    {
        t.writer
            .apply(
                &t.principal,
                &t.id,
                &t.token,
                &format!("change-{i}"),
                mutations,
            )
            .await
            .unwrap();
    }
    let cut = t.metadata.snapshot(&t.id).await.unwrap();
    let baseline = t.reader(2, &cpu);
    let mut candidate = t.reader(2, &cpu);
    candidate.enable_newest_first_keys();
    async fn read(
        engine: &Engine,
        t: &Tenant,
        cut: Snapshot,
        keys: &[String],
    ) -> Result<query::snapshot::SnapshotRecords> {
        query::snapshot::materialize_vector_keys(
            engine.blobs.as_ref(),
            &t.id,
            cut,
            engine.cpu.clone(),
            keys,
            engine.checkpoint_cache.as_ref(),
            &engine.decoded_wal_batch_budget,
            None,
        )
        .await
    }
    let keys: Vec<_> = [0, 1, 2, 3, 4, 5, 99, 4].map(|i| document(i).key).into();
    let expected = read(&baseline, &t, cut.clone(), &keys).await.unwrap();
    let actual = read(&candidate, &t, cut.clone(), &keys).await.unwrap();
    assert_eq!(actual.cursor, 12);
    assert_eq!(actual.records, expected.records);
    assert_eq!(actual.records[&document(1).key].sequence, 10);
    assert_eq!(actual.records[&document(2).key].sequence, 3);
    assert_eq!(actual.records[&document(4).key].sequence, 7);
    assert!(
        actual
            .records
            .keys()
            .all(|k| k != &document(0).key && k != &document(3).key && k != &document(99).key)
    );
    let absent = [document(99).key];
    // A new reader must verify the tail before negative summaries can serve a lookup.
    for cache_bytes in [32 * 1024, 1 << 20] {
        let mut summarized = t.reader(2, &cpu).with_checkpoint_cache(cache_bytes);
        summarized.enable_wal_key_summaries();
        assert_eq!(summarized.wal_key_summary_usage(), (0, 0));
        t.meter.count.store(0, Ordering::Relaxed);
        let cold = read(&summarized, &t, cut.clone(), &absent).await.unwrap();
        let cold_calls = t.meter.count.load(Ordering::Relaxed);
        assert!(cold.records.is_empty() && cold_calls >= 4);
        let (entries, bytes) = summarized.wal_key_summary_usage();
        assert!(entries > 0 && bytes <= cache_bytes / 32);
        t.meter.count.store(0, Ordering::Relaxed);
        let warm = read(&summarized, &t, cut.clone(), &absent).await.unwrap();
        let warm_calls = t.meter.count.load(Ordering::Relaxed);
        assert!(warm.records.is_empty());
        if cache_bytes == 32 * 1024 {
            assert!(entries < 4 && warm_calls > 0);
        } else {
            assert_eq!(entries, 4);
            assert_eq!(warm_calls, 0);
        }
        assert_eq!(
            read(&summarized, &t, cut.clone(), &keys)
                .await
                .unwrap()
                .records,
            expected.records
        );
        let mut wrong = cut.clone();
        wrong.wal.last_mut().unwrap().digest = "0".repeat(64);
        assert!(read(&summarized, &t, wrong, &absent).await.is_err());
        if cache_bytes == 1 << 20 {
            for (request, mutation, present) in [
                ("insert-missing", upsert(99, 3), true),
                ("delete-inserted", delete(99), false),
            ] {
                let ack = t
                    .writer
                    .apply(&t.principal, &t.id, &t.token, request, vec![mutation])
                    .await
                    .unwrap();
                let next = t.metadata.snapshot(&t.id).await.unwrap();
                let latest = read(&summarized, &t, next, &absent).await.unwrap();
                assert_eq!(latest.cursor, ack.last_sequence);
                assert_eq!(
                    latest.records.get(&absent[0]).map(|r| r.sequence),
                    present.then_some(ack.last_sequence)
                );
                assert!(
                    read(&summarized, &t, cut.clone(), &absent)
                        .await
                        .unwrap()
                        .records
                        .is_empty()
                );
            }
        }
    }
    let recent = [document(1).key];
    let early = cut
        .wal
        .iter()
        .position(|r| r.token.first_sequence == 5)
        .unwrap();
    let mut invalid = cut.clone();
    invalid.wal[early].token.first_sequence += 1;
    assert!(read(&candidate, &t, invalid, &recent).await.is_err());
    let mut invalid = cut.clone();
    invalid.wal[early].slot = Some(999);
    assert!(read(&candidate, &t, invalid, &recent).await.is_err());
    // Corruption of an older, superseded payload is detected on a read that
    // actually needs it. Complete membership and ordinal checks still run above.
    let mut changed = cut.clone();
    changed.wal[early].digest = "0".repeat(64);
    t.meter.count.store(0, Ordering::Relaxed);
    assert!(read(&candidate, &t, changed.clone(), &recent).await.is_ok());
    assert_eq!(t.meter.count.load(Ordering::Relaxed), 2);
    assert!(
        read(&candidate, &t, changed, &[document(99).key])
            .await
            .is_err()
    );
    let mut damaged_manifest = cut.clone();
    damaged_manifest.manifest.as_mut().unwrap().object.sha256 = "0".repeat(64);
    assert!(
        read(&candidate, &t, damaged_manifest, &recent)
            .await
            .is_err()
    );
    let mut damaged = cut;
    damaged.wal.last_mut().unwrap().digest = "0".repeat(64);
    assert!(read(&candidate, &t, damaged, &recent).await.is_err());
}
