use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::{Metadata, PublishManifestRequest, object::ObjectMetadata},
    model::*,
    storage::{BlobStore, ObjectStoreBlob},
};
use s3v_objstore::ConditionalState;
use s3v_proto::{SlotAllocation, SlotControl};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

struct OneCheckpointFailure {
    inner: ObjectStoreBlob,
    fail: AtomicBool,
}

#[async_trait]
impl BlobStore for OneCheckpointFailure {
    async fn put(&self, key: &str, body: Bytes) -> s3search::Result<ObjectRef> {
        if key.contains("/checkpoints/") && self.fail.swap(false, Ordering::SeqCst) {
            return Err(Error::Dependency("injected checkpoint failure".into()));
        }
        self.inner.put(key, body).await
    }

    async fn get(&self, reference: &ObjectRef) -> s3search::Result<Bytes> {
        self.inner.get(reference).await
    }

    async fn delete(&self, id: &IndexId, object: &ObjectRef) -> s3search::Result<()> {
        self.inner.delete(id, object).await
    }
}

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "slot-history".into(),
    }
}

fn schema() -> IndexSchema {
    IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

#[tokio::test]
async fn repeated_maintenance_externalizes_completed_history_without_losing_receipts() {
    const CYCLES: u64 = 65;
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "slot_history", None).unwrap());
    let blobs = Arc::new(OneCheckpointFailure {
        inner: ObjectStoreBlob::new(backend.clone()),
        fail: AtomicBool::new(false),
    });
    let engine =
        Arc::new(Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let id = id();
    let schema = schema();
    let principal = Principal::local("synthetic".into()).unwrap();
    engine.create_index(&principal, &id, &schema).await.unwrap();
    let mut tickets = Vec::new();
    let mut failed_jobs = Vec::new();

    for cycle in 1..=CYCLES {
        let writer = metadata.claim_writer(&id, "writer").await.unwrap();
        let mutation = Mutation::Upsert {
            document: Document {
                key: "record".into(),
                vector: vec![cycle as f32, 0.0],
                metadata: Default::default(),
                text: None,
            },
        };
        let request = format!("cycle-{cycle}");
        let (batch, _, digest) = s3v_ingest::prepare_batch(&id, &schema, &request, vec![mutation])
            .unwrap()
            .into_parts();
        let token = metadata
            .commit_slot(&id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .expect("slot-backed metadata");
        assert_eq!(token.last_sequence, cycle);

        blobs.fail.store(true, Ordering::SeqCst);
        assert!(engine.worker_tick(&principal, &id, "worker").await.is_err());
        let failed = metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .jobs
            .into_iter()
            .find(|job| matches!(job.record.phase, JobPhase::Failed))
            .map(|job| job.record.job_id)
            .expect("failed checkpoint job remains recoverable");
        failed_jobs.push(failed);
        assert_eq!(
            engine
                .worker_tick(&principal, &id, "worker")
                .await
                .unwrap()
                .manifest
                .unwrap()
                .indexed_through,
            cycle
        );

        let ticket = engine
            .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
            .await
            .unwrap();
        for (position, object) in ticket.objects.iter().enumerate() {
            blobs.delete(&id, object).await.unwrap();
            metadata
                .advance_retirement_ticket(&id, &ticket.ticket_id, position)
                .await
                .unwrap();
        }
        metadata
            .complete_retirement_ticket(&id, &ticket.ticket_id)
            .await
            .unwrap();
        let receipt = metadata
            .retirement_ticket(&id, &ticket.ticket_id)
            .await
            .unwrap();
        assert!(receipt.completed);
        assert_eq!(receipt.next_object, receipt.objects.len());
        tickets.push((ticket.ticket_id, receipt));
    }

    for (ticket_id, expected) in &tickets {
        assert_eq!(
            metadata.retirement_ticket(&id, ticket_id).await.unwrap(),
            *expected,
            "completed ticket survives restarts and archive eviction"
        );
    }
    for job_id in &failed_jobs {
        let job = metadata.job(&id, job_id).await.unwrap();
        assert!(matches!(job.phase, JobPhase::Failed));
        assert!(job.base.slot_cut.is_some());
    }
    let snapshot = metadata.snapshot(&id).await.unwrap();
    assert_eq!(snapshot.cursor, CYCLES);
    assert_eq!(snapshot.wal_floor, CYCLES);
    let search = engine
        .search(&principal, &id, &[CYCLES as f32, 0.0], 1, None)
        .await
        .unwrap();
    assert_eq!(search.hits[0].key, "record");

    let conditional = ConditionalState::new(
        backend.clone(),
        "slot_history",
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let raw = conditional
        .read(&id, "slot-control")
        .await
        .unwrap()
        .unwrap();
    let control: SlotControl = serde_json::from_slice(&raw.bytes).unwrap();
    let root = control.root.expect("slot lifecycle projection");
    let root_bytes = ObjectStoreBlob::new(backend.clone())
        .get(&root.object)
        .await
        .unwrap();
    assert!(
        root_bytes.len() < 128 * 1024,
        "aggregate projection remained bounded"
    );
    let projection: serde_json::Value = serde_json::from_slice(&root_bytes).unwrap();
    let retired = projection["retired_objects"].as_object().unwrap();
    assert!(
        retired
            .keys()
            .all(|key| s3v_format::layout::slot_ordinal(&id, key).is_err())
    );
    let proposed = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: snapshot.manifest.as_ref().unwrap().generation + 1,
        indexed_through: snapshot.cursor,
        object: tickets[0].1.objects[0].clone(),
    };
    assert!(matches!(
        metadata
            .publish_manifest(PublishManifestRequest {
                id: &id,
                writer: &WriterToken {
                    owner: "writer".into(),
                    epoch: 1
                },
                expected_generation: proposed.generation - 1,
                manifest: &proposed,
            })
            .await,
        Err(Error::GenerationConflict)
    ));

    assert!(matches!(
        control.allocation,
        SlotAllocation::Allocated { .. }
    ));
    let slot_cut = snapshot.slot_cut.expect("sealed snapshot");
    let cut_body = ObjectStoreBlob::new(backend)
        .get(&slot_cut.object)
        .await
        .unwrap();
    let sealed =
        s3v_format::control::decode_cut(&cut_body, &id, &schema, &slot_cut.object.key).unwrap();
    assert!(
        s3v_format::control::cut_members(&sealed)
            .iter()
            .all(|member| !matches!(
                member,
                s3v_proto::CutMember::Data {
                    disposition: s3v_proto::DataDisposition::Included,
                    ..
                }
            ))
    );
}
