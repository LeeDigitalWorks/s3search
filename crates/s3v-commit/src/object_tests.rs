use crate::{Clock, ObjectMetadata};
use s3v_proto::model::*;
use sha2::{Digest, Sha256};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;

#[tokio::test]
async fn competing_transfers_preserve_acked_writes_and_leave_peer_index_owned() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let open = || ObjectMetadata::new(backend.clone(), "conditional_transfer", None).unwrap();
    let original = open();
    let id = IndexId {
        tenant: "tenant".into(),
        index: "hot".into(),
    };
    let peer = IndexId {
        index: "quiet".into(),
        ..id.clone()
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    for index in [&id, &peer] {
        original.create_index(index, &schema).await.unwrap();
    }
    let old = original.claim_writer(&id, "alpha").await.unwrap();
    let quiet = original.claim_writer(&peer, "alpha").await.unwrap();
    let batch = |index: &IndexId, request: &str| {
        let body = WalBatch {
            format_version: FORMAT_VERSION,
            index: index.clone(),
            schema_version: FORMAT_VERSION,
            request_id: request.into(),
            mutations: vec![Mutation::Delete { key: "k".into() }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&body).unwrap()));
        (body, digest)
    };
    let (prior, digest) = batch(&id, "before");
    let ack = original
        .commit_slot(&id, &old, &prior, &digest)
        .await
        .unwrap();
    let first = open();
    let second = open();
    let beta = first.writer_transfer(&id, &old, "beta").unwrap();
    let gamma = second.writer_transfer(&id, &old, "gamma").unwrap();
    let (a, b) = tokio::join!(beta.execute(), gamma.execute());
    let (successor, token) = match (a, b) {
        (Ok(t), Err(crate::CommitError::Fenced)) => (&first, t),
        (Err(crate::CommitError::Fenced), Ok(t)) => (&second, t),
        other => panic!("expected one fenced successor, got {other:?}"),
    };
    assert_eq!(token.epoch, old.epoch + 1);
    assert!(matches!(
        open()
            .writer_transfer(&id, &old, "late")
            .unwrap()
            .execute()
            .await,
        Err(crate::CommitError::Fenced)
    ));
    let (next, next_digest) = batch(&id, "after");
    assert!(matches!(
        original.commit_slot(&id, &old, &next, &next_digest).await,
        Err(crate::CommitError::Fenced)
    ));
    let next_ack = successor
        .commit_slot(&id, &token, &next, &next_digest)
        .await
        .unwrap();
    assert_eq!(next_ack.first_sequence, ack.last_sequence + 1);
    let reopened = open();
    assert_eq!(
        reopened
            .lookup_request_receipt(&id, "before")
            .await
            .unwrap(),
        Some(ack)
    );
    assert_eq!(
        reopened.lookup_request_receipt(&id, "after").await.unwrap(),
        Some(next_ack)
    );
    let (other, digest) = batch(&peer, "unaffected");
    original
        .commit_slot(&peer, &quiet, &other, &digest)
        .await
        .unwrap();
}

#[tokio::test]
async fn persisted_slots_fence_writers_and_preserve_receipts_and_pins() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let first = ObjectMetadata::new(backend.clone(), "object_tests", None).unwrap();
    first.verify_provider("test").await.unwrap();
    let id = IndexId {
        tenant: "test".into(),
        index: "index".into(),
    };
    let schema = IndexSchema {
        version: FORMAT_VERSION,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    first.create_index(&id, &schema).await.unwrap();
    let obsolete = first.claim_writer(&id, "earlier").await.unwrap();
    let second = ObjectMetadata::new(backend.clone(), "object_tests", None).unwrap();
    let writer = second.claim_writer(&id, "current").await.unwrap();
    let batch = WalBatch {
        format_version: FORMAT_VERSION,
        index: id.clone(),
        schema_version: FORMAT_VERSION,
        request_id: "request".into(),
        mutations: vec![
            Mutation::Delete { key: "a".into() },
            Mutation::Delete { key: "b".into() },
        ],
    };
    let digest = s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
    assert!(matches!(
        first.commit_slot(&id, &obsolete, &batch, &digest).await,
        Err(crate::CommitError::Fenced)
    ));
    let receipt = second
        .commit_slot(&id, &writer, &batch, &digest)
        .await
        .unwrap();
    let reopened = ObjectMetadata::new(backend, "object_tests", None).unwrap();
    assert_eq!(
        reopened
            .lookup_request(&id, "request", &digest)
            .await
            .unwrap(),
        Some(receipt.clone())
    );
    assert_eq!(
        reopened
            .commit_slot(&id, &obsolete, &batch, &digest)
            .await
            .unwrap(),
        receipt
    );
    let pin = first
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(pin.snapshot.cursor, 2);
    reopened.validate_pin(&pin.token).await.unwrap();
    reopened.retire_resource(&id).await.unwrap();
    assert!(first.validate_pin(&pin.token).await.is_err());
    assert!(matches!(
        first.snapshot(&id).await,
        Err(crate::CommitError::NotFound)
    ));
    first.release_pin(&pin.token).await.unwrap();
}

#[tokio::test]
async fn empty_slot_index_archives_jobs_and_tickets_without_changing_its_cut() {
    struct ManualClock(AtomicU64);
    impl Clock for ManualClock {
        fn now_ms(&self) -> crate::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }
    let clock = Arc::new(ManualClock(AtomicU64::new(1_000)));
    let metadata = ObjectMetadata::new(
        Arc::new(object_store::memory::InMemory::new()),
        "native_lifecycle",
        None,
    )
    .unwrap()
    .with_clock(clock);
    let id = IndexId {
        tenant: "test".into(),
        index: "lifecycle".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    metadata.create_index(&id, &schema).await.unwrap();
    let job = metadata.enqueue_job(&id, "job").await.unwrap();
    let claimed = metadata
        .claim_job(&id, "job", "worker", Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(claimed.token.epoch, 1);
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 0,
        object: ObjectRef {
            key: "v1/tenants/test/indexes/lifecycle/checkpoints/00000000-0000-0000-0000-000000000001/manifest".into(),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    assert_eq!(
        metadata
            .publish_job_manifest(&claimed.token, &manifest)
            .await
            .unwrap(),
        manifest
    );
    assert_eq!(
        metadata.job(&id, "job").await.unwrap().phase,
        JobPhase::Completed
    );
    let pin = metadata
        .acquire_pin(
            &id,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            Duration::from_secs(30),
        )
        .await
        .unwrap();
    assert_eq!(pin.snapshot.manifest, Some(manifest.clone()));
    assert_eq!(
        metadata
            .renew_pin(&pin.token, Duration::from_secs(30))
            .await
            .unwrap()
            .epoch,
        pin.token.epoch
    );
    metadata.release_pin(&pin.token).await.unwrap();
    assert!(matches!(
        metadata.validate_pin(&pin.token).await,
        Err(crate::CommitError::Fenced)
    ));
    let before = metadata.lifecycle_view(&id).await.unwrap();
    let revision = before.revision;
    assert_ne!(revision, job.base.expected_generation);
    let ticket = metadata
        .compact_index(&id, &uuid::Uuid::new_v4().to_string(), revision)
        .await
        .unwrap();
    assert!(ticket.objects.is_empty());
    assert!(ticket.completed);
    let after = metadata.lifecycle_view(&id).await.unwrap();
    assert_eq!(after.current.slot_cut, before.current.slot_cut);
    assert_eq!(after.current.manifest, Some(manifest));
    assert_eq!(
        metadata.job(&id, "job").await.unwrap().phase,
        JobPhase::Completed
    );
    assert_eq!(
        metadata
            .retirement_ticket(&id, &ticket.ticket_id)
            .await
            .unwrap(),
        ticket
    );
    metadata
        .complete_retirement_ticket(&id, &ticket.ticket_id)
        .await
        .unwrap();
}
