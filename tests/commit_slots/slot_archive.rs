use crate::support::object_coordinator::{Fixture, schema};
use s3search::{
    engine::{Engine, Principal},
    metadata::Metadata,
    model::{Document, JobPhase, Mutation},
    storage::ObjectStoreBlob,
};
use std::sync::Arc;

#[tokio::test]
async fn terminal_archive_faults_preserve_and_reconcile_receipts() {
    let fixture = Fixture::new("terminal_archive_faults").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        &fixture.id,
        &schema(),
        "archive-request",
        vec![Mutation::Upsert {
            document: Document {
                key: "near".into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    )
    .unwrap()
    .into_parts();
    metadata
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .expect("slot-backed metadata");

    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let engine = Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    engine
        .worker_tick(&principal, &fixture.id, "worker")
        .await
        .unwrap();
    let before = metadata.lifecycle_view(&fixture.id).await.unwrap();
    let job_id = before
        .jobs
        .iter()
        .find(|job| job.record.phase == JobPhase::Completed)
        .map(|job| job.record.job_id.clone())
        .expect("completed checkpoint job");
    let revision = before.revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();

    fixture.store.fail_path_put("/slot-jobs/", false);
    assert!(
        engine
            .compact(&principal, &fixture.id, &ticket_id)
            .await
            .is_err()
    );
    let failed = metadata.lifecycle_view(&fixture.id).await.unwrap();
    assert_eq!(failed.revision, revision);
    assert!(failed.jobs.iter().any(|job| job.record.job_id == job_id));
    assert!(
        metadata
            .retirement_ticket(&fixture.id, &ticket_id)
            .await
            .is_err()
    );

    let ticket = engine
        .compact(&principal, &fixture.id, &ticket_id)
        .await
        .unwrap();
    assert_eq!(
        metadata.job(&fixture.id, &job_id).await.unwrap().phase,
        JobPhase::Completed
    );
    for (position, object) in ticket.objects.iter().enumerate() {
        s3search::storage::BlobStore::delete(&*blobs, &fixture.id, object)
            .await
            .unwrap();
        metadata
            .advance_retirement_ticket(&fixture.id, &ticket_id, position)
            .await
            .unwrap();
    }

    fixture.store.reset_stats();
    // The archive write succeeds but its response is lost. Conditional-state
    // reconciliation proves the exact bytes before root eviction can publish.
    fixture.store.fail_path_put("/slot-tickets/", true);
    metadata
        .complete_retirement_ticket(&fixture.id, &ticket_id)
        .await
        .unwrap();
    assert_eq!(fixture.store.stats().applied_faults, 1);

    let reopened = fixture.slots();
    let receipt = reopened
        .retirement_ticket(&fixture.id, &ticket_id)
        .await
        .unwrap();
    assert!(receipt.completed);
    assert_eq!(receipt.next_object, receipt.objects.len());
    assert_eq!(
        reopened.job(&fixture.id, &job_id).await.unwrap().phase,
        JobPhase::Completed
    );
}
