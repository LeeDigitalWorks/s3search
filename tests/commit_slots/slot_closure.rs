use crate::support::object_coordinator::{Fixture, schema};
use object_store::ObjectStoreExt as _;
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::Metadata,
    model::{Document, Mutation, PinKind, WalBatch},
};
use s3v_proto::{RequestDecision, SlotClosureObservation};
use std::{sync::Arc, time::Duration};

async fn commit(
    metadata: &Arc<s3search::metadata::object::ObjectMetadata>,
    fixture: &Fixture,
    writer: &s3search::model::WriterToken,
    request_id: &str,
) -> (WalBatch, String, s3search::model::CommitToken) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        &fixture.id,
        &schema(),
        request_id,
        vec![Mutation::Upsert {
            document: Document {
                key: request_id.into(),
                vector: vec![1.0, 0.0],
                metadata: Default::default(),
                text: None,
            },
        }],
    )
    .unwrap()
    .into_parts();
    let token = metadata
        .commit_slot(&fixture.id, writer, &batch, &digest, &[])
        .await
        .unwrap()
        .expect("slot-backed metadata");
    (batch, digest, token)
}

fn control_path(fixture: &Fixture) -> object_store::path::Path {
    object_store::path::Path::from(
        s3v_format::layout::coordination_context(
            &fixture.namespace,
            &fixture.id,
            s3v_format::layout::CoordinationKind::SlotControl,
        )
        .unwrap()
        .object_key,
    )
}

#[tokio::test]
async fn closure_overlaps_ordered_request_evidence_reads() {
    let fixture = Fixture::new("closure_bounded_reads").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    commit(&metadata, &fixture, &writer, "read-order-a").await;
    commit(&metadata, &fixture, &writer, "read-order-b").await;

    let request_key = s3v_format::layout::request_coordination_context(
        &fixture.namespace,
        &fixture.id,
        "read-order-a",
    )
    .unwrap()
    .object_key;
    let prefix = request_key.rsplit_once('/').unwrap().0;
    fixture.store.synchronize_reads_containing(prefix, 2);
    // A serial first request read would wait forever for the second reader.
    let observation =
        tokio::time::timeout(Duration::from_secs(5), metadata.slot_closure(&fixture.id))
            .await
            .expect("independent request reads must be overlapped")
            .unwrap();
    let ids = observation
        .requests
        .iter()
        .map(|evidence| evidence.record.as_ref().unwrap().request_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(ids, ["read-order-a", "read-order-b"]);
}

#[tokio::test]
async fn closure_observes_live_root_and_pins_without_writes() {
    let fixture = Fixture::new("closure_observation").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();

    let empty = metadata.slot_closure(&fixture.id).await.unwrap();
    assert!(empty.requests.is_empty());
    assert_eq!(empty.lifecycle.current.cursor, 0);
    assert_eq!(
        empty.lifecycle.current.slot_cut,
        Some(empty.control.sealed_cut)
    );

    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    let (batch, _, token) = commit(&metadata, &fixture, &writer, "closure-request").await;
    let pin_id = uuid::Uuid::new_v4().to_string();
    metadata
        .acquire_pin(
            &fixture.id,
            &pin_id,
            PinKind::Reader,
            Duration::from_secs(60),
        )
        .await
        .unwrap();
    let control_before = fixture.store.get(&control_path(&fixture)).await.unwrap();
    fixture.store.reset_stats();
    let observation = metadata.slot_closure(&fixture.id).await.unwrap();
    let stats = fixture.store.stats();
    assert_eq!(stats.put_calls, 0, "{stats:?}");
    assert_eq!(stats.accepted, 0, "{stats:?}");
    assert!(stats.get_calls > 0, "{stats:?}");
    assert_eq!(observation.observation_version, 1);
    assert_eq!(
        observation.control.sealed_cut.cut_id,
        observation.cut.cut_id
    );
    assert_eq!(observation.lifecycle.pins.len(), 1);
    assert_eq!(observation.lifecycle.current.cursor, token.last_sequence);
    assert_eq!(observation.requests.len(), 1);
    let evidence = &observation.requests[0];
    let record = evidence.record.as_ref().unwrap();
    assert_eq!(record.request_id, batch.request_id);
    assert!(matches!(
        &record.decision,
        RequestDecision::Committed { sealed_cut, .. }
            if sealed_cut == &observation.control.sealed_cut
    ));
    assert_eq!(
        evidence.cut.as_ref().unwrap().cut_id,
        observation.cut.cut_id
    );
    let control_after = fixture.store.get(&control_path(&fixture)).await.unwrap();
    assert_eq!(control_before.meta.e_tag, control_after.meta.e_tag);
    assert_eq!(
        control_before.bytes().await.unwrap(),
        control_after.bytes().await.unwrap()
    );

    let bytes = serde_json::to_vec(&observation).unwrap();
    let round_trip: SlotClosureObservation = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(round_trip.control, observation.control);
    let mut json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    json["deletion_authorized"] = serde_json::Value::Bool(true);
    assert!(serde_json::from_value::<SlotClosureObservation>(json).is_err());

    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(s3search::storage::ObjectStoreBlob::new(
            fixture.store.clone(),
        )),
    );
    fixture.store.reset_stats();
    let plan = engine.gc_slot_plan(&principal, &fixture.id).await.unwrap();
    assert!(!plan.observation.resource_closed);
    assert!(!plan.report.deletion_authorized);
    assert!(
        plan.protected_slot_closure
            .contains(&plan.observation.control.root.as_ref().unwrap().object)
    );
    assert!(
        plan.protected_slot_closure
            .contains(&plan.observation.control.sealed_cut.object)
    );
    let stats = fixture.store.stats();
    assert_eq!(stats.put_calls, 0, "{stats:?}");
    assert!(stats.get_calls > 0, "{stats:?}");

    metadata.retire_resource(&fixture.id).await.unwrap();
    let closed = engine.gc_slot_plan(&principal, &fixture.id).await.unwrap();
    assert!(closed.observation.resource_closed);
    assert!(!closed.report.deletion_authorized);
}

#[tokio::test]
async fn closure_authenticates_compacted_historical_receipt_cut() {
    let fixture = Fixture::new("closure_compaction").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    commit(&metadata, &fixture, &writer, "covered").await;
    let blobs = Arc::new(s3search::storage::ObjectStoreBlob::new(
        fixture.store.clone(),
    ));
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    Engine::new(metadata.clone(), blobs)
        .with_vector_only_checkpoints(true)
        .worker_tick(&principal, &fixture.id, "checkpoint")
        .await
        .unwrap();
    commit(&metadata, &fixture, &writer, "retained-tail").await;
    let before = metadata
        .snapshot(&fixture.id)
        .await
        .unwrap()
        .slot_cut
        .unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(s3search::storage::ObjectStoreBlob::new(
            fixture.store.clone(),
        )),
    )
    .with_vector_only_checkpoints(true);
    engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let snapshot = metadata.snapshot(&fixture.id).await.unwrap();
    assert_eq!(snapshot.cursor, 2);
    assert_eq!(snapshot.wal_floor, 1);
    assert_eq!(snapshot.wal.len(), 1);
    assert_eq!(snapshot.wal[0].request_id, "retained-tail");
    assert_ne!(snapshot.slot_cut.unwrap(), before);

    let observation = metadata.slot_closure(&fixture.id).await.unwrap();
    assert_eq!(observation.requests.len(), 1);
    let evidence = &observation.requests[0];
    assert!(matches!(
        &evidence.member,
        s3v_proto::CutMember::Data { plan, .. } if plan.token.last_sequence == 2
    ));
    assert!(matches!(
        &evidence.record.as_ref().unwrap().decision,
        RequestDecision::Committed { sealed_cut, .. }
            if sealed_cut == &before
    ));
    assert_eq!(evidence.cut.as_ref().unwrap().cut_id, before.cut_id);
    assert_ne!(observation.control.sealed_cut, before);
    fixture.store.reset_stats();
    let plan = engine.gc_slot_plan(&principal, &fixture.id).await.unwrap();
    assert_eq!(plan.report.observed_cursor, 2);
    assert!(!plan.report.deletion_authorized);
    assert!(plan.protected_slot_closure.contains(&before.object));
    let stats = fixture.store.stats();
    assert_eq!(stats.put_calls, 0, "{stats:?}");
}

#[tokio::test]
async fn closure_rejects_root_that_changes_during_observation() {
    let fixture = Fixture::new("closure_conflict").await;
    let metadata = fixture.slots();
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&fixture.id, "writer").await.unwrap();
    commit(&metadata, &fixture, &writer, "old-root").await;

    // Slot loading reads control once before the Root. Hold its required final
    // control read until this writer's later request is completely published.
    let held = fixture.store.hold_get_at(control_path(&fixture), 1);
    let observer_metadata = metadata.clone();
    let observer_id = fixture.id.clone();
    let observer = tokio::spawn(async move { observer_metadata.slot_closure(&observer_id).await });
    tokio::time::timeout(Duration::from_secs(5), held.entered.notified())
        .await
        .expect("observer must revalidate its exact slot control");
    commit(&metadata, &fixture, &writer, "new-root").await;
    held.release();
    let result = tokio::time::timeout(Duration::from_secs(5), observer)
        .await
        .expect("control revalidation must terminate")
        .unwrap();
    assert!(
        matches!(result, Err(Error::GenerationConflict)),
        "{result:?}"
    );
    assert_eq!(metadata.snapshot(&fixture.id).await.unwrap().cursor, 2);
}
