//! Native hold versus actual provider deletion ordering on the production path.

use crate::support::object_coordinator::{Fixture, schema};
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, IndexId, Mutation, WalBatch},
    storage::{BlobStore, ObjectStoreBlob},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

struct TestClock(AtomicU64);
impl s3v_commit::Clock for TestClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}

struct Retired {
    metadata: Arc<ObjectMetadata>,
    clock: Arc<TestClock>,
    object: s3v_proto::ObjectRef,
    revision: u64,
}

fn batch_request(id: &IndexId, request: &str) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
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
    .into_parts();
    (batch, digest)
}

async fn retired(fixture: &Fixture) -> Retired {
    retired_with_requests(fixture, &["delete-race"]).await
}

async fn retired_with_requests(fixture: &Fixture, requests: &[&str]) -> Retired {
    let clock = Arc::new(TestClock(AtomicU64::new(1_000_000)));
    let metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    metadata.create_index(&fixture.id, &schema()).await.unwrap();
    let writer = metadata
        .claim_writer(&fixture.id, "delete-race-writer")
        .await
        .unwrap();
    let mut object = None;
    for request in requests {
        let (batch, digest) = batch_request(&fixture.id, request);
        assert!(
            metadata
                .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
                .await
                .unwrap()
                .is_some()
        );
        object = Some(
            metadata
                .snapshot(&fixture.id)
                .await
                .unwrap()
                .wal
                .into_iter()
                .find(|wal| wal.request_id == *request)
                .expect("the committed request is selected")
                .object,
        );
    }
    let object = object.expect("a retired fixture requires one committed object");
    metadata.retire_resource(&fixture.id).await.unwrap();
    let revision = metadata
        .retired_lifecycle_view(&fixture.id)
        .await
        .unwrap()
        .revision;
    Retired {
        metadata,
        clock,
        object,
        revision,
    }
}

#[tokio::test]
async fn a_published_hold_fences_new_ticket_admission() {
    let fixture = Fixture::new("recovery_before_ticket_admission").await;
    let case = retired(&fixture).await;
    let id = fixture.id.clone();
    let metadata = case.metadata.clone();
    let baseline_deletes = fixture.store.stats().delete_calls;
    let root = metadata
        .slot_closure(&id)
        .await
        .unwrap()
        .control
        .root
        .unwrap()
        .object
        .key;
    // Hold the ticket producer at a real immutable Root read, before it can
    // advertise a candidate. A competing real capture must be able to advance.
    let gate = fixture
        .store
        .hold_get_at(object_store::path::Path::from(root), 0);
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let admission = tokio::spawn({
        let metadata = metadata.clone();
        let id = id.clone();
        let ticket_id = ticket_id.clone();
        async move {
            metadata
                .retire_closed_wal(&id, &ticket_id, case.revision)
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
        .await
        .expect("ticket admission must read the selected Root");
    let point = uuid::Uuid::new_v4().to_string();
    let captured = metadata.capture_recovery_hold(&id, &point).await;
    gate.release();
    let admission = tokio::time::timeout(Duration::from_secs(5), admission)
        .await
        .expect("admission must be fenced by control CAS")
        .unwrap();
    assert!(captured.is_ok());
    assert!(
        matches!(
            admission,
            Err(Error::RecoveryProtected | Error::GenerationConflict)
        ),
        "admission result: {admission:?}"
    );
    assert!(
        !metadata
            .retired_lifecycle_view(&id)
            .await
            .unwrap()
            .pending_tickets
            .iter()
            .any(|ticket| ticket.ticket_id == ticket_id)
    );
    let capture = metadata.read_recovery_capture(&id, &point).await.unwrap();
    assert!(!capture.hold.released);
    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    assert!(blobs.get(&case.object).await.is_ok());
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes);
    assert!(metadata.supports_recovery());
}

#[tokio::test(start_paused = true)]
async fn unselected_recovery_upload_does_not_block_ticket_deletion() {
    let fixture = Fixture::new("unselected_recovery_upload").await;
    let case = retired(&fixture).await;
    let id = fixture.id.clone();
    let metadata = case.metadata.clone();
    let point = uuid::Uuid::new_v4().to_string();
    fixture.store.uncertain_path_put("/slot-roots/");
    let interrupted = metadata.capture_recovery_hold(&id, &point).await;
    assert!(interrupted.is_err());
    assert_eq!(fixture.store.consumed_faults(), 1);

    let staged = metadata.inventory_slot_physical(&id).await.unwrap();
    let orphan = staged
        .roots
        .iter()
        .find(|root| {
            !root.selected
                && root
                    .recovery
                    .as_ref()
                    .is_some_and(|recovery| recovery.active.contains_key(&point))
        })
        .expect("non-selected Root retains the applied capture projection")
        .root
        .object
        .clone();
    assert!(staged.captures.is_empty());
    assert!(matches!(
        metadata.read_recovery_capture(&id, &point).await,
        Err(Error::NotFound)
    ));

    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = metadata
        .retire_closed_wal(&id, &ticket_id, case.revision)
        .await
        .unwrap();
    assert!(!ticket.completed && ticket.next_object == 0);
    assert_eq!(ticket.objects, vec![case.object.clone()]);
    let deadline = metadata.retirement_grace(&id, &ticket_id).await.unwrap();
    case.clock.0.store(deadline, Ordering::SeqCst);
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let baseline_deletes = fixture.store.stats().delete_calls;
    let baseline_targets = fixture.store.deleted_targets();
    let completed = engine
        .delete_retired(&principal, &id, &ticket_id)
        .await
        .unwrap();
    assert!(completed.completed && completed.next_object == 1);
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes + 1);
    assert_eq!(
        &fixture.store.deleted_targets()[baseline_targets.len()..],
        std::slice::from_ref(&case.object.key)
    );

    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    assert!(blobs.get(&case.object).await.is_err());
    assert!(blobs.get(&orphan).await.is_ok());
    assert!(matches!(
        metadata.read_recovery_capture(&id, &point).await,
        Err(Error::NotFound)
    ));
}

#[tokio::test(start_paused = true)]
async fn a_delayed_retirement_cas_cannot_spend_reader_grace_before_selection() {
    use s3v_format::layout::{CoordinationKind, coordination_context};
    use s3v_proto::RECLAIM_GRACE_MS;

    let fixture = Fixture::new("delayed_retirement_grace").await;
    let case = retired(&fixture).await;
    let id = &fixture.id;
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let control =
        coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl).unwrap();
    let gate = fixture.store.hold_next_update(control.object_key.into());
    let mut retiring = Box::pin(
        case.metadata
            .retire_closed_wal(id, &ticket_id, case.revision),
    );
    tokio::select! {
        _ = gate.entered.notified() => {}
        result = &mut retiring => panic!("retirement bypassed delayed control update: {result:?}"),
        _ = tokio::time::sleep(Duration::from_secs(5)) => panic!("retirement never reached CAS"),
    }
    let selected_at = case.clock.0.load(Ordering::SeqCst) + RECLAIM_GRACE_MS * 2;
    case.clock.0.store(selected_at, Ordering::SeqCst);
    assert!(matches!(
        case.metadata.retirement_ticket(id, &ticket_id).await,
        Err(Error::NotFound)
    ));
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    blobs.get(&case.object).await.unwrap();
    gate.release();
    assert_eq!(
        retiring.await.unwrap().objects.as_slice(),
        std::slice::from_ref(&case.object)
    );
    let deadline = case
        .metadata
        .retirement_grace(id, &ticket_id)
        .await
        .unwrap();
    assert_eq!(deadline, selected_at + RECLAIM_GRACE_MS);

    // An independent cleaner is 30 s ahead of the observer that stamped
    // the ticket. It must still preserve the retired object for a bounded read.
    let cleaner_clock = Arc::new(TestClock(AtomicU64::new(selected_at + 30_000)));
    let cleaner_metadata = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(cleaner_clock.clone()),
    );
    assert_eq!(
        cleaner_metadata
            .retirement_grace(id, &ticket_id)
            .await
            .unwrap(),
        deadline
    );
    let cleaner = Engine::new(cleaner_metadata.clone(), blobs.clone());
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let deletes = fixture.store.stats().delete_calls;
    assert!(
        tokio::time::timeout(
            Duration::from_secs(30),
            cleaner.delete_retired(&principal, id, &ticket_id),
        )
        .await
        .is_err()
    );
    assert_eq!(fixture.store.stats().delete_calls, deletes);
    blobs.get(&case.object).await.unwrap();
    let backup = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        cleaner_metadata.capture_recovery_hold(id, &backup).await,
        Err(Error::RecoveryProtected)
    ));
    cleaner_clock.0.store(deadline, Ordering::SeqCst);
    assert!(
        cleaner
            .delete_retired(&principal, id, &ticket_id)
            .await
            .unwrap()
            .completed
    );
    assert_eq!(fixture.store.stats().delete_calls, deletes + 1);
    assert!(
        !cleaner_metadata
            .capture_recovery_hold(id, &backup)
            .await
            .unwrap()
            .hold
            .released
    );
}

#[tokio::test(start_paused = true)]
async fn pending_ticket_cannot_release_a_hold_during_the_provider_delete() {
    let fixture = Fixture::new("recovery_before_actual_delete").await;
    let case = retired(&fixture).await;
    let id = fixture.id.clone();
    let metadata = case.metadata.clone();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = metadata
        .retire_closed_wal(&id, &ticket_id, case.revision)
        .await
        .unwrap();
    assert!(!ticket.completed && ticket.next_object == 0);
    assert_eq!(ticket.objects, vec![case.object.clone()]);
    let deadline = metadata.retirement_grace(&id, &ticket_id).await.unwrap();
    case.clock.0.store(deadline, Ordering::SeqCst);
    let baseline_deletes = fixture.store.stats().delete_calls;

    // This hold is inside the provider object-store call, after the protected
    // BlobStore guard and exact immutable-object read have succeeded.
    let provider_delete = fixture.store.hold_next_delete();
    let engine = Arc::new(Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    ));
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let delete = tokio::spawn({
        let engine = engine.clone();
        let principal = principal.clone();
        let id = id.clone();
        let ticket_id = ticket_id.clone();
        async move { engine.delete_retired(&principal, &id, &ticket_id).await }
    });
    tokio::time::timeout(Duration::from_secs(5), provider_delete.entered.notified())
        .await
        .expect("the real provider delete must be reached");

    let point = uuid::Uuid::new_v4().to_string();
    let calls_before_capture = fixture.store.stats().delete_calls - baseline_deletes;
    assert!(matches!(
        metadata.capture_recovery_hold(&id, &point).await,
        Err(Error::RecoveryProtected)
    ));
    let calls_after_capture = fixture.store.stats().delete_calls - baseline_deletes;
    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    assert!(blobs.get(&case.object).await.is_ok());
    assert_eq!(
        calls_before_capture,
        1,
        "provider delete targets: {:?}",
        fixture.store.deleted_targets()
    );
    assert_eq!(
        calls_after_capture,
        calls_before_capture,
        "provider delete targets: {:?}",
        fixture.store.deleted_targets()
    );

    provider_delete.release();
    let completed = tokio::time::timeout(Duration::from_secs(5), delete)
        .await
        .expect("provider delete and durable ticket advancement must finish")
        .unwrap()
        .unwrap();
    assert!(completed.completed && completed.next_object == 1);
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes + 1);
    assert!(fixture.store.deleted_targets().contains(&case.object.key));
    assert!(blobs.get(&case.object).await.is_err());
    // Only after the provider deletion and complete durable progress may a new
    // capture publish its active Root projection.
    let acquired = metadata.capture_recovery_hold(&id, &point).await.unwrap();
    assert!(!acquired.hold.released);
    assert!(metadata.read_recovery_capture(&id, &point).await.is_ok());
    assert!(
        !engine
            .gc_slot_plan(&principal, &id)
            .await
            .unwrap()
            .report
            .deletion_authorized
    );
    assert!(metadata.supports_recovery());
}

#[tokio::test(start_paused = true)]
async fn partial_ticket_progress_fences_capture_across_reopen_and_reconcile() {
    let fixture = Fixture::new("recovery_partial_drain_reopen").await;
    let case = retired_with_requests(&fixture, &["first-retired", "second-retired"]).await;
    let id = fixture.id.clone();
    let metadata = case.metadata.clone();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = metadata
        .retire_closed_wal(&id, &ticket_id, case.revision)
        .await
        .unwrap();
    assert_eq!(ticket.next_object, 0);
    assert!(!ticket.completed && ticket.objects.len() == 2);
    let baseline_deletes = fixture.store.stats().delete_calls;
    case.clock.0.store(
        metadata.retirement_grace(&id, &ticket_id).await.unwrap(),
        Ordering::SeqCst,
    );

    // The provider gate is after the first successful delete and ticket advance,
    // while the next delete is pending. Reconstruct all metadata authority from
    // object storage rather than retaining in-memory coordinator state.
    let second_provider_delete = fixture.store.hold_delete_after(1);
    // Checkpoint progress after each delete so hold_delete_after(1) exposes partial.next_object == 1.
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    )
    .with_retirement_delete_batch(1);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let drain = tokio::spawn({
        let id = id.clone();
        let ticket_id = ticket_id.clone();
        let principal = principal.clone();
        async move { engine.delete_retired(&principal, &id, &ticket_id).await }
    });
    tokio::time::timeout(
        Duration::from_secs(5),
        second_provider_delete.entered.notified(),
    )
    .await
    .expect("drain must reach the second physical delete");

    let reopened = Arc::new(
        ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
            .unwrap()
            .with_clock(case.clock.clone()),
    );
    let partial = reopened.retirement_ticket(&id, &ticket_id).await.unwrap();
    assert_eq!(partial.next_object, 1);
    assert!(!partial.completed);
    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    assert!(blobs.get(&partial.objects[0]).await.is_err());
    assert!(blobs.get(&partial.objects[1]).await.is_ok());
    let point = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        reopened.capture_recovery_hold(&id, &point).await,
        Err(Error::RecoveryProtected)
    ));
    assert!(matches!(
        reopened.read_recovery_capture(&id, &point).await,
        Err(Error::NotFound)
    ));

    second_provider_delete.release();
    let completed = tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("completed durable progress must allow drain")
        .unwrap()
        .unwrap();
    assert!(completed.completed && completed.next_object == 2);
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes + 2);

    // Replaying an already completed ticket neither deletes again nor authorizes
    // arbitrary deletion. Capture becomes eligible only after that replay proof.
    let reopened_engine = Engine::new(
        reopened.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    assert!(
        reopened_engine
            .delete_retired(&principal, &id, &ticket_id)
            .await
            .unwrap()
            .completed
    );
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes + 2);
    let capture = reopened.capture_recovery_hold(&id, &point).await.unwrap();
    assert!(!capture.hold.released && capture.hold.resource_retired);
    assert_eq!(capture.hold.captured_cursor, 2);
    assert!(matches!(
        reopened_engine
            .delete_retired(&principal, &id, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(Error::NotFound)
    ));
    assert_eq!(fixture.store.stats().delete_calls, baseline_deletes + 2);
    assert!(
        !reopened_engine
            .gc_slot_plan(&principal, &id)
            .await
            .unwrap()
            .report
            .deletion_authorized
    );
}

#[tokio::test]
async fn drain_retirement_ticket_batches_20_deletes_and_recovers_mid_batch_interruptions() {
    // 1. Batched drain of 20 objects uses <= 2 advance_retirement_ticket_to CAS updates.
    let fixture = Fixture::new("batched_drain_20").await;
    let names: Vec<String> = (0..20).map(|i| format!("batched-{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let case = retired_with_requests(&fixture, &refs).await;
    let id = fixture.id.clone();
    let metadata = case.metadata.clone();
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = metadata
        .retire_closed_wal(&id, &ticket_id, case.revision)
        .await
        .unwrap();
    assert_eq!(ticket.objects.len(), 20);
    case.clock.0.store(
        metadata.retirement_grace(&id, &ticket_id).await.unwrap(),
        Ordering::SeqCst,
    );

    let principal = Principal::local(id.tenant.clone()).unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(fixture.store.clone())),
    );
    fixture.store.reset_stats();
    let completed = engine
        .delete_retired(&principal, &id, &ticket_id)
        .await
        .unwrap();
    assert!(completed.completed);
    assert_eq!(completed.next_object, 20);
    let stats = fixture.store.stats();
    assert_eq!(stats.delete_calls, 20);
    // 2 batch advances (0..16, 16..20) + 1 complete_retirement_ticket = 3 Root updates.
    assert!(
        stats.updates <= 3,
        "expected <= 2 advance CAS updates + 1 completion update, got {} updates",
        stats.updates
    );

    // 2. Crash/abort mid-batch after 3 physical deletes (before batch CAS) resumes cleanly
    // with zero skipped objects; mid-batch error after 3 deletes flushes next_object == 3.
    let fixture2 = Fixture::new("batched_drain_partial").await;
    let case2 = retired_with_requests(&fixture2, &refs).await;
    let id2 = fixture2.id.clone();
    let metadata2 = case2.metadata.clone();
    let ticket_id2 = uuid::Uuid::new_v4().to_string();
    metadata2
        .retire_closed_wal(&id2, &ticket_id2, case2.revision)
        .await
        .unwrap();
    case2.clock.0.store(
        metadata2.retirement_grace(&id2, &ticket_id2).await.unwrap(),
        Ordering::SeqCst,
    );

    let fourth_delete = fixture2.store.hold_delete_after(3);
    let principal2 = Principal::local(id2.tenant.clone()).unwrap();
    let engine2 = Engine::new(
        metadata2.clone(),
        Arc::new(ObjectStoreBlob::new(fixture2.store.clone())),
    );
    let drain = tokio::spawn({
        let id = id2.clone();
        let ticket_id = ticket_id2.clone();
        let principal = principal2.clone();
        async move { engine2.delete_retired(&principal, &id, &ticket_id).await }
    });
    tokio::time::timeout(Duration::from_secs(5), fourth_delete.entered.notified())
        .await
        .expect("drain must reach fourth delete");
    // Delete #4 (position 3) already consumed delete_fault == None before entering the
    // hold, so arming fail_next_delete() here fails delete #5 and flushes next_object == 4.
    fixture2.store.fail_next_delete();
    fourth_delete.release();
    assert!(drain.await.unwrap().is_err());

    let reopened = Arc::new(
        ObjectMetadata::new(fixture2.store.clone(), &fixture2.namespace, None)
            .unwrap()
            .with_clock(case2.clock.clone()),
    );
    let partial = reopened.retirement_ticket(&id2, &ticket_id2).await.unwrap();
    assert_eq!(partial.next_object, 4);
    assert!(!partial.completed);

    // Now abort mid-batch BEFORE CAS on the resumed run (deletes 4, 5 succeed and delete 6
    // blocks before deleting object[6], leaving persisted next_object == 4).
    let seventh_delete = fixture2.store.hold_delete_after(2);
    let resumed_abort_engine = Engine::new(
        reopened.clone(),
        Arc::new(ObjectStoreBlob::new(fixture2.store.clone())),
    );
    let abort_drain = tokio::spawn({
        let id = id2.clone();
        let ticket_id = ticket_id2.clone();
        let principal = principal2.clone();
        async move {
            resumed_abort_engine
                .delete_retired(&principal, &id, &ticket_id)
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), seventh_delete.entered.notified())
        .await
        .expect("resumed drain must reach seventh delete");
    abort_drain.abort();
    assert!(abort_drain.await.unwrap_err().is_cancelled());

    let reopened_after_abort = Arc::new(
        ObjectMetadata::new(fixture2.store.clone(), &fixture2.namespace, None)
            .unwrap()
            .with_clock(case2.clock.clone()),
    );
    let after_abort = reopened_after_abort
        .retirement_ticket(&id2, &ticket_id2)
        .await
        .unwrap();
    assert_eq!(after_abort.next_object, 4);

    let blobs = ObjectStoreBlob::new(fixture2.store.clone());
    for obj in &after_abort.objects[..6] {
        assert!(blobs.get(obj).await.is_err());
    }
    for obj in &after_abort.objects[6..] {
        assert!(blobs.get(obj).await.is_ok());
    }

    // Final resume must delete remaining objects cleanly with zero skipped objects.
    let final_engine = Engine::new(
        reopened_after_abort.clone(),
        Arc::new(ObjectStoreBlob::new(fixture2.store.clone())),
    );
    let done = final_engine
        .delete_retired(&principal2, &id2, &ticket_id2)
        .await
        .unwrap();
    assert!(done.completed);
    assert_eq!(done.next_object, 20);
    for obj in &done.objects {
        assert!(blobs.get(obj).await.is_err());
    }
}

#[tokio::test]
async fn orphan_reclamation_reclaims_aged_abandoned_upload_without_touching_active_wal() {
    use object_store::{ObjectStoreExt, path::Path};
    use s3search::storage::{ORPHAN_GRACE_MS, VerifiedOrphanProof};
    use s3v_format::layout::slot_key;

    let fixture = Fixture::new("orphan_delete_race").await;
    let id = fixture.id.clone();
    let metadata = ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    metadata.create_index(&id, &schema()).await.unwrap();
    let writer = metadata.claim_writer(&id, "writer").await.unwrap();
    let (batch, digest) = batch_request(&id, "active-slot-req");
    assert!(
        metadata
            .commit_slot(&id, &writer, &batch, &digest, &[])
            .await
            .unwrap()
            .is_some()
    );
    let active_wal = metadata.snapshot(&id).await.unwrap().wal[0].object.clone();

    // Stage an abandoned pre-CAS WAL upload outside committed slot metadata.
    let blobs = ObjectStoreBlob::new(fixture.store.clone());
    let orphan_key = slot_key(&id, 555).unwrap();
    let orphan_ref = blobs
        .put(&orphan_key, bytes::Bytes::from_static(b"pre-cas-abandoned"))
        .await
        .unwrap();
    let meta = fixture
        .store
        .head(&Path::from(orphan_key.clone()))
        .await
        .unwrap();
    let modified_ms: u64 = meta.last_modified.timestamp_millis().try_into().unwrap();

    let closure = metadata.slot_closure(&id).await.unwrap();
    let aged_now_ms = modified_ms + ORPHAN_GRACE_MS + 5_000;
    let proof = VerifiedOrphanProof::new(
        id.clone(),
        schema(),
        &fixture.namespace,
        closure.control.revision,
        orphan_key,
        modified_ms,
        aged_now_ms,
        None,
    )
    .unwrap();
    blobs.delete_orphan(&id, &proof).await.unwrap();
    assert!(blobs.get(&orphan_ref).await.is_err());
    assert!(blobs.get(&active_wal).await.is_ok());
}
