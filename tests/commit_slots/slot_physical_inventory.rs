//! Physical slot evidence through the production metadata facade and real Roots.

use crate::support::object_coordinator::{Fixture, schema};
use futures::TryStreamExt;
use object_store::ObjectStoreExt as _;
use s3search::{
    Error,
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, IndexId, JobFailure, Mutation, WalBatch},
};
use s3v_commit::{SlotRecoveryArtifactKind, SlotRequestObservation};
use s3v_proto::{
    SLOT_INVENTORY_MAX_BYTES, SLOT_INVENTORY_MAX_ROWS, SLOT_INVENTORY_PAGE_SIZE,
    SlotInventoryUsage, SlotRootIdentity,
};
use std::{sync::Arc, time::Duration};

fn batch(id: &IndexId, request: &str) -> (WalBatch, String) {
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

async fn create(metadata: &ObjectMetadata, id: &IndexId) -> s3v_proto::WriterToken {
    metadata.create_index(id, &schema()).await.unwrap();
    metadata.claim_writer(id, "physical-writer").await.unwrap()
}

fn receipt(request: &SlotRequestObservation) -> bool {
    request.receipt_proven
}

#[tokio::test]
async fn paged_ticket_restore_requires_exact_pages_and_ignores_unselected_uploads() {
    use object_store::{ObjectStore, memory::InMemory, path::Path};

    let fixture = Fixture::new("paged_ticket_restore").await;
    let source = ObjectMetadata::new(fixture.store.clone(), &fixture.namespace, None)
        .unwrap()
        .with_retirement_pages(true);
    let id = &fixture.id;
    let writer = create(&source, id).await;
    let (batch, digest) = batch(id, "retirement-restore-ack");
    source
        .commit_slot(id, &writer, &batch, &digest, &[])
        .await
        .unwrap();
    source.retire_resource(id).await.unwrap();
    let revision = source.retired_lifecycle_view(id).await.unwrap().revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();

    // Reject the Root after the worker has staged its immutable pages.
    fixture.store.fail_path_put("/slot-roots/", false);
    assert!(
        source
            .retire_closed_wal(id, &ticket_id, revision)
            .await
            .is_err()
    );
    assert_eq!(fixture.store.consumed_faults(), 1);
    let staged = source.inventory_slot_physical(id).await.unwrap();
    assert!(!staged.retirement_pages.is_empty());
    assert!(
        staged
            .retirement_pages
            .iter()
            .all(|page| page.referenced_by_roots.is_empty())
    );
    assert!(matches!(
        source.retirement_ticket(id, &ticket_id).await,
        Err(Error::NotFound)
    ));

    let ticket = source
        .retire_closed_wal(id, &ticket_id, revision)
        .await
        .unwrap();
    assert!(!ticket.completed && !ticket.objects.is_empty());
    let before_gets = fixture.store.stats().retirement_page_get_calls;
    let selected = source.inventory_slot_physical(id).await.unwrap();
    assert_eq!(
        fixture.store.stats().retirement_page_get_calls - before_gets,
        selected.retirement_pages.len(),
        "selection, historical reconstruction, and listing share one GET per exact page"
    );
    let root = selected.roots.iter().find(|root| root.selected).unwrap();
    let required = root.retirement_pages.first().unwrap();
    assert!(
        selected.retirement_pages.iter().any(|page| {
            page.object == *required && page.referenced_by_roots.contains(&root.root)
        })
    );
    let required_key = Path::from(required.key.as_str());
    let destination = Arc::new(InMemory::new());
    let reopen = || ObjectMetadata::new(destination.clone(), &fixture.namespace, None).unwrap();
    // Copy the quiesced backing store, deliberately withholding one selected
    // page. Each validation opens a fresh reader with no source-side cache.
    let mut keys = fixture.store.list(None);
    while let Some(row) = keys.try_next().await.unwrap() {
        if row.location != required_key {
            let encoded = fixture
                .store
                .get(&row.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            destination
                .put(&row.location, encoded.into())
                .await
                .unwrap();
        }
    }
    assert!(reopen().retirement_ticket(id, &ticket_id).await.is_err());
    assert!(reopen().inventory_slot_physical(id).await.is_err());
    let encoded = fixture
        .store
        .get(&required_key)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let mut damaged = encoded.to_vec();
    *damaged.last_mut().unwrap() ^= 1;
    destination
        .put(&required_key, damaged.into())
        .await
        .unwrap();
    assert!(reopen().retirement_ticket(id, &ticket_id).await.is_err());
    destination
        .put(&required_key, encoded.into())
        .await
        .unwrap();
    let restored = reopen();
    assert_eq!(
        restored.retirement_ticket(id, &ticket_id).await.unwrap(),
        ticket
    );
    let inventory = restored.inventory_slot_physical(id).await.unwrap();
    assert_eq!(inventory.requests.len(), 1);
    assert_eq!(inventory.requests[0].record.request_id, batch.request_id);
    assert!(receipt(&inventory.requests[0]));
}

#[tokio::test]
async fn capture_release_and_real_terminal_archives_survive_physical_reopen() {
    let fixture = Fixture::new("physical_reopened_recovery").await;
    let metadata = fixture.slots();
    let writer = create(&metadata, &fixture.id).await;
    let (batch, digest) = batch(&fixture.id, "physical-receipt");
    metadata
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap();
    assert!(metadata.supports_recovery());
    let point = uuid::Uuid::new_v4().to_string();
    metadata
        .capture_recovery_hold(&fixture.id, &point)
        .await
        .unwrap();
    let active = fixture
        .slots()
        .inventory_slot_physical(&fixture.id)
        .await
        .unwrap();
    assert_eq!(active.roots.iter().filter(|root| root.selected).count(), 1);
    assert_eq!(active.captures.len(), 1);
    assert!(!active.captures[0].released);
    assert_eq!(active.captures[0].capture.hold.point_id, point);
    assert_eq!(active.requests.len(), 1);
    assert!(receipt(&active.requests[0]));
    assert!(active.slots.iter().any(|slot| {
        matches!(&slot.record, s3v_proto::SlotRecord::Data(data)
            if data.plan.request_id == "physical-receipt")
    }));
    assert!(active.recovery_artifacts.iter().any(|artifact| {
        artifact.kind == SlotRecoveryArtifactKind::Capture
            && artifact.object == active.captures[0].record.archive
    }));
    assert!(active.usage.rows > 0 && active.usage.bytes > 0);

    metadata
        .release_recovery_hold(&fixture.id, &point)
        .await
        .unwrap();
    let job = uuid::Uuid::new_v4().to_string();
    metadata.enqueue_job(&fixture.id, &job).await.unwrap();
    let claim = metadata
        .claim_job(
            &fixture.id,
            &job,
            "physical-worker",
            Duration::from_secs(60),
        )
        .await
        .unwrap();
    metadata
        .fail_job(&claim.token, JobFailure::Dependency)
        .await
        .unwrap();
    let blobs = Arc::new(s3search::storage::ObjectStoreBlob::new(
        fixture.store.clone(),
    ));
    let engine = Engine::new(metadata.clone(), blobs).with_vector_only_checkpoints(true);
    let principal = Principal::local(fixture.id.tenant.clone()).unwrap();
    engine
        .worker_tick(&principal, &fixture.id, "physical-checkpoint")
        .await
        .unwrap();
    engine
        .compact(&principal, &fixture.id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    let reopened = fixture.slots();
    let inventory = reopened.inventory_slot_physical(&fixture.id).await.unwrap();
    assert_eq!(inventory.captures.len(), 1);
    assert!(inventory.captures.iter().all(|capture| capture.released));
    assert_eq!(inventory.history.len(), 1);
    assert!(inventory.history[0].released_entries >= 1);
    assert!(inventory.jobs.iter().any(|job_record| {
        job_record.record.record.job_id == job
            && job_record.record.record.phase == s3v_proto::JobPhase::Failed
    }));
    assert!(
        reopened
            .inventory_slot_physical(&fixture.id)
            .await
            .unwrap()
            .requests
            .iter()
            .all(receipt)
    );

    let empty = IndexId {
        tenant: fixture.id.tenant.clone(),
        index: "physical_completed_ticket".into(),
    };
    reopened.create_index(&empty, &schema()).await.unwrap();
    reopened.retire_resource(&empty).await.unwrap();
    let revision = reopened
        .retired_lifecycle_view(&empty)
        .await
        .unwrap()
        .revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = reopened
        .retire_closed_wal(&empty, &ticket_id, revision)
        .await
        .unwrap();
    assert!(ticket.completed && ticket.objects.is_empty());
    let inventory = reopened.inventory_slot_physical(&empty).await.unwrap();
    assert!(inventory.tickets.iter().any(|ticket| {
        ticket.record.ticket.ticket_id == ticket_id && ticket.record.ticket.completed
    }));
    assert!(reopened.supports_recovery());
}

#[tokio::test]
async fn lost_root_upload_is_an_orphan_until_a_real_hold_wins_publication() {
    let fixture = Fixture::new("physical_lost_root_upload").await;
    let metadata = fixture.slots();
    let writer = create(&metadata, &fixture.id).await;
    let (original_batch, original_digest) = batch(&fixture.id, "orphan-provenance");
    metadata
        .commit_slot(&fixture.id, &writer, &original_batch, &original_digest, &[])
        .await
        .unwrap();
    let point = uuid::Uuid::new_v4().to_string();
    fixture.store.uncertain_path_put("/slot-roots/");
    let interrupted = metadata.capture_recovery_hold(&fixture.id, &point).await;
    assert!(interrupted.is_err());
    assert_eq!(fixture.store.consumed_faults(), 1);
    let staged = metadata.inventory_slot_physical(&fixture.id).await.unwrap();
    assert!(staged.captures.is_empty());
    assert!(staged.roots.iter().any(|root| {
        !root.selected
            && root
                .recovery
                .as_ref()
                .is_some_and(|recovery| recovery.active.contains_key(&point))
    }));
    assert!(
        staged
            .recovery_artifacts
            .iter()
            .any(|artifact| artifact.kind == SlotRecoveryArtifactKind::Capture)
    );
    assert!(matches!(
        metadata.read_recovery_capture(&fixture.id, &point).await,
        Err(Error::NotFound)
    ));

    // Retry through the actual Root transition. The orphan remains visible, but
    // only the newly selected projection grants hold authority.
    metadata
        .capture_recovery_hold(&fixture.id, &point)
        .await
        .unwrap();
    let acquired = metadata.inventory_slot_physical(&fixture.id).await.unwrap();
    assert_eq!(acquired.captures.len(), 1);
    assert!(!acquired.captures[0].released);
    assert_eq!(acquired.captures[0].capture.hold.point_id, point);
    assert!(acquired.roots.iter().any(|root| !root.selected));
    assert!(metadata.supports_recovery());

    fixture.store.uncertain_path_put("/wal/slots/");
    let (orphan_batch, orphan_digest) = batch(&fixture.id, "orphan-slot-upload");
    assert!(
        metadata
            .commit_slot(&fixture.id, &writer, &orphan_batch, &orphan_digest, &[])
            .await
            .is_err()
    );
    let staged = metadata.inventory_slot_physical(&fixture.id).await.unwrap();
    assert!(staged.slots.iter().any(|slot| {
        matches!(&slot.record, s3v_proto::SlotRecord::Data(data)
            if data.plan.request_id == "orphan-slot-upload")
            && slot.referenced_by_roots.is_empty()
    }));
    assert!(
        staged.requests.iter().any(|request| {
            request.record.request_id == "orphan-slot-upload" && !receipt(request)
        })
    );
}

#[tokio::test]
async fn bounded_reads_reject_expiry_and_physical_cursor_insertion() {
    let fixture = Fixture::new("physical_keyset_confirmation").await;
    let metadata = fixture.slots();
    let _writer = create(&metadata, &fixture.id).await;
    // Each real capture/release transition preserves immutable Roots and
    // cumulative release history without requiring historical request-cut reads.
    for _ in 0..33 {
        let point = uuid::Uuid::new_v4().to_string();
        metadata
            .capture_recovery_hold(&fixture.id, &point)
            .await
            .unwrap();
        metadata
            .release_recovery_hold(&fixture.id, &point)
            .await
            .unwrap();
    }
    let deadline = metadata.inventory_slot_deadline().unwrap();
    for usage in [
        SlotInventoryUsage {
            rows: SLOT_INVENTORY_MAX_ROWS,
            bytes: 0,
        },
        SlotInventoryUsage {
            rows: 0,
            bytes: SLOT_INVENTORY_MAX_BYTES - 1,
        },
    ] {
        assert!(matches!(
            metadata
                .inventory_slot_physical_with_usage(&fixture.id, deadline, usage)
                .await,
            Err(Error::Capacity(_))
        ));
    }
    let expired = metadata.inventory_slot_clock().unwrap();
    assert!(matches!(
        metadata
            .inventory_slot_physical_with_usage(
                &fixture.id,
                expired,
                SlotInventoryUsage::default(),
            )
            .await,
        Err(Error::GenerationConflict)
    ));

    let prefix = s3v_format::layout::slot_object_prefix(
        &fixture.id,
        s3v_format::layout::SlotObjectFamily::Roots,
    )
    .unwrap();
    let roots = object_store::ObjectStore::list(
        &*fixture.store,
        Some(&object_store::path::Path::from(prefix)),
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap();
    assert!(
        roots.len() > s3v_proto::SLOT_INVENTORY_PAGE_SIZE,
        "real commit history produced {} physical Roots",
        roots.len()
    );
    let gate = fixture
        .store
        .hold_list_after("/slot-roots", SLOT_INVENTORY_PAGE_SIZE);
    let mut observer = tokio::spawn({
        let metadata = metadata.clone();
        let id = fixture.id.clone();
        async move { metadata.inventory_slot_physical(&id).await }
    });
    if tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
        .await
        .is_err()
    {
        let early = tokio::time::timeout(Duration::from_secs(31), &mut observer)
            .await
            .expect("incomplete inventory must obey its deadline")
            .expect("inventory task must not panic");
        match early {
            Err(error) => panic!("inventory failed before the Root page gate: {error:?}"),
            Ok(_) => panic!("inventory completed without entering the Root page gate"),
        }
    }

    // Insert a canonical, readback-valid Root-shaped object behind that cursor.
    // This changes no control record and consequently authors no new authority.
    let visited = &roots[0];
    let (object, body) = s3v_objstore::ObjectStoreBlob::new(fixture.store.clone())
        .observe_object(visited.location.to_string())
        .await
        .unwrap()
        .unwrap();
    let root: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let revision = root["revision"].as_u64().unwrap();
    let identity = SlotRootIdentity {
        root_id: "00000000-0000-0000-0000-000000000001".into(),
        revision,
        object,
    };
    let inserted = s3v_format::layout::slot_root_key(&fixture.id, &identity).unwrap();
    assert!(inserted < visited.location.to_string());
    let encoded = fixture
        .store
        .get(&visited.location)
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    fixture
        .store
        .put(
            &object_store::path::Path::from(inserted),
            object_store::PutPayload::from(encoded),
        )
        .await
        .unwrap();
    gate.release();
    let outcome = tokio::time::timeout(Duration::from_secs(30), observer)
        .await
        .expect("confirmation must complete")
        .unwrap();
    assert!(
        matches!(outcome, Err(Error::GenerationConflict)),
        "physical inventory accepted a Root inserted behind its consumed cursor"
    );
    let stable = metadata.inventory_slot_physical(&fixture.id).await.unwrap();
    assert_eq!(stable.roots.len(), roots.len() + 1);
    assert!(stable.roots.iter().filter(|root| root.selected).count() == 1);
    assert_eq!(stable.captures.len(), 33);
    assert!(stable.captures.iter().all(|capture| capture.released));
    assert_eq!(stable.history.len(), 1);
    assert_eq!(stable.history[0].released_entries, 33);
    assert!(stable.usage.valid());
}

#[tokio::test]
async fn truncated_conditional_archive_is_rejected_before_payload_access() {
    let fixture = Fixture::new("physical_archive_truncation").await;
    let metadata = fixture.slots();
    create(&metadata, &fixture.id).await;
    let job = uuid::Uuid::new_v4().to_string();
    metadata.enqueue_job(&fixture.id, &job).await.unwrap();
    let claim = metadata
        .claim_job(&fixture.id, &job, "archive-worker", Duration::from_secs(60))
        .await
        .unwrap();
    metadata
        .fail_job(&claim.token, JobFailure::Dependency)
        .await
        .unwrap();
    // The real terminal-archival transition writes the conditional archive.
    metadata.retire_resource(&fixture.id).await.unwrap();
    let key = s3v_format::layout::slot_archive_path(
        &fixture.id,
        s3v_format::layout::SlotArchiveKind::Job,
        &job,
    )
    .unwrap()
    .object_key;
    let valid = metadata.inventory_slot_physical(&fixture.id).await.unwrap();
    assert!(
        valid
            .jobs
            .iter()
            .any(|archive| archive.record.record.job_id == job)
    );

    // Decodes to a zero-length conditional payload, which is shorter than the
    // required 16-byte nonce. It must fail before either slicing or JSON parse.
    fixture
        .store
        .put(
            &object_store::path::Path::from(key),
            object_store::PutPayload::from_static(b""),
        )
        .await
        .unwrap();
    assert!(matches!(
        metadata.inventory_slot_physical(&fixture.id).await,
        Err(Error::Corrupt(_))
    ));
}
