use object_store::ObjectStoreExt;
use s3search::{
    Error,
    metadata::{
        CommitRequest, Metadata, PublishManifestRequest, memory::MemoryMetadata,
        object::ObjectMetadata,
    },
    model::*,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
fn id(tenant: &str, name: &str) -> IndexId {
    IndexId {
        tenant: tenant.into(),
        index: name.into(),
    }
}
fn object(i: &IndexId) -> ObjectRef {
    ObjectRef {
        key: format!(
            "v1/tenants/{}/indexes/{}/wal/{}",
            i.tenant,
            i.index,
            uuid::Uuid::new_v4()
        ),
        sha256: "a".repeat(64),
        bytes: 32,
    }
}
async fn write(m: &dyn Metadata, i: &IndexId, w: &WriterToken, request: &str, slots: bool) {
    if slots {
        let batch = WalBatch {
            format_version: 1,
            index: i.clone(),
            schema_version: 1,
            request_id: request.into(),
            mutations: vec![Mutation::Upsert {
                document: Document {
                    key: request.into(),
                    vector: vec![1.0, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        };
        let digest =
            s3v_format::encode_hex_lower(&Sha256::digest(serde_json::to_vec(&batch).unwrap()));
        m.commit_slot(i, w, &batch, &digest, &[])
            .await
            .unwrap()
            .expect("native slots return the committed token");
        return;
    }
    m.commit(CommitRequest {
        id: i,
        writer: w,
        schema_version: 1,
        request_id: request,
        digest: &"b".repeat(64),
        object: &object(i),
        mutation_count: 1,
    })
    .await
    .unwrap();
}
async fn hold_contract(m: Arc<dyn Metadata>, i: IndexId, slots: bool) {
    m.create_index(&i, &schema()).await.unwrap();
    let w = m.claim_writer(&i, "writer").await.unwrap();
    write(m.as_ref(), &i, &w, "one", slots).await;
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 1,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(PublishManifestRequest {
        id: &i,
        writer: &w,
        expected_generation: 0,
        manifest: &manifest,
    })
    .await
    .unwrap();
    let job = m.enqueue_job(&i, "captured_job").await.unwrap();
    let pin = m
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Checkpoint,
            std::time::Duration::from_secs(30),
        )
        .await
        .unwrap();
    let point = uuid::Uuid::new_v4().to_string();
    let first = m.capture_recovery_hold(&i, &point).await.unwrap();
    assert_eq!(first.snapshot.current.cursor, 1);
    assert_eq!(first.snapshot.jobs[0].record, job);
    assert_eq!(first.snapshot.pins[0].token, pin.token);
    assert_eq!(first.snapshot.retained_manifests, vec![manifest]);
    assert!(matches!(
        m.ensure_deletion_allowed(&i).await,
        Err(Error::RecoveryProtected)
    ));
    write(m.as_ref(), &i, &w, "two", slots).await;
    let retry = m.capture_recovery_hold(&i, &point).await.unwrap();
    assert_eq!(
        serde_json::to_value(&first).unwrap(),
        serde_json::to_value(&retry).unwrap(),
        "lost acknowledgement retains original capture after source advances"
    );
    assert_eq!(m.snapshot(&i).await.unwrap().cursor, 2);
    m.retire_resource(&i).await.unwrap();
    assert!(matches!(m.snapshot(&i).await, Err(Error::NotFound)));
    assert!(
        matches!(
            m.ensure_deletion_allowed(&i).await,
            Err(Error::RecoveryProtected)
        ),
        "closed resource still protected"
    );
    assert_eq!(
        m.validate_recovery_hold(&i, &point).await.unwrap(),
        first.hold
    );
    m.release_recovery_hold(&i, &point).await.unwrap();
    m.release_recovery_hold(&i, &point).await.unwrap();
    m.ensure_deletion_allowed(&i).await.unwrap();
    assert!(
        matches!(
            m.capture_recovery_hold(&i, &point).await,
            Err(Error::LeaseExpired)
        ),
        "released point cannot revive"
    );
    assert!(matches!(
        m.validate_recovery_hold(&i, &point).await,
        Err(Error::LeaseExpired)
    ));
    let closed_point = uuid::Uuid::new_v4().to_string();
    let closed = m.capture_recovery_hold(&i, &closed_point).await.unwrap();
    assert!(closed.hold.resource_retired);
    assert_eq!(closed.snapshot.current.cursor, 2);
    m.release_recovery_hold(&i, &closed_point).await.unwrap();
    let revision = m.retired_lifecycle_view(&i).await.unwrap().revision;
    let ticket_id = uuid::Uuid::new_v4().to_string();
    let ticket = m.retire_closed_wal(&i, &ticket_id, revision).await.unwrap();
    assert!(!ticket.completed);
    let before = m.retired_lifecycle_view(&i).await.unwrap();
    let rejected_point = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        m.capture_recovery_hold(&i, &rejected_point).await,
        Err(Error::RecoveryProtected)
    ));
    let after = m.retired_lifecycle_view(&i).await.unwrap();
    assert_eq!(
        after.revision, before.revision,
        "rejected capture changed revision"
    );
    assert!(matches!(
        m.validate_recovery_hold(&i, &rejected_point).await,
        Err(Error::NotFound)
    ));
    assert_eq!(
        after.pending_tickets,
        vec![ticket],
        "rejected capture advanced reclamation"
    );
}
#[tokio::test]
async fn complete_capture_survives_advancement_and_closure() {
    hold_contract(
        Arc::new(MemoryMetadata::new()),
        id("synthetic_recovery", "hold"),
        false,
    )
    .await;
}
#[tokio::test]
async fn complete_native_slot_capture_survives_advancement_and_closure() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata = ObjectMetadata::new(backend, "native_recovery_holds", None).unwrap();
    hold_contract(
        Arc::new(metadata),
        id("synthetic_slot_recovery", "hold"),
        true,
    )
    .await;
}
#[tokio::test]
async fn recovery_tickets_fenced_while_held_and_complete_ticket_replay_stays_live() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let m = ObjectMetadata::new(backend.clone(), "recovery_ticket_fence", None).unwrap();
    let i = id("synthetic_recovery", "ticket_fence");
    m.create_index(&i, &schema()).await.unwrap();
    let writer = m.claim_writer(&i, "writer").await.unwrap();
    write(&m, &i, &writer, "one", true).await;
    let manifest = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 1,
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/checkpoints/{}/manifest",
                i.tenant,
                i.index,
                uuid::Uuid::new_v4()
            ),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    m.publish_manifest(PublishManifestRequest {
        id: &i,
        writer: &writer,
        expected_generation: 0,
        manifest: &manifest,
    })
    .await
    .unwrap();
    let point = uuid::Uuid::new_v4().to_string();
    let captured = m.capture_recovery_hold(&i, &point).await.unwrap();
    let retry = serde_json::to_vec(&captured).unwrap();
    let ticket = uuid::Uuid::new_v4().to_string();
    assert!(matches!(
        m.compact_index(&i, &ticket, captured.snapshot.revision)
            .await,
        Err(Error::RecoveryProtected)
    ));
    assert!(
        m.lifecycle_view(&i)
            .await
            .unwrap()
            .pending_tickets
            .is_empty()
    );
    assert_eq!(
        serde_json::to_vec(&m.capture_recovery_hold(&i, &point).await.unwrap()).unwrap(),
        retry,
        "rejected ticket creation must preserve the exact original hold"
    );
    m.retire_resource(&i).await.unwrap();
    let revision = m.retired_lifecycle_view(&i).await.unwrap().revision;
    assert!(matches!(
        m.retire_closed_wal(&i, &ticket, revision).await,
        Err(Error::RecoveryProtected)
    ));

    m.release_recovery_hold(&i, &point).await.unwrap();
    let revision = m.retired_lifecycle_view(&i).await.unwrap().revision;
    let pending = m.retire_closed_wal(&i, &ticket, revision).await.unwrap();
    assert!(!pending.objects.is_empty());
    assert!(!pending.completed);
    let before_rejected_capture = m.retired_lifecycle_view(&i).await.unwrap().revision;
    assert!(matches!(
        m.capture_recovery_hold(&i, &uuid::Uuid::new_v4().to_string())
            .await,
        Err(Error::RecoveryProtected)
    ));
    assert_eq!(
        m.retired_lifecycle_view(&i).await.unwrap().revision,
        before_rejected_capture,
        "an unresolved ticket must not allow capture to advance Root"
    );
    for object in &pending.objects {
        backend
            .get(&object_store::path::Path::from(object.key.clone()))
            .await
            .unwrap();
    }

    let empty = id("synthetic_recovery", "completed_ticket");
    m.create_index(&empty, &schema()).await.unwrap();
    m.retire_resource(&empty).await.unwrap();
    let empty_revision = m.retired_lifecycle_view(&empty).await.unwrap().revision;
    let empty_ticket = uuid::Uuid::new_v4().to_string();
    let completed = m
        .retire_closed_wal(&empty, &empty_ticket, empty_revision)
        .await
        .unwrap();
    assert!(completed.completed);
    assert!(completed.objects.is_empty());
    m.capture_recovery_hold(&empty, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    m.complete_retirement_ticket(&empty, &empty_ticket)
        .await
        .unwrap();
}

#[tokio::test]
async fn hold_capacity_and_invalid_identity_are_atomic() {
    for adapter in ["memory", "slots"] {
        let m: Arc<dyn Metadata> = match adapter {
            "memory" => Arc::new(MemoryMetadata::new()),
            "slots" => Arc::new(
                ObjectMetadata::new(
                    Arc::new(object_store::memory::InMemory::new()),
                    "native_recovery_capacity",
                    None,
                )
                .unwrap(),
            ),
            _ => unreachable!(),
        };
        let i = id("synthetic_recovery", adapter);
        m.create_index(&i, &schema()).await.unwrap();
        let before = m.lifecycle_view(&i).await.unwrap().revision;
        for point in ["", "not_uuid", "AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"] {
            assert!(
                matches!(
                    m.capture_recovery_hold(&i, point).await,
                    Err(Error::Invalid(_))
                ),
                "{adapter}: case {point}"
            );
            assert_eq!(m.lifecycle_view(&i).await.unwrap().revision, before);
        }
        let mut points = Vec::new();
        for _ in 0..64 {
            let p = uuid::Uuid::new_v4().to_string();
            m.capture_recovery_hold(&i, &p).await.unwrap();
            points.push(p);
        }
        let full = m.lifecycle_view(&i).await.unwrap().revision;
        assert!(matches!(
            m.capture_recovery_hold(&i, &uuid::Uuid::new_v4().to_string())
                .await,
            Err(Error::Capacity(_))
        ));
        assert_eq!(m.lifecycle_view(&i).await.unwrap().revision, full);
        m.capture_recovery_hold(&i, &points[0]).await.unwrap();
        m.release_recovery_hold(&i, &points[0]).await.unwrap();
        m.capture_recovery_hold(&i, &uuid::Uuid::new_v4().to_string())
            .await
            .unwrap();
        assert!(matches!(
            m.ensure_deletion_allowed(&i).await,
            Err(Error::RecoveryProtected)
        ));
    }
}
#[tokio::test]
async fn memory_encryption_enrollment_is_tenant_scoped_and_fresh_only() {
    let encrypted = MemoryMetadata::new().with_encryption_required(true);
    let i = id("synthetic_cipher", "one");
    encrypted.create_index(&i, &schema()).await.unwrap();
    encrypted.snapshot(&i).await.unwrap();
    let pin = encrypted
        .acquire_pin(
            &i,
            &uuid::Uuid::new_v4().to_string(),
            PinKind::Reader,
            std::time::Duration::from_secs(30),
        )
        .await
        .unwrap();
    let claim = encrypted.enqueue_job(&i, "job").await.unwrap();
    let job = encrypted
        .claim_job(
            &i,
            &claim.job_id,
            "worker",
            std::time::Duration::from_secs(30),
        )
        .await
        .unwrap();
    // Each double owns its state; consuming builder change models operator profile drift.
    let plain = encrypted.with_encryption_required(false);
    assert!(matches!(plain.snapshot(&i).await, Err(Error::Invalid(_))));
    assert!(matches!(
        plain.validate_pin(&pin.token).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        plain
            .renew_pin(&pin.token, std::time::Duration::from_secs(30))
            .await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        plain.release_pin(&pin.token).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        plain.fail_job(&job.token, JobFailure::Dependency).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        plain
            .create_index(&id("synthetic_cipher", "two"), &schema())
            .await,
        Err(Error::Invalid(_))
    ));
    let legacy = MemoryMetadata::new();
    let old = id("synthetic_legacy", "one");
    legacy.create_index(&old, &schema()).await.unwrap();
    let changed = legacy.with_encryption_required(true);
    assert!(matches!(
        changed
            .create_index(&id("synthetic_legacy", "two"), &schema())
            .await,
        Err(Error::Invalid(_))
    ));
}
