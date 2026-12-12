use crate::coordinator_support::*;
use s3search::{
    catalog::{Catalog, CatalogError},
    metadata::Metadata,
};

#[tokio::test]
async fn catalog_resume_uses_a_real_slot_root() {
    let fixture = Fixture::new("catalog_resume").await;
    let metadata = fixture.slots();
    let catalog = fixture.catalog(metadata.clone());
    catalog
        .create_bucket(&fixture.id.tenant, "bucket")
        .await
        .expect("create catalog bucket");

    // Allow reservation and slot Root creation, then fail catalog activation.
    fixture.store.fail_path_put_after("/catalog/", 1, false);
    let interrupted = catalog
        .create_index(&fixture.id.tenant, "bucket", "index", &schema())
        .await;
    assert!(
        matches!(interrupted, Err(CatalogError::UnknownOutcome)),
        "activation failure should remain resumable: {interrupted:?}"
    );
    assert!(matches!(
        catalog
            .get_index(&fixture.id.tenant, "bucket", "index")
            .await,
        Err(CatalogError::NotFound)
    ));

    let reopened_metadata = fixture.slots();
    let reopened_catalog = fixture.catalog(reopened_metadata.clone());
    assert_eq!(
        reopened_catalog
            .resume_initializations(&fixture.id.tenant, 10)
            .await
            .expect("resume the durable initialization"),
        1
    );
    let record = reopened_catalog
        .get_index(&fixture.id.tenant, "bucket", "index")
        .await
        .expect("resumed index must become visible");
    assert_eq!(record.schema, schema());
    assert_eq!(
        reopened_metadata
            .schema(&record.id)
            .await
            .expect("read the persisted slot Root"),
        schema()
    );
    assert!(reopened_metadata.supports_lifecycle());
    assert!(reopened_metadata.supports_recovery());
    assert_eq!(
        reopened_catalog
            .resume_initializations(&fixture.id.tenant, 10)
            .await
            .expect("active initialization should need no resume"),
        0
    );
}

#[tokio::test]
async fn slot_claim_reconciles_lost_put_responses_and_reopens_with_a_new_fence() {
    for (name, successful_puts) in [("origin", 0), ("control", 1), ("fence", 2)] {
        let fixture = Fixture::new(name).await;
        fixture.store.reset_stats();
        fixture
            .store
            .lose_put_response_after(successful_puts, false);
        let open = || {
            s3v_commit::SlotClaims::new(fixture.store.clone(), &fixture.namespace, None).unwrap()
        };
        let first = open()
            .claim(&fixture.id, &schema(), "writer")
            .await
            .unwrap();
        assert_eq!(first.writer.epoch, 1, "{name}");
        assert_eq!(first.next_slot, 2, "{name}");
        assert_eq!(first.frontier.next_sequence, 1, "{name}");
        assert_eq!(fixture.store.stats().applied_faults, 1, "{name}");
        assert_eq!(fixture.store.stats().accepted, 3, "{name}");
        let second = open()
            .claim(&fixture.id, &schema(), "writer")
            .await
            .unwrap();
        assert_eq!(second.writer.epoch, 2, "{name}");
        assert_ne!(second.writer.attempt_id, first.writer.attempt_id, "{name}");
        assert_eq!(second.next_slot, 3, "{name}");
        assert_eq!(second.base, first.base, "{name}");
        assert_eq!(second.frontier, first.frontier, "{name}");
        assert_eq!(fixture.store.stats().overwrites, 0, "{name}");
        assert_eq!(fixture.store.stats().updates_without_etag, 0, "{name}");
    }
}

#[tokio::test]
async fn concurrent_slot_claims_cannot_share_a_fence_or_epoch() {
    let fixture = Fixture::new("slot_contenders").await;
    let open =
        || s3v_commit::SlotClaims::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    let a = open();
    let b = open();
    let schema = schema();
    let context = s3v_format::layout::coordination_context(
        &fixture.namespace,
        &fixture.id,
        s3v_format::layout::CoordinationKind::SlotControl,
    )
    .unwrap();
    fixture
        .store
        .synchronize_control_reads(object_store::path::Path::from(context.object_key));
    let (a, b) = tokio::join!(
        a.claim(&fixture.id, &schema, "a"),
        b.claim(&fixture.id, &schema, "b"),
    );
    let latest = match (a, b) {
        (Ok(a), Ok(b)) => {
            assert_ne!(a.writer.epoch, b.writer.epoch);
            assert_ne!(a.fence.key, b.fence.key);
            if a.writer.epoch > b.writer.epoch {
                a
            } else {
                b
            }
        }
        (Ok(winner), Err(s3v_commit::CommitError::Fenced))
        | (Err(s3v_commit::CommitError::Fenced), Ok(winner)) => winner,
        pair => panic!("unexpected claim outcomes: {pair:?}"),
    };
    assert_eq!(latest.writer.epoch, 2);
    assert!(fixture.store.stats().conditional_rejections > 0);
    let reopened = open().claim(&fixture.id, &schema, "c").await.unwrap();
    assert_eq!(reopened.writer.epoch, 3);
    assert_eq!(reopened.next_slot, latest.next_slot + 1);
    assert_eq!(reopened.base, latest.base);
}

#[tokio::test]
async fn slot_claim_rejects_legacy_heads_and_does_not_guess_missing_write_outcomes() {
    let fixture = Fixture::new("legacy_head").await;
    use s3v_objstore::ConditionalState;

    let state = ConditionalState::new::<s3search::crypto::EnvelopeCodec>(
        fixture.store.clone(),
        &fixture.namespace,
        None,
    )
    .unwrap();
    assert!(
        state
            .write(
                &fixture.id,
                "head",
                None,
                bytes::Bytes::from_static(b"old head payload")
            )
            .await
            .unwrap()
    );
    let claims =
        s3v_commit::SlotClaims::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    let before = fixture.store.stats().put_calls;
    assert!(matches!(
        claims.claim(&fixture.id, &schema(), "writer").await,
        Err(s3v_commit::CommitError::AlreadyExists)
    ));
    assert_eq!(fixture.store.stats().put_calls, before);

    let fixture = Fixture::new("unobserved_fence").await;
    fixture.store.reset_stats();
    fixture.store.lose_put_response_after(2, true);
    let open =
        || s3v_commit::SlotClaims::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    assert!(matches!(
        open().claim(&fixture.id, &schema(), "writer").await,
        Err(s3v_commit::CommitError::UnknownOutcome)
    ));
    assert_eq!(fixture.store.stats().applied_faults, 1);
    assert_eq!(fixture.store.stats().accepted, 3);
    let recovered = open()
        .claim(&fixture.id, &schema(), "writer")
        .await
        .unwrap();
    assert_eq!(recovered.writer.epoch, 2);
    assert_eq!(recovered.next_slot, 3);
}

#[tokio::test]
async fn slot_takeover_keeps_selected_sealed_membership_and_rejects_missing_base() {
    use s3v_format::{control, slot};
    use s3v_objstore::{BlobStore, ConditionalState, ObjectStoreBlob};
    use s3v_proto::{CutBase, CutBody, CutMember, SEALED_CUT_VERSION, SealedCut, SlotCutIdentity};

    let fixture = Fixture::new("sealed_takeover").await;
    let id = &fixture.id;
    let schema = schema();
    let open =
        || s3v_commit::SlotClaims::new(fixture.store.clone(), &fixture.namespace, None).unwrap();
    let original = open().claim(id, &schema, "writer").await.unwrap();
    let blobs = ObjectStoreBlob::new(fixture.store.clone()).with_conditional_blobs();
    let body = blobs.get(&original.fence).await.unwrap();
    let s3v_proto::SlotRecord::Fence(fence) =
        slot::decode_slot(&body, id, &schema, &original.fence.key).unwrap()
    else {
        panic!("expected a fence");
    };
    let cut = SealedCut {
        cut_version: SEALED_CUT_VERSION,
        index: id.clone(),
        schema_version: schema.version,
        cut_id: uuid::Uuid::new_v4().to_string(),
        compaction_generation: 0,
        body: CutBody::Sealed {
            publisher: original.writer.clone(),
            base: Box::new(CutBase {
                identity: original.base,
                frontier: original.frontier,
            }),
            members: vec![CutMember::Fence {
                object: original.fence,
                fence,
            }],
            next_sequence: 1,
        },
    };
    let key = control::cut_object_key(&cut, id, &schema).unwrap();
    let body = control::encode_cut(&cut, id, &schema).unwrap();
    let reference = blobs.put(&key, body).await.unwrap();
    let state = ConditionalState::new::<s3search::crypto::EnvelopeCodec>(
        fixture.store.clone(),
        &fixture.namespace,
        None,
    )
    .unwrap();
    let prior = state.read(id, "slot-control").await.unwrap().unwrap();
    let mut selected: s3v_proto::SlotControl = serde_json::from_slice(&prior.bytes).unwrap();
    selected.revision += 1;
    selected.sealed_cut = SlotCutIdentity {
        cut_id: cut.cut_id.clone(),
        terminal_slot: 1,
        compaction_generation: 0,
        object: reference.clone(),
    };
    assert!(
        state
            .write(
                id,
                "slot-control",
                Some(&prior),
                control::encode_control(&selected, id, &schema).unwrap(),
            )
            .await
            .unwrap()
    );

    let takeover = open().claim(id, &schema, "next").await.unwrap();
    assert_eq!(takeover.writer.epoch, 2);
    assert_eq!(takeover.next_slot, 3);
    assert_eq!(takeover.base, selected.sealed_cut);
    assert_eq!(takeover.frontier.last_sealed_slot, 1);
    assert_eq!(takeover.frontier.nearest_fence_epoch, 1);

    blobs.delete(id, &reference).await.unwrap();
    let puts = fixture.store.stats().put_calls;
    assert!(matches!(
        open().claim(id, &schema, "later").await,
        Err(s3v_commit::CommitError::Object(
            s3v_objstore::Error::Corrupt(_)
        ))
    ));
    assert_eq!(fixture.store.stats().put_calls, puts);
}
