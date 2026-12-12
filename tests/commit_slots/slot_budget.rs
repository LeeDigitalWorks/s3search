use crate::support::object_coordinator::{Fixture, schema};
use s3search::{
    Error,
    metadata::Metadata,
    model::{Document, IndexId, Mutation, WalBatch, WriterToken},
};
use s3v_objstore::ConditionalState;
use std::{sync::Arc, time::Duration};

fn make_batch(id: &IndexId, request_id: &str) -> (WalBatch, String) {
    let (batch, _, digest) = s3v_ingest::prepare_batch(
        id,
        &schema(),
        request_id,
        vec![Mutation::Upsert {
            document: Document {
                key: "at-limit".into(),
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

#[tokio::test]
async fn claim_budget_and_selected_receipt_survive_the_real_incarnation_boundary() {
    let fixture = Fixture::new("claim_budget_boundary").await;
    fixture
        .slots()
        .create_index(&fixture.id, &schema())
        .await
        .unwrap();
    let mut incumbent: Option<(Arc<s3search::metadata::object::ObjectMetadata>, WriterToken)> =
        None;

    // Do not assign state.claims or invoke low-level admission here. Every
    // activation must have a qualifying fence and a Root selected by control.
    tokio::time::timeout(Duration::from_secs(60), async {
        for ordinal in 0..1024u64 {
            let runtime = fixture.slots();
            let writer = runtime
                .claim_writer(&fixture.id, "repeated-public-owner")
                .await
                .unwrap();
            assert_eq!(writer.epoch, ordinal + 2);
            incumbent = Some((runtime, writer));
        }
    })
    .await
    .expect("the real claim-boundary sequence must remain bounded");
    let (incumbent, writer) = incumbent.expect("at least one real writer claim");
    let conditional = ConditionalState::new(
        fixture.store.clone(),
        &fixture.namespace,
        None::<Arc<s3search::crypto::EnvelopeCodec>>,
    )
    .unwrap();
    let before = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap()
        .bytes;

    // Capacity is checked against the current Root before writing a new
    // private allocation or probing a physical fence. Existing private tenure
    // is not revoked by the per-incarnation limit on additional writers.
    let next_slot = s3v_format::layout::slot_key(&fixture.id, 1026).unwrap();
    fixture.store.fail_next_get_at(&next_slot);
    assert!(matches!(
        fixture
            .slots()
            .claim_writer(&fixture.id, "one-claim-too-many")
            .await,
        Err(Error::Capacity(message)) if message == "writer claims"
    ));
    fixture.store.clear_read_faults();
    assert_eq!(
        conditional
            .read(&fixture.id, "slot-control")
            .await
            .unwrap()
            .unwrap()
            .bytes,
        before
    );

    // Apply the Root and lose its response before the final Committed record.
    // A fresh runtime must recover the exact selected Committing receipt, not
    // reserve another writer claim to finish it.
    let (batch, digest) = make_batch(&fixture.id, "last-claim-receipt");
    fixture.store.uncertain_path_put("/slot-control/");
    assert!(matches!(
        incumbent
            .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
            .await,
        Err(Error::UnknownOutcome)
    ));
    assert_eq!(fixture.store.stats().applied_faults, 1);
    // The failed conditional write performs and consumes its own
    // reconciliation-read fault. Selection must nevertheless contain the
    // applied Root; receipt recovery must not infer a fresh private attempt.
    let after_loss = conditional
        .read(&fixture.id, "slot-control")
        .await
        .unwrap()
        .unwrap()
        .bytes;
    let selected = incumbent.snapshot(&fixture.id).await.unwrap();
    assert_eq!(selected.cursor, 1);
    assert_eq!(selected.wal.len(), 1);
    let tail_slot = selected.slot_cut.unwrap().terminal_slot;
    assert_eq!(tail_slot, 1026);

    let recovered = fixture
        .slots()
        .commit_slot(&fixture.id, &writer, &batch, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(recovered.first_sequence, 1);
    assert_eq!(recovered.last_sequence, 1);
    assert_eq!(
        conditional
            .read(&fixture.id, "slot-control")
            .await
            .unwrap()
            .unwrap()
            .bytes,
        after_loss,
        "receipt recovery must not allocate or publish another writer"
    );
    let fresh = fixture.slots();
    assert_eq!(
        fresh
            .lookup_request(&fixture.id, "last-claim-receipt", &digest)
            .await
            .unwrap(),
        Some(recovered.clone())
    );
    assert!(matches!(
        fresh
            .claim_writer(&fixture.id, "still-at-the-limit")
            .await,
        Err(Error::Capacity(message)) if message == "writer claims"
    ));
}
