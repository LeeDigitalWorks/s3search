use crate::support::object_coordinator::{Fixture, schema};

use s3search::{
    checkpoint::save_checkpoint,
    engine::{Engine, Principal},
    metadata::{Metadata, PublishManifestRequest},
    model::{Document, FORMAT_VERSION, IndexSchema, ManifestRef, Mutation, VersionedDocument},
    storage::ObjectStoreBlob,
    text::TextIndex,
};
use s3v_format::layout::{CoordinationKind, coordination_context};
use s3v_objstore::provider_timing::{
    ProviderCall, ProviderTiming, PublicationEvent, publication_scope,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

fn document(n: u32) -> Document {
    Document {
        key: format!("k{n}"),
        vector: vec![n as f32; 128],
        metadata: Default::default(),
        text: None,
    }
}

fn observe_publication(event: PublicationEvent) {
    let provider = |call| {
        let (calls, elapsed_us) = event.timing.totals(call);
        json!({"calls":calls, "elapsed_us":elapsed_us})
    };
    eprintln!(
        "{}",
        json!({
            "api_version":1, "event":"publication_provider_timing",
            "publication_id":event.id.as_ref(), "publication_scope_id":event.scope_id,
            "elapsed_us":event.elapsed.as_micros(), "status":event.status,
            "outcome":if event.status.is_some() {"responded"} else {"cancelled"},
            "stages":event.stages, "stage_records_dropped":event.dropped_stages,
            "provider": {
                "conditional_read":provider(ProviderCall::ConditionalRead),
                "conditional_write":provider(ProviderCall::ConditionalWrite),
                "immutable_read":provider(ProviderCall::ImmutableRead),
                "immutable_write":provider(ProviderCall::ImmutableWrite)
            }
        })
    );
}

async fn run_case(pair: usize, collision: bool) {
    let fixture = Fixture::new("writer_checkpoint_collision").await;
    let id = &fixture.id;
    let schema = IndexSchema {
        dimension: 128,
        ..schema()
    };
    let writer = fixture.slots();
    let maint = fixture.slots();
    writer.create_index(id, &schema).await.unwrap();
    let owner = writer.claim_writer(id, "writer").await.unwrap();
    let batch = |req: &str, range: std::ops::Range<u32>| {
        s3v_ingest::prepare_batch(
            id,
            &schema,
            req,
            range
                .map(|n| Mutation::Upsert {
                    document: document(n),
                })
                .collect(),
        )
        .unwrap()
        .into_parts()
    };
    let (seed, _, digest) = batch("seed", 0..1);
    let seed_ack = writer
        .commit_slot(id, &owner, &seed, &digest, &[])
        .await
        .unwrap()
        .unwrap();
    let records = BTreeMap::from([(
        "k0".to_owned(),
        VersionedDocument {
            sequence: seed_ack.last_sequence,
            document: document(0),
        },
    )]);
    let blobs = Arc::new(ObjectStoreBlob::new(fixture.store.clone()));
    let archive = TextIndex::build(&schema, &records)
        .unwrap()
        .archive()
        .unwrap();
    let manifest = ManifestRef {
        format_version: FORMAT_VERSION,
        generation: 1,
        indexed_through: 1,
        object: save_checkpoint(blobs.as_ref(), id, &schema, 1, &records, &archive)
            .await
            .unwrap(),
    };
    let publish = || {
        maint.publish_manifest(PublishManifestRequest {
            id,
            writer: &owner,
            expected_generation: 0,
            manifest: &manifest,
        })
    };
    let key = coordination_context(&fixture.namespace, id, CoordinationKind::SlotControl)
        .unwrap()
        .object_key;
    let held = fixture.store.hold_next_update(key.into());
    let request_id = format!("foreground-{pair}-{}", u8::from(collision));
    let (put, _, digest) = batch(&request_id, 1..5);
    let mutation_count = put.mutations.len();
    let io = Arc::new(ProviderTiming::default());
    // The slot primitive does not allocate full-publication metadata itself.
    // This explicit diagnostic scope provides correlation, not an HTTP acknowledgement.
    let capture = std::env::var("S3SEARCH_ROOT_CAS_TRACE").as_deref() == Ok("1");
    let mut writing = Box::pin(publication_scope(
        capture,
        &request_id,
        Some(observe_publication),
        io.scope(writer.commit_slot(id, &owner, &put, &digest, &[])),
    ));
    fixture.store.reset_stats();
    let start = Instant::now();
    tokio::select! {
        _=held.entered.notified()=>{},
        result=&mut writing=>panic!("append bypassed slot-control hold: {result:?}"),
    }
    let before = fixture.store.stats();
    let hold_start = Instant::now();
    if collision {
        assert_eq!(publish().await.unwrap(), manifest);
    }
    let after = fixture.store.stats();
    assert_eq!(after.conditional_rejections, before.conditional_rejections);
    let hold_us = hold_start.elapsed().as_micros();
    let resumed = Instant::now();
    held.release();
    let ack = writing.await.unwrap().unwrap();
    let first_sequence = ack.first_sequence;
    let last_sequence = ack.last_sequence;
    let elapsed = start.elapsed().as_micros();
    let resume_us = resumed.elapsed().as_micros();
    let end = fixture.store.stats();
    let conflicts = end.conditional_rejections - after.conditional_rejections;
    assert_eq!(conflicts, usize::from(collision));
    assert_eq!((ack.first_sequence, ack.last_sequence), (2, 5));
    let reopened = fixture.slots();
    let reader = Engine::new(reopened.clone(), blobs);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let verify = || async {
        let view = reader.read(&principal, id).await.unwrap();
        assert_eq!((view.cursor, view.records.len()), (5, 5));
        for n in 0..5 {
            let d = document(n);
            assert_eq!(view.records[&d.key].document, d);
            assert_eq!(view.records[&d.key].sequence, u64::from(n) + 1);
        }
    };
    verify().await;
    if !collision {
        assert_eq!(publish().await.unwrap(), manifest);
    }
    verify().await;
    assert_eq!(
        reopened.snapshot(id).await.unwrap().manifest,
        Some(manifest)
    );
    assert_eq!(
        reopened
            .lookup_request(id, &request_id, &digest)
            .await
            .unwrap(),
        Some(ack)
    );
    let calls = |call| io.totals(call).0;
    eprintln!(
        "{}",
        json!({
            "event":"writer_checkpoint_collision", "pair":pair, "collision":collision, "cas_conflicts":conflicts,
            "writer_elapsed_us":elapsed,"controller_hold_us":hold_us,"writer_after_release_us":resume_us,
            "gets":end.get_calls-(after.get_calls-before.get_calls),"puts":end.put_calls-(after.put_calls-before.put_calls),
            "conditional_read":calls(ProviderCall::ConditionalRead),"conditional_write":calls(ProviderCall::ConditionalWrite),
            "immutable_read":calls(ProviderCall::ImmutableRead),"immutable_write":calls(ProviderCall::ImmutableWrite)
        })
    );
    if capture {
        println!(
            "{}",
            json!({
                "event":"native_publication_members",
                "member_evidence":[{
                    "request_id": request_id,
                    "source": "native_commit_return",
                    "http_status": null,
                    "mutation_count": mutation_count,
                    "receipt": {"first_sequence":first_sequence, "last_sequence":last_sequence},
                }]
            })
        );
    }
}

#[tokio::test]
async fn checkpoint_wins_before_writer_selection_in_alternating_pairs() {
    tokio::time::timeout(Duration::from_secs(30), async {
        for pair in 0..5 {
            for collision in [pair % 2 == 1, pair % 2 == 0] {
                run_case(pair, collision).await;
            }
        }
    })
    .await
    .expect("matched cases exceeded 30 seconds");
}

#[tokio::test]
#[ignore = "opt-in Root publication-cost capture on SFO2"]
async fn root_publication_cost_trace() {
    for pair in 0..5 {
        for collision in [pair % 2 == 1, pair % 2 == 0] {
            run_case(pair, collision).await;
        }
    }
}
