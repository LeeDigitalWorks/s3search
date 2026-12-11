//! Physical cleanup against independent wall clocks and a lost pin-free reader.
use super::*;
use object_store::ObjectStoreExt;
use s3v_commit::Clock;
use tokio::time::Instant;

struct WorkerClock {
    origin: Instant,
    initial_ms: u64,
}

impl Clock for WorkerClock {
    fn now_ms(&self) -> s3v_commit::Result<u64> {
        Ok(self.initial_ms + self.origin.elapsed().as_millis() as u64)
    }
}

#[tokio::test(start_paused = true)]
async fn reader_loss_with_fast_and_slow_cleaners_preserves_acknowledged_data() {
    for offset_ms in [-30_000i64, 30_000] {
        reader_loss_during_cleanup(offset_ms).await;
    }
}

async fn reader_loss_during_cleanup(offset_ms: i64) {
    const NAMESPACE: &str = "reader_loss_skew";
    const GET: &str = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near"],"returnData":true}"#;
    let backend = Arc::new(object_coordinator::TestStore::new());
    let origin = Instant::now();
    let clock = |offset| {
        Arc::new(WorkerClock {
            origin,
            initial_ms: 1_000_000u64.checked_add_signed(offset).unwrap(),
        })
    };
    let open = |clock| {
        Arc::new(
            ObjectMetadata::new(backend.clone(), NAMESPACE, None)
                .unwrap()
                .with_clock(clock),
        )
    };
    let durable = open(clock(0));
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let app = |engine: Arc<Engine>| {
        let catalog =
            Arc::new(ObjectCatalog::new(backend.clone(), NAMESPACE, None, open(clock(0))).unwrap());
        let (api, verifier) = fixture_with_engine(catalog, engine);
        s3search::http::router(api, verifier)
    };
    let reader = || {
        app(Arc::new(Engine::new(
            open(clock(0)),
            Arc::new(ObjectStoreBlob::new(backend.clone())),
        )))
    };
    let writer =
        Arc::new(Engine::new(durable.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let writer_app = app(writer.clone());
    create_index(&writer_app).await;
    let ack = writer_app.oneshot(signed("/PutVectors", r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"near","data":{"float32":[1,0]}}]}"#)).await.unwrap();
    assert_eq!(ack.status(), 200);
    let request_id = ack.headers()["x-amzn-requestid"]
        .to_str()
        .unwrap()
        .to_owned();
    let catalog = ObjectCatalog::new(backend.clone(), NAMESPACE, None, durable.clone()).unwrap();
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let old = durable.snapshot(&id).await.unwrap().wal[0].object.clone();

    let puts = backend.stats().put_calls;
    let wal_read = backend.hold_get_at(old.key.clone().into(), 0);
    let lost = tokio::spawn(reader().oneshot(signed("/GetVectors", GET)));
    tokio::time::timeout(Duration::from_secs(2), wal_read.entered.notified())
        .await
        .unwrap();
    assert!(durable.lifecycle_view(&id).await.unwrap().pins.is_empty());
    assert_eq!(backend.stats().put_calls, puts);

    let principal = Principal::local(id.tenant.clone()).unwrap();
    let fence = writer
        .claim_writer(&principal, &id, "maintenance")
        .await
        .unwrap();
    writer.checkpoint(&principal, &id, &fence, 0).await.unwrap();
    let ticket = writer
        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(ticket.objects.contains(&old));
    let deadline = durable
        .retirement_grace(&id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(deadline >= 1_000_000 + s3v_proto::RECLAIM_GRACE_MS);
    let cleaner_clock = clock(offset_ms);
    let cleaner_control = open(cleaner_clock.clone());
    assert_eq!(
        cleaner_control
            .retirement_grace(&id, &ticket.ticket_id)
            .await
            .unwrap(),
        deadline
    );
    let cleaner = Engine::new(cleaner_control, blobs.clone());
    let deletes = backend.stats().delete_calls;
    let physical = backend.hold_next_delete();
    let cleaning = cleaner.delete_retired(&principal, &id, &ticket.ticket_id);
    tokio::pin!(cleaning);
    assert!(
        tokio::time::timeout(Duration::from_millis(5), &mut cleaning)
            .await
            .is_err()
    );

    // Drop the in-flight handler and its API state without completing the read.
    lost.abort();
    assert!(lost.await.unwrap_err().is_cancelled());
    wal_read.release();
    let restart = reader();
    let puts = backend.stats().put_calls;
    let expected = json!([{"key":"near","data":{"float32":[1.0,0.0]}}]);
    assert_eq!(
        request(&restart, "/GetVectors", GET).await["vectors"],
        expected
    );
    assert_eq!(backend.stats().put_calls, puts);

    let remaining = deadline
        .checked_sub(cleaner_clock.now_ms().unwrap())
        .unwrap();
    tokio::time::advance(Duration::from_millis(remaining - 1)).await;
    assert!(futures::poll!(&mut cleaning).is_pending());
    assert_eq!(cleaner_clock.now_ms().unwrap(), deadline - 1);
    assert_eq!(backend.stats().delete_calls, deletes);
    blobs.get(&old).await.unwrap();
    tokio::time::advance(Duration::from_millis(1)).await;
    tokio::select! {
        _ = physical.entered.notified() => {},
        result = &mut cleaning => panic!("cleanup bypassed provider delete gate: {result:?}"),
        _ = tokio::time::sleep(Duration::from_secs(2)) => panic!("cleanup did not reach DELETE"),
    }
    assert_eq!(cleaner_clock.now_ms().unwrap(), deadline);
    assert_eq!(result_ids(&query(&restart).await), ["near"]);
    physical.release();
    assert!(cleaning.await.unwrap().completed);
    assert!(matches!(
        backend.head(&old.key.into()).await,
        Err(object_store::Error::NotFound { .. })
    ));
    assert_eq!(
        request(&reader(), "/GetVectors", GET).await["vectors"],
        expected
    );
    assert!(durable.lifecycle_view(&id).await.unwrap().pins.is_empty());
    let fresh = s3v_commit::ObjectMetadata::new(backend, NAMESPACE, None).unwrap();
    let receipt = fresh
        .lookup_request_receipt(&id, &request_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!((receipt.first_sequence, receipt.last_sequence), (1, 1));
}
