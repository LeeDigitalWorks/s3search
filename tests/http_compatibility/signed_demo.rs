use super::{ListingClock, fixture_with_engine, signed, signed_as};
use async_trait::async_trait;
use axum::{Router, body::to_bytes};
use bytes::Bytes;
use s3search::{
    Error, Result,
    api::{Api, ApiConfig},
    auth::{LocalCredential, SigV4Verifier},
    catalog::{Catalog, ObjectCatalog},
    engine::{Engine, Principal},
    metadata::{Metadata, object::ObjectMetadata},
    model::{Document, IndexId, Mutation, ObjectRef, Snapshot},
    storage::{BlobStore, ObjectStoreBlob},
};
use s3v_proto::RequestDecision;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tower::ServiceExt;

#[path = "../support/read_gate.rs"]
mod read_gate;
use read_gate::ReadGate;

#[path = "retention_skew.rs"]
mod retention_skew;

#[path = "pagination_cut.rs"]
mod pagination_cut;

#[allow(dead_code)]
#[path = "../support/object_coordinator.rs"]
pub(super) mod object_coordinator;

async fn request(app: &Router, path: &str, body: &str) -> Value {
    let response = app.clone().oneshot(signed(path, body)).await.unwrap();
    assert_eq!(response.status(), 200, "{path}");
    serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap()
}

pub(super) async fn create_index(app: &Router) {
    request(
        app,
        "/CreateVectorBucket",
        r#"{"vectorBucketName":"demo-bucket"}"#,
    )
    .await;
    request(
        app,
        "/CreateIndex",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","dataType":"float32","dimension":2,"distanceMetric":"euclidean"}"#,
    )
    .await;
}

pub(super) async fn put(app: &Router) {
    assert_eq!(
        request(
            app,
            "/PutVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"near","data":{"float32":[1,0]}},{"key":"far","data":{"float32":[3,4]}}]}"#,
        )
        .await,
        json!({})
    );
}

pub(super) async fn query(app: &Router) -> Value {
    request(
        app,
        "/QueryVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","topK":2,"queryVector":{"float32":[0,0]}}"#,
    )
    .await
}

#[tokio::test(start_paused = true)]
async fn bounded_reads_survive_retirement_and_reject_expired_point_reads() {
    let backend = Arc::new(object_coordinator::TestStore::new());
    let clock = Arc::new(ListingClock(AtomicU64::new(10_000)));
    let metadata = || {
        Arc::new(
            ObjectMetadata::new(backend.clone(), "bounded_reads", None)
                .unwrap()
                .with_clock(clock.clone()),
        )
    };
    let control = metadata();
    let catalog = Arc::new(
        ObjectCatalog::new(backend.clone(), "bounded_reads", None, control.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let reader = || {
        let (api, verifier) =
            fixture_with_engine(catalog.clone(), Engine::new(metadata(), blobs.clone()));
        s3search::http::router(api, verifier)
    };
    let writer =
        Arc::new(Engine::new(metadata(), blobs.clone()).with_vector_only_checkpoints(true));
    let (api, verifier) = fixture_with_engine(catalog.clone(), writer.clone());
    let writer_app = s3search::http::router(api, verifier);
    create_index(&writer_app).await;
    let empty_puts = backend.stats().put_calls;
    assert!(result_ids(&query(&reader()).await).is_empty());
    assert_eq!(backend.stats().put_calls, empty_puts);
    put(&writer_app).await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let old = control.snapshot(&id).await.unwrap().wal[0].object.clone();
    let get = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near"],"returnData":true}"#;
    let a = reader();
    let b = reader();
    let puts = backend.stats().put_calls;
    let hold = backend.hold_get_at(old.key.clone().into(), 0);
    let expires = tokio::spawn(a.clone().oneshot(signed("/GetVectors", get)));
    tokio::time::timeout(Duration::from_secs(2), hold.entered.notified())
        .await
        .unwrap();
    tokio::time::advance(Duration::from_secs(31)).await;
    assert_eq!(expires.await.unwrap().unwrap().status(), 408);
    hold.release();
    let hold = backend.hold_get_at(old.key.clone().into(), 0);
    let ongoing = tokio::spawn({
        let a = a.clone();
        async move { query(&a).await }
    });
    tokio::time::timeout(Duration::from_secs(2), hold.entered.notified())
        .await
        .unwrap();
    assert!(control.lifecycle_view(&id).await.unwrap().pins.is_empty());
    assert_eq!(backend.stats().put_calls, puts);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let fence = writer
        .claim_writer(&principal, &id, "replacement")
        .await
        .unwrap();
    writer
        .apply(
            &principal,
            &id,
            &fence,
            "remove-near",
            vec![Mutation::Delete { key: "near".into() }],
        )
        .await
        .unwrap();
    writer.checkpoint(&principal, &id, &fence, 0).await.unwrap();
    let ticket = writer
        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(ticket.objects.contains(&old));
    let deadline = control
        .retirement_grace(&id, &ticket.ticket_id)
        .await
        .unwrap();
    assert!(deadline >= 10_000 + s3v_proto::RECLAIM_GRACE_MS);
    // A replacement cleaner whose wall clock leads by the supported 30 seconds
    // must still wait for the persisted grace while the old reader is running.
    clock.0.fetch_add(30_000, Ordering::SeqCst);
    // An interrupted cleaner leaves the ticket and the reader's WAL intact.
    assert!(
        tokio::time::timeout(
            Duration::from_millis(5),
            writer.delete_retired(&principal, &id, &ticket.ticket_id)
        )
        .await
        .is_err()
    );
    let puts = backend.stats().put_calls;
    for app in [&a, &b] {
        assert_eq!(result_ids(&query(app).await), ["far"]);
        assert_eq!(request(app, "/GetVectors", get).await["vectors"], json!([]));
    }
    hold.release();
    assert_eq!(result_ids(&ongoing.await.unwrap()), ["near", "far"]);
    assert!(
        metadata()
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pins
            .is_empty()
    );
    assert_eq!(backend.stats().put_calls, puts);
    let reopened = metadata();
    assert_eq!(
        reopened
            .retirement_grace(&id, &ticket.ticket_id)
            .await
            .unwrap(),
        deadline
    );
    clock.0.store(deadline, std::sync::atomic::Ordering::SeqCst);
    let cleaner = Engine::new(reopened, blobs.clone());
    assert!(
        cleaner
            .delete_retired(&principal, &id, &ticket.ticket_id)
            .await
            .unwrap()
            .completed
    );
    assert!(blobs.get(&old).await.is_err());
    assert_eq!(result_ids(&query(&b).await), ["far"]);
}

#[tokio::test(start_paused = true)]
async fn bounded_reads_survive_retirement_and_independent_restore() {
    let backend = Arc::new(object_coordinator::TestStore::new());
    let clock = Arc::new(ListingClock(AtomicU64::new(10_000)));
    let open = || {
        Arc::new(
            ObjectMetadata::new(backend.clone(), "retention_restore", None)
                .unwrap()
                .with_clock(clock.clone()),
        )
    };
    let original = open();
    let catalog = Arc::new(
        ObjectCatalog::new(backend.clone(), "retention_restore", None, original.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let app = |meta| {
        let (api, verifier) =
            fixture_with_engine(catalog.clone(), Engine::new(meta, blobs.clone()));
        s3search::http::router(api, verifier)
    };
    let old_app = app(original.clone());
    create_index(&old_app).await;
    put(&old_app).await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let original_engine =
        Engine::new(original.clone(), blobs.clone()).with_vector_only_checkpoints(true);
    let owner = original_engine
        .claim_writer(&principal, &id, "original")
        .await
        .unwrap();
    original_engine
        .checkpoint(&principal, &id, &owner, 0)
        .await
        .unwrap();
    let ticket = original_engine
        .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
        .await
        .unwrap();
    assert!(!ticket.completed && !ticket.objects.is_empty());

    let metadata = open();
    let successor = Engine::new(metadata.clone(), blobs.clone());
    let fence = successor
        .claim_writer(&principal, &id, "successor")
        .await
        .unwrap();
    let publish = async |request: &str| {
        successor
            .apply(
                &principal,
                &id,
                &fence,
                request,
                vec![Mutation::Delete {
                    key: "absent".into(),
                }],
            )
            .await
            .unwrap();
    };
    publish("during-ticket").await;
    assert_eq!(result_ids(&query(&app(open())).await), ["near", "far"]);
    let deadline = metadata
        .retirement_grace(&id, &ticket.ticket_id)
        .await
        .unwrap();
    clock.0.store(deadline, Ordering::SeqCst);
    assert!(
        original_engine
            .delete_retired(&principal, &id, &ticket.ticket_id)
            .await
            .unwrap()
            .completed
    );
    let hold = uuid::Uuid::new_v4().to_string();
    metadata.capture_recovery_hold(&id, &hold).await.unwrap();
    publish("during-hold").await;
    assert_eq!(result_ids(&query(&app(open())).await), ["near", "far"]);
    metadata.release_recovery_hold(&id, &hold).await.unwrap();
    publish("after-release").await;
    let reopened = open();
    let puts = backend.stats().put_calls;
    assert_eq!(result_ids(&query(&app(reopened)).await), ["near", "far"]);
    assert_eq!(backend.stats().put_calls, puts);

    // Restore a quiesced, held copy into an independent object store. Reopen
    // catalog, metadata and blobs from that copy with no source-side caches.
    use futures::TryStreamExt;
    use object_store::{ObjectStore, ObjectStoreExt};
    let hold = uuid::Uuid::new_v4().to_string();
    let capture = metadata.capture_recovery_hold(&id, &hold).await.unwrap();
    let copy = Arc::new(object_store::memory::InMemory::new());
    let mut objects = backend.list(None);
    while let Some(object) = objects.try_next().await.unwrap() {
        let bytes = backend
            .get(&object.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        copy.put(&object.location, bytes.into()).await.unwrap();
    }
    metadata.release_recovery_hold(&id, &hold).await.unwrap();
    let restored = Arc::new(ObjectMetadata::new(copy.clone(), "retention_restore", None).unwrap());
    let restored_capture = restored.read_recovery_capture(&id, &hold).await.unwrap();
    assert_eq!(
        serde_json::to_value(restored_capture).unwrap(),
        serde_json::to_value(capture).unwrap()
    );
    let restored_catalog = Arc::new(
        ObjectCatalog::new(copy.clone(), "retention_restore", None, restored.clone()).unwrap(),
    );
    let (api, verifier) = fixture_with_engine(
        restored_catalog,
        Engine::new(restored.clone(), Arc::new(ObjectStoreBlob::new(copy))),
    );
    assert_eq!(
        result_ids(&query(&s3search::http::router(api, verifier)).await),
        ["near", "far"]
    );
    restored.release_recovery_hold(&id, &hold).await.unwrap();
}

#[tokio::test]
async fn independent_copy_restores_catalog_receipts_and_writer_fencing() {
    fn service(
        catalog: Arc<ObjectCatalog>,
        metadata: Arc<ObjectMetadata>,
        backend: Arc<object_store::memory::InMemory>,
    ) -> Router {
        let verifier = Arc::new(
            SigV4Verifier::new(
                "us-west-2".into(),
                vec![
                    LocalCredential {
                        access_key: "SYNTHETICKEY".into(),
                        secret_key: "synthetic-secret-for-local-testing".into(),
                        tenant: "synthetic".into(),
                    },
                    LocalCredential {
                        access_key: "QUIETKEY".into(),
                        secret_key: "synthetic-secret-for-local-testing".into(),
                        tenant: "quiet".into(),
                    },
                ],
            )
            .unwrap(),
        );
        let api = Api::new(
            Arc::new(Engine::new(
                metadata,
                Arc::new(ObjectStoreBlob::new(backend)),
            )),
            catalog,
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
        .unwrap();
        s3search::http::router(Arc::new(api), verifier)
    }

    async fn call(app: &Router, key: &str, method: &str, body: Value) -> (String, Value) {
        let response = app
            .clone()
            .oneshot(signed_as(key, method, &body.to_string()))
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{method}");
        let request_id = response.headers()["x-amzn-requestid"]
            .to_str()
            .unwrap()
            .to_owned();
        let body = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
        (request_id, serde_json::from_slice(&body).unwrap())
    }

    let backend = Arc::new(object_store::memory::InMemory::new());
    let metadata =
        Arc::new(ObjectMetadata::new(backend.clone(), "independent_restore_smoke", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(
            backend.clone(),
            "independent_restore_smoke",
            None,
            metadata.clone(),
        )
        .unwrap(),
    );
    let source = service(catalog.clone(), metadata.clone(), backend.clone());
    create_index(&source).await;
    let hot_id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let hot_principal = Principal::local("synthetic".into()).unwrap();
    let quiet_principal = Principal::local("quiet".into()).unwrap();
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(backend.clone())),
    )
    .with_vector_only_checkpoints(true);
    let hot_owner = engine
        .claim_writer(&hot_principal, &hot_id, "api")
        .await
        .unwrap();
    let (request_id, _) = call(
        &source,
        "SYNTHETICKEY",
        "/PutVectors",
        json!({
            "vectorBucketName":"demo-bucket", "indexName":"demo-index",
            "vectors":[
                {"key":"near", "data":{"float32":[1.0, 0.0]}},
                {"key":"far", "data":{"float32":[3.0, 4.0]}}
            ]
        }),
    )
    .await;
    engine
        .checkpoint(&hot_principal, &hot_id, &hot_owner, 0)
        .await
        .unwrap();

    call(
        &source,
        "QUIETKEY",
        "/CreateVectorBucket",
        json!({"vectorBucketName":"demo-bucket"}),
    )
    .await;
    call(
        &source,
        "QUIETKEY",
        "/CreateIndex",
        json!({
            "vectorBucketName":"demo-bucket", "indexName":"demo-index",
            "dataType":"float32", "dimension":2, "distanceMetric":"euclidean"
        }),
    )
    .await;
    call(
        &source,
        "QUIETKEY",
        "/PutVectors",
        json!({
            "vectorBucketName":"demo-bucket", "indexName":"demo-index",
            "vectors":[{"key":"seed","data":{"float32":[9.0, 0.0]}}]
        }),
    )
    .await;
    let quiet_id = catalog
        .get_index("quiet", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    assert_ne!(hot_id.tenant, quiet_id.tenant);
    assert_ne!(hot_id.index, quiet_id.index);
    let quiet_owner = engine
        .claim_writer(&quiet_principal, &quiet_id, "api")
        .await
        .unwrap();

    let hot_point = uuid::Uuid::new_v4().to_string();
    let quiet_point = uuid::Uuid::new_v4().to_string();
    let hot_capture = metadata
        .capture_recovery_hold(&hot_id, &hot_point)
        .await
        .unwrap();
    let quiet_capture = metadata
        .capture_recovery_hold(&quiet_id, &quiet_point)
        .await
        .unwrap();
    use futures::TryStreamExt;
    use object_store::{ObjectStore as _, ObjectStoreExt as _};
    let copy = Arc::new(object_store::memory::InMemory::new());
    let mut objects = backend.list(None);
    while let Some(object) = objects.try_next().await.unwrap() {
        let bytes = backend
            .get(&object.location)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        copy.put(&object.location, bytes.into()).await.unwrap();
    }

    let restored =
        Arc::new(ObjectMetadata::new(copy.clone(), "independent_restore_smoke", None).unwrap());
    assert_eq!(restored.snapshot(&hot_id).await.unwrap().cursor, 2);
    assert_eq!(restored.snapshot(&quiet_id).await.unwrap().cursor, 1);
    let hot_digest = restored
        .snapshot(&hot_id)
        .await
        .unwrap()
        .wal
        .iter()
        .find(|wal| wal.request_id == request_id)
        .map(|wal| wal.digest.clone())
        .expect("restored WAL retains the signed request digest");
    assert_eq!(
        restored
            .lookup_request(&hot_id, &request_id, &hot_digest)
            .await
            .unwrap()
            .map(|receipt| (receipt.first_sequence, receipt.last_sequence)),
        Some((1, 2))
    );
    for (id, point, capture) in [
        (&hot_id, &hot_point, hot_capture),
        (&quiet_id, &quiet_point, quiet_capture),
    ] {
        let replayed = restored.read_recovery_capture(id, point).await.unwrap();
        assert_eq!(
            serde_json::to_value(replayed).unwrap(),
            serde_json::to_value(capture).unwrap()
        );
        restored.release_recovery_hold(id, point).await.unwrap();
    }
    let restored_catalog = Arc::new(
        ObjectCatalog::new(
            copy.clone(),
            "independent_restore_smoke",
            None,
            restored.clone(),
        )
        .unwrap(),
    );
    assert_eq!(
        restored_catalog
            .get_index("synthetic", "demo-bucket", "demo-index")
            .await
            .unwrap()
            .id,
        hot_id
    );
    assert_eq!(
        restored_catalog
            .get_index("quiet", "demo-bucket", "demo-index")
            .await
            .unwrap()
            .id,
        quiet_id
    );
    let restored_app = service(restored_catalog, restored.clone(), copy.clone());
    let restored_engine = Engine::new(restored, Arc::new(ObjectStoreBlob::new(copy)));
    let restored_owner = restored_engine
        .claim_writer(&hot_principal, &hot_id, "restored")
        .await
        .unwrap();
    assert!(restored_owner.epoch > hot_owner.epoch);
    let restored_quiet_owner = restored_engine
        .claim_writer(&quiet_principal, &quiet_id, "restored-quiet")
        .await
        .unwrap();
    assert!(restored_quiet_owner.epoch > quiet_owner.epoch);
    let acknowledged = restored_engine
        .apply(
            &hot_principal,
            &hot_id,
            &restored_owner,
            "restore-new-write",
            vec![Mutation::Upsert {
                document: Document {
                    key: "restored".into(),
                    vector: vec![1.5, 0.0],
                    metadata: Default::default(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    assert_eq!(
        (acknowledged.first_sequence, acknowledged.last_sequence),
        (3, 3)
    );
    assert!(matches!(
        restored_engine
            .apply(
                &hot_principal,
                &hot_id,
                &hot_owner,
                "old-writer-delete",
                vec![Mutation::Delete { key: "near".into() }],
            )
            .await,
        Err(Error::Fenced)
    ));
    assert!(matches!(
        restored_engine
            .apply(
                &quiet_principal,
                &quiet_id,
                &quiet_owner,
                "old-quiet-delete",
                vec![Mutation::Delete { key: "seed".into() }],
            )
            .await,
        Err(Error::Fenced)
    ));
    assert_eq!(
        restored_engine
            .read(&quiet_principal, &quiet_id)
            .await
            .unwrap()
            .cursor,
        1
    );
    let deleted = restored_engine
        .apply(
            &hot_principal,
            &hot_id,
            &restored_owner,
            "restore-committed-delete",
            vec![Mutation::Delete { key: "near".into() }],
        )
        .await
        .unwrap();
    assert_eq!((deleted.first_sequence, deleted.last_sequence), (4, 4));
    assert_eq!(
        restored_engine
            .read(&hot_principal, &hot_id)
            .await
            .unwrap()
            .cursor,
        4
    );

    for (key, expected) in [("restored", [1.5, 0.0]), ("far", [3.0, 4.0])] {
        let (_, response) = call(
            &restored_app,
            "SYNTHETICKEY",
            "/GetVectors",
            json!({
                "vectorBucketName":"demo-bucket", "indexName":"demo-index",
                "keys":[key], "returnData":true
            }),
        )
        .await;
        let vectors = response["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0]["key"], key);
        let coordinates: Vec<_> = vectors[0]["data"]["float32"]
            .as_array()
            .unwrap()
            .iter()
            .map(|number| number.as_f64().unwrap())
            .collect();
        assert_eq!(coordinates, expected);
    }
    assert_eq!(result_ids(&query(&restored_app).await), ["restored", "far"]);
    let (_, quiet) = call(
        &restored_app,
        "QUIETKEY",
        "/GetVectors",
        json!({
            "vectorBucketName":"demo-bucket", "indexName":"demo-index",
            "keys":["seed"], "returnData":true
        }),
    )
    .await;
    assert_eq!(
        quiet["vectors"][0]["data"]["float32"]
            .as_array()
            .unwrap()
            .iter()
            .map(|number| number.as_f64().unwrap())
            .collect::<Vec<_>>(),
        [9.0, 0.0]
    );
}

#[tokio::test(start_paused = true)]
async fn signed_point_reads_share_only_the_current_durable_cut_across_writer_handoff() {
    let backend = Arc::new(object_coordinator::TestStore::new());
    let namespace = "point_read_writer_handoff";
    let metadata = || Arc::new(ObjectMetadata::new(backend.clone(), namespace, None).unwrap());
    let reader_metadata = metadata();
    let catalog = Arc::new(
        ObjectCatalog::new(backend.clone(), namespace, None, reader_metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let reader = Arc::new(Engine::new(reader_metadata.clone(), blobs.clone()));
    let (api, verifier) = fixture_with_engine(catalog.clone(), reader);
    let reader_app = s3search::http::router(api, verifier);
    let incumbent = Engine::new(metadata(), blobs.clone());
    let (api, verifier) = fixture_with_engine(catalog.clone(), incumbent);
    let writer_app = s3search::http::router(api, verifier);
    create_index(&writer_app).await;
    put(&writer_app).await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    assert_eq!(result_ids(&query(&reader_app).await), ["near", "far"]);
    assert_eq!(reader_metadata.snapshot(&id).await.unwrap().cursor, 2);
    assert!(
        reader_metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pins
            .is_empty()
    );

    let get = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near","far"],"returnData":true}"#;
    let puts = backend.stats().put_calls;
    assert_eq!(
        request(&reader_app, "/GetVectors", get).await["vectors"],
        json!([
            {"key":"near","data":{"float32":[1.0,0.0]}},
            {"key":"far","data":{"float32":[3.0,4.0]}}
        ])
    );
    assert_eq!(
        backend.stats().put_calls,
        puts,
        "same-cut read performs no metadata writes"
    );

    let replacement = Engine::new(metadata(), blobs);
    let principal = Principal::local(id.tenant.clone()).unwrap();
    let writer = replacement
        .claim_writer(&principal, &id, "replacement")
        .await
        .unwrap();
    replacement
        .apply(
            &principal,
            &id,
            &writer,
            "replacement-write",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "near".into(),
                        vector: vec![2.0, 5.0],
                        text: None,
                        metadata: Default::default(),
                    },
                },
                Mutation::Delete { key: "far".into() },
            ],
        )
        .await
        .unwrap();
    assert_eq!(
        request(&reader_app, "/GetVectors", get).await["vectors"],
        json!([{"key":"near","data":{"float32":[2.0,5.0]}}])
    );
    assert!(
        reader_metadata
            .lifecycle_view(&id)
            .await
            .unwrap()
            .pins
            .is_empty()
    );
}

#[tokio::test(start_paused = true)]
async fn queued_puts_reconcile_the_request_ids_returned_at_the_http_deadline() {
    let backend = Arc::new(object_coordinator::TestStore::new());
    let namespace = "queued_http_timeout";
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), namespace, None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), namespace, None, metadata.clone()).unwrap());
    let engine = Arc::new(Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(backend.clone())),
    ));
    let (api, verifier) = fixture_with_engine(catalog.clone(), engine.clone());
    let api = Arc::new(
        Arc::into_inner(api)
            .unwrap()
            .with_group_commit_queue(Duration::from_secs(1), 256 * 1024),
    );
    let app = s3search::http::router(api, verifier);
    create_index(&app).await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let principal = Principal::local(id.tenant.clone()).unwrap();
    engine
        .ensure_api_writer(&principal, &id, "api")
        .await
        .unwrap();
    let next_slot = metadata
        .snapshot(&id)
        .await
        .unwrap()
        .slot_cut
        .unwrap()
        .terminal_slot
        + 1;
    let hold = backend.hold_get_at(
        object_store::path::Path::from(s3v_format::layout::slot_key(&id, next_slot).unwrap()),
        0,
    );

    let put = move |key: &str| {
        let body = json!({
            "vectorBucketName": "demo-bucket",
            "indexName": "demo-index",
            "vectors": [{"key":key, "data":{"float32":[1,0]}}]
        })
        .to_string();
        let (parts, _) = signed("/PutVectors", &body).into_parts();
        // Spend most of the transport deadline reading the signed body so
        // the held storage call has its own deadline after the HTTP timeout.
        let body = axum::body::Body::from_stream(futures::stream::once(async move {
            tokio::time::sleep(Duration::from_secs(25)).await;
            Ok::<_, std::convert::Infallible>(Bytes::from(body))
        }));
        app.clone()
            .oneshot(axum::http::Request::from_parts(parts, body))
    };
    let pending = tokio::spawn(async move { tokio::join!(put("first"), put("second")) });
    tokio::time::timeout(Duration::from_secs(29), hold.entered.notified())
        .await
        .unwrap();
    let (first, second) = pending.await.unwrap();
    let request_id = |response: axum::response::Response| {
        assert_eq!(response.status(), 408);
        response.headers()["x-amzn-requestid"]
            .to_str()
            .unwrap()
            .to_owned()
    };
    let timed_out = [request_id(first.unwrap()), request_id(second.unwrap())];
    hold.release();
    let snapshot = tokio::time::timeout(Duration::from_millis(500), async {
        loop {
            let snapshot = metadata.snapshot(&id).await.unwrap();
            if snapshot.cursor == 2 {
                break snapshot;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        snapshot.wal.len(),
        1,
        "both timed-out puts committed in one group"
    );

    let reopened = s3v_commit::ObjectMetadata::new(backend, namespace, None).unwrap();
    let mut sequences = Vec::new();
    for request_id in timed_out {
        let token = reopened
            .lookup_request_receipt(&id, &request_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(token.first_sequence, token.last_sequence);
        sequences.push(token.first_sequence);
    }
    sequences.sort_unstable();
    assert_eq!(sequences, [1, 2]);
}

struct QueryBlobs {
    inner: ObjectStoreBlob,
    old: ReadGate,
    fresh: ReadGate,
}

#[async_trait]
impl BlobStore for QueryBlobs {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        self.inner.put(key, bytes).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        if reference.key.contains("/wal/slots/") && !self.old.pause_if_armed().await {
            self.fresh.pause_if_armed().await;
        }
        self.inner.get(reference).await
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        self.inner.delete(id, reference).await
    }
}

async fn committed_cut(metadata: &ObjectMetadata, id: &IndexId, cursor: u64) -> Snapshot {
    let selected = metadata.slot_closure(id).await.unwrap();
    let snapshot = selected.lifecycle.current;
    let wal = snapshot.wal.last().unwrap();
    assert_eq!(snapshot.cursor, cursor);
    assert_eq!(wal.token.last_sequence, cursor);
    assert_eq!(
        snapshot.slot_cut.as_ref(),
        Some(&selected.control.sealed_cut)
    );
    assert_eq!(selected.control.sealed_cut.compaction_generation, 0);
    let receipt = selected
        .requests
        .iter()
        .filter_map(|evidence| evidence.record.as_ref())
        .find(|record| record.request_id == wal.request_id)
        .unwrap();
    let RequestDecision::Committed {
        plan,
        slot,
        sealed_cut,
    } = &receipt.decision
    else {
        panic!("signed mutation returned before its receipt was committed");
    };
    assert_eq!(plan.token, wal.token);
    assert_eq!(Some(plan.header.slot), wal.slot);
    assert_eq!(slot, &wal.object);
    assert_eq!(sealed_cut, &selected.control.sealed_cut);
    snapshot
}

async fn wait_for_wal_read(gate: &ReadGate, metadata: &ObjectMetadata, id: &IndexId) {
    tokio::time::timeout(Duration::from_secs(5), gate.entered.acquire())
        .await
        .expect("signed query did not reach its selected WAL read")
        .unwrap()
        .forget();
    assert!(metadata.lifecycle_view(id).await.unwrap().pins.is_empty());
}

fn result_ids(response: &Value) -> Vec<&str> {
    assert_eq!(response["distanceMetric"], "euclidean");
    response["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["key"].as_str().unwrap())
        .collect()
}

#[tokio::test]
async fn signed_protected_read_replay() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "signed_protected_read";
    let clock = Arc::new(ListingClock(AtomicU64::new(1_000)));
    let metadata = Arc::new(
        ObjectMetadata::new(backend.clone(), namespace, None)
            .unwrap()
            .with_clock(clock.clone()),
    );
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), namespace, None, metadata.clone()).unwrap());
    let blobs = Arc::new(QueryBlobs {
        inner: ObjectStoreBlob::new(backend),
        old: ReadGate::new(),
        fresh: ReadGate::new(),
    });
    let engine =
        Arc::new(Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true));
    let (api, verifier) = fixture_with_engine(catalog.clone(), engine.clone());
    let app = s3search::http::router(api, verifier);
    create_index(&app).await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let principal = Principal::local("synthetic".into()).unwrap();

    put(&app).await;
    let put_cut = committed_cut(&metadata, &id, 2).await;
    blobs.old.arm();
    let old_query = tokio::spawn({
        let app = app.clone();
        async move { query(&app).await }
    });
    wait_for_wal_read(&blobs.old, &metadata, &id).await;
    let old_cut = put_cut.slot_cut.as_ref().unwrap();
    let old_wal = &put_cut.wal[0].object;

    assert_eq!(
        request(
            &app,
            "/DeleteVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near"]}"#,
        )
        .await,
        json!({})
    );
    let delete_cut = committed_cut(&metadata, &id, 3).await;
    assert_ne!(delete_cut.slot_cut.as_ref(), Some(old_cut));
    blobs.fresh.arm();
    let fresh_query = tokio::spawn({
        let app = app.clone();
        async move { query(&app).await }
    });
    wait_for_wal_read(&blobs.fresh, &metadata, &id).await;
    let fresh_cut = delete_cut.slot_cut.as_ref().unwrap();
    blobs.fresh.resume.add_permits(1);
    let fresh_results = fresh_query.await.unwrap();
    let fresh_ids = result_ids(&fresh_results);
    assert_eq!(fresh_ids, ["far"]);

    let writer = engine
        .ensure_api_writer(&principal, &id, "api")
        .await
        .unwrap();
    let manifest = engine
        .checkpoint(&principal, &id, &writer, fresh_cut.compaction_generation)
        .await
        .unwrap();
    assert_eq!(manifest.generation, 1);
    assert_eq!(manifest.indexed_through, delete_cut.cursor);
    assert_eq!(
        metadata.snapshot(&id).await.unwrap().manifest,
        Some(manifest.clone())
    );

    let retirement = engine
        .compact(&principal, &id, "00000000-0000-4000-8000-000000000001")
        .await
        .unwrap();
    assert_eq!(retirement.wal_floor, manifest.indexed_through);
    assert_eq!(retirement.objects.len(), 2);
    assert!(retirement.objects.contains(old_wal));
    let grace = metadata
        .retirement_grace(&id, &retirement.ticket_id)
        .await
        .unwrap();
    assert!(grace > clock.0.load(Ordering::SeqCst));
    let current = metadata.snapshot(&id).await.unwrap();
    assert_eq!(current.manifest.as_ref(), Some(&manifest));
    assert!(current.wal.is_empty());
    blobs.inner.get(old_wal).await.unwrap();

    blobs.old.resume.add_permits(1);
    let old_results = old_query.await.unwrap();
    let old_ids = result_ids(&old_results);
    assert_eq!(old_ids, ["near", "far"]);
    assert!(metadata.lifecycle_view(&id).await.unwrap().pins.is_empty());
    clock.0.store(grace, Ordering::SeqCst);
    let reclaimed = engine
        .delete_retired(&principal, &id, &retirement.ticket_id)
        .await
        .unwrap();
    assert!(reclaimed.completed);
    assert!(
        matches!(blobs.inner.get(old_wal).await, Err(Error::Corrupt(message)) if message == "committed object is missing")
    );
    let after = metadata.snapshot(&id).await.unwrap();
    assert_eq!(after.cursor, delete_cut.cursor);
    assert_eq!(after.wal_floor, reclaimed.wal_floor);
    assert!(after.wal.is_empty());
    assert_eq!(after.manifest.as_ref(), Some(&manifest));
    assert_eq!(query(&app).await, fresh_results);

    let fixture = json!({
        "schema_version": 1,
        "scenario": "protected-read",
        "source": "replay",
        "view": "current_protocol",
        "events": [
            {"id":1,"parent":null,"operation":"put","stage":"acknowledge","outcome":"committed","cut":put_cut.cursor,"generation":old_cut.compaction_generation},
            {"id":2,"parent":1,"operation":"query","stage":"select_cut","outcome":"selected","cut":put_cut.cursor,"generation":old_cut.compaction_generation},
            {"id":3,"parent":2,"operation":"delete","stage":"acknowledge","outcome":"committed","cut":delete_cut.cursor,"generation":fresh_cut.compaction_generation},
            {"id":4,"parent":3,"operation":"query","stage":"select_cut","outcome":"selected","cut":delete_cut.cursor,"generation":fresh_cut.compaction_generation},
            {"id":5,"parent":4,"operation":"query","stage":"results","outcome":"succeeded","cut":delete_cut.cursor,"generation":fresh_cut.compaction_generation,"results":fresh_ids},
            {"id":6,"parent":5,"operation":"checkpoint","stage":"publish_manifest","outcome":"published","cut":manifest.indexed_through,"generation":manifest.generation},
            {"id":7,"parent":6,"operation":"compaction","stage":"retire_wal","outcome":"retired","cut":current.cursor,"generation":manifest.generation,"wal_floor":retirement.wal_floor},
            {"id":8,"parent":2,"operation":"query","stage":"resume_read","outcome":"resumed","cut":put_cut.cursor,"generation":old_cut.compaction_generation},
            {"id":9,"parent":8,"operation":"query","stage":"results","outcome":"succeeded","cut":put_cut.cursor,"generation":old_cut.compaction_generation,"results":old_ids},
            {"id":10,"parent":9,"operation":"compaction","stage":"reclaim_wal","outcome":"deleted","cut":after.cursor,"generation":manifest.generation,"wal_floor":reclaimed.wal_floor}
        ]
    });
    let compact = fixture.to_string();
    assert!(compact.len() <= 4_096);
    println!("S3SEARCH_REPLAY_FIXTURE={compact}");
}
