//! A continuation is bound to the cut selected by the first signed request.
use super::*;

#[tokio::test(start_paused = true)]
async fn signed_list_keeps_original_cut_across_writes_and_compaction() {
    for checkpoint_first in [false, true] {
        let backend = Arc::new(object_coordinator::TestStore::new());
        let clock = Arc::new(ListingClock(AtomicU64::new(10_000)));
        let metadata = Arc::new(
            ObjectMetadata::new(backend.clone(), "pages", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let catalog =
            Arc::new(ObjectCatalog::new(backend.clone(), "pages", None, metadata.clone()).unwrap());
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true),
        );
        let (api, verifier) = fixture_with_engine(catalog.clone(), engine.clone());
        let app = s3search::http::router(api, verifier);
        create_index(&app).await;
        put(&app).await;
        let id = catalog
            .get_index("synthetic", "demo-bucket", "demo-index")
            .await
            .unwrap()
            .id;
        let principal = Principal::local(id.tenant.clone()).unwrap();
        let writer = engine
            .ensure_api_writer(&principal, &id, "api")
            .await
            .unwrap();
        let generation = if checkpoint_first {
            engine
                .checkpoint(&principal, &id, &writer, 0)
                .await
                .unwrap()
                .generation
        } else {
            0
        };
        // Capture a WAL override as well as the sorted checkpoint/base records.
        request(&app, "/PutVectors", r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"near","data":{"float32":[2,0]}}]}"#).await;
        let before = metadata.snapshot(&id).await.unwrap();
        let selected_wal = before.wal.last().unwrap().object.clone();
        let mut input = json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true});
        let puts = backend.stats().put_calls;
        // Delay the first page itself. A continuation must expire 60 seconds
        // from selection, even when the client received page one later.
        let held = backend.hold_get_at(selected_wal.key.clone().into(), 0);
        let first_page = tokio::spawn({
            let app = app.clone();
            let body = input.to_string();
            async move { request(&app, "/ListVectors", &body).await }
        });
        tokio::time::timeout(Duration::from_secs(2), held.entered.notified())
            .await
            .expect("first page must fetch the selected WAL");
        tokio::time::advance(Duration::from_secs(10)).await;
        held.release();
        let first = first_page.await.unwrap();
        assert_eq!(first["vectors"][0]["key"], "far");
        assert_eq!(backend.stats().put_calls, puts);
        input["nextToken"] = first["nextToken"].clone();

        request(
            &app,
            "/DeleteVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near"]}"#,
        )
        .await;
        request(&app, "/PutVectors", r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"middle","data":{"float32":[4,3]}}]}"#).await;
        engine
            .checkpoint(&principal, &id, &writer, generation)
            .await
            .unwrap();
        let ticket = engine
            .compact(&principal, &id, &uuid::Uuid::new_v4().to_string())
            .await
            .unwrap();
        assert!(ticket.objects.contains(&selected_wal));
        let deadline = metadata
            .retirement_grace(&id, &ticket.ticket_id)
            .await
            .unwrap();
        tokio::time::advance(Duration::from_secs(49)).await;
        let puts = backend.stats().put_calls;
        for _ in 0..2 {
            let page = request(&app, "/ListVectors", &input.to_string()).await;
            assert_eq!(
                page,
                json!({"vectors":[{"key":"near","data":{"float32":[2.,0.]}}]})
            );
        }
        assert_eq!(backend.stats().put_calls, puts);
        tokio::time::advance(Duration::from_secs(1)).await;
        clock.0.store(deadline, Ordering::SeqCst);
        assert!(
            engine
                .delete_retired(&principal, &id, &ticket.ticket_id)
                .await
                .unwrap()
                .completed
        );
        assert!(blobs.get(&selected_wal).await.is_err());
        let expired = app
            .clone()
            .oneshot(signed("/ListVectors", &input.to_string()))
            .await
            .unwrap();
        assert_eq!(expired.status(), 400);
        let fresh = request(
            &app,
            "/ListVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index"}"#,
        )
        .await;
        assert_eq!(fresh, json!({"vectors":[{"key":"far"},{"key":"middle"}]}));
    }
}

#[tokio::test]
async fn stateless_list_vectors_continues_across_api_instances_with_zero_s3_writes() {
    let shared_key = [0x5a_u8; 32];
    for checkpoint_first in [false, true] {
        let backend = Arc::new(object_coordinator::TestStore::new());
        let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "stateless", None).unwrap());
        let catalog = Arc::new(
            ObjectCatalog::new(backend.clone(), "stateless", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
        let make_pod = |key: Option<[u8; 32]>| {
            let engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true),
            );
            let mut api = Api::new(
                engine,
                catalog.clone(),
                ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "000000000000".into(),
                    writer_owner: "api".into(),
                },
            )
            .unwrap();
            if let Some(key) = key {
                api = api.with_page_token_key(key);
            }
            let api = Arc::new(api);
            let verifier = Arc::new(
                SigV4Verifier::new(
                    "us-west-2".into(),
                    vec![LocalCredential {
                        access_key: "SYNTHETICKEY".into(),
                        secret_key: "synthetic-secret-for-local-testing".into(),
                        tenant: "synthetic".into(),
                    }],
                )
                .unwrap(),
            );
            s3search::http::router(api, verifier)
        };
        let pod_a = make_pod(Some(shared_key));
        let pod_b = make_pod(Some(shared_key));
        let unshared_pod = make_pod(None);

        create_index(&pod_a).await;
        request(
            &pod_a,
            "/PutVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"a","data":{"float32":[1,0]}},{"key":"b","data":{"float32":[2,0]}},{"key":"c","data":{"float32":[3,0]}}]}"#,
        )
        .await;
        let id = catalog
            .get_index("synthetic", "demo-bucket", "demo-index")
            .await
            .unwrap()
            .id;
        if checkpoint_first {
            let engine = Arc::new(
                Engine::new(metadata.clone(), blobs.clone()).with_vector_only_checkpoints(true),
            );
            let principal = Principal::local(id.tenant.clone()).unwrap();
            let writer = engine
                .ensure_api_writer(&principal, &id, "api")
                .await
                .unwrap();
            engine
                .checkpoint(&principal, &id, &writer, 0)
                .await
                .unwrap();
            request(
                &pod_a,
                "/PutVectors",
                r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"d","data":{"float32":[4,0]}}]}"#,
            )
            .await;
        }

        let puts = backend.stats().put_calls;
        let page1 = request(
            &pod_a,
            "/ListVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true}"#,
        )
        .await;
        assert_eq!(page1["vectors"][0]["key"], "a");
        assert_eq!(backend.stats().put_calls, puts);
        let token1 = page1["nextToken"].as_str().unwrap().to_owned();

        // Intervening mutation must not alter the cut carried in pod_a's nextToken.
        request(
            &pod_b,
            "/PutVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"ab","data":{"float32":[9,9]}}]}"#,
        )
        .await;
        let puts = backend.stats().put_calls;

        // Continue page 2 on pod_b using pod_a's stateless token.
        let page2 = request(
            &pod_b,
            "/ListVectors",
            &json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true,"nextToken":token1}).to_string(),
        )
        .await;
        assert_eq!(page2["vectors"][0]["key"], "b");
        assert_eq!(backend.stats().put_calls, puts);
        let token2 = page2["nextToken"].as_str().unwrap().to_owned();

        // Unshared pod rejects pod_a's HMAC-signed token with 400.
        let wrong_key = unshared_pod
            .clone()
            .oneshot(signed(
                "/ListVectors",
                &json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true,"nextToken":token1}).to_string(),
            ))
            .await
            .unwrap();
        assert_eq!(wrong_key.status(), 400);

        // Continue back on pod_a until completion.
        let page3 = request(
            &pod_a,
            "/ListVectors",
            &json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true,"nextToken":token2}).to_string(),
        )
        .await;
        assert_eq!(page3["vectors"][0]["key"], "c");
        if checkpoint_first {
            let token3 = page3["nextToken"].as_str().unwrap().to_owned();
            let page4 = request(
                &pod_b,
                "/ListVectors",
                &json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","maxResults":1,"returnData":true,"nextToken":token3}).to_string(),
            )
            .await;
            assert_eq!(
                page4,
                json!({"vectors":[{"key":"d","data":{"float32":[4.,0.]}}]})
            );
        } else {
            assert!(page3.get("nextToken").is_none());
        }
        assert_eq!(backend.stats().put_calls, puts);
    }
}

fn signed_with_headers(
    path: &str,
    body: &str,
    idempotency_key: Option<&str>,
    sign_idempotency_key: bool,
) -> axum::http::Request<axum::body::Body> {
    use hmac::{Hmac, KeyInit, Mac};
    use sha2::{Digest, Sha256};

    let mac = |key: &[u8], input: &str| -> Vec<u8> {
        let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
        m.update(input.as_bytes());
        m.finalize().into_bytes().to_vec()
    };
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() };

    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let timestamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let scope = format!("{date}/us-west-2/s3vectors/aws4_request");
    let (names, extra) = match idempotency_key {
        Some(key) if sign_idempotency_key => (
            "content-type;host;x-amz-date;x-s3search-idempotency-key",
            format!("x-s3search-idempotency-key:{key}\n"),
        ),
        _ => ("content-type;host;x-amz-date", String::new()),
    };
    let canonical = format!(
        "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{timestamp}\n{extra}\n{names}\n{}",
        hex(&Sha256::digest(body.as_bytes()))
    );
    let string = format!(
        "AWS4-HMAC-SHA256\n{timestamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let day = mac(b"AWS4synthetic-secret-for-local-testing", &date);
    let region = mac(&day, "us-west-2");
    let service = mac(&region, "s3vectors");
    let key = mac(&service, "aws4_request");
    let mut builder = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("x-amz-date", timestamp)
        .header(
            "authorization",
            format!(
                "AWS4-HMAC-SHA256 Credential=SYNTHETICKEY/{scope}, SignedHeaders={names}, Signature={}",
                hex(&mac(&key, &string))
            ),
        );
    if let Some(token) = idempotency_key {
        builder = builder.header("x-s3search-idempotency-key", token);
    }
    builder
        .body(axum::body::Body::from(body.to_owned()))
        .unwrap()
}

#[tokio::test]
async fn caller_idempotency_survives_intervening_writes_conflicts_on_digest_and_forwards() {
    use s3search::{api::WriterRoutes, http::ApiServer};

    let backend = Arc::new(object_coordinator::TestStore::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "idemp", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), "idemp", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let (api, verifier) = fixture_with_engine(
        catalog.clone(),
        Engine::new(metadata.clone(), blobs.clone()),
    );
    let app = s3search::http::router(api.clone(), verifier.clone());
    create_index(&app).await;

    let put_k1_v1 = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"k","data":{"float32":[1,0]}}]}"#;
    let put_k1_v2 = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"k","data":{"float32":[2,0]}}]}"#;
    let put_k1_intervening = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"k","data":{"float32":[9,9]}}]}"#;

    // Unsigned x-s3search-idempotency-key is rejected by SigV4 SignedHeaders enforcement.
    let unsigned_resp = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_k1_v1,
            Some("tok-unsigned"),
            false,
        ))
        .await
        .unwrap();
    assert_eq!(unsigned_resp.status(), 403);

    // Unsupported operation or oversized token is rejected with 400.
    let bad_op = app
        .clone()
        .oneshot(signed_with_headers(
            "/GetVectors",
            r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["k"]}"#,
            Some("tok-read"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(bad_op.status(), 400);
    let too_long = "a".repeat(129);
    let oversized = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_k1_v1,
            Some(&too_long),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(oversized.status(), 400);

    // Initial PutVectors with x-s3search-idempotency-key.
    let first = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_k1_v1,
            Some("tok-put-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(first.status(), 200);
    let attempt1_id = first.headers()["x-amzn-requestid"]
        .to_str()
        .unwrap()
        .to_owned();

    // Intervening write overwrites key "k" with [9, 9].
    request(&app, "/PutVectors", put_k1_intervening).await;

    // Retrying with the same idempotency key + identical payload succeeds idempotently
    // with a fresh per-attempt x-amzn-requestid and without clobbering [9, 9].
    let retry = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_k1_v1,
            Some("tok-put-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(retry.status(), 200);
    let attempt2_id = retry.headers()["x-amzn-requestid"]
        .to_str()
        .unwrap()
        .to_owned();
    assert_ne!(attempt1_id, attempt2_id);

    let current = request(
        &app,
        "/GetVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["k"],"returnData":true}"#,
    )
    .await;
    assert_eq!(
        current["vectors"],
        json!([{"key":"k","data":{"float32":[9.,9.]}}])
    );

    // Reusing the same idempotency key with a different body triggers 409 ConflictException.
    let conflict = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_k1_v2,
            Some("tok-put-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(conflict.status(), 409);
    assert_eq!(conflict.headers()["x-amzn-errortype"], "ConflictException");

    // DeleteVectors via JSON clientToken + intervening PutVectors + idempotent DeleteVectors retry + 409 conflict.
    let del_k = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["k"],"clientToken":"tok-del-1"}"#;
    let del_other = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["other"],"clientToken":"tok-del-1"}"#;
    let del_resp = app
        .clone()
        .oneshot(signed_with_headers("/DeleteVectors", del_k, None, false))
        .await
        .unwrap();
    assert_eq!(del_resp.status(), 200);
    request(
        &app,
        "/PutVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"k","data":{"float32":[7,7]}}]}"#,
    )
    .await;
    let del_retry = app
        .clone()
        .oneshot(signed_with_headers("/DeleteVectors", del_k, None, false))
        .await
        .unwrap();
    assert_eq!(del_retry.status(), 200);
    let after_del_retry = request(
        &app,
        "/GetVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["k"],"returnData":true}"#,
    )
    .await;
    assert_eq!(
        after_del_retry["vectors"],
        json!([{"key":"k","data":{"float32":[7.,7.]}}])
    );
    let del_conflict = app
        .clone()
        .oneshot(signed_with_headers(
            "/DeleteVectors",
            del_other,
            None,
            false,
        ))
        .await
        .unwrap();
    assert_eq!(del_conflict.status(), 409);

    // Verify x-s3search-idempotency-key also forwards across WriterRoutes::forward.
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let bind: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
    let probe = tokio::net::TcpListener::bind(bind).await.unwrap();
    let owner_addr = probe.local_addr().unwrap();
    drop(probe);
    let routes_doc = json!({
        "revision": 1,
        "assignments": [{
            "tenant": id.tenant,
            "index": id.index,
            "owner": "owner-b",
            "endpoint": owner_addr.to_string(),
            "predecessor": {"owner": "api", "epoch": 2}
        }]
    })
    .to_string();
    let owner_routes = Arc::new(WriterRoutes::from_json(&routes_doc).unwrap());
    let ingress_routes = Arc::new(WriterRoutes::from_json(&routes_doc).unwrap());
    let owner_api = Arc::new(
        Api::new(
            Arc::new(Engine::new(metadata.clone(), blobs.clone())),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "owner-b".into(),
            },
        )
        .unwrap()
        .with_writer_routes(owner_routes),
    );
    let owner_server = ApiServer::bind(owner_addr, true, owner_api, verifier.clone())
        .await
        .unwrap();
    let ingress_api = Arc::new(
        Api::new(
            Arc::new(Engine::new(metadata, blobs)),
            catalog,
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "ingress-a".into(),
            },
        )
        .unwrap()
        .with_writer_routes(ingress_routes),
    );
    let ingress = s3search::http::router(ingress_api, verifier);

    let put_fwd_v1 = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"fwd","data":{"float32":[3,4]}}]}"#;
    let put_fwd_v2 = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"fwd","data":{"float32":[5,6]}}]}"#;
    let put_fwd_other = r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"fwd","data":{"float32":[8,8]}}]}"#;
    let fwd_first = ingress
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_fwd_v1,
            Some("tok-fwd-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(fwd_first.status(), 200);
    request(&ingress, "/PutVectors", put_fwd_other).await;
    let fwd_retry = ingress
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_fwd_v1,
            Some("tok-fwd-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(fwd_retry.status(), 200);
    let fwd_get = request(
        &ingress,
        "/GetVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["fwd"],"returnData":true}"#,
    )
    .await;
    assert_eq!(
        fwd_get["vectors"],
        json!([{"key":"fwd","data":{"float32":[8.,8.]}}])
    );
    let fwd_conflict = ingress
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            put_fwd_v2,
            Some("tok-fwd-1"),
            true,
        ))
        .await
        .unwrap();
    assert_eq!(fwd_conflict.status(), 409);
    owner_server.shutdown().await.unwrap();
}

#[tokio::test]
async fn group_queue_commits_12_members_via_g4_manifest_slot_and_resolves_member_receipts() {
    use futures::TryStreamExt;
    use object_store::ObjectStore;
    use s3v_format::layout::{CoordinationKind, coordination_context};

    let backend = Arc::new(object_coordinator::TestStore::new());
    let metadata = Arc::new(ObjectMetadata::new(backend.clone(), "g4queue", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(backend.clone(), "g4queue", None, metadata.clone()).unwrap());
    let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
    let engine = Arc::new(Engine::new(metadata.clone(), blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
        .unwrap()
        .with_opportunistic_group_commit_queue(
            Duration::from_secs(2),
            256 * 1024,
            Duration::from_millis(200),
        )
        .with_group_commit_members(16)
        .unwrap(),
    );
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-west-2".into(),
            vec![LocalCredential {
                access_key: "SYNTHETICKEY".into(),
                secret_key: "synthetic-secret-for-local-testing".into(),
                tenant: "synthetic".into(),
            }],
        )
        .unwrap(),
    );
    let app = s3search::http::router(api, verifier);
    create_index(&app).await;

    // Seed initial write so writer claim is durable on slot-control.
    request(
        &app,
        "/PutVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"seed-claim","data":{"float32":[0,0]}}]}"#,
    )
    .await;
    let id = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let control_key = coordination_context("g4queue", &id, CoordinationKind::SlotControl)
        .unwrap()
        .object_key;

    // Hold the next write's slot-control CAS so all 12 queued puts accumulate together.
    let held = backend.hold_update_after(control_key.into(), 0);
    let hold_put = tokio::spawn({
        let app = app.clone();
        async move {
            request(
                &app,
                "/PutVectors",
                r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"seed-hold","data":{"float32":[0,1]}}]}"#,
            )
            .await
        }
    });
    tokio::time::timeout(Duration::from_secs(5), held.entered.notified())
        .await
        .expect("hold put reached slot-control CAS");

    let member_bodies: Vec<(String, String)> = (0..12)
        .map(|i| {
            (
                format!("tok-g4-{i:02}"),
                json!({
                    "vectorBucketName": "demo-bucket",
                    "indexName": "demo-index",
                    "vectors": [{"key": format!("g4-k{i:02}"), "data": {"float32": [i as f32, 1.0]}}]
                })
                .to_string(),
            )
        })
        .collect();
    let mut member_tasks = Vec::with_capacity(12);
    for (token, body) in &member_bodies {
        let app = app.clone();
        let req = signed_with_headers("/PutVectors", body, Some(token), true);
        member_tasks.push(tokio::spawn(async move {
            app.oneshot(req).await.unwrap().status()
        }));
    }
    // Give spawned tasks a moment to enter the index write queue before releasing the hold.
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(Duration::from_millis(25)).await;
    held.release();

    hold_put.await.unwrap();
    for task in member_tasks {
        assert_eq!(task.await.unwrap(), 200);
    }

    let snapshot = metadata.snapshot(&id).await.unwrap();
    assert_eq!(snapshot.cursor, 14);
    let last_wal = snapshot.wal.last().unwrap();
    assert_eq!(last_wal.request_id.len(), 39);
    assert!(s3v_format::queued_group::is_manifest_group_id(
        &last_wal.request_id
    ));
    assert_eq!(
        last_wal.token,
        s3search::model::CommitToken {
            first_sequence: 3,
            last_sequence: 14,
        }
    );

    let objects = backend.list(None).try_collect::<Vec<_>>().await.unwrap();
    let member_locators = objects
        .iter()
        .filter(|meta| meta.location.as_ref().contains("/request-members/"))
        .count();
    assert_eq!(member_locators, 12);

    // Verify member receipt idempotency + digest conflict via the g4_ MemberLocator.
    request(
        &app,
        "/PutVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"g4-k00","data":{"float32":[99,99]}}]}"#,
    )
    .await;
    let retry_status = app
        .clone()
        .oneshot(signed_with_headers(
            "/PutVectors",
            &member_bodies[0].1,
            Some(&member_bodies[0].0),
            true,
        ))
        .await
        .unwrap()
        .status();
    assert_eq!(retry_status, 200);
    let read_back = request(
        &app,
        "/GetVectors",
        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["g4-k00","g4-k11"],"returnData":true}"#,
    )
    .await;
    assert_eq!(
        read_back["vectors"],
        json!([
            {"key":"g4-k00","data":{"float32":[99.,99.]}},
            {"key":"g4-k11","data":{"float32":[11.,1.]}}
        ])
    );
    let conflict_body = json!({
        "vectorBucketName": "demo-bucket",
        "indexName": "demo-index",
        "vectors": [{"key": "g4-k00", "data": {"float32": [123.0, 0.0]}}]
    })
    .to_string();
    let conflict_status = app
        .oneshot(signed_with_headers(
            "/PutVectors",
            &conflict_body,
            Some(&member_bodies[0].0),
            true,
        ))
        .await
        .unwrap()
        .status();
    assert_eq!(conflict_status, 409);
}
