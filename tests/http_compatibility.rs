use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use s3search::{
    api::{Api, ApiConfig},
    auth::{LocalCredential, SigV4Verifier},
    catalog::{Catalog, MemoryCatalog},
    engine::Engine,
    metadata::{Metadata, memory::MemoryMetadata},
    storage::ObjectStoreBlob,
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

struct ListingClock(AtomicU64);
impl s3v_commit::Clock for ListingClock {
    fn now_ms(&self) -> std::result::Result<u64, s3v_commit::CommitError> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}
use tower::ServiceExt;

fn fixture() -> (Arc<Api>, Arc<SigV4Verifier>, Arc<MemoryCatalog>) {
    let metadata = Arc::new(MemoryMetadata::new());
    let engine = Engine::new(
        metadata.clone(),
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    );
    let catalog = Arc::new(MemoryCatalog::new(metadata));
    let (api, verifier) = fixture_with_engine(catalog.clone(), engine);
    (api, verifier, catalog)
}

fn fixture_with_engine(
    catalog: Arc<dyn Catalog>,
    engine: impl Into<Arc<Engine>>,
) -> (Arc<Api>, Arc<SigV4Verifier>) {
    let api = Arc::new(
        Api::new(
            engine.into(),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "api".into(),
            },
        )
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
    (api, verifier)
}

#[path = "support/sigv4.rs"]
mod sigv4;
use sigv4::signed_as;
fn signed(path: &str, body: &str) -> Request<Body> {
    signed_as("SYNTHETICKEY", path, body)
}

#[tokio::test]
async fn authenticated_dispatch_and_modeled_error_headers() {
    let (api, verifier, catalog) = fixture();
    let metrics =
        s3search::metrics::MetricsServer::bind("127.0.0.1:0".parse().unwrap(), api.metrics())
            .await
            .unwrap();
    let app = s3search::http::router(api, verifier);
    let response = app
        .clone()
        .oneshot(signed(
            "/CreateVectorBucket",
            r#"{"vectorBucketName":"synthetic-bucket"}"#,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "application/json");
    assert!(response.headers().contains_key("x-amzn-requestid"));
    catalog
        .get_bucket("synthetic", "synthetic-bucket")
        .await
        .unwrap();
    assert!(
        catalog
            .get_bucket("another", "synthetic-bucket")
            .await
            .is_err()
    );
    let response = app
        .oneshot(signed(
            "/GetVectorBucket",
            r#"{"vectorBucketName":"missing-bucket"}"#,
        ))
        .await
        .unwrap();
    assert_eq!(response.status(), 404);
    assert_eq!(response.headers()["x-amzn-errortype"], "NotFoundException");
    let body: serde_json::Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
    assert!(body["message"].is_string());
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut socket = tokio::net::TcpStream::connect(metrics.local_addr())
        .await
        .unwrap();
    socket
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut bytes = Vec::new();
    socket.read_to_end(&mut bytes).await.unwrap();
    let scrape = String::from_utf8(bytes).unwrap();
    assert!(scrape.contains("s3search_api_requests_total{outcome=\"ok\"} 1\n"));
    assert!(scrape.contains("s3search_api_requests_total{outcome=\"not_found\"} 1\n"));
    assert!(scrape.contains("s3search_api_requests_inflight 0\n"));
    metrics.shutdown().await.unwrap();
}

#[tokio::test]
async fn invalid_transport_and_auth_inputs_do_not_create_resources() {
    for (name, body, header, status) in [
        (
            "unsigned",
            r#"{"vectorBucketName":"synthetic-bucket"}"#.to_string(),
            None,
            403,
        ),
        ("oversized_body", " ".repeat(1024 * 1024 + 1), None, 400),
        (
            "oversized_header",
            "{}".into(),
            Some("a".repeat(16 * 1024 + 1)),
            400,
        ),
    ] {
        let (api, verifier, catalog) = fixture();
        let mut request = Request::builder().method("POST").uri("/CreateVectorBucket");
        if let Some(header) = header {
            request = request.header("x-invalid", header);
        }
        let response = s3search::http::router(api, verifier)
            .oneshot(request.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), status, "{name}");
        assert!(
            catalog
                .get_bucket("synthetic", "synthetic-bucket")
                .await
                .is_err(),
            "{name}"
        );
    }
}

#[tokio::test]
async fn plaintext_bind_requires_explicit_loopback_opt_in() {
    for (name, address, opt_in) in [
        ("no_opt_in", "127.0.0.1:0", false),
        ("wildcard", "0.0.0.0:0", true),
    ] {
        let (api, verifier, _) = fixture();
        let result =
            s3search::http::ApiServer::bind(address.parse().unwrap(), opt_in, api, verifier).await;
        assert!(matches!(result, Err(s3search::Error::Invalid(_))), "{name}");
    }
    let (api, verifier, _) = fixture();
    let server =
        s3search::http::ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .unwrap();
    assert!(server.local_addr().ip().is_loopback());
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn loopback_reuses_signed_connection_and_drains_it_on_shutdown() {
    let (api, verifier, _) = fixture();
    let server =
        s3search::http::ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .unwrap();
    let socket = tokio::net::TcpStream::connect(server.local_addr())
        .await
        .unwrap();
    let (mut client, connection) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(socket))
            .await
            .unwrap();
    let connection = tokio::spawn(connection);
    for _ in 0..2 {
        let response = client
            .send_request(signed("/ListVectorBuckets", "{}"))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        to_bytes(Body::new(response.into_body()), 1024)
            .await
            .unwrap();
    }
    tokio::time::timeout(std::time::Duration::from_secs(2), server.shutdown())
        .await
        .expect("idle keep-alive connection should close on drain")
        .unwrap();
    connection.await.unwrap().unwrap();
}

#[test]
fn configured_cold_admission_leaves_http_headroom() {
    let (api, verifier, _) = fixture();
    let resolver = Arc::new(s3search::api::resolver::FileTenantResolver::new(
        verifier.clone(),
        api.clone(),
    ));
    for (limit, valid) in [
        (0, false),
        (1, true),
        (15, true),
        (16, false),
        (usize::MAX, false),
    ] {
        let router = s3search::http::router_with_cold_limit(
            api.metrics(),
            verifier.clone(),
            resolver.clone(),
            limit,
        );
        assert_eq!(router.is_ok(), valid, "limit {limit}");
    }
    for (waiting, valid) in [(0, true), (16, true), (64, true), (65, false)] {
        let router = s3search::http::router_with_admission_limits(
            api.metrics(),
            verifier.clone(),
            resolver.clone(),
            8,
            waiting,
        );
        assert_eq!(router.is_ok(), valid, "waiting limit {waiting}");
    }
}

#[tokio::test(start_paused = true)]
async fn admission_precedes_body_buffering_and_cancellation_releases_capacity() {
    use s3search::http::HttpCapacityRejection;
    let (api, verifier, _) = fixture();
    let resolver = Arc::new(s3search::api::resolver::FileTenantResolver::new(
        verifier.clone(),
        api.clone(),
    ));
    for limit in [0, 8, 16] {
        let app = s3search::http::router_with_admission_limits(
            api.metrics(),
            verifier.clone(),
            resolver.clone(),
            8,
            limit,
        )
        .unwrap();
        check_capacity(app, limit).await;
    }

    async fn check_capacity(app: axum::Router, limit: usize) {
        let entered = Arc::new(tokio::sync::Semaphore::new(0));
        let mut tasks = Vec::new();
        if limit == 0 {
            signed_demo::create_index(&app).await;
            signed_demo::put(&app).await;
        }
        for slot in 0..16 {
            if slot == 14 {
                entered.acquire_many(14).await.unwrap().forget();
                for path in ["/QueryVectors", "/GetVectors"] {
                    let body = if path == "/GetVectors" {
                        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":["near"],"returnData":true}"#
                    } else {
                        r#"{"vectorBucketName":"demo-bucket","indexName":"demo-index","queryVector":{"float32":[1,0]},"topK":1}"#
                    };
                    let result = app.clone().oneshot(signed(path, body)).await.unwrap();
                    assert_eq!(result.status(), 200);
                    let body = to_bytes(result.into_body(), 65536).await.unwrap();
                    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(json["vectors"][0]["key"], "near");
                    if path == "/GetVectors" {
                        assert_eq!(
                            json["vectors"][0]["data"]["float32"],
                            serde_json::json!([1.0, 0.0])
                        );
                    }
                }
                assert_eq!(
                    app.clone()
                        .oneshot(Request::post("/PutVectors").body(Body::empty()).unwrap())
                        .await
                        .unwrap()
                        .status(),
                    429
                );
            }
            let entered = entered.clone();
            let mut announced = false;
            let stream = futures::stream::poll_fn(move |_| {
                if !announced {
                    entered.add_permits(1);
                    announced = true;
                }
                std::task::Poll::<Option<std::result::Result<bytes::Bytes, std::io::Error>>>::Pending
            });
            let request = Request::builder()
                .method("POST")
                .uri(if slot < 14 {
                    "/PutVectors"
                } else if slot == 14 {
                    "/QueryVectors"
                } else {
                    "/GetVectors"
                })
                .body(Body::from_stream(stream))
                .unwrap();
            let app = app.clone();
            tasks.push(tokio::spawn(
                async move { app.oneshot(request).await.unwrap() },
            ));
        }
        entered.acquire_many(2).await.unwrap().forget();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/CreateVectorBucket")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 429);
        assert_eq!(
            response.headers()["x-amzn-errortype"],
            "TooManyRequestsException"
        );
        assert_eq!(
            response.extensions().get::<HttpCapacityRejection>(),
            Some(&HttpCapacityRejection::Busy)
        );
        let query = || {
            Box::pin(
                app.clone()
                    .oneshot(Request::post("/QueryVectors").body(Body::empty()).unwrap()),
            )
        };
        let mut waiting: Vec<_> = (0..limit).map(|_| query()).collect();
        for request in &mut waiting {
            assert!(futures::poll!(request).is_pending());
        }
        let rejected = query().await.unwrap();
        assert_eq!(rejected.status(), 429);
        assert_eq!(
            rejected.extensions().get::<HttpCapacityRejection>(),
            Some(&HttpCapacityRejection::QueueFull)
        );
        if limit == 0 {
            for task in tasks {
                task.abort();
                assert!(task.await.unwrap_err().is_cancelled());
            }
            return;
        }
        drop(waiting.pop().unwrap());
        let mut replacement = query();
        assert!(futures::poll!(&mut replacement).is_pending());
        tokio::time::advance(std::time::Duration::from_millis(5)).await;
        let expired = replacement.await.unwrap();
        assert_eq!(expired.status(), 429);
        assert_eq!(
            expired.extensions().get::<HttpCapacityRejection>(),
            Some(&HttpCapacityRejection::WaitExpired)
        );
        for request in waiting {
            assert_eq!(request.await.unwrap().status(), 429);
        }
        let mut waiting = query();
        assert!(futures::poll!(&mut waiting).is_pending());
        for task in tasks {
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
        }
        // Released HTTP capacity allows the waiting request to reach authentication.
        assert_eq!(waiting.await.unwrap().status(), 403);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/CreateVectorBucket")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), 403);
    }
}

#[tokio::test]
async fn absolute_form_target_cannot_bypass_origin_form_signature_contract() {
    let (api, verifier, catalog) = fixture();
    let mut request = signed(
        "/CreateVectorBucket",
        r#"{"vectorBucketName":"synthetic-bucket"}"#,
    );
    *request.uri_mut() = "http://different-authority/CreateVectorBucket"
        .parse()
        .unwrap();
    let response = s3search::http::router(api, verifier)
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    assert!(
        catalog
            .get_bucket("synthetic", "synthetic-bucket")
            .await
            .is_err()
    );
}

#[path = "http_compatibility/signed_demo.rs"]
mod signed_demo;

#[tokio::test]
async fn signed_vector_demo_survives_reopening_the_object_backed_api() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let namespace = "signed_demo_slots";
    let reopen = || {
        let metadata = Arc::new(
            s3search::metadata::object::ObjectMetadata::new(backend.clone(), namespace, None)
                .unwrap(),
        );
        let catalog = Arc::new(
            s3search::catalog::ObjectCatalog::new(
                backend.clone(),
                namespace,
                None,
                metadata.clone(),
            )
            .unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
        let (api, verifier) =
            fixture_with_engine(catalog.clone(), Engine::new(metadata.clone(), blobs));
        (s3search::http::router(api, verifier), metadata, catalog)
    };
    let (app, metadata, catalog) = reopen();
    signed_demo::create_index(&app).await;
    signed_demo::put(&app).await;
    let expected =
        serde_json::json!({"vectors":[{"key":"near"},{"key":"far"}],"distanceMetric":"euclidean"});
    assert_eq!(signed_demo::query(&app).await, expected);
    let index = catalog
        .get_index("synthetic", "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let snapshot = metadata.snapshot(&index).await.unwrap();
    assert!(snapshot.slot_cut.is_some());
    assert!(snapshot.wal.iter().all(|wal| wal.slot.is_some()));
    assert_eq!(signed_demo::query(&reopen().0).await, expected);
}

#[tokio::test]
async fn signed_object_listing_expires_at_one_deadline_after_restart() {
    let backend = Arc::new(object_store::memory::InMemory::new());
    let start = 1_000_000;
    let clock = Arc::new(ListingClock(AtomicU64::new(start)));
    let reopen = || {
        let namespace = "signed_object_listing";
        let metadata = Arc::new(
            s3search::metadata::object::ObjectMetadata::new(backend.clone(), namespace, None)
                .unwrap(),
        );
        let catalog = Arc::new(
            s3search::catalog::ObjectCatalog::with_clock(
                backend.clone(),
                namespace,
                None,
                metadata.clone(),
                clock.clone(),
            )
            .unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(backend.clone()));
        let (api, verifier) =
            fixture_with_engine(catalog.clone(), Engine::new(metadata.clone(), blobs));
        (s3search::http::router(api, verifier), catalog)
    };

    async fn page(
        app: &axum::Router,
        next_token: Option<&str>,
    ) -> (axum::http::StatusCode, serde_json::Value) {
        let request = match next_token {
            Some(token) => serde_json::json!({"maxResults":1, "nextToken":token}),
            None => serde_json::json!({"maxResults":1}),
        };
        let response = app
            .clone()
            .oneshot(signed("/ListVectorBuckets", &request.to_string()))
            .await
            .unwrap();
        let status = response.status();
        let body =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        (status, body)
    }

    let (app, _) = reopen();
    for name in ["first-bucket", "second-bucket", "third-bucket"] {
        let request = serde_json::json!({"vectorBucketName":name}).to_string();
        let response = app
            .clone()
            .oneshot(signed("/CreateVectorBucket", &request))
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "create {name}");
    }
    let (status, first) = page(&app, None).await;
    assert_eq!(status, 200);
    assert_eq!(
        first["vectorBuckets"][0]["vectorBucketName"],
        "first-bucket"
    );
    let first_token = first["nextToken"].as_str().unwrap().to_owned();
    let deadline = start + s3v_catalog::LISTING_TTL_MS;
    clock.0.store(deadline - 1, Ordering::SeqCst);

    let (app, _) = reopen();
    let (status, second) = page(&app, Some(&first_token)).await;
    assert_eq!(status, 200);
    assert_eq!(
        second["vectorBuckets"][0]["vectorBucketName"],
        "second-bucket"
    );
    let second_token = second["nextToken"].as_str().unwrap().to_owned();
    clock.0.store(deadline, Ordering::SeqCst);
    for token in [first_token, second_token] {
        let (status, error) = page(&app, Some(&token)).await;
        assert_eq!(status, 400);
        assert_eq!(
            error["message"],
            "Invalid or unsupported catalog request or pagination token"
        );
    }

    // Expiry ends only this continuation. A deliberate new walk reauthenticates
    // the current Root and starts with its own deadline instead of hanging.
    let (status, fresh) = page(&app, None).await;
    assert_eq!(status, 200);
    assert_eq!(
        fresh["vectorBuckets"][0]["vectorBucketName"],
        "first-bucket"
    );
}

#[path = "http_compatibility/tenant_burst.rs"]
mod tenant_burst;

#[path = "http_compatibility/resolver_refresh.rs"]
mod resolver_refresh;

#[cfg(target_os = "linux")]
#[path = "support/linux_clock.rs"]
mod linux_clock;
#[cfg(target_os = "linux")]
use linux_clock::clock_ns;

#[path = "http_compatibility/writer_routes.rs"]
mod writer_routes;
