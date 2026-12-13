use super::*;
use crate::{
    Error,
    api::ApiConfig,
    auth::LocalCredential,
    catalog::{Catalog, MemoryCatalog},
    engine::Engine,
    metadata::memory::MemoryMetadata,
    storage::ObjectStoreBlob,
};
use axum::http::{StatusCode, Version};
use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};
use std::{io, time::Duration};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::watch,
};
use tower::ServiceExt;

#[tokio::test(start_paused = true)]
async fn accept_retry_recovers_from_transient_errors() {
    let started = tokio::time::Instant::now();
    let mut attempts = 0;
    let accepted = accept_with_retry(|| {
        attempts += 1;
        std::future::ready(if attempts < 3 {
            Err(io::ErrorKind::ConnectionAborted.into())
        } else {
            Ok(42)
        })
    })
    .await;
    assert_eq!(accepted.unwrap(), 42);
    assert_eq!(attempts, 3);
    assert_eq!(started.elapsed(), Duration::from_millis(75));
}

#[tokio::test(start_paused = true)]
async fn accept_retry_reports_persistent_error_after_bounded_backoff() {
    let started = tokio::time::Instant::now();
    let mut attempts = 0;
    let result = accept_with_retry(|| {
        attempts += 1;
        std::future::ready(Err::<(), _>(io::ErrorKind::Other.into()))
    })
    .await;
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Other);
    assert_eq!(attempts, 6);
    assert_eq!(started.elapsed(), Duration::from_millis(775));
}

#[tokio::test]
async fn pod_network_bind_requires_separate_opt_in() {
    assert!(HttpBind::from_flags(false, false).is_err());
    assert!(HttpBind::from_flags(true, true).is_err());
    let wildcard = "0.0.0.0:0".parse().unwrap();
    assert!(
        ApiServer::bind_router(wildcard, true, Router::new())
            .await
            .is_err()
    );
    let server = ApiServer::bind_listener(
        wildcard,
        HttpBind::from_flags(false, true).unwrap(),
        Router::new(),
        true,
        DEFAULT_CONNECTIONS,
    )
    .await
    .unwrap();
    assert!(server.local_addr().ip().is_unspecified());
    server.shutdown().await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn connection_age_drains_an_active_response() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let entered = Arc::new(tokio::sync::Notify::new());
    let finish = Arc::new(tokio::sync::Notify::new());
    let app = Router::new().route(
        "/",
        any({
            let entered = entered.clone();
            let finish = finish.clone();
            move || async move {
                entered.notify_one();
                finish.notified().await;
                "query finished"
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let (socket, _) = listener.accept().await.unwrap();
    let (_drain, receiver) = watch::channel(false);
    let server = tokio::spawn(serve_connection(socket, app, true, receiver));
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    entered.notified().await;
    tokio::time::advance(super::http_common::CONNECTION_MAX_AGE_MAX + Duration::from_millis(1))
        .await;
    tokio::task::yield_now().await;
    assert!(!server.is_finished(), "active request was interrupted");
    finish.notify_one();
    let mut response = String::new();
    client.read_to_string(&mut response).await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
    assert!(response.ends_with("query finished"), "{response}");
    assert!(server.await.unwrap());
}

#[tokio::test(start_paused = true)]
async fn listener_shutdown_allows_an_admitted_request_to_finish() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let entered = Arc::new(tokio::sync::Notify::new());
    let finish = Arc::new(tokio::sync::Notify::new());
    let app = Router::new().route(
        "/",
        any({
            let entered = entered.clone();
            let finish = finish.clone();
            move || async move {
                entered.notify_one();
                finish.notified().await;
                "finished during shutdown"
            }
        }),
    );
    let mut server = ApiServer::bind_listener(
        "127.0.0.1:0".parse().unwrap(),
        HttpBind::Loopback,
        app,
        true,
        DEFAULT_CONNECTIONS,
    )
    .await
    .unwrap();
    let mut client = TcpStream::connect(server.local_addr()).await.unwrap();
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    entered.notified().await;
    server.stop.take().unwrap().send(()).unwrap();
    server.wait_for_listener_loss().await;
    assert!(!server.task.as_ref().unwrap().is_finished());
    let stopping = tokio::spawn(server.shutdown_for_handoff());
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_secs(10)).await;
    tokio::task::yield_now().await;
    finish.notify_one();
    let mut response = String::new();
    client.read_to_string(&mut response).await.unwrap();
    assert!(response.ends_with("finished during shutdown"), "{response}");
    stopping.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn handoff_rejects_a_forced_http_drain() {
    use tokio::io::AsyncWriteExt;

    let entered = Arc::new(tokio::sync::Notify::new());
    let app = Router::new().route(
        "/",
        any({
            let entered = entered.clone();
            move || async move {
                entered.notify_one();
                std::future::pending::<&'static str>().await
            }
        }),
    );
    let mut server = ApiServer::bind_listener(
        "127.0.0.1:0".parse().unwrap(),
        HttpBind::Loopback,
        app,
        true,
        DEFAULT_CONNECTIONS,
    )
    .await
    .unwrap();
    let mut client = TcpStream::connect(server.local_addr()).await.unwrap();
    client
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    entered.notified().await;
    server.stop.take().unwrap().send(()).unwrap();
    server.wait_for_listener_loss().await;
    assert!(matches!(
        server.shutdown_for_handoff().await,
        Err(Error::Dependency(message)) if message == "writer handoff HTTP drain did not finish"
    ));
}

#[test]
fn configured_http_limits_preserve_resident_headroom() {
    let limits = HttpLimits {
        connections: 128,
        requests: 96,
        reserved_vector_reads: 2,
        cold_requests: 64,
        waiting_queries: 0,
    };
    assert!(limits.validate().is_ok());
    assert!(
        HttpLimits {
            cold_requests: limits.requests,
            ..limits
        }
        .validate()
        .is_err()
    );
    assert!(
        HttpLimits {
            connections: limits.requests - 1,
            ..limits
        }
        .validate()
        .is_err()
    );
    assert!(
        HttpLimits {
            waiting_queries: limits.connections + 1,
            ..limits
        }
        .validate()
        .is_err()
    );
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn mac(key: &[u8], input: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
    mac.update(input.as_bytes());
    mac.finalize().into_bytes().to_vec()
}
fn signed(path: &str, guard: Option<&str>) -> Request<Body> {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let body = r#"{"vectorBucketName":"synthetic-bucket"}"#;
    let names = if guard.is_some() {
        "content-type;host;x-amz-date;x-s3search-expected-resource-id"
    } else {
        "content-type;host;x-amz-date"
    };
    let extra = guard.map_or(String::new(), |id| {
        format!("x-s3search-expected-resource-id:{id}\n")
    });
    let canonical = format!(
        "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{stamp}\n{extra}\n{names}\n{}",
        hex(&Sha256::digest(body.as_bytes()))
    );
    let scope = format!("{date}/us-east-1/s3vectors/aws4_request");
    let string = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let key = mac(
        &mac(
            &mac(
                &mac(b"AWS4synthetic-secret-only-for-http-test", &date),
                "us-east-1",
            ),
            "s3vectors",
        ),
        "aws4_request",
    );
    let mut request = Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("x-amz-date", stamp)
        .header(
            "authorization",
            format!(
                "AWS4-HMAC-SHA256 Credential=SYNTHETICHTTP/{scope}, SignedHeaders={names}, Signature={}",
                hex(&mac(&key, &string))
            ),
        );
    if let Some(guard) = guard {
        request = request.header("x-s3search-expected-resource-id", guard);
    }
    request.body(Body::from(body)).unwrap()
}
fn fixture(read_only: bool) -> (Router, Arc<MemoryCatalog>) {
    let metadata = Arc::new(MemoryMetadata::new());
    let catalog = Arc::new(MemoryCatalog::new(metadata.clone()));
    let engine = Arc::new(Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        ))),
    ));
    let api = Arc::new(
        Api::new(
            engine,
            catalog.clone(),
            ApiConfig {
                region: "us-east-1".into(),
                account_id: "000000000000".into(),
                writer_owner: "http".into(),
            },
        )
        .unwrap(),
    );
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-east-1".into(),
            vec![LocalCredential {
                access_key: "SYNTHETICHTTP".into(),
                secret_key: "synthetic-secret-only-for-http-test".into(),
                tenant: "synthetic".into(),
            }],
        )
        .unwrap(),
    );
    let resolver = Arc::new(FileTenantResolver::new(verifier.clone(), api.clone()));
    (
        router_with_limits(
            api.metrics(),
            verifier,
            resolver,
            HttpLimits::default(),
            read_only,
        ),
        catalog,
    )
}

#[tokio::test]
async fn reader_accepts_only_signed_vector_reads() {
    let (reader, _) = fixture(true);
    for path in [
        "/PutVectors",
        "/DeleteVectors",
        "/CreateVectorBucket",
        "/ListVectors",
    ] {
        let result = reader.clone().oneshot(signed(path, None)).await.unwrap();
        assert_eq!(result.status(), 403, "{path}");
    }
    for path in ["/GetVectors", "/QueryVectors"] {
        // The synthetic payload omits indexName and reaches API validation.
        let result = reader.clone().oneshot(signed(path, None)).await.unwrap();
        assert_eq!(result.status(), 400, "{path}");
    }
}

#[tokio::test(start_paused = true)]
async fn signed_listener_times_out_incomplete_body_before_dispatch() {
    let (app, catalog) = fixture(false);
    let (parts, _) = signed("/CreateVectorBucket", None).into_parts();
    let body = Body::from_stream(futures::stream::pending::<
        std::result::Result<bytes::Bytes, std::io::Error>,
    >());
    let response = app.oneshot(Request::from_parts(parts, body)).await.unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert!(
        catalog
            .get_bucket("synthetic", "synthetic-bucket")
            .await
            .is_err()
    );
}

#[tokio::test]
async fn pod_listener_closes_an_incomplete_header() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (app, _) = fixture(false);
    let server = ApiServer::bind_listener(
        "0.0.0.0:0".parse().unwrap(),
        HttpBind::Pod,
        app,
        true,
        DEFAULT_CONNECTIONS,
    )
    .await
    .unwrap();
    let mut client = TcpStream::connect(("127.0.0.1", server.local_addr().port()))
        .await
        .unwrap();
    client
        .write_all(b"POST /CreateVectorBucket HTTP/1.1\r\nHost: ")
        .await
        .unwrap();
    let mut bytes = Vec::new();
    tokio::time::timeout(
        HEADER_DEADLINE + Duration::from_secs(3),
        client.read_to_end(&mut bytes),
    )
    .await
    .expect("incomplete headers exceeded the listener deadline")
    .unwrap();
    assert!(!bytes.starts_with(b"HTTP/1.1 200"));
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn signed_resource_guard_crosses_http_and_preserves_replacement() {
    let (app, catalog) = fixture(false);
    let created = app
        .clone()
        .oneshot(signed("/CreateVectorBucket", None))
        .await
        .unwrap();
    assert_eq!(created.status(), 200);
    let old = created.headers()["x-s3search-resource-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let deleted = app
        .clone()
        .oneshot(signed("/DeleteVectorBucket", Some(&old)))
        .await
        .unwrap();
    assert_eq!(deleted.status(), 200);
    assert_eq!(deleted.headers()["x-s3search-resource-id"], old);
    let fresh = app
        .clone()
        .oneshot(signed("/CreateVectorBucket", None))
        .await
        .unwrap();
    assert_eq!(fresh.status(), 200);
    let fresh = fresh.headers()["x-s3search-resource-id"]
        .to_str()
        .unwrap()
        .to_owned();
    assert_ne!(old, fresh);
    let retry = app
        .clone()
        .oneshot(signed("/DeleteVectorBucket", Some(&old)))
        .await
        .unwrap();
    assert_eq!(retry.status(), 200);
    assert_eq!(retry.headers()["x-s3search-resource-id"], old);
    for tampered in [false, true] {
        let mut request = if tampered {
            signed("/DeleteVectorBucket", Some(&old))
        } else {
            signed("/DeleteVectorBucket", None)
        };
        request
            .headers_mut()
            .insert("x-s3search-expected-resource-id", fresh.parse().unwrap());
        let denied = app.clone().oneshot(request).await.unwrap();
        assert_eq!(denied.status(), 403, "tampered={tampered}");
        assert!(!denied.headers().contains_key("x-s3search-resource-id"));
    }
    assert_eq!(
        catalog
            .get_bucket("synthetic", "synthetic-bucket")
            .await
            .unwrap()
            .id,
        fresh
    );
}

#[test]
fn http2_authority_uri_validation_and_virtual_host_injection_contract() {
    // HTTP/1.1 absolute-URI remains rejected with 403.
    let (h1_abs, _) = Request::builder()
        .method("GET")
        .uri("http://127.0.0.1:8081/v1/namespaces")
        .version(Version::HTTP_11)
        .body(Body::empty())
        .unwrap()
        .into_parts();
    assert_eq!(
        validate_and_collect_headers(&h1_abs, "req-1")
            .unwrap_err()
            .status(),
        403
    );

    // HTTP/2 authority URI without Host synthesizes virtual host header.
    let (h2_abs, _) = Request::builder()
        .method("GET")
        .uri("https://api.example.com:8443/v1/namespaces")
        .version(Version::HTTP_2)
        .body(Body::empty())
        .unwrap()
        .into_parts();
    let headers = validate_and_collect_headers(&h2_abs, "req-2").unwrap();
    assert!(
        headers
            .iter()
            .any(|(k, v)| k == "host" && v == "api.example.com:8443")
    );

    // HTTP/2 mismatched Host header or userinfo in :authority is rejected with 403.
    let (h2_mismatch, _) = Request::builder()
        .method("GET")
        .uri("http://api.example.com/v1/namespaces")
        .version(Version::HTTP_2)
        .header("host", "evil.example.com")
        .body(Body::empty())
        .unwrap()
        .into_parts();
    assert_eq!(
        validate_and_collect_headers(&h2_mismatch, "req-3")
            .unwrap_err()
            .status(),
        403
    );

    let (h2_userinfo, _) = Request::builder()
        .method("GET")
        .uri("http://user@api.example.com/v1/namespaces")
        .version(Version::HTTP_2)
        .body(Body::empty())
        .unwrap()
        .into_parts();
    assert_eq!(
        validate_and_collect_headers(&h2_userinfo, "req-4")
            .unwrap_err()
            .status(),
        403
    );
}

#[test]
fn jittered_connection_max_age_stays_within_bounds() {
    assert_eq!(CONNECTION_MAX_AGE, Duration::from_secs(300));
    assert!(super::http_common::CONNECTION_MAX_AGE_MIN < CONNECTION_MAX_AGE);
    assert!(CONNECTION_MAX_AGE < super::http_common::CONNECTION_MAX_AGE_MAX);
    let mut samples = std::collections::BTreeSet::new();
    for _ in 0..256 {
        let age = super::http_common::jittered_connection_max_age();
        assert!(
            age >= super::http_common::CONNECTION_MAX_AGE_MIN
                && age <= super::http_common::CONNECTION_MAX_AGE_MAX,
            "jittered connection max age {age:?} outside [255s, 345s]"
        );
        assert!(
            age >= Duration::from_secs(255) && age <= Duration::from_secs(345),
            "jittered connection max age {age:?} outside [255s, 345s]"
        );
        samples.insert(age);
    }
    assert!(
        samples.len() > 1,
        "jittered max age must vary across samples"
    );
}
