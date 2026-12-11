use s3search::{
    Error, Result,
    metrics::{Metrics, MetricsServer, Operation},
};
use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
fn address() -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
}
async fn request(address: SocketAddr, bytes: &[u8]) -> String {
    tokio::time::timeout(Duration::from_secs(3), async {
        let mut socket = TcpStream::connect(address).await.unwrap();
        socket.write_all(bytes).await.unwrap();
        let mut response = Vec::new();
        let result = socket.read_to_end(&mut response).await;
        if let Err(error) = result {
            assert!(
                error.kind() == std::io::ErrorKind::ConnectionReset && !response.is_empty(),
                "unexpected response read error"
            );
        }
        let text = String::from_utf8(response).unwrap();
        let (headers, body) = text.split_once("\r\n\r\n").expect("complete HTTP headers");
        let declared = headers
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length: "))
            .expect("declared response length")
            .parse::<usize>()
            .unwrap();
        assert_eq!(
            body.len(),
            declared,
            "response must be complete even if close resets TCP"
        );
        text
    })
    .await
    .expect("metrics request deadline")
}
async fn scrape(address: SocketAddr) -> String {
    request(address, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").await
}
#[tokio::test]
async fn metrics_http_records_fixed_outcomes_histogram_inflight_and_cancellation() {
    let metrics = Arc::new(Metrics::default());
    let server = MetricsServer::bind(address(), metrics.clone())
        .await
        .unwrap();
    let active = metrics.start(Operation::Read);
    let before = scrape(server.local_addr()).await;
    assert!(before.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(before.contains("Content-Type: text/plain; version=0.0.4"));
    assert!(before.contains("s3search_operations_inflight{operation=\"read\"} 1\n"));
    active.finish(&Ok::<(), Error>(()));
    let categories: Vec<(&str, Error)> = vec![
        ("invalid", Error::Invalid("synthetic_tenant_secret".into())),
        ("not_found", Error::NotFound),
        ("already_exists", Error::AlreadyExists),
        ("unauthorized", Error::Unauthorized),
        ("fenced", Error::Fenced),
        ("generation_conflict", Error::GenerationConflict),
        ("idempotency_conflict", Error::IdempotencyConflict),
        ("capacity", Error::Capacity("synthetic_document_key".into())),
        ("corrupt", Error::Corrupt("synthetic_user_text".into())),
        (
            "dependency",
            Error::Dependency("synthetic_credential_url".into()),
        ),
        #[cfg(feature = "lexical-search")]
        (
            "dependency",
            Error::TextIndex {
                source: tantivy::TantivyError::InvalidArgument("synthetic_tantivy_secret".into()),
            },
        ),
        ("unknown_outcome", Error::UnknownOutcome),
        (
            "invalid",
            Error::Json(serde_json::from_str::<serde_json::Value>("bad").unwrap_err()),
        ),
    ];
    for (_, error) in categories {
        let result: Result<()> = Err(error);
        metrics.start(Operation::Apply).finish(&result);
    }
    drop(metrics.start(Operation::Read));
    let text = scrape(server.local_addr()).await;
    assert!(text.contains("s3search_operations_total{operation=\"read\",outcome=\"ok\"} 1\n"));
    assert!(
        text.contains("s3search_operations_total{operation=\"read\",outcome=\"cancelled\"} 1\n")
    );
    assert!(
        text.contains("s3search_operations_total{operation=\"apply\",outcome=\"invalid\"} 2\n")
    );
    for outcome in [
        "not_found",
        "already_exists",
        "unauthorized",
        "fenced",
        "generation_conflict",
        "idempotency_conflict",
        "capacity",
        "corrupt",
        "unknown_outcome",
    ] {
        assert!(
            text.contains(&format!(
                "s3search_operations_total{{operation=\"apply\",outcome=\"{outcome}\"}} 1\n"
            )),
            "{outcome}"
        );
    }
    let expected_dependency = if cfg!(feature = "lexical-search") {
        2
    } else {
        1
    };
    assert!(text.contains(&format!(
        "s3search_operations_total{{operation=\"apply\",outcome=\"dependency\"}} {expected_dependency}\n"
    )));
    assert!(text.contains("# TYPE s3search_operation_duration_seconds histogram\n"));
    assert!(text.contains(
        "s3search_operation_duration_seconds_bucket{operation=\"read\",le=\"+Inf\"} 2\n"
    ));
    assert!(text.contains("s3search_operation_duration_seconds_count{operation=\"read\"} 2\n"));
    assert!(text.contains("s3search_operation_duration_seconds_sum{operation=\"read\"}"));
    assert!(text.contains("s3search_operations_inflight{operation=\"read\"} 0\n"));
    for forbidden in ["tenant=", "key=", "request_id=", "synthetic_", "credential"] {
        assert!(!text.contains(forbidden), "{forbidden}");
    }
    let addr = server.local_addr();
    server.shutdown().await.unwrap();
    assert!(TcpStream::connect(addr).await.is_err());
}
#[tokio::test]
async fn independent_registries_and_cancelled_futures_are_isolated() {
    let left = Arc::new(Metrics::default());
    let right = Arc::new(Metrics::default());
    let entered = Arc::new(tokio::sync::Semaphore::new(0));
    let blocked = {
        let metrics = left.clone();
        let entered = entered.clone();
        tokio::spawn(async move {
            let _guard = metrics.start(Operation::Search);
            entered.add_permits(1);
            std::future::pending::<()>().await;
        })
    };
    entered.acquire().await.unwrap().forget();
    blocked.abort();
    assert!(blocked.await.unwrap_err().is_cancelled());
    let first = MetricsServer::bind(address(), left).await.unwrap();
    let second = MetricsServer::bind(address(), right).await.unwrap();
    let metric = "s3search_operations_total{operation=\"search\",outcome=\"cancelled\"}";
    assert!(
        scrape(first.local_addr())
            .await
            .contains(&format!("{metric} 1\n"))
    );
    assert!(
        scrape(second.local_addr())
            .await
            .contains(&format!("{metric} 0\n"))
    );
    first.shutdown().await.unwrap();
    second.shutdown().await.unwrap();
}
#[tokio::test]
async fn metrics_http_bounds_routes_headers_and_slow_clients() {
    let server = MetricsServer::bind(address(), Arc::new(Metrics::default()))
        .await
        .unwrap();
    let addr = server.local_addr();
    for (name, input, status) in [
        (
            "method",
            b"POST /metrics HTTP/1.1\r\n\r\n".as_slice(),
            "405",
        ),
        ("route", b"GET /query HTTP/1.1\r\n\r\n".as_slice(), "404"),
        (
            "version",
            b"GET /metrics HTTP/9.9\r\n\r\n".as_slice(),
            "400",
        ),
        ("malformed", b"GET HTTP/1.1\r\n\r\n".as_slice(), "400"),
    ] {
        let result = request(addr, input).await;
        assert!(result.starts_with(&format!("HTTP/1.1 {status}")), "{name}");
    }
    assert!(
        request(addr, &vec![b'x'; 4097])
            .await
            .starts_with("HTTP/1.1 431")
    );
    // The externally visible close is the deadline event; no guessed sleeps.
    let mut slow = TcpStream::connect(addr).await.unwrap();
    slow.write_all(b"GET /metrics HTTP/1.1\r\n").await.unwrap();
    let mut byte = [0];
    let read = tokio::time::timeout(Duration::from_secs(3), slow.read(&mut byte))
        .await
        .expect("slow client must close within bound");
    assert!(matches!(read, Ok(0) | Err(_)));
    server.shutdown().await.unwrap();
}
#[tokio::test]
async fn exporter_caps_clients_and_drop_closes_idle_connections() {
    let server = MetricsServer::bind(address(), Arc::new(Metrics::default()))
        .await
        .unwrap();
    let addr = server.local_addr();
    let mut held = Vec::new();
    for _ in 0..8 {
        let mut socket = TcpStream::connect(addr).await.unwrap();
        socket
            .write_all(b"GET /metrics HTTP/1.1\r\n")
            .await
            .unwrap();
        held.push(socket);
    }
    let busy = request(addr, b"GET /metrics HTTP/1.1\r\n\r\n").await;
    assert!(busy.starts_with("HTTP/1.1 503"));
    drop(server);
    for mut socket in held {
        let mut byte = [0];
        let closed = tokio::time::timeout(Duration::from_secs(3), socket.read(&mut byte))
            .await
            .expect("drop closes active clients");
        assert!(matches!(closed, Ok(0) | Err(_)));
    }
    assert!(TcpStream::connect(addr).await.is_err());
}

#[tokio::test]
async fn lifecycle_samples_accumulate_zeros_without_overwriting_or_identity_labels() {
    let metrics = Arc::new(Metrics::default());
    let server = MetricsServer::bind(address(), metrics.clone())
        .await
        .unwrap();
    let before = scrape(server.local_addr()).await;
    for name in [
        "s3search_indexing_lag_mutations",
        "s3search_snapshot_pins",
        "s3search_gc_plan_candidates",
    ] {
        assert!(before.contains(&format!("{name}_count 0\n")), "{name}");
    }
    let shared = metrics.as_ref().clone();
    shared.observe_lifecycle(7, 2, 1, 3, 5);
    metrics.observe_lifecycle(0, 0, 0, 0, 0);
    metrics.observe_lifecycle(1, 4, 2, 1, 0);
    let observed = scrape(server.local_addr()).await;
    for (name, sum, zero_count) in [
        ("s3search_indexing_lag_mutations", 8, 1),
        ("s3search_snapshot_pins", 4, 1),
        ("s3search_gc_plan_candidates", 5, 2),
    ] {
        assert!(observed.contains(&format!("{name}_count 3\n")), "{name}");
        assert!(observed.contains(&format!("{name}_sum {sum}\n")), "{name}");
        assert!(
            observed.contains(&format!("{name}_bucket{{le=\"0\"}} {zero_count}\n")),
            "{name}"
        );
    }
    for (state, sum) in [("queued", 6), ("running", 3)] {
        assert!(
            observed.contains(&format!(
                "s3search_job_backlog_count{{state=\"{state}\"}} 3\n"
            )),
            "{state}"
        );
        assert!(
            observed.contains(&format!(
                "s3search_job_backlog_sum{{state=\"{state}\"}} {sum}\n"
            )),
            "{state}"
        );
        assert!(
            observed.contains(&format!(
                "s3search_job_backlog_bucket{{state=\"{state}\",le=\"0\"}} 1\n"
            )),
            "{state}"
        );
    }
    for forbidden in ["tenant=", "index=", "job_id=", "pin_id=", "request_id="] {
        assert!(!observed.contains(forbidden), "{forbidden}");
    }
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn lifecycle_operations_record_fixed_outcomes_in_isolated_registries() {
    let metrics = Arc::new(Metrics::default());
    let isolated = MetricsServer::bind(address(), Arc::new(Metrics::default()))
        .await
        .unwrap();
    for (operation, result) in [
        (Operation::EnqueueJob, Ok(())),
        (Operation::RunJob, Err(Error::Fenced)),
        (Operation::PinSnapshot, Err(Error::LeaseExpired)),
        (Operation::ReleasePin, Err(Error::UnknownOutcome)),
        (
            Operation::GcPlan,
            Err(Error::Corrupt("synthetic_private_object".into())),
        ),
    ] {
        metrics.start(operation).finish(&result);
    }
    drop(metrics.start(Operation::RunJob));
    let server = MetricsServer::bind(address(), metrics).await.unwrap();
    let observed = scrape(server.local_addr()).await;
    let untouched = scrape(isolated.local_addr()).await;
    for (operation, outcome) in [
        ("enqueue_job", "ok"),
        ("run_job", "fenced"),
        ("run_job", "cancelled"),
        ("pin_snapshot", "lease_expired"),
        ("release_pin", "unknown_outcome"),
        ("gc_plan", "corrupt"),
    ] {
        let metric =
            format!("s3search_operations_total{{operation=\"{operation}\",outcome=\"{outcome}\"}}");
        assert!(
            observed.contains(&format!("{metric} 1\n")),
            "{operation}/{outcome}"
        );
        assert!(
            untouched.contains(&format!("{metric} 0\n")),
            "{operation}/{outcome}"
        );
        assert!(
            observed.contains(&format!(
                "s3search_operations_inflight{{operation=\"{operation}\"}} 0\n"
            )),
            "{operation}"
        );
    }
    assert!(!observed.contains("synthetic_private_object"));
    server.shutdown().await.unwrap();
    isolated.shutdown().await.unwrap();
}

#[tokio::test]
async fn concurrent_lifecycle_samples_accumulate_in_one_registry() {
    let metrics = Arc::new(Metrics::default());
    let barrier = Arc::new(tokio::sync::Barrier::new(8));
    let mut workers = Vec::new();
    for lag in 0..8 {
        let metrics = metrics.clone();
        let barrier = barrier.clone();
        workers.push(tokio::spawn(async move {
            barrier.wait().await;
            metrics.observe_lifecycle(lag, 1, 2, 3, 4);
        }));
    }
    for worker in workers {
        worker.await.unwrap();
    }
    let server = MetricsServer::bind(address(), metrics).await.unwrap();
    let observed = scrape(server.local_addr()).await;
    for line in [
        "s3search_indexing_lag_mutations_count 8\n",
        "s3search_indexing_lag_mutations_sum 28\n",
        "s3search_job_backlog_sum{state=\"queued\"} 8\n",
        "s3search_job_backlog_sum{state=\"running\"} 16\n",
        "s3search_snapshot_pins_sum 24\n",
        "s3search_gc_plan_candidates_sum 32\n",
    ] {
        assert!(observed.contains(line), "{line}");
    }
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn worker_and_reclamation_metrics_distinguish_samples_calls_and_confirmed_deletes() {
    let metrics = Arc::new(Metrics::default());
    let server = MetricsServer::bind(address(), metrics.clone())
        .await
        .unwrap();
    metrics.observe_worker_state(9, 1, 2, 3);
    metrics
        .start(Operation::ReapReaders)
        .finish(&Ok::<(), Error>(()));
    metrics.observe_deleted_objects(0);
    metrics
        .start(Operation::WorkerTick)
        .finish(&Ok::<(), Error>(()));
    metrics
        .start(Operation::Compact)
        .finish(&Ok::<(), Error>(()));
    metrics
        .start(Operation::RetireManifests)
        .finish(&Err::<(), Error>(Error::GenerationConflict));
    metrics
        .start(Operation::DeleteRetired)
        .finish(&Err::<(), Error>(Error::UnknownOutcome));
    let before = scrape(server.local_addr()).await;
    for line in [
        "s3search_operations_total{operation=\"reap_readers\",outcome=\"ok\"} 1\n",
        "s3search_indexing_lag_mutations_count 1\n",
        "s3search_gc_plan_candidates_count 0\n",
        "s3search_object_deletions_total 0\n",
        "s3search_operations_total{operation=\"worker_tick\",outcome=\"ok\"} 1\n",
        "s3search_operations_total{operation=\"compact\",outcome=\"ok\"} 1\n",
        "s3search_operations_total{operation=\"retire_manifests\",outcome=\"generation_conflict\"} 1\n",
        "s3search_operations_total{operation=\"delete_retired\",outcome=\"unknown_outcome\"} 1\n",
    ] {
        assert!(before.contains(line), "{line}");
    }
    metrics.observe_deleted_objects(2);
    metrics.observe_deleted_objects(1);
    metrics.observe_lifecycle(0, 0, 0, 0, 8);
    let after = scrape(server.local_addr()).await;
    assert!(after.contains("s3search_object_deletions_total 3\n"));
    assert!(after.contains("s3search_gc_plan_candidates_sum 8\n"));
    assert!(after.contains("s3search_gc_plan_candidates_count 1\n"));
    assert!(after.contains("s3search_indexing_lag_mutations_count 2\n"));
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn api_metrics_have_bounded_outcomes_and_cancelled_guards() {
    let metrics = Arc::new(Metrics::default());
    let server = MetricsServer::bind(address(), metrics.clone())
        .await
        .unwrap();
    let guard = metrics.start_api();
    assert!(
        scrape(server.local_addr())
            .await
            .contains("s3search_api_requests_inflight 1\n")
    );
    guard.finish(200);
    for (status, outcome) in [
        (400, "invalid"),
        (403, "unauthorized"),
        (404, "not_found"),
        (409, "conflict"),
        (429, "capacity"),
        (408, "timeout"),
        (503, "dependency"),
        (500, "internal"),
    ] {
        metrics.start_api().finish(status);
        assert!(
            scrape(server.local_addr()).await.contains(&format!(
                "s3search_api_requests_total{{outcome=\"{outcome}\"}} 1\n"
            )),
            "status {status}"
        );
    }
    drop(metrics.start_api());
    let result = scrape(server.local_addr()).await;
    assert!(result.contains("s3search_api_requests_total{outcome=\"cancelled\"} 1\n"));
    assert!(result.contains("s3search_api_request_duration_seconds_count 10\n"));
    assert!(result.contains("s3search_api_requests_inflight 0\n"));
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn policy_metrics_are_fixed_cardinality_complete_cache_observations() {
    use s3search::metrics::{PolicyRpcOperation, PolicyRpcOutcome};
    let metrics = Arc::new(Metrics::default());
    let server = MetricsServer::bind(address(), metrics.clone())
        .await
        .unwrap();
    metrics.observe_admission_snapshot(&s3search::admission::AdmissionSnapshot {
        known_tenants: 2,
        active_leases: 7,
        active_requests: 3,
        refreshes: 1,
    });
    metrics
        .start_policy_rpc(PolicyRpcOperation::Grant)
        .finish(PolicyRpcOutcome::Ok);
    drop(metrics.start_policy_rpc(PolicyRpcOperation::Other));
    let text = scrape(server.local_addr()).await;
    for expected in [
        "s3search_admission_cache_observed{kind=\"known_tenants\"} 2",
        "s3search_admission_cache_observed{kind=\"unexpired_allocations\"} 7",
        "s3search_admission_cache_observed{kind=\"active_requests\"} 3",
        "s3search_admission_cache_observed{kind=\"refreshes\"} 1",
        "s3search_policy_rpc_attempts_total{operation=\"grant\",outcome=\"ok\"} 1",
        "s3search_policy_rpc_attempts_total{operation=\"other\",outcome=\"cancelled\"} 1",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
    metrics.observe_admission_snapshot(&s3search::admission::AdmissionSnapshot {
        known_tenants: 2,
        active_leases: 0,
        active_requests: 0,
        refreshes: 0,
    });
    assert!(
        scrape(server.local_addr())
            .await
            .contains("s3search_admission_cache_observed{kind=\"unexpired_allocations\"} 0")
    );
    server.shutdown().await.unwrap();
}
