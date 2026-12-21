#[allow(unused_imports)]
use super::collectors::{
    AnnQueryWorkspaceCollector, CollectionHook, CollectionPoint, ConditionalOperationCollector,
    DecodedValueCollector, ImmutableIoCollector,
};
#[allow(unused_imports)]
use super::server::{HEADER_LIMIT, classify_request};
#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use prometheus::core::Collector;
#[allow(unused_imports)]
use std::{net::SocketAddr, time::Duration};
#[allow(unused_imports)]
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::Semaphore,
};

#[cfg(test)]
mod snapshot_collection_tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::AtomicUsize,
        mpsc::{Receiver, Sender, channel},
    };

    struct Observer;

    impl s3v_query::snapshot::SnapshotObserver for Observer {
        fn observe_checkpoint_load(&self, _kind: &'static str) {}
        fn observe_centroid_page_lookup(&self, _hit: bool) {}
        fn observe_centroid_page_read(&self, _bytes: usize) {}
        fn observe_compact_page_read(&self, _kind: &'static str) {}
        fn observe_filtered_page_lookup(&self, _hit: bool) {}
        fn observe_centroid_query_route(&self, _route: &'static str) {}
    }

    fn encoded(collector: &dyn Collector) -> String {
        let families = collector.collect();
        let mut bytes = Vec::new();
        TextEncoder::new().encode(&families, &mut bytes).unwrap();
        String::from_utf8(bytes).unwrap()
    }

    async fn receive(receiver: Receiver<()>) {
        tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || receiver.recv_timeout(Duration::from_secs(5))),
        )
        .await
        .expect("collector test synchronization deadline")
        .unwrap()
        .expect("collector test synchronization must receive a signal");
    }

    fn first_sample_hook() -> (CollectionHook, Receiver<()>, Sender<()>) {
        let (sampled_tx, sampled_rx) = channel();
        let (release_tx, release_rx) = channel();
        // Only the first gather consumes this release. Both receive paths are
        // bounded, including the one hidden behind the shared Fn hook.
        let release_rx = Mutex::new(release_rx);
        let samples = Arc::new(AtomicUsize::new(0));
        let hook = Arc::new(move |point| {
            if matches!(point, CollectionPoint::AfterSample)
                && samples.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0
            {
                sampled_tx.send(()).unwrap();
                release_rx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .recv_timeout(Duration::from_secs(5))
                    .expect("first gather must receive its bounded release");
            }
        });
        (hook, sampled_rx, release_tx)
    }

    fn assert_samples(text: &str, family: &str, values: &[(&str, usize)]) {
        for (kind, expected) in values {
            assert!(
                text.contains(&format!("{family}{{kind=\"{kind}\"}} {expected}\n")),
                "missing {family} {kind}={expected}: {text}"
            );
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with(&format!("{family}{{kind=\"")))
                .count(),
            values.len(),
            "unexpected sample cardinality for {family}"
        );
    }

    #[allow(clippy::too_many_arguments)]
    async fn assert_snapshot_overlap(
        collector: Arc<dyn Collector>,
        sampled_rx: Receiver<()>,
        release_first_tx: Sender<()>,
        reserve: impl FnOnce(),
        release: impl FnOnce(),
        family: &str,
        initial: &[(&str, usize)],
        changed: &[(&str, usize)],
    ) {
        let first = {
            let collector = collector.clone();
            tokio::task::spawn_blocking(move || encoded(collector.as_ref()))
        };
        // The first gather has sampled its initial state and cannot switch it.
        receive(sampled_rx).await;
        reserve();
        let second = {
            let collector = collector.clone();
            tokio::task::spawn_blocking(move || encoded(collector.as_ref()))
        };
        // No gather lock may serialize these snapshots. The second can finish
        // while the first is paused, with its own post-reservation values.
        let changed_text = tokio::time::timeout(Duration::from_secs(5), second)
            .await
            .expect("second independent gather join deadline")
            .unwrap();
        assert_samples(&changed_text, family, changed);
        release_first_tx.send(()).unwrap();
        let initial_text = tokio::time::timeout(Duration::from_secs(5), first)
            .await
            .expect("first independent gather join deadline")
            .unwrap();
        assert_samples(&initial_text, family, initial);
        release();
        assert_samples(&encoded(collector.as_ref()), family, initial);
    }

    #[tokio::test]
    async fn overlapping_scrapes_retain_their_own_conditional_occupancy_samples() {
        let operations = Arc::new(Semaphore::new(1));
        let held = Arc::new(Mutex::new(None));
        let (hook, sampled_rx, release_first_tx) = first_sample_hook();
        let mut collector = ConditionalOperationCollector::new(&operations, 1);
        collector.collect_hook = Some(hook);
        let before = [("capacity", 1), ("in_use", 0)];
        let acquired = [("capacity", 1), ("in_use", 1)];
        assert_snapshot_overlap(
            Arc::new(collector),
            sampled_rx,
            release_first_tx,
            || {
                *held.lock().unwrap() = Some(operations.clone().try_acquire_owned().unwrap());
            },
            || drop(held.lock().unwrap().take()),
            "s3search_conditional_operation_permits",
            &before,
            &acquired,
        )
        .await;
        assert_eq!(operations.available_permits(), 1);
    }

    #[tokio::test]
    async fn overlapping_scrapes_retain_their_own_immutable_io_samples() {
        let budget = ImmutableIoBudget::with_concurrency(1).unwrap();
        let held = Arc::new(Mutex::new(None));
        let (hook, sampled_rx, release_first_tx) = first_sample_hook();
        let mut collector = ImmutableIoCollector::new(&budget);
        collector.collect_hook = Some(hook);
        let before = [
            ("active_capacity", 1),
            ("active_in_use", 0),
            ("pending_capacity", 2),
            ("pending_in_use", 0),
        ];
        let acquired = [
            ("active_capacity", 1),
            ("active_in_use", 1),
            ("pending_capacity", 2),
            ("pending_in_use", 1),
        ];
        assert_snapshot_overlap(
            Arc::new(collector),
            sampled_rx,
            release_first_tx,
            || {
                *held.lock().unwrap() = Some((
                    budget.pending_owner().try_acquire_owned().unwrap(),
                    budget.active_owner().try_acquire_owned().unwrap(),
                ));
            },
            || drop(held.lock().unwrap().take()),
            "s3search_immutable_io_permits",
            &before,
            &acquired,
        )
        .await;
        assert_eq!(budget.active_owner().available_permits(), 1);
        assert_eq!(budget.pending_owner().available_permits(), 2);
    }

    #[tokio::test]
    async fn overlapping_scrapes_retain_their_own_ann_query_workspace_samples() {
        let stats = s3v_format::checkpoint::PackedRecordsStats {
            record_count: 1,
            header_bytes: 32,
        };
        let charge = std::mem::size_of::<s3v_proto::VersionedDocument>()
            + 2 * stats.header_bytes
            + 2 * std::mem::size_of::<f32>()
            + s3v_filter::MAX_ID_BYTES;
        let owner = Arc::new(SharedAnnQueryWorkspaceBudget::with_capacity(charge).unwrap());
        let compact = s3v_query::snapshot::SharedCompactWorkspaceBudget::with_shared_budget(
            owner.clone(),
            Arc::new(Observer),
        );
        let held = Arc::new(Mutex::new(None));
        let attached = Arc::new(RwLock::new(Some(owner.clone())));
        let (hook, sampled_rx, release_first_tx) = first_sample_hook();
        let mut collector = AnnQueryWorkspaceCollector::new(attached);
        collector.collect_hook = Some(hook);
        let before = [("capacity_bytes", charge), ("reserved_bytes", 0)];
        let occupied = [("capacity_bytes", charge), ("reserved_bytes", charge)];
        assert_snapshot_overlap(
            Arc::new(collector),
            sampled_rx,
            release_first_tx,
            || {
                *held.lock().unwrap() = Some(
                    compact
                        .retain_page_records(
                            stats,
                            2,
                            s3v_query::snapshot::CompactPageKind::Canonical,
                        )
                        .unwrap(),
                );
                assert_eq!(owner.reserved_bytes(), charge);
            },
            || drop(held.lock().unwrap().take()),
            "s3search_ann_query_workspace_bytes",
            &before,
            &occupied,
        )
        .await;
        assert_eq!(owner.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn overlapping_scrapes_retain_their_own_decoded_value_samples() {
        let stats = s3v_format::checkpoint::PackedRecordsStats {
            record_count: 1,
            header_bytes: 32,
        };
        let charge = std::mem::size_of::<s3v_proto::VersionedDocument>()
            + 2 * stats.header_bytes
            + std::mem::size_of::<f32>();
        let owner = Arc::new(SharedDecodedValueBudget::with_capacity(charge).unwrap());
        let page = s3v_query::snapshot::SharedDecodedCentroidPageBudget::with_shared_budget(
            owner.clone(),
            Arc::new(Observer),
        );
        let held = Arc::new(Mutex::new(None));
        let attached = Arc::new(RwLock::new(Some(owner.clone())));
        let (hook, sampled_rx, release_first_tx) = first_sample_hook();
        let mut collector = DecodedValueCollector::new(attached);
        collector.collect_hook = Some(hook);
        let before = [("capacity_bytes", charge), ("reserved_bytes", 0)];
        let occupied = [("capacity_bytes", charge), ("reserved_bytes", charge)];
        assert_snapshot_overlap(
            Arc::new(collector),
            sampled_rx,
            release_first_tx,
            || {
                *held.lock().unwrap() = Some(Arc::new(page.retain_records(stats, 1).unwrap()));
                assert_eq!(owner.reserved_bytes(), charge);
            },
            || drop(held.lock().unwrap().take()),
            "s3search_decoded_value_bytes",
            &before,
            &occupied,
        )
        .await;
        assert_eq!(owner.reserved_bytes(), 0);
    }
}

#[cfg(test)]
pub(crate) mod parser_tests {
    use super::*;
    use proptest::prelude::*;
    use tokio::sync::Notify;

    pub(crate) async fn probe(addr: SocketAddr, path: &str) -> String {
        let mut socket = TcpStream::connect(addr).await.unwrap();
        socket
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).await.unwrap();
        response
    }

    #[tokio::test]
    async fn stalled_readiness_is_bounded_and_leaves_liveness_and_metrics_available() {
        let entered = Arc::new(Notify::new());
        let ready: Readiness = Arc::new({
            let entered = entered.clone();
            move || {
                let entered = entered.clone();
                Box::pin(async move {
                    entered.notify_one();
                    std::future::pending().await
                })
            }
        });
        let server = MetricsServer::bind_with_readiness(
            "127.0.0.1:0".parse().unwrap(),
            Arc::new(Metrics::default()),
            Some(ready),
        )
        .await
        .unwrap();
        let addr = server.local_addr();
        let stalled = tokio::spawn(probe(addr, "/readyz"));
        entered.notified().await;
        assert!(probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));
        assert!(probe(addr, "/metrics").await.starts_with("HTTP/1.1 200"));
        assert!(!stalled.is_finished());
        assert!(probe(addr, "/readyz").await.starts_with("HTTP/1.1 503"));
        assert!(stalled.await.unwrap().starts_with("HTTP/1.1 503"));
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn healthz_draining_readyz_and_prometheus_disabled_behave_cleanly() {
        let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ready: Readiness = Arc::new({
            let probes = probes.clone();
            move || {
                let probes = probes.clone();
                Box::pin(async move {
                    probes.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
        });
        let server = MetricsServer::bind_with_options(
            "127.0.0.1:0".parse().unwrap(),
            Arc::new(Metrics::default()),
            Some(ready),
            false,
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        assert!(probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));
        assert!(probe(addr, "/healthz").await.starts_with("HTTP/1.1 200"));
        assert!(probe(addr, "/metrics").await.starts_with("HTTP/1.1 404"));
        assert!(probe(addr, "/readyz").await.starts_with("HTTP/1.1 200"));
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        server.start_draining();
        let draining_resp = probe(addr, "/readyz").await;
        assert!(draining_resp.starts_with("HTTP/1.1 503"));
        assert!(draining_resp.ends_with("\r\n\r\ndraining\n"));
        assert_eq!(probes.load(Ordering::SeqCst), 1);
        assert!(probe(addr, "/healthz").await.starts_with("HTTP/1.1 200"));
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn metrics_server_readiness_gate_transitions_503_to_200_to_503() {
        use std::sync::atomic::AtomicUsize;
        let probes = Arc::new(AtomicUsize::new(0));
        let ready: Readiness = Arc::new({
            let probes = Arc::clone(&probes);
            move || {
                let probes = Arc::clone(&probes);
                Box::pin(async move {
                    probes.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
        });
        let server = MetricsServer::bind_with_options_and_ready(
            "127.0.0.1:0".parse().unwrap(),
            Arc::new(Metrics::default()),
            Some(ready),
            false,
            false,
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        assert!(probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));
        let unready_resp = probe(addr, "/readyz").await;
        assert!(unready_resp.starts_with("HTTP/1.1 503"));
        assert!(unready_resp.ends_with("\r\n\r\nunready\n"));
        assert_eq!(probes.load(Ordering::SeqCst), 0);

        server.set_ready(true);
        let ready_resp = probe(addr, "/readyz").await;
        assert!(ready_resp.starts_with("HTTP/1.1 200"));
        assert!(ready_resp.ends_with("\r\n\r\nready\n"));
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        server.set_ready(false);
        server.start_draining();
        let draining_resp = probe(addr, "/readyz").await;
        assert!(draining_resp.starts_with("HTTP/1.1 503"));
        assert!(draining_resp.ends_with("\r\n\r\ndraining\n"));
        assert_eq!(probes.load(Ordering::SeqCst), 1);
        assert!(probe(addr, "/livez").await.starts_with("HTTP/1.1 200"));
        server.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn concurrent_readyz_probes_coalesce_and_all_return_200() {
        use std::sync::atomic::AtomicUsize;

        let probes = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let ready: Readiness = Arc::new({
            let probes = Arc::clone(&probes);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            move || {
                let probes = Arc::clone(&probes);
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    if probes.fetch_add(1, Ordering::SeqCst) == 0 {
                        entered.notify_one();
                        release.notified().await;
                    }
                    Ok(())
                })
            }
        });
        let server = MetricsServer::bind_with_readiness(
            "127.0.0.1:0".parse().unwrap(),
            Arc::new(Metrics::default()),
            Some(ready),
        )
        .await
        .unwrap();
        let addr = server.local_addr();

        let first = tokio::spawn(probe(addr, "/readyz"));
        entered.notified().await;
        let second = tokio::spawn(probe(addr, "/readyz"));
        // Give the second TCP request time to enter run_readiness_probe while the leader is held.
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        release.notify_waiters();
        let first_resp = first.await.unwrap();
        let second_resp = second.await.unwrap();
        assert!(first_resp.starts_with("HTTP/1.1 200"), "first={first_resp}");
        assert!(
            second_resp.starts_with("HTTP/1.1 200"),
            "second={second_resp}"
        );
        assert_eq!(probes.load(Ordering::SeqCst), 1);

        // Once the inflight leader completes, subsequent probes execute a fresh check.
        assert!(probe(addr, "/readyz").await.starts_with("HTTP/1.1 200"));
        assert_eq!(probes.load(Ordering::SeqCst), 2);
        server.shutdown().await.unwrap();
    }

    struct ReleaseOnDrop(Option<std::sync::mpsc::SyncSender<()>>);

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    fn sync_http_get(addr: SocketAddr, path: &str) -> String {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200))
            .expect("ops server connect within 200ms");
        stream
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        stream
            .write_all(
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
            )
            .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }

    #[test]
    fn ops_server_serves_livez_and_metrics_while_caller_runtime_blocked() {
        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let server =
                MetricsServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(Metrics::default()))
                    .await
                    .unwrap();
            let addr = server.local_addr();
            let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
            let probe_thread = std::thread::spawn(move || {
                let _release = ReleaseOnDrop(Some(release_tx));
                entered_rx
                    .recv_timeout(Duration::from_secs(5))
                    .expect("caller worker must enter blocking wait");
                let start = std::time::Instant::now();
                let livez = sync_http_get(addr, "/livez");
                let metrics = sync_http_get(addr, "/metrics");
                let elapsed = start.elapsed();
                assert!(
                    livez.starts_with("HTTP/1.1 200 OK\r\n"),
                    "unexpected /livez response: {livez}"
                );
                assert!(livez.ends_with("\r\n\r\nlive\n"));
                assert!(
                    metrics.starts_with("HTTP/1.1 200 OK\r\n"),
                    "unexpected /metrics response: {metrics}"
                );
                assert!(metrics.contains("s3search_"));
                assert!(
                    elapsed < Duration::from_millis(200),
                    "ops probes took {elapsed:?} while caller runtime was blocked"
                );
            });
            entered_tx.send(()).unwrap();
            // Block the single caller worker thread completely until probes finish.
            release_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("probe thread must release blocked caller worker");
            probe_thread.join().unwrap();
            server.shutdown().await.unwrap();
        });
    }

    #[tokio::test]
    async fn ops_server_bind_error_returns_err_without_panicking() {
        let first =
            MetricsServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(Metrics::default()))
                .await
                .unwrap();
        let err = match MetricsServer::bind(first.local_addr(), Arc::new(Metrics::default())).await
        {
            Ok(_) => panic!("second bind on occupied loopback port must fail"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::Dependency(_)), "got {err:?}");
        first.shutdown().await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn ops_server_drop_inside_async_and_paused_runtime_never_panics() {
        let server =
            MetricsServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(Metrics::default()))
                .await
                .unwrap();
        let addr = server.local_addr();
        assert!(
            sync_http_get(addr, "/livez").starts_with("HTTP/1.1 200 OK\r\n"),
            "server must serve before drop"
        );
        drop(server);
        assert!(
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_err(),
            "listener must be closed after Drop inside paused async runtime"
        );
    }

    proptest! {
        #[test]
        fn bounded_header_classification_never_panics(bytes in proptest::collection::vec(any::<u8>(),0..=HEADER_LIMIT)) {
            let _=classify_request(&bytes);
        }
    }
}

#[cfg(test)]
mod maintenance_observation_tests {
    use super::*;
    use crate::maintenance::{MaintenanceKind, MaintenanceOutcome, MaintenanceReport};

    #[test]
    fn pass_outcomes_and_progress_are_fixed_cardinality_and_distinct() {
        let metrics = Metrics::default();
        let initial = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for kind in ["indexing", "cleanup", "retirement"] {
            assert!(initial.contains(&format!(
                "s3search_maintenance_last_successful_item_unix_ms{{kind=\"{kind}\"}} 0"
            )));
        }
        metrics.observe_maintenance_item_success(MaintenanceKind::Cleanup);
        let recorded = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(
            !recorded.contains(
                "s3search_maintenance_last_successful_item_unix_ms{kind=\"cleanup\"} 0\n"
            )
        );
        metrics.record_maintenance_item_success_at(MaintenanceKind::Cleanup, 123_456);
        metrics.observe_maintenance_pass(
            MaintenanceKind::Indexing,
            MaintenanceOutcome::WorkLimit,
            &MaintenanceReport {
                list_pages: 5,
                visited: 2,
                attempted: 1,
                failed: 1,
                empty_buckets: 1,
                elapsed: Duration::from_millis(5),
                ..MaintenanceReport::default()
            },
        );
        metrics.observe_maintenance_pass(
            MaintenanceKind::Indexing,
            MaintenanceOutcome::TimeLimit,
            &MaintenanceReport {
                list_pages: 2,
                visited: 1,
                attempted: 1,
                timed_out: 1,
                elapsed: Duration::from_millis(10),
                ..MaintenanceReport::default()
            },
        );
        metrics.observe_maintenance_pass(
            MaintenanceKind::Cleanup,
            MaintenanceOutcome::EndOfCatalog,
            &MaintenanceReport {
                list_pages: 1,
                visited: 1,
                attempted: 1,
                succeeded: 1,
                elapsed: Duration::from_millis(1),
                ..MaintenanceReport::default()
            },
        );
        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(text.contains(
            "s3search_maintenance_passes_total{kind=\"indexing\",outcome=\"work_limit\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_maintenance_passes_total{kind=\"indexing\",outcome=\"time_limit\"} 1\n"
        ));
        assert!(text.contains("s3search_maintenance_catalog_pages_total{kind=\"indexing\"} 7\n"));
        assert!(text.contains(
            "s3search_maintenance_item_observations_total{kind=\"indexing\",outcome=\"failed\"} 1\n"
        ));
        assert!(text.contains("s3search_maintenance_item_observations_total{kind=\"indexing\",outcome=\"timeout\"} 1\n"));
        assert!(text.contains("s3search_maintenance_item_observations_total{kind=\"indexing\",outcome=\"empty_bucket\"} 1\n"));
        assert!(
            text.contains(
                "s3search_maintenance_pass_duration_seconds_count{kind=\"indexing\"} 2\n"
            )
        );
        assert!(
            text.contains(
                "s3search_maintenance_last_successful_item_unix_ms{kind=\"indexing\"} 0\n"
            )
        );
        assert!(text.contains(
            "s3search_maintenance_item_observations_total{kind=\"cleanup\",outcome=\"succeeded\"} 1\n"
        ));
        assert!(text.contains(
            "s3search_maintenance_last_successful_item_unix_ms{kind=\"cleanup\"} 123456\n"
        ));
        assert!(text.contains(
            "s3search_maintenance_last_successful_item_unix_ms{kind=\"retirement\"} 0\n"
        ));
        for line in text.lines() {
            assert!(!line.contains("tenant=\""));
            assert!(!line.contains("index=\""));
            assert!(!line.contains("object=\""));
        }
    }

    #[test]
    fn immutable_hedge_outcomes_export_fixed_cardinality_prometheus_counters() {
        let metrics = Metrics::default();
        for outcome in [
            s3v_objstore::HedgeOutcome::Won,
            s3v_objstore::HedgeOutcome::Lost,
            s3v_objstore::HedgeOutcome::SuppressedBudget,
            s3v_objstore::HedgeOutcome::SuppressedSlowdown,
            s3v_objstore::HedgeOutcome::SuppressedPermit,
        ] {
            metrics.observe_immutable_hedge(outcome);
        }
        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for outcome in [
            "won",
            "lost",
            "suppressed_budget",
            "suppressed_slowdown",
            "suppressed_permit",
        ] {
            assert!(
                text.contains(&format!(
                    "s3search_immutable_hedges_total{{outcome=\"{outcome}\"}} 1\n"
                )),
                "missing counter line for outcome={outcome}"
            );
        }
    }
}

#[cfg(test)]
mod write_unavailable_tests {
    use super::*;

    #[test]
    fn write_unavailable_uses_bounded_stage_and_cause_labels() {
        let metrics = Metrics::default();
        metrics.observe_api_write_unavailable(
            "claim_writer",
            Some(&Error::Capacity("concurrent operations".into())),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity("encryption CPU tasks".into())),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity("slot request contention".into())),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity(s3v_commit::CUT_MEMBER_CAPACITY.into())),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity(s3v_commit::SLOT_CONTROL_CONTENTION.into())),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity(
                s3v_commit::PENDING_RETIREMENT_CAPACITY.into(),
            )),
        );
        metrics.observe_api_write_unavailable(
            "apply",
            Some(&Error::Capacity("private context".into())),
        );
        metrics.observe_api_write_unavailable("catalog", None);
        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for (stage, cause) in [
            ("claim_writer", "engine_operations"),
            ("apply", "encrypt_cpu"),
            ("apply", "slot_request_contention"),
            ("apply", "cut_members"),
            ("apply", "slot_control_contention"),
            ("apply", "pending_retirement_tickets"),
            ("apply", "other_capacity"),
            ("catalog", "dependency"),
        ] {
            assert!(rendered.contains(&format!(
                "s3search_api_write_unavailable_total{{cause=\"{cause}\",stage=\"{stage}\"}} 1\n"
            )));
        }
        assert!(!rendered.contains("private context"));
    }
}

#[cfg(test)]
mod disk_cache_observation_tests {
    use super::*;

    /// Cache outcomes and gauges expose pressure without identity labels.
    #[test]
    fn disk_cache_outcomes_and_idle_gauges_use_fixed_labels() {
        let metrics = Metrics::default();
        let empty = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(empty.contains("s3search_checkpoint_disk_cache{kind=\"entries\"} 0\n"));
        assert!(empty.contains(
            "s3search_checkpoint_disk_cache_events_total{operation=\"read\",outcome=\"hit\"} 0\n"
        ));

        metrics.observe_checkpoint_disk_cache("read", "corrupt");
        metrics.observe_checkpoint_disk_cache("read", "timeout");
        metrics.observe_checkpoint_disk_cache("write", "reserve");
        metrics.observe_checkpoint_disk_cache("eviction", "capacity");
        for (kind, value) in [
            ("entries", 2),
            ("charged_bytes", 8192),
            ("capacity_bytes", 16384),
            ("reserve_bytes", 4096),
        ] {
            metrics.set_checkpoint_disk_cache_gauge(kind, value);
        }
        for (operation, outcome) in [
            ("read", "tenant"),
            ("write", "index"),
            ("eviction", "object"),
            ("blob", "stored"),
        ] {
            metrics.observe_checkpoint_disk_cache(operation, outcome);
        }
        metrics.set_checkpoint_disk_cache_gauge("tenant", 42);
        metrics.set_checkpoint_disk_cache_gauge("capacity_bytes", u64::MAX);
        assert_eq!(
            metrics
                .checkpoint_disk_cache_state
                .with_label_values(&["capacity_bytes"])
                .get(),
            i64::MAX,
            "undersized signed gauges must saturate rather than wrap"
        );

        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for (operation, outcome) in [
            ("read", "corrupt"),
            ("read", "timeout"),
            ("write", "reserve"),
            ("eviction", "capacity"),
        ] {
            assert!(text.contains(&format!(
                "s3search_checkpoint_disk_cache_events_total{{operation=\"{operation}\",outcome=\"{outcome}\"}} 1\n"
            )));
        }
        assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"entries\"} 2\n"));
        assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"charged_bytes\"} 8192\n"));
        assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"reserve_bytes\"} 4096\n"));
        for line in text.lines() {
            assert!(!line.contains("tenant=\""));
            assert!(!line.contains("index=\""));
            assert!(!line.contains("object=\""));
        }
    }

    #[test]
    fn immutable_hedge_outcomes_export_fixed_cardinality_prometheus_counters() {
        let metrics = Metrics::default();
        for outcome in [
            s3v_objstore::HedgeOutcome::Won,
            s3v_objstore::HedgeOutcome::Lost,
            s3v_objstore::HedgeOutcome::SuppressedBudget,
            s3v_objstore::HedgeOutcome::SuppressedSlowdown,
            s3v_objstore::HedgeOutcome::SuppressedPermit,
        ] {
            metrics.observe_immutable_hedge(outcome);
        }
        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for outcome in [
            "won",
            "lost",
            "suppressed_budget",
            "suppressed_slowdown",
            "suppressed_permit",
        ] {
            assert!(
                text.contains(&format!(
                    "s3search_immutable_hedges_total{{outcome=\"{outcome}\"}} 1\n"
                )),
                "missing counter line for outcome={outcome}"
            );
        }
    }

    #[test]
    fn snapshot_cache_collector_exports_all_subcache_gauges_and_resets_when_cleared() {
        let metrics = Metrics::default();
        let initial = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(initial.contains("s3search_snapshot_cache_bytes{cache=\"budget\"} 0\n"));
        assert!(initial.contains("s3search_snapshot_cache_bytes{cache=\"total\"} 0\n"));

        let mut by_stage = s3v_query::snapshot::HydrationStageFailures::default();
        by_stage.counts[s3v_query::snapshot::HydrationStage::Checkpoint as usize]
            [s3v_query::snapshot::HydrationFailureReason::Capacity as usize] = 7;
        by_stage.counts[s3v_query::snapshot::HydrationStage::Manifest as usize]
            [s3v_query::snapshot::HydrationFailureReason::Dependency as usize] = 3;
        by_stage.counts[s3v_query::snapshot::HydrationStage::CompactRerank as usize]
            [s3v_query::snapshot::HydrationFailureReason::S3Throttle as usize] = 5;
        by_stage.counts[s3v_query::snapshot::HydrationStage::CompactCandidate as usize]
            [s3v_query::snapshot::HydrationFailureReason::WorkerError as usize] = 4;
        by_stage.counts[s3v_query::snapshot::HydrationStage::PostingFilter as usize]
            [s3v_query::snapshot::HydrationFailureReason::BackendError as usize] = 6;
        by_stage.counts[s3v_query::snapshot::HydrationStage::HierarchicalL1 as usize]
            [s3v_query::snapshot::HydrationFailureReason::Corrupt as usize] = 1;
        metrics.set_snapshot_cache_reporter(Some(Arc::new(move || {
            s3v_query::snapshot::SnapshotCacheStats {
                budget_bytes: 6_442_450_944,
                total_bytes: 1_234_567,
                compact_candidates_bytes: 100,
                compact_rerank_bytes: 200,
                centroid_directories_bytes: 300,
                packed_manifests_bytes: 400,
                hierarchical_l1_bytes: 500,
                posting_filters_bytes: 550,
                filtered_pages_bytes: 600,
                columnar_rerank_bytes: 700,
                delta_overlays_bytes: 800,
                other_bytes: 900,
                live_bytes: 2_345_678,
                pinned_bytes: 1_111_111,
                key_bytes: 12_345,
                table_bytes: 23_456,
                scratch_retained_bytes: 34_567,
                hydration_capacity_failures: 7,
                hydration_dependency_failures: 3,
                hydration_s3_throttle_failures: 5,
                hydration_backend_failures: 6,
                hydration_worker_failures: 4,
                hydration_corrupt_failures: 1,
                hydration_flight_timeouts: 2,
                hydration_failures_by_stage: by_stage,
                policy_epoch: 17,
                policy_rerank_floor_bytes: 2_000,
                policy_candidates_ceiling_bytes: 5_000,
                policy_metadata_ceiling_bytes: 3_000,
                policy_rerank_target_bytes: 2_100,
                policy_candidates_target_bytes: 4_900,
                policy_cand_relief_hold_epochs: 12,
            }
        })));
        let live = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for (label, value) in [
            ("budget", 6_442_450_944_usize),
            ("total", 1_234_567),
            ("compact_candidates", 100),
            ("compact_rerank", 200),
            ("centroid_directories", 300),
            ("packed_manifests", 400),
            ("hierarchical_l1", 500),
            ("posting_filters", 550),
            ("filtered_pages", 600),
            ("columnar_rerank", 700),
            ("delta_overlays", 800),
            ("other", 900),
        ] {
            assert!(
                live.contains(&format!(
                    "s3search_snapshot_cache_bytes{{cache=\"{label}\"}} {value}\n"
                )),
                "missing snapshot cache gauge for cache={label}"
            );
        }
        for (kind, value) in [
            ("live", 2_345_678_usize),
            ("pinned", 1_111_111),
            ("key", 12_345),
            ("table", 23_456),
            ("scratch", 34_567),
        ] {
            assert!(
                live.contains(&format!(
                    "s3search_snapshot_cache_overhead_bytes{{kind=\"{kind}\"}} {value}\n"
                )),
                "missing snapshot cache overhead gauge for kind={kind}: {live}"
            );
        }
        for (kind, value) in [
            ("rerank_floor", 2_000_usize),
            ("candidates_ceiling", 5_000),
            ("metadata_ceiling", 3_000),
            ("rerank_target", 2_100),
            ("candidates_target", 4_900),
        ] {
            assert!(
                live.contains(&format!(
                    "s3search_snapshot_cache_policy_bytes{{kind=\"{kind}\"}} {value}\n"
                )),
                "missing snapshot cache policy byte gauge for kind={kind}: {live}"
            );
        }
        for (kind, value) in [("epoch", 17_u64), ("cand_relief_hold_epochs", 12)] {
            assert!(
                live.contains(&format!(
                    "s3search_snapshot_cache_policy_state{{kind=\"{kind}\"}} {value}\n"
                )),
                "missing snapshot cache policy state gauge for kind={kind}: {live}"
            );
        }
        for (stage, reason, value) in [
            ("checkpoint", "capacity", 7_u64),
            ("manifest", "dependency", 3),
            ("compact_rerank", "s3_throttle", 5),
            ("compact_candidate", "worker_error", 4),
            ("posting_filter", "backend_error", 6),
            ("hierarchical_l1", "corrupt", 1),
            ("flight", "flight_timeout", 2),
        ] {
            assert!(
                live.contains(&format!(
                    "s3search_hydration_failures_total{{reason=\"{reason}\",stage=\"{stage}\"}} {value}\n"
                )) || live.contains(&format!(
                    "s3search_hydration_failures_total{{stage=\"{stage}\",reason=\"{reason}\"}} {value}\n"
                )),
                "missing hydration failure counter for stage={stage} reason={reason}: {live}"
            );
        }

        metrics.set_snapshot_cache_reporter(None);
        let cleared = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(cleared.contains("s3search_snapshot_cache_bytes{cache=\"total\"} 0\n"));
        assert!(cleared.contains("s3search_snapshot_cache_bytes{cache=\"posting_filters\"} 0\n"));
        assert!(cleared.contains("s3search_snapshot_cache_overhead_bytes{kind=\"live\"} 0\n"));
        assert!(
            cleared.contains("s3search_snapshot_cache_policy_bytes{kind=\"rerank_floor\"} 0\n")
        );
        assert!(cleared.contains("s3search_snapshot_cache_policy_state{kind=\"epoch\"} 0\n"));
        assert!(
            cleared.contains(
                "s3search_hydration_failures_total{reason=\"capacity\",stage=\"checkpoint\"} 0\n"
            ) || cleared.contains(
                "s3search_hydration_failures_total{stage=\"checkpoint\",reason=\"capacity\"} 0\n"
            )
        );
    }

    #[test]
    fn posting_filter_lookup_metrics_export_bounded_source_outcome_pairs() {
        let metrics = Metrics::default();
        for (source, outcome) in [
            ("cache", "hit"),
            ("cache", "miss"),
            ("cache", "absent"),
            ("storage", "hit"),
            ("storage", "absent"),
            ("storage", "error"),
        ] {
            metrics.observe_posting_filter_lookup(source, outcome);
        }
        // Unknown labels must not create unbounded series.
        metrics.observe_posting_filter_lookup("unknown", "hit");
        metrics.observe_posting_filter_lookup("cache", "unknown");
        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        for (source, outcome, expected) in [
            ("cache", "hit", 1),
            ("cache", "miss", 1),
            ("cache", "absent", 1),
            ("cache", "error", 0),
            ("storage", "hit", 1),
            ("storage", "miss", 0),
            ("storage", "absent", 1),
            ("storage", "error", 1),
        ] {
            assert!(
                text.contains(&format!(
                    "s3search_posting_filter_lookups_total{{outcome=\"{outcome}\",source=\"{source}\"}} {expected}\n"
                )) || text.contains(&format!(
                    "s3search_posting_filter_lookups_total{{source=\"{source}\",outcome=\"{outcome}\"}} {expected}\n"
                )),
                "missing posting filter lookup counter for source={source} outcome={outcome}: {text}"
            );
        }
        assert!(
            !text
                .lines()
                .filter(|line| line.starts_with("s3search_posting_filter_lookups_total"))
                .any(|line| line.contains("unknown")),
            "unknown labels must not appear in posting_filter_lookups_total"
        );
    }

    #[test]
    fn disk_cache_writeback_fadvise_bypass_and_extra_memory_metrics_encode_safely() {
        let metrics = Metrics::default();
        metrics.set_checkpoint_disk_cache_gauge("metadata_bytes", 16_384);
        metrics.set_checkpoint_disk_cache_gauge("ghost_entries", 42);
        metrics.observe_disk_cache_write("ephemeral", 8192, std::time::Duration::from_millis(2));
        metrics.set_disk_cache_dirty_bytes(8192);
        metrics.observe_disk_cache_fadvise("write", 8192, true);
        metrics.observe_disk_cache_fadvise("read", 4096, false);
        metrics.observe_disk_cache_insert_bypass("dirty_budget");

        metrics.set_snapshot_cache_reporter(Some(Arc::new(|| {
            s3v_query::snapshot::SnapshotCacheStats {
                live_bytes: 200,
                key_bytes: 20,
                table_bytes: 30,
                scratch_retained_bytes: 50,
                ..Default::default()
            }
        })));
        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            rss_anon_bytes: 1_000,
            cgroup_anon_bytes: 1_000,
            cgroup_anon_known: true,
            cgroup_active_anon_bytes: 1_450,
            cgroup_active_anon_known: true,
            cgroup_file_dirty_bytes: 111,
            cgroup_file_writeback_bytes: 222,
            cgroup_workingset_refault_file: 33,
            cgroup_slab_reclaimable_bytes: 444,
            cgroup_slab_unreclaimable_bytes: 555,
            ..Default::default()
        })));

        let text = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"metadata_bytes\"} 16384\n"));
        assert!(text.contains("s3search_checkpoint_disk_cache{kind=\"ghost_entries\"} 42\n"));
        assert!(text.contains("s3search_disk_cache_write_bytes_total{mode=\"ephemeral\"} 8192\n"));
        assert!(text.contains("s3search_disk_cache_dirty_bytes 8192\n"));
        assert!(
            text.contains("s3search_disk_cache_fadvise_bytes_total{operation=\"write\"} 8192\n")
        );
        assert!(text.contains("s3search_disk_cache_fadvise_errors_total{operation=\"read\"} 1\n"));
        assert!(
            text.contains("s3search_disk_cache_insert_bypass_total{reason=\"dirty_budget\"} 1\n")
        );
        assert!(
            text.contains("s3search_process_memory_extra_bytes{kind=\"cgroup_file_dirty\"} 111\n")
        );
        assert!(text.contains(
            "s3search_process_memory_extra_bytes{kind=\"rss_anon_minus_live_pool\"} 700\n"
        ));
        assert!(text.contains(
            "s3search_process_memory_extra_bytes{kind=\"cgroup_anon_deferred_thp_gap\"} 450\n"
        ));
        assert!(text.contains("s3search_process_memory_refaults_total{kind=\"file\"} 33\n"));
    }

    #[test]
    fn cgroup_anon_deferred_thp_gap_metric_exports_and_clamps_underflow() {
        let metrics = Metrics::default();

        let unset = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(unset.contains(
            "s3search_process_memory_extra_bytes{kind=\"cgroup_anon_deferred_thp_gap\"} 0\n"
        ));

        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            cgroup_anon_bytes: 2_000,
            cgroup_anon_known: true,
            cgroup_active_anon_bytes: 2_750,
            cgroup_active_anon_known: true,
            ..Default::default()
        })));
        let positive = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(positive.contains(
            "s3search_process_memory_extra_bytes{kind=\"cgroup_anon_deferred_thp_gap\"} 750\n"
        ));

        metrics.set_process_memory_sampler(Some(Arc::new(|| ProcessMemorySample {
            cgroup_anon_bytes: 3_000,
            cgroup_anon_known: true,
            cgroup_active_anon_bytes: 2_500,
            cgroup_active_anon_known: true,
            ..Default::default()
        })));
        let clamped = String::from_utf8(metrics.encode().unwrap()).unwrap();
        assert!(clamped.contains(
            "s3search_process_memory_extra_bytes{kind=\"cgroup_anon_deferred_thp_gap\"} 0\n"
        ));

        // Missing or malformed/overflowing anon must NOT turn valid active_anon into a false THP gap.
        for (stat_text, expected_known, expected_gap) in [
            ("active_anon 1073741824\n", (false, true), 0),
            ("anon bad\nactive_anon 1073741824\n", (false, true), 0),
            (
                "anon 99999999999999999999999\nactive_anon 1073741824\n",
                (false, true),
                0,
            ),
            ("anon 512\n", (true, false), 0),
            (
                "anon 0\nactive_anon 1073741824\n",
                (true, true),
                1_073_741_824,
            ),
        ] {
            let parsed = super::process_memory::parse_cgroup_memory_stat_detailed(stat_text);
            assert_eq!(
                (parsed.anon_known, parsed.active_anon_known),
                expected_known,
                "case {stat_text:?}"
            );
            let sample = ProcessMemorySample {
                cgroup_anon_bytes: parsed.anon,
                cgroup_anon_known: parsed.anon_known,
                cgroup_active_anon_bytes: parsed.active_anon,
                cgroup_active_anon_known: parsed.active_anon_known,
                ..Default::default()
            };
            assert_eq!(
                sample.cgroup_anon_deferred_thp_gap_bytes(),
                expected_gap,
                "gap mismatch for {stat_text:?}"
            );
        }
    }
}
