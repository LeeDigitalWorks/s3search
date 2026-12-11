//! Signed foreground traffic on the same checkpoint scheduler and encrypted stores.
use super::*;
use crate::{
    api::resolver::{FileTenantResolver, LocalLookup, LookupResult, TenantContext},
    auth::{CredentialBinding, LocalCredential},
};
use axum::{Router, body::to_bytes};
use serde_json::{Value, json};
use tower::ServiceExt;

#[path = "fixed_cut_ann.rs"]
mod fixed_cut_ann;

#[path = "changing_cut_replay.rs"]
mod changing_cut_replay;

mod signing {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/sigv4.rs"
    ));
}

#[cfg(target_os = "linux")]
mod linux_clock {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/linux_clock.rs"
    ));
}

struct Resident {
    credentials: FileTenantResolver,
    contexts: std::collections::BTreeMap<String, Arc<TenantContext>>,
}

#[async_trait::async_trait]
impl TenantResolver for Resident {
    fn local_credential(&self, key: &str) -> LocalLookup<CredentialBinding> {
        self.credentials.local_credential(key)
    }
    fn local_context(&self, name: &str) -> LocalLookup<TenantContext> {
        LocalLookup::Ready(self.contexts.get(name).cloned())
    }
    async fn credential(&self, key: &str) -> LookupResult<Option<Arc<CredentialBinding>>> {
        self.credentials.credential(key).await
    }
    async fn serving_context(&self, name: &str) -> LookupResult<Option<Arc<TenantContext>>> {
        Ok(self.contexts.get(name).cloned())
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum ServingRole {
    Reader,
    Direct,
    Backlog,
    BacklogWithGroupBytes(usize),
    Pair,
}

impl ServingRole {
    fn group_bytes(self) -> Option<usize> {
        match self {
            Self::Pair | Self::Backlog => Some(256 * 1024),
            Self::BacklogWithGroupBytes(bytes) => Some(bytes),
            Self::Direct | Self::Reader => None,
        }
    }
}

fn router(tenants: &[&Tenant], role: ServingRole) -> Router {
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-west-2".into(),
            tenants
                .iter()
                .map(|t| LocalCredential {
                    access_key: format!("TEST{}", t.principal.tenant().to_uppercase()),
                    secret_key: "synthetic-secret-for-local-testing".into(),
                    tenant: t.principal.tenant().into(),
                })
                .collect(),
        )
        .unwrap(),
    );
    let mut contexts = std::collections::BTreeMap::new();
    let mut apis = Vec::new();
    for t in tenants {
        let engine = match role {
            ServingRole::Reader => &t.reader,
            _ => &t.writer,
        };
        let api = Api::new(
            engine.clone(),
            t.catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: "owner".into(),
            },
        )
        .unwrap();
        let api = Arc::new(if let Some(bytes) = role.group_bytes() {
            assert!(bytes <= crate::api::group_commit::MAX_QUEUE_GROUP_BYTES);
            let api = if role == ServingRole::Pair {
                api.with_opportunistic_group_commit_queue(
                    Duration::from_millis(400),
                    bytes,
                    Duration::from_millis(100),
                )
            } else {
                api.with_group_commit_queue(Duration::from_millis(140), bytes)
            };
            api.with_group_commit_members(if role == ServingRole::Pair { 2 } else { 4 })
                .unwrap()
        } else {
            api
        });
        contexts.insert(
            t.principal.tenant().into(),
            Arc::new(TenantContext::new(t.principal.tenant().into(), api.clone())),
        );
        apis.push(api);
    }
    let resolver = Resident {
        credentials: FileTenantResolver::new(verifier.clone(), apis[0].clone()),
        contexts,
    };
    crate::http::router_with_resolver(apis[0].metrics(), verifier, Arc::new(resolver))
}

async fn call(app: &Router, key: &str, path: &str, mut input: Value) -> (String, u16, Value) {
    input["vectorBucketName"] = json!("bucket");
    input["indexName"] = json!("z-query");
    let serving = app
        .clone()
        .oneshot(signing::signed_as(key, path, &input.to_string()));
    let owner = match (key, path) {
        ("TESTHOT", "/QueryVectors") => s3v_objstore::IoOwner::HotQuery,
        (_, "/QueryVectors") => s3v_objstore::IoOwner::QuietQuery,
        (_, "/GetVectors") => s3v_objstore::IoOwner::PointRead,
        (_, "/PutVectors") => s3v_objstore::IoOwner::WriteRequest,
        _ => s3v_objstore::IoOwner::Unclassified,
    };
    let serving = s3v_objstore::with_io_owner(owner, serving);
    let observe = key == "TESTHOT"
        && matches!(path, "/QueryVectors" | "/GetVectors")
        && OBSERVE_WAL.try_with(|_| ()).is_ok();
    let (response, samples) = if observe {
        let scope = &crate::object_coordinator::WAL_RESPONSES;
        scope
            .scope(Default::default(), async {
                (serving.await.unwrap(), Some(scope.with(|rows| rows.take())))
            })
            .await
    } else {
        (serving.await.unwrap(), None)
    };
    let id = response.headers()["x-amzn-requestid"]
        .to_str()
        .unwrap()
        .to_owned();
    if let Ok(counts) = crate::object_coordinator::BACKING_READS.try_with(std::cell::Cell::get) {
        eprintln!(
            "{}",
            json!({"event":"fixed_backing_reads", "request_id":id, "status":response.status().as_u16(), "counts":counts})
        );
    }
    if let Some(rows) = samples {
        eprintln!(
            "{}",
            json!({"event":"hot_wal_responses","request_id":id,"gets":rows})
        );
    }
    let status = response.status().as_u16();
    let body = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
    (id, status, serde_json::from_slice(&body).unwrap())
}

fn success(status: u16, body: &Value) -> Result<()> {
    if status == 200 {
        return Ok(());
    }
    Err(Error::Dependency(format!(
        "HTTP {status} {}",
        body["message"]
    )))
}

async fn query(app: &Router, tenant: &Tenant, key: &str) -> Result<()> {
    let last = tenant.acknowledged.lock().unwrap().0;
    let (_, status, body) = call(
        app,
        key,
        "/QueryVectors",
        json!({"topK":1,"queryVector":{"float32":doc(last).vector}}),
    )
    .await;
    success(status, &body)?;
    assert_eq!(body["vectors"], json!([{"key":doc(last).key}]));
    Ok(())
}

async fn signed_arrivals<F, Fut>(
    start: Instant,
    seconds: usize,
    hz: usize,
    op: F,
) -> (Vec<Sample>, Value)
where
    F: Fn(usize) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    let lateness = Mutex::new(Vec::with_capacity(seconds * hz));
    let rows = arrivals(start, seconds, hz, |i| {
        let due = start + Duration::from_millis((i * 1000 / hz) as u64);
        lateness
            .lock()
            .unwrap()
            .push(due.elapsed().as_millis() as u64);
        op(i)
    })
    .await;
    let mut ms = lateness.into_inner().unwrap();
    ms.sort_unstable();
    let stats = json!({"attempts":ms.len(), "p95_ms":percentile(&ms,95),
        "max_ms":ms.last(), "over_100_ms":ms.iter().filter(|v| **v > 100).count(),
        "over_1s":ms.iter().filter(|v| **v > 1000).count()});
    (rows, stats)
}

struct Put {
    first: usize,
    id: String,
    status: u16,
    point: Option<Sample>,
    point_requests: usize,
    elapsed: u64,
}

fn signed_traffic_intervals(
    hot: &[Sample],
    quiet: &[Sample],
    puts: &[Put],
    puts_per_second: usize,
) -> Vec<Value> {
    let mut ordered: Vec<_> = puts.iter().collect();
    ordered.sort_by_key(|p| p.first);
    ordered
        .chunks(30 * puts_per_second)
        .enumerate()
        .map(|(window, chunk)| {
            let mut statuses = std::collections::BTreeMap::new();
            let mut put_ms = Vec::new();
            let mut points = Vec::new();
            for p in chunk {
                *statuses.entry(p.status).or_insert(0_usize) += 1;
                if p.status == 200 {
                    put_ms.push(p.elapsed);
                }
                if let Some(sample) = &p.point {
                    points.push(sample.clone());
                }
            }
            put_ms.sort_unstable();
            json!({"offset_s":30*window, "hot":summary(&hot[window*120..(window+1)*120]),
            "quiet":summary(&quiet[window*60..(window+1)*60]),"put_status":statuses,
            "put_p95_ms":percentile(&put_ms,95), "immediate":summary(&points)})
        })
        .collect()
}

async fn signed_arm(items: usize, interval: Duration, role: ServingRole) {
    signed_admission_arm(
        items,
        interval,
        role,
        ReadWaits::default(),
        Duration::ZERO,
        4,
    )
    .await;
}

async fn signed_admission_arm(
    items: usize,
    interval: Duration,
    role: ServingRole,
    waits: ReadWaits,
    encryption_wait: Duration,
    posting_window: usize,
) {
    signed_admission_schedule(
        items,
        interval,
        role,
        waits,
        encryption_wait,
        posting_window,
        &[(30, 2), (30, 32), (30, 2)],
    )
    .await;
}

async fn signed_admission_schedule(
    items: usize,
    interval: Duration,
    role: ServingRole,
    waits: ReadWaits,
    encryption_wait: Duration,
    posting_window: usize,
    phases: &[(usize, usize)],
) -> Vec<Value> {
    signed_write_schedule(
        items,
        interval,
        role,
        waits,
        encryption_wait,
        posting_window,
        SignedWrites {
            phases,
            vectors_per_put: 4,
            audit_phase_boundaries: false,
        },
    )
    .await
}

struct SignedWrites<'a> {
    phases: &'a [(usize, usize)],
    vectors_per_put: usize,
    audit_phase_boundaries: bool,
}

async fn signed_write_schedule(
    items: usize,
    interval: Duration,
    role: ServingRole,
    waits: ReadWaits,
    encryption_wait: Duration,
    posting_window: usize,
    writes: SignedWrites<'_>,
) -> Vec<Value> {
    let SignedWrites {
        phases,
        vectors_per_put,
        audit_phase_boundaries,
    } = writes;
    assert!(vectors_per_put > 0);
    let cpu = Arc::new(Semaphore::new(4));
    let io = if waits.checkpoint_admission == Some(true) {
        assert!(!waits.reserve_wal);
        ImmutableIoBudget::with_bounded_checkpoint_admission(ImmutableIoBudget::DEFAULT_CONCURRENCY)
    } else {
        ImmutableIoBudget::with_checkpoint_wal_reserve(
            ImmutableIoBudget::DEFAULT_CONCURRENCY,
            waits.reserve_wal,
        )
    }
    .unwrap();
    let io = if waits.trace_io_owners {
        io.with_admission_trace()
    } else {
        io
    };
    let tenant = |name: &'static str, indexes| {
        Tenant::with_admission(
            name,
            indexes,
            &io,
            &cpu,
            waits,
            encryption_wait,
            posting_window,
        )
    };
    let serving_reader = |mut tenant: Tenant| {
        if waits.protected_same_cut {
            fresh_decode_reader(tenant, true, false, true, waits, Some(waits.cpu))
        } else {
            if RAM_CACHED_READER.try_with(|_| ()).is_ok() {
                let engine = Arc::try_unwrap(tenant.reader)
                    .ok()
                    .expect("all signed routers must have drained");
                tenant.reader = Arc::new(
                    engine
                        .with_shared_checkpoint_loads(true)
                        .with_per_tenant_cache_budget(64 * 1024 * 1024)
                        .with_wal_fetch_width(2)
                        .unwrap(),
                );
            }
            tenant
        }
    };
    let hot = serving_reader(tenant("hot", 7).await);
    let peer = tenant("peer", 7).await;
    let quiet = serving_reader(tenant("quiet", 1).await);
    let reader = router(&[&hot, &quiet], ServingRole::Reader);
    let writer = router(&[&hot], role);
    let start = Instant::now() + Duration::from_millis(100);
    let _ = CHECKPOINT_MISS.try_with(|e| e.start.set(start).unwrap());
    let (done, finished) = watch::channel(false);
    let traffic = async {
        let mut ledger = Vec::new();
        let mut reports = Vec::new();
        let mut ordinal = 0;
        let mut phase_start = start;
        let mut prior_tickets = std::collections::BTreeSet::new();
        let mut first_observed = std::collections::BTreeMap::new();
        for (phase, &(seconds, hz)) in phases.iter().enumerate() {
            if audit_phase_boundaries {
                eprintln!(
                    "{}",
                    json!({"event":"hot_wal_window_start","vectors_s":vectors_per_put * hz,
                    "scheduled_start_unix_ms":crate::read_trace::unix_time_ms().map(|now| {
                       now + phase_start.saturating_duration_since(Instant::now()).as_millis()
                           - Instant::now().saturating_duration_since(phase_start).as_millis()
                    })})
                );
            }
            #[cfg(target_os = "linux")]
            let cpu_start = linux_clock::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
            let before = [&hot, &peer, &quiet].map(|t| t.store.stats());
            let puts = Mutex::new(Vec::new());
            let writes = signed_arrivals(phase_start, seconds, hz, |i| {
                let (hot, reader, writer, puts) = (&hot, &reader, &writer, &puts);
                async move {
                    let first = BASE + vectors_per_put * (ordinal + i);
                    let vectors: Vec<_> = (first..first + vectors_per_put)
                        .map(|n| json!({"key":doc(n).key,"data":{"float32":doc(n).vector}}))
                        .collect();
                    let (id, status, body) =
                        call(writer, "TESTHOT", "/PutVectors", json!({"vectors":vectors})).await;
                    let due = phase_start + Duration::from_millis((i * 1000 / hz) as u64);
                    let elapsed = due.elapsed().as_millis() as u64;
                    let mut point_requests = 0;
                    let point = if status == 200 {
                        hot.acknowledged.lock().unwrap().0 = first + vectors_per_put - 1;
                        let t = Instant::now();
                        let mut error = None;
                        // GetVectors accepts at most 100 keys. Measure until the
                        // complete acknowledged batch has been verified.
                        for expected in vectors.chunks(100) {
                            let keys: Vec<_> = expected.iter().map(|v| &v["key"]).collect();
                            point_requests += 1;
                            let (_, ps, pb) = call(
                                reader,
                                "TESTHOT",
                                "/GetVectors",
                                json!({"keys":keys,"returnData":true}),
                            )
                            .await;
                            if let Err(e) = success(ps, &pb) {
                                error = Some(e.to_string());
                                break;
                            }
                            let actual = pb["vectors"].as_array().unwrap();
                            assert_eq!(actual.len(), expected.len());
                            let by_key: std::collections::BTreeMap<_, _> = actual
                                .iter()
                                .map(|v| (v["key"].as_str().unwrap(), v))
                                .collect();
                            for vector in expected {
                                assert_eq!(by_key[vector["key"].as_str().unwrap()], vector);
                            }
                        }
                        Some((t.elapsed().as_millis() as u64, error))
                    } else {
                        None
                    };
                    puts.lock().unwrap().push(Put {
                        first,
                        id,
                        status,
                        point,
                        point_requests,
                        elapsed,
                    });
                    success(status, &body)
                }
            });
            let ((qh, hot_lag), (qq, quiet_lag), (wp, write_lag)) = tokio::join!(
                signed_arrivals(phase_start, seconds, 4, |_| query(&reader, &hot, "TESTHOT")),
                signed_arrivals(phase_start, seconds, 2, |_| query(
                    &reader,
                    &quiet,
                    "TESTQUIET"
                )),
                writes
            );
            let drained_at = Instant::now();
            if OBSERVE_WAL.try_with(|_| ()).is_ok() {
                eprintln!(
                    "{}",
                    json!({"event":"hot_wal_window_end","vectors_s":vectors_per_put*hz})
                );
            }
            let puts = puts.into_inner().unwrap();
            let points = puts
                .iter()
                .filter_map(|p| p.point.clone())
                .collect::<Vec<_>>();
            let mut latencies = puts
                .iter()
                .filter(|p| p.status == 200)
                .map(|p| p.elapsed)
                .collect::<Vec<_>>();
            latencies.sort_unstable();
            let metrics =
                String::from_utf8(hot.writer.metrics().encode_for_test().unwrap()).unwrap();
            let counters: Vec<_> = metrics
                .lines()
                .filter(|l| l.starts_with("s3search_api_index_write_rejections_total{"))
                .collect();
            #[cfg(target_os = "linux")]
            let cpu_ms = Some(
                (linux_clock::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID) - cpu_start) / 1_000_000,
            );
            #[cfg(not(target_os = "linux"))]
            let cpu_ms: Option<u64> = None;
            let publication: Vec<_> = metrics
                .lines()
                .filter(|l| {
                    l.starts_with("s3search_put_groups_total{")
                        || l.starts_with("s3search_api_write_unavailable_total{")
                })
                .collect();
            let io_calls: Vec<_> = [&hot, &peer, &quiet]
                .iter()
                .zip(before)
                .map(|(tenant, prev)| {
                    let now = tenant.store.stats();
                    json!({
                        "tenant": tenant.principal.tenant(),
                        "get_calls": now.get_calls - prev.get_calls,
                        "put_calls": now.put_calls - prev.put_calls,
                        "put_attempt_bytes": now.put_attempt_bytes - prev.put_attempt_bytes,
                        "retirement_page_put_attempts": now.retirement_page_put_attempts - prev.retirement_page_put_attempts,
                        "retirement_page_put_bytes": now.retirement_page_put_bytes - prev.retirement_page_put_bytes,
                        "retirement_page_get_calls": now.retirement_page_get_calls - prev.retirement_page_get_calls,
                        "retirement_page_response_bytes": now.retirement_page_response_bytes - prev.retirement_page_response_bytes,
                        "get_response_bytes": now.get_response_bytes - prev.get_response_bytes,
                        "conditional_put_calls": (now.creates - prev.creates) + (now.updates - prev.updates),
                        "conditional_rejections": now.conditional_rejections - prev.conditional_rejections,
                        "delete_calls": now.delete_calls - prev.delete_calls,
                    })
                }).collect();

            reports.push(json!({
                "publication_cumulative": publication,
                "process_cpu_ms": cpu_ms,
                "arrival_lateness": {"hot":hot_lag, "quiet":quiet_lag, "put":write_lag},
                "object_store": io_calls,
                "start_ms": (phase_start - start).as_millis(),
                "end_ms": (drained_at - start).as_millis(),
                "vectors_per_put": vectors_per_put,"puts_s":hz,"vectors_s": vectors_per_put * hz, "seconds": seconds,
                "hot": summary(&qh),
                "quiet": summary(&qq),
                "put_and_point": summary(&wp),
                "put_p50_ms": percentile(&latencies, 50),
                "put_p95_ms": percentile(&latencies, 95),
                "put_p99_ms": percentile(&latencies, 99),
                "drain_ms": phase_start.elapsed().saturating_sub(Duration::from_secs(seconds as u64)).as_millis(),
                "point": summary(&points),
                "point_requests": puts.iter().map(|p| p.point_requests).sum::<usize>(),
                "writer_rejections_cumulative": counters,
            }));
            if waits.prompt_retirement_grace.is_some() {
                reports.last_mut().unwrap()["traffic_intervals"] =
                    json!(signed_traffic_intervals(&qh, &qq, &puts, hz));
            }
            if let Some(enabled) = waits.checkpoint_admission {
                let (samples, dropped) = io.take_checkpoint_admission_samples();
                let report = reports.last_mut().unwrap();
                report["checkpoint_admission"] = json!(enabled);
                report["checkpoint_pressure"] = json!({"samples":samples, "dropped":dropped});
            }
            if waits.sample_retirement_turnover {
                // Group by scheduled arrival, even if the response crossed a window boundary.
                let mut acks = vec![0_usize; seconds.div_ceil(30)];
                for put in puts.iter().filter(|put| put.status == 200) {
                    let arrival = (put.first - BASE) / vectors_per_put - ordinal;
                    acks[arrival / hz / 30] += 1;
                }
                reports.last_mut().unwrap()["acks_by_30s_arrival_window"] = json!(acks);
            }
            if audit_phase_boundaries && phase + 1 < phases.len() {
                // The signed arrivals have drained. Keep the same live maintenance workers
                // and account for the diagnostic sample in the gap before the next phase.
                let snapshot = hot.metadata.snapshot(&hot.id).await;
                reports.last_mut().unwrap()["phase_frontier_after_drain"] = match snapshot {
                    Ok(snapshot) => {
                        let watermark = snapshot.manifest.as_ref().unwrap().indexed_through;
                        json!({"sample_ms":start.elapsed().as_millis(),"cursor":snapshot.cursor,
                            "indexed_through":watermark,"wal_floor":snapshot.wal_floor,
                            "unindexed_batches":snapshot.wal.iter().filter(|w| w.token.last_sequence > watermark).count()})
                    }
                    Err(error) => {
                        json!({"sample_ms":start.elapsed().as_millis(),"error":error.to_string()})
                    }
                };
            }
            if waits.sample_retirement_turnover {
                // Sample after arrivals and their immediate reads drain. Compare pending IDs
                // privately so a saturated count cannot disguise completed deletions.
                let observed = if waits.cross_visit_compaction_proofs.is_some() {
                    hot.metadata
                        .lifecycle_retirement_inventory(&hot.id)
                        .await
                        .map(|(view, inventory)| (view, Some(inventory)))
                } else {
                    hot.metadata
                        .lifecycle_view(&hot.id)
                        .await
                        .map(|view| (view, None))
                };
                let sample = match observed {
                    Ok((view, inventory)) => {
                        let pending: std::collections::BTreeSet<_> = view
                            .pending_tickets
                            .into_iter()
                            .map(|ticket| ticket.ticket_id)
                            .collect();
                        let now = start.elapsed().as_millis();
                        let mut sample = json!({"sample_ms": now,
                            "pending": pending.len(), "new_since_prior_sample": pending.difference(&prior_tickets).count(),
                            "left_since_prior_sample": prior_tickets.difference(&pending).count()});
                        if let Some(inventory) = inventory {
                            first_observed.retain(|id, _| pending.contains(id));
                            let oldest_ms = pending
                                .iter()
                                .map(|id| now - *first_observed.entry(id.clone()).or_insert(now))
                                .max();
                            sample["revision"] = json!(view.revision);
                            sample["oldest_since_first_sample_ms"] = json!(oldest_ms);
                            sample["inventory"] = json!(inventory);
                        }
                        prior_tickets = pending;
                        sample
                    }
                    Err(error) => {
                        json!({"sample_ms": start.elapsed().as_millis(), "error": error.to_string()})
                    }
                };
                reports.last_mut().unwrap()["retirement_turnover"] = sample;
            }
            ledger.push(puts);
            ordinal += seconds * hz;
            phase_start = Instant::now().max(phase_start + Duration::from_secs(seconds as u64));
        }
        done.send(true).unwrap();
        let snapshot = hot.metadata.snapshot(&hot.id).await.unwrap();
        let watermark = snapshot.manifest.unwrap().indexed_through;
        reports.last_mut().unwrap()["after_request_drain"] = json!({
            "sample_ms": start.elapsed().as_millis(),
            "cursor": snapshot.cursor,
            "indexed_through": watermark,
            "wal_floor": snapshot.wal_floor,
            "unindexed_batches": snapshot.wal.iter()
                .filter(|w| w.token.last_sequence > watermark).count(),
        });
        if audit_phase_boundaries {
            let last = reports.last_mut().unwrap();
            last["phase_frontier_after_drain"] = last["after_request_drain"].clone();
        }
        (ledger, reports)
    };
    let mut cleanup_stop = finished.clone();
    let cleanup = async {
        if !waits.sample_retirement_turnover {
            return;
        }
        // Production runs deletion independently from checkpoint visits. Target the
        // written index here so both arms actually exercise ticket turnover.
        loop {
            tokio::select! {
                biased;
                _ = cleanup_stop.changed() => break,
                _ = tokio::time::sleep(interval) => {}
            }
            let result = s3v_objstore::with_io_owner(
                s3v_objstore::IoOwner::Cleanup,
                hot.maintenance.drain_pending_batch(
                    &hot.principal,
                    &hot.id,
                    false,
                    Some(&cleanup_stop),
                ),
            )
            .await;
            eprintln!(
                "{}",
                json!({"event": "hot_retirement_drain",
                "sample_ms": start.elapsed().as_millis(), "completed": result.as_ref().ok(),
                "error": result.as_ref().err().map(ToString::to_string)})
            );
            if *cleanup_stop.borrow() {
                break;
            }
        }
    };
    let maintenance = schedule(items, interval, start, &hot, &peer, &quiet, finished);
    let ((ledger, mut reports), (), (visits, samples, floors)) = tokio::join!(
        traffic,
        Box::pin(cleanup),
        async {
            if waits.refuse_manifest_once {
                let state = (io.clone(), std::sync::OnceLock::new());
                crate::metadata::object::REFUSE_MANIFEST_ONCE
                .scope(state, async {
                    let measured = maintenance.await;
                    let failed = crate::metadata::object::REFUSE_MANIFEST_ONCE.with(|(_, used)| used.get().expect("fixture must reach manifest publication").clone());
                    let snapshot = hot.metadata.snapshot(&hot.id).await.unwrap();
                    let selected = snapshot.manifest.unwrap();
                    assert_ne!(selected.object,failed.object);
                    use object_store::ObjectStoreExt;
                    let path = object_store::path::Path::from(failed.object.key.as_str());
                    let retained = match hot.store.get(&path).await {
                        Ok(object) => {
                            let bytes = object.bytes().await.unwrap();
                            assert_eq!(bytes.len() as u64, failed.object.bytes);
                            assert_eq!(s3v_format::layout::checksum(&bytes),failed.object.sha256);
                            true
                        },
                        Err(object_store::Error::NotFound { .. }) => false,
                        Err(e) => panic!("could not audit failed checkpoint object: {e}"),
                    };
                    eprintln!("{}", json!({"event":"manifest_refusal_audit","failed_watermark":failed.indexed_through,
                        "selected_watermark":selected.indexed_through,"failed_object_present":retained}));
                    measured
                })
                .await
            } else {
                maintenance.await
            }
        }
    );
    for report in &mut reports {
        let start = u128::from(report["start_ms"].as_u64().unwrap());
        let end = start + u128::from(report["seconds"].as_u64().unwrap()) * 1000;
        report["cleanup_progress"] = cleanup_progress(&floors, start..end);
    }
    if waits.protected_same_cut {
        for t in [&hot, &quiet] {
            let (participants, live, peak, capacity) = t.reader.protected_same_cut_replay_usage();
            assert_eq!((participants, live), (0, 0));
            assert!(capacity > 0 && peak <= capacity);
            assert_eq!(t.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
        }
    }
    let state = hot.reader.read(&hot.principal, &hot.id).await.unwrap();
    let schema = hot.metadata.schema(&hot.id).await.unwrap();
    let mut ranges = Vec::new();
    let mut acks = 0;
    let mut committed_errors = 0;
    #[derive(Default, serde::Serialize)]
    struct Reconciled {
        absent: usize,
        committed: usize,
    }
    let mut ambiguous_by_status = std::collections::BTreeMap::new();
    for (phase_puts, report) in ledger.into_iter().zip(&mut reports) {
        let mut phase_acks = 0;
        let mut phase_committed_errors = 0;
        let mut phase_non_acks = std::collections::BTreeMap::new();
        for p in phase_puts {
            if p.status == 429 && !audit_phase_boundaries {
                for k in p.first..p.first + vectors_per_put {
                    assert!(!state.records.contains_key(&doc(k).key));
                }
                continue;
            }
            let (_, _, digest) =
                s3v_ingest::prepare_batch(&hot.id, &schema, &p.id, batch(p.first, vectors_per_put))
                    .unwrap()
                    .into_parts();
            let receipt = hot
                .metadata
                .lookup_request(&hot.id, &p.id, &digest)
                .await
                .unwrap();
            if p.status == 200 {
                assert!(receipt.is_some());
                acks += 1;
                phase_acks += 1;
            } else {
                assert!(
                    p.status != 429 || receipt.is_none(),
                    "a rejected put was committed"
                );
                let phase_counts = phase_non_acks
                    .entry(p.status)
                    .or_insert_with(Reconciled::default);
                if receipt.is_some() {
                    phase_counts.committed += 1;
                    phase_committed_errors += 1;
                } else {
                    phase_counts.absent += 1;
                }
                let counts = ambiguous_by_status
                    .entry(p.status)
                    .or_insert_with(Reconciled::default);
                if receipt.is_some() {
                    counts.committed += 1;
                } else {
                    counts.absent += 1;
                    for k in p.first..p.first + vectors_per_put {
                        assert!(!state.records.contains_key(&doc(k).key));
                    }
                }
                eprintln!(
                    "{}",
                    json!({
                        "event": "signed_put_reconciliation", "request_id": p.id,
                        "status": p.status, "receipt": receipt,
                    })
                );
            }
            if let Some(token) = receipt {
                committed_errors += usize::from(p.status != 200);
                assert_eq!(
                    token.last_sequence - token.first_sequence + 1,
                    vectors_per_put as u64
                );
                for offset in 0..vectors_per_put {
                    let d = doc(p.first + offset);
                    let record = &state.records[&d.key];
                    assert_eq!(record.document, d);
                    assert_eq!(record.sequence, token.first_sequence + offset as u64);
                }
                ranges.push(token.first_sequence);
            }
        }
        if audit_phase_boundaries {
            report["historical_membership_reads"] = json!(waits.historical_membership_reads);
            report["recover_checkpoint_failure"] = json!(waits.recover_checkpoint_failure);
            report["wal_ticket_priority"] = json!(waits.wal_ticket_priority);
            report["retirement_pages"] = json!(waits.retirement_pages);
            report["retry_predecessor_cas"] = json!(waits.retry_predecessor_cas);
            report["append_refresh_identity_precheck"] =
                json!(waits.append_refresh_identity_precheck);
            report["verified_acks"] = json!(phase_acks);
            report["committed_errors"] = json!(phase_committed_errors);
            report["non_ack_by_status"] = json!(phase_non_acks);
        }
    }
    assert!(acks > 0, "signed workload acknowledged no puts");
    ranges.sort_unstable();
    assert!(
        ranges
            .iter()
            .enumerate()
            .all(|(i, s)| *s == (BASE + vectors_per_put * i + 1) as u64)
    );
    assert_eq!(state.cursor, (BASE + vectors_per_put * ranges.len()) as u64);
    let mut summary = json!({
        "overlap_receipt_precheck": waits.overlap_receipt_precheck,
        "compaction_receipt_reads_override": waits.compaction_receipt_reads,
        "optimistic_compaction_attempts": waits.optimistic_compaction_attempts,
        "reuse_compaction_membership": waits.reuse_compaction_membership,
        "prepare_compaction_outside_lock": waits.optimistic_compaction_attempts > 0,
        "wal_key_summaries": waits.wal_key_summaries, "reader_cache_bytes": waits.reader_cache_bytes,
        "snapshot_wait_ms": waits.snapshot.as_millis(), "read_cpu_wait_ms": waits.cpu.as_millis(), "scoring_cpu_wait_ms": waits.scoring_cpu.as_millis(), "encryption_wait_ms": encryption_wait.as_millis(),
        "checkpoint_miss": CHECKPOINT_MISS.try_with(|e| json!({"retry":e.retry, "repair":e.repair, "elapsed_ms":e.observed_ms.get().expect("checkpoint never reached the fault")})).ok(),
        "overlap_append_reads":waits.overlap_append_reads,"overlap_control_reads":waits.overlap_control_reads,"fresh_projections":waits.fresh_projections,"overlap_writer_reads":waits.overlap_writer_reads,"newest_first_keys":waits.newest_first_keys,"committing_request_version": waits.committing_request_version, "planned_request_version": waits.planned_request_version, "verified_retry_slot": waits.verified_retry_slot, "precheck_reader_reap": waits.precheck_reader_reap, "create_first": waits.create_first, "share_wal": waits.share_wal, "checkpoint_build_wait_ms": waits.checkpoint_build_wait.as_millis(), "checkpoint_load_wait_ms": waits.checkpoint_load_wait.as_millis(), "reuse_publication_base": waits.reuse_publication_base, "reuse_writer_schema": waits.reuse_writer_schema, "reserve_wal": waits.reserve_wal, "checkpoint_wal_grants": io.checkpoint_wal_grants(),
        "posting_window": posting_window, "publisher": format!("{role:?}"), "group_bytes": role.group_bytes(), "items": items,
        "interval_ms": interval.as_millis(), "phases": reports, "sampled_wal": samples, "visits": visits,
        "verified_acks": acks, "committed_errors": committed_errors, "non_ack_by_status": ambiguous_by_status,
        "cursor": state.cursor,
    });
    summary["start_based_directory_interval"] = json!(
        START_BASED_DIRECTORY_INTERVAL
            .try_with(|v| *v)
            .unwrap_or(false)
    );
    summary["shared_posting_upload_window"] = json!(
        crate::checkpoint::SHARED_POSTING_UPLOAD_WINDOW
            .try_with(|enabled| *enabled)
            .unwrap_or(false)
    );
    if let Some(candidate) = waits.retirement_ann_candidate {
        let serial_uploads = crate::checkpoint::SERIAL_POSTING_UPLOADS
            .try_with(|enabled| *enabled)
            .unwrap_or(false);
        let release = s3v_objstore::fenced_retirement_release();
        summary["fenced_retirement_release"] = json!(release);
        let encrypt_ms = CHECKPOINT_ENCRYPTION_WAIT.try_with(|w| w.as_millis()).ok();
        if let Some(grace) = waits.prompt_retirement_grace {
            summary["prompt_retirement_grace"] = json!(grace);
            if let Some(wait) = waits.protected_posting_cpu_wait {
                summary["protected_posting_cpu_wait_ms"] = json!(wait.as_millis());
            }
        }
        if let Some(proofs) = waits.cross_visit_compaction_proofs {
            summary["cross_visit_compaction_proofs"] = json!(proofs);
        }
        if let Some(width) = waits.ann_wal_loader_width {
            summary["ann_wal_loader_width"] = json!(width);
        }
        if let Some(ms) = encrypt_ms {
            summary["checkpoint_encryption_wait_ms"] = json!(ms);
        }
        if let Some(slots) = waits.ann_wal_group_slots {
            summary["repair_unconfirmed_checkpoint"] = json!(waits.repair_unconfirmed_checkpoint);
            summary["ann_wal_group_slots"] = json!(slots);
        }
        summary["retirement_ann_candidate"] = json!(candidate);
        summary["serial_posting_uploads"] = json!(serial_uploads);
        for phase in summary["phases"].as_array_mut().unwrap() {
            if let Some(slots) = waits.ann_wal_group_slots {
                phase["repair_unconfirmed_checkpoint"] = json!(waits.repair_unconfirmed_checkpoint);
                phase["ann_wal_group_slots"] = json!(slots);
            }
            phase["newest_first_keys"] = json!(waits.newest_first_keys);
            if let Some(grace) = waits.prompt_retirement_grace {
                phase["prompt_retirement_grace"] = json!(grace);
                if let Some(wait) = waits.protected_posting_cpu_wait {
                    phase["protected_posting_cpu_wait_ms"] = json!(wait.as_millis());
                }
            }
            if let Some(proofs) = waits.cross_visit_compaction_proofs {
                phase["cross_visit_compaction_proofs"] = json!(proofs);
            }
            phase["retirement_ann_candidate"] = json!(candidate);
            phase["serial_posting_uploads"] = json!(serial_uploads);
            phase["fenced_retirement_release"] = json!(release);
            if let Some(width) = waits.ann_wal_loader_width {
                phase["ann_wal_loader_width"] = json!(width);
            }
            if let Some(ms) = encrypt_ms {
                phase["checkpoint_encryption_wait_ms"] = json!(ms);
            }
        }
    }
    if waits.protected_same_cut {
        summary["protected_reader"] = json!({
            "weak_wal_decode_reuse":true, "same_cut_replay":true,
            "retained_plaintext_bytes":0, "configured_checkpoint_cache_bytes":PACKAGED_CHECKPOINT_CACHE_BYTES,
            "materialized_cpu_wait_ms":waits.cpu.as_millis(), "wal_fetch_width":1, "centroid_probes":13
        });
    }
    summary["replay_cache"] = json!(waits.replay_cache);
    summary["independent_claimed_maintenance"] = json!(waits.independent_claimed_maintenance);
    summary["preload_compaction"] = json!(waits.preload_compaction);
    summary["stale_compaction_hint"] = json!(waits.stale_compaction_hint);
    summary["overlap_compaction_resume_reads"] = json!(waits.overlap_compaction_resume_reads);
    summary["append_refresh_identity_precheck"] = json!(waits.append_refresh_identity_precheck);
    summary["historical_membership_reads"] = json!(waits.historical_membership_reads);
    if let Some(enabled) = waits.checkpoint_admission {
        summary["checkpoint_admission"] = json!(enabled);
    }
    summary["recover_checkpoint_failure"] = json!(waits.recover_checkpoint_failure);
    summary["wal_ticket_priority"] = json!(waits.wal_ticket_priority);
    summary["retirement_pages"] = json!(waits.retirement_pages);
    if waits.sample_retirement_turnover {
        use futures::TryStreamExt;
        use object_store::{ObjectStore, path::Path};
        let prefix = Path::from(
            s3v_format::layout::slot_object_prefix(
                &hot.id,
                s3v_format::layout::SlotObjectFamily::Retirements,
            )
            .unwrap(),
        );
        let (objects, bytes) = hot
            .store
            .list(Some(&prefix))
            .try_fold((0_u64, 0_u64), |(objects, bytes), object| async move {
                Ok((objects + 1, bytes + object.size))
            })
            .await
            .unwrap();
        summary["physical_retirement_pages_after_audit"] = json!({"objects":objects,"bytes":bytes});
    }
    summary["retry_predecessor_cas"] = json!(waits.retry_predecessor_cas);
    summary["compaction_retry_turn"] = json!(waits.compaction_retry_turn);
    summary["compaction_append_links"] = json!(waits.compaction_append_links.unwrap_or(1));
    summary["preverify_owner_receipts"] = json!(waits.preverify_owner_receipts);
    summary["owner_compaction"] = json!(waits.owner_compaction);
    summary["compaction_writer_turn_ms"] = json!(waits.compaction_writer_turn.as_millis());
    summary["compaction_append_yield"] = json!(waits.compaction_append_yield);
    summary["retain_failed_revisit"] = json!(RETAIN_FAILED_REVISIT.try_with(|v| *v).ok());
    summary["paced_revisit"] = json!(PACED_REVISIT.try_with(|v| *v).unwrap_or(false));
    summary["targeted_revisit"] = json!(TARGETED_REVISIT.try_with(|v| *v).unwrap_or(false));
    summary["posting_wait_ms"] = json!(waits.posting_wait.as_millis());
    summary["append_replay"] = json!(waits.append_replay);
    summary["compaction_membership_wait_ms"] = json!(waits.compaction_membership_wait.as_millis());
    if let Some((samples, dropped)) = io.admission_refusals() {
        summary["pending_refusals"] = json!({"samples":samples,"dropped":dropped});
    }
    eprintln!("signed_schedule {summary}");
    reports
}

#[path = "signed_checkpoint_schedule_cases.rs"]
mod cases;
use cases::{
    PACKAGED_CHECKPOINT_CACHE_BYTES, RAM_CACHED_READER, cleanup_progress,
    combined_candidate_settings, decode_fixture_query, fixed_key_points, fixed_tail_points,
    fresh_decode_reader,
};
