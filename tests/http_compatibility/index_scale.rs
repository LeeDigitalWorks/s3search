//! Matched signed traffic on one ingress and two fixed-capacity writer endpoints.
use super::*;
use futures::future::join_all;
use s3search::{
    metrics::{Metrics, MetricsServer},
    model::IndexId,
};
use std::collections::BTreeMap;
use tokio::time::{Instant, sleep_until};

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Policy {
    Backlog,
    Direct,
}

impl Policy {
    pub(super) fn configure(self, api: Api) -> Api {
        let wait = Duration::from_millis(1400);
        match self {
            Self::Backlog => {
                api.with_opportunistic_group_commit_queue(wait, 262144, Duration::ZERO)
            }
            Self::Direct => api,
        }
    }
}

pub(super) fn name(i: usize) -> String {
    if i == 0 {
        "demo-index".into()
    } else {
        format!("index-{i}")
    }
}

fn vectors(label: &str, count: usize, start: usize) -> Vec<Value> {
    (0..count)
        .map(|i| {
            json!({"key":format!("{label}-{i:02}"),
        "data":{"float32":vec![(start+i) as f32;128]}})
        })
        .collect()
}

struct Sample {
    lane: &'static str,
    index: usize,
    status: u16,
    latency: Duration,
    ended: Instant,
    receipt: Option<String>,
    readback_status: Option<u16>,
}

async fn scheduled(
    app: &Router,
    at: Instant,
    lane: &'static str,
    slot: usize,
    indexes: usize,
) -> Sample {
    let index = if lane == "quiet" { 0 } else { slot % indexes };
    let key = if lane == "quiet" { PEER } else { HOT };
    let mut body = json!({"vectorBucketName":"demo-bucket","indexName":name(index)});
    let operation = if lane == "put" {
        body["vectors"] = json!(vectors(&format!("put-{slot}"), 4, slot * 4 + 100));
        "/PutVectors"
    } else {
        body["queryVector"] = json!({"float32":vec![0.;128]});
        body["topK"] = json!(1);
        "/QueryVectors"
    };
    sleep_until(at).await;
    let (status, id, data) = request(app, key, operation, body.clone()).await;
    let ended = Instant::now();
    let mut readback_status = None;
    if status == 200 && lane == "put" {
        let expected = body["vectors"].as_array().unwrap();
        let keys: Vec<_> = expected.iter().map(|v| &v["key"]).collect();
        let (status, _, found) = request(
            app,
            HOT,
            "/GetVectors",
            json!({"vectorBucketName":"demo-bucket",
            "indexName":name(index),"keys":keys,"returnData":true}),
        )
        .await;
        readback_status = Some(status.as_u16());
        if status == 200 {
            let mut found = found["vectors"].as_array().unwrap().clone();
            found.sort_by(|a, b| a["key"].as_str().cmp(&b["key"].as_str()));
            assert_eq!(&found, expected);
        }
    } else if status == 200 {
        let first_seed = index * (16 / indexes);
        assert_eq!(data["vectors"][0]["key"], format!("seed-{first_seed:02}"));
    }
    Sample {
        lane,
        index,
        status: status.as_u16(),
        latency: ended - at,
        ended,
        receipt: (lane == "put").then_some(id),
        readback_status,
    }
}

// Scrape each actual owner's cumulative counters outside the traffic window.
async fn owner_times(server: &MetricsServer) -> [f64; 4] {
    let text = reqwest::get(format!("http://{}/metrics", server.local_addr()))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    [
        "s3search_put_commit_wait_seconds_sum ",
        "s3search_put_commit_wait_seconds_count ",
        "s3search_queue_publication_seconds_sum ",
        "s3search_queue_publication_seconds_count ",
    ]
    .map(|prefix| {
        text.lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap()
            .parse()
            .unwrap()
    })
}

#[derive(Clone, Copy)]
pub(super) struct Workload {
    pub puts_per_second: usize,
    pub seconds: usize,
    pub policy: Policy,
    pub require_all_readbacks: bool,
}

pub(super) async fn run(
    app: &Router,
    store: &Arc<TestStore>,
    hot: &[IndexId],
    split: bool,
    workload: Workload,
    metrics: [Arc<Metrics>; 2],
) {
    let Workload {
        puts_per_second: rate,
        seconds,
        policy,
        require_all_readbacks,
    } = workload;
    let audit = s3v_commit::ObjectMetadata::new(store.clone(), "signed_assignment", None).unwrap();
    let seed_rows = 16 / hot.len();
    let seeds = vectors("seed", 16, 0);
    for (key, i, rows) in seeds
        .chunks(seed_rows)
        .enumerate()
        .map(|(i, rows)| (HOT, i, rows))
        .chain([(PEER, 0, &seeds[..1])])
    {
        assert_eq!(
            request(
                app,
                key,
                "/PutVectors",
                json!({"vectorBucketName":"demo-bucket","indexName":name(i),
            "vectors":rows})
            )
            .await
            .0,
            200
        );
        assert_eq!(
            request(
                app,
                key,
                "/QueryVectors",
                json!({"vectorBucketName":"demo-bucket","indexName":name(i),
            "queryVector":{"float32":vec![0.;128]},"topK":1})
            )
            .await
            .0,
            200
        );
    }
    let mut initial = Vec::new();
    for id in hot {
        initial.push(audit.snapshot(id).await.unwrap());
    }
    let mut metrics_servers = Vec::new();
    let mut baseline = Vec::new();
    for owner in metrics {
        let server = MetricsServer::bind("127.0.0.1:0".parse().unwrap(), owner)
            .await
            .unwrap();
        baseline.push(owner_times(&server).await);
        metrics_servers.push(server);
    }
    store.reset_stats();
    #[cfg(target_os = "linux")]
    let cpu_start_ns = crate::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
    let start = Instant::now();
    let mut traffic = Vec::new();
    for (lane, lane_rate) in [("put", rate), ("hot", 4), ("quiet", 2)] {
        for slot in 0..seconds * lane_rate {
            let offset = Duration::from_secs_f64(slot as f64 / lane_rate as f64);
            traffic.push(scheduled(app, start + offset, lane, slot, hot.len()));
        }
    }
    let samples = join_all(traffic).await;
    let wall_secs = start.elapsed().as_secs_f64();
    #[cfg(target_os = "linux")]
    let cpu_secs = (crate::clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID) - cpu_start_ns) as f64 / 1e9;
    let stats = store.stats();
    let mut report = json!({"policy":policy,"indexes":hot.len(),"split":split,"offered_puts_s":rate,"seconds":seconds,
        "mixed_store_gets":stats.get_calls,"mixed_store_puts":stats.put_calls,
        "mixed_creates":stats.creates,"mixed_updates":stats.updates,"mixed_precondition_failures":stats.conditional_rejections});
    report["traffic_wall_seconds"] = json!(wall_secs);
    report["available_parallelism"] =
        json!(std::thread::available_parallelism().ok().map(|n| n.get()));
    report["runtime_workers"] = json!(tokio::runtime::Handle::current().metrics().num_workers());
    #[cfg(target_os = "linux")]
    {
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let model = cpuinfo
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.trim() == "model name");
        report["cpu_model"] = json!(model.map(|(_, name)| name.trim()));
        report["process_cpu_seconds"] = json!(cpu_secs);
        report["mean_cores_used"] = json!(cpu_secs / wall_secs);
    }
    for lane in ["put", "hot", "quiet"] {
        let mut ok = Vec::new();
        let mut statuses = BTreeMap::<u16, usize>::new();
        for sample in samples.iter().filter(|s| s.lane == lane) {
            *statuses.entry(sample.status).or_default() += 1;
            if sample.status == 200 {
                ok.push(sample.latency.as_micros());
            }
        }
        ok.sort_unstable();
        let p95 = (ok.len() * 95).div_ceil(100).checked_sub(1).map(|i| ok[i]);
        report[lane] = json!({"statuses":statuses,"p95_us":p95});
    }
    let mut readback_statuses = BTreeMap::<u16, usize>::new();
    for status in samples.iter().filter_map(|s| s.readback_status) {
        *readback_statuses.entry(status).or_default() += 1;
    }
    report["immediate_readback_statuses"] = json!(readback_statuses);
    let mut acked = 0;
    let mut per_index = Vec::new();
    for (i, id) in hot.iter().enumerate() {
        let mut ranges = Vec::new();
        for sample in samples
            .iter()
            .filter(|s| s.index == i && s.receipt.is_some())
        {
            let receipt = audit
                .lookup_request_receipt(id, sample.receipt.as_ref().unwrap())
                .await
                .unwrap();
            if sample.status == 200 {
                let receipt = receipt.unwrap();
                assert_eq!(receipt.last_sequence, receipt.first_sequence + 3);
                ranges.push(receipt.first_sequence);
            } else {
                assert!(receipt.is_none());
            }
        }
        ranges.sort_unstable();
        for (j, first) in ranges.iter().enumerate() {
            assert_eq!(*first, initial[i].cursor + 1 + 4 * j as u64);
        }
        let end = audit.snapshot(id).await.unwrap();
        assert_eq!(end.cursor, initial[i].cursor + 4 * ranges.len() as u64);
        acked += ranges.len();
        let new_wal = &end.wal[initial[i].wal.len()..];
        let wal_bytes: u64 = new_wal.iter().map(|reference| reference.object.bytes).sum();
        per_index.push(json!({"acks":ranges.len(),"wal_publications":new_wal.len(),
            "selected_wal_bytes":wal_bytes,"wal_lag_rows":end.cursor-end.wal_floor}));
    }
    let offered_end = start + Duration::from_secs(seconds as u64);
    let last = samples
        .iter()
        .filter(|s| s.lane == "put")
        .map(|s| s.ended)
        .max()
        .unwrap();
    let elapsed = last.max(offered_end) - start;
    report["indexes_measured"] = json!(per_index);
    report["acks_per_s"] = json!(acked as f64 / elapsed.as_secs_f64());
    report["acknowledged_vectors_per_s"] = json!(4. * acked as f64 / elapsed.as_secs_f64());
    let mut totals = [0.; 4];
    let mut submissions = Vec::new();
    for (server, before) in metrics_servers.into_iter().zip(baseline) {
        let after = owner_times(&server).await;
        for i in 0..4 {
            totals[i] += after[i] - before[i];
        }
        submissions.push((after[1] - before[1]) as usize);
        server.shutdown().await.unwrap();
    }
    report["owner_submissions"] = json!(submissions);
    report["commit_wait_count"] = json!(totals[1]);
    report["commit_wait_ms_mean"] = json!(1000. * totals[0] / totals[1]);
    report["publication_count"] = json!(totals[3]);
    report["publication_ms_mean"] = json!((totals[3] > 0.).then(|| 1000. * totals[2] / totals[3]));
    let all_visible = readback_statuses.get(&200).copied().unwrap_or(0) == acked;
    report["every_ack_immediately_visible"] = json!(all_visible);
    println!("INDEX_PLACEMENT {report}");
    if require_all_readbacks {
        assert!(
            all_visible,
            "an acknowledged batch failed immediate readback"
        );
    }
}
