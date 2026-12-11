//! Fixed arrival local handoff drill. Record overload and audit every write outcome.
use super::*;
use futures::future::join_all;
use tokio::time::{Instant, sleep_until};

fn put_batch(prefix: &str) -> Value {
    let vectors: Vec<_> = (0..4)
        .map(|n| json!({"key":format!("{prefix}-{n}"),"data":{"float32":vec![1.0;128]}}))
        .collect();
    json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":vectors})
}

pub(super) async fn run(
    apps: [Router; 2],
    ingress: [Arc<WriterRoutes>; 2],
    owners: [Arc<WriterRoutes>; 2],
    [initial, moved]: [&str; 2],
    store: &Arc<TestStore>,
    hot: &s3search::model::IndexId,
    burst: bool,
) {
    use crate::clock_ns;
    let query = json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","topK":1,"queryVector":{"float32":vec![0.0;128]}});
    for tenant in [HOT, PEER] {
        let seed = json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":"seed","data":{"float32":vec![0.0;128]}}]});
        assert_eq!(request(&apps[0], tenant, "/PutVectors", seed).await.0, 200);
    }
    let mut pause: Value = serde_json::from_str(initial).unwrap();
    pause["revision"] = json!(3);
    pause["assignments"][0]["paused"] = json!(true);
    let pause = pause.to_string();
    let mut next: Value = serde_json::from_str(moved).unwrap();
    next["revision"] = json!(4);
    let next = next.to_string();
    let mut schedule = Vec::new();
    for tick in 0..48 {
        let at = tick * 250;
        schedule.push((
            at,
            "hot_query",
            HOT,
            tick % 2,
            "/QueryVectors",
            query.clone(),
        ));
        if tick % 2 == 0 {
            schedule.push((
                at,
                "quiet_query",
                PEER,
                tick / 2 % 2,
                "/QueryVectors",
                query.clone(),
            ));
            schedule.push((
                at,
                "steady_put",
                HOT,
                tick / 2 % 2,
                "/PutVectors",
                put_batch(&format!("steady-{tick}")),
            ));
        }
    }
    for n in 0..if burst { 40 } else { 0 } {
        schedule.push((
            4300,
            "burst_put",
            HOT,
            n % 2,
            "/PutVectors",
            put_batch(&format!("burst-{n}")),
        ));
    }
    let requests: Vec<_> = schedule
        .into_iter()
        .map(|(ms, lane, key, node, op, input)| {
            (ms, lane, node, signed_as(key, op, &input.to_string()))
        })
        .collect();
    store.reset_stats();
    let start_ns = clock_ns(libc::CLOCK_MONOTONIC);
    let cpu = clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID);
    let origin = Instant::now();
    let control = async {
        sleep_until(origin + Duration::from_millis(4000)).await;
        ingress[0].drain_and_replace_json(&pause).await.unwrap();
        sleep_until(origin + Duration::from_millis(4100)).await;
        ingress[1].drain_and_replace_json(&pause).await.unwrap();
        let paused_ms = origin.elapsed().as_millis();
        sleep_until(origin + Duration::from_millis(5200)).await;
        for node in owners.iter().rev().chain(ingress.iter()) {
            node.drain_and_replace_json(&next).await.unwrap();
        }
        (paused_ms, origin.elapsed().as_millis())
    };
    let traffic = join_all(requests.into_iter().map(|(ms, lane, node, req)| {
        let app = apps[node as usize].clone();
        async move {
            let due = origin + Duration::from_millis(ms);
            sleep_until(due).await;
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status().as_u16();
            let id = resp.headers()["x-amzn-requestid"]
                .to_str()
                .unwrap()
                .to_owned();
            let data = to_bytes(resp.into_body(), 16384).await.unwrap();
            if status == 200 && lane.ends_with("query") {
                assert_eq!(
                    serde_json::from_slice::<Value>(&data).unwrap()["vectors"][0]["key"],
                    "seed"
                );
            }
            let elapsed = due.elapsed().as_micros();
            let error = (status != 200)
                .then(|| serde_json::from_slice::<Value>(&data).unwrap()["message"].clone());
            (ms, lane, status, id, elapsed, error)
        }
    }));
    let ((paused_ms, resumed_ms), rows) = tokio::join!(control, traffic);
    let end_ns = clock_ns(libc::CLOCK_MONOTONIC);
    let cpu_ns = clock_ns(libc::CLOCK_PROCESS_CPUTIME_ID) - cpu;
    let stats = store.stats();
    println!(
        "CPU_WINDOW {}",
        json!({"start_ns":start_ns,"end_ns":end_ns})
    );
    println!(
        "HANDOFF_WINDOW {}",
        json!({"paused_ms":paused_ms,"resumed_ms":resumed_ms,"cpu_ns":cpu_ns,"gets":stats.get_calls,"puts":stats.put_calls,"creates":stats.creates,"updates":stats.updates,"conditional_rejections":stats.conditional_rejections})
    );
    let audit = s3v_commit::ObjectMetadata::new(store.clone(), "signed_assignment", None).unwrap();
    let mut sequences = vec![];
    for (ms, lane, status, id, elapsed_us, error) in rows {
        println!(
            "HANDOFF_REQUEST {}",
            json!({"arrival_ms":ms,"lane":lane,"status":status,"elapsed_us":elapsed_us,"error":error})
        );
        if lane.ends_with("put") {
            let r = audit.lookup_request_receipt(hot, &id).await.unwrap();
            if status == 200 {
                let r = r.unwrap();
                assert_eq!(r.last_sequence - r.first_sequence, 3);
                sequences.extend(r.first_sequence..=r.last_sequence);
            } else {
                assert!(r.is_none(), "failed request published");
            }
        }
    }
    sequences.sort_unstable();
    assert_eq!(
        sequences,
        (2..=1 + sequences.len() as u64).collect::<Vec<_>>()
    );
    assert_eq!(
        audit.snapshot(hot).await.unwrap().cursor,
        1 + sequences.len() as u64
    );
}
