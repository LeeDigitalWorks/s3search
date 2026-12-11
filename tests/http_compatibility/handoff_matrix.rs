//! One ingress and two owner APIs share an in-memory object store. Apply the
//! prepared protocol at fixed offsets from the first offered put in each arm.
use super::*;
use futures::future::join_all;
use tokio::time::{Instant, sleep, sleep_until};

const ARM_MS: u64 = 6_000;
const WRITES: u64 = ARM_MS / 500;

struct Sample {
    lane: &'static str,
    offered: Instant,
    ended: Instant,
    status: u16,
    receipt: Option<String>,
}

fn summary(rows: &[&Sample]) -> Value {
    let mut times: Vec<_> = rows
        .iter()
        .filter(|r| r.status == 200)
        .map(|r| (r.ended - r.offered).as_micros() as u64)
        .collect();
    times.sort_unstable();
    let rank = (times.len() * 95).div_ceil(100);
    let p95 = times.get(rank.saturating_sub(1));
    json!({"offered": rows.len(), "ok":times.len(),
           "429":rows.iter().filter(|r|r.status==429).count(),
           "p95_us": p95})
}

async fn sample(
    app: &Router,
    arm: usize,
    tick: u64,
    lane: &'static str,
    offered: Instant,
) -> Sample {
    sleep_until(offered).await;
    let is_put = lane == "put";
    let keys: Vec<_> = (0..4).map(|i| format!("m{arm}-{tick}-{i}")).collect();
    let payload = if is_put {
        let vectors: Vec<_> = keys.iter().enumerate().map(|(i, key)| json!({
            "key":key, "data":{"float32":vec![(1 + 1000 * arm as u64 + tick*4 + i as u64) as f64;128]}})).collect();
        json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":vectors})
    } else {
        json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","topK":1,
               "queryVector":{"float32":vec![0.;128]}})
    };
    let (status, id, reply) = request(
        app,
        if lane == "quiet" { PEER } else { HOT },
        if is_put {
            "/PutVectors"
        } else {
            "/QueryVectors"
        },
        payload.clone(),
    )
    .await;
    let ended = Instant::now();
    if is_put && status == 200 {
        let (get, _, read) = request(
            app,
            HOT,
            "/GetVectors",
            json!({"vectorBucketName":"demo-bucket",
            "indexName":"demo-index","returnData":true,"keys":keys}),
        )
        .await;
        assert_eq!(get, 200);
        let mut actual = read["vectors"].as_array().unwrap().clone();
        actual.sort_by(|a, b| a["key"].as_str().cmp(&b["key"].as_str()));
        assert_eq!(actual, payload["vectors"].as_array().unwrap().clone());
    } else if is_put {
        assert_eq!(status, 429, "{reply}");
        assert_eq!(reply["message"], "Writer handoff wait capacity exhausted");
    } else {
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["vectors"][0]["key"], "seed");
    }
    Sample {
        lane,
        offered,
        ended,
        status: status.as_u16(),
        receipt: is_put.then_some(id),
    }
}

pub(super) async fn run(
    app: &Router,
    ingress: Arc<WriterRoutes>,
    owners: [Arc<WriterRoutes>; 2],
    endpoints: [&str; 2],
    store: &Arc<TestStore>,
    hot: &s3search::model::IndexId,
) {
    let seed = json!({"vectorBucketName":"demo-bucket","indexName":"demo-index",
        "vectors":[{"key":"seed","data":{"float32":vec![0.;128]}}]});
    for key in [HOT, PEER] {
        assert_eq!(request(app, key, "/PutVectors", seed.clone()).await.0, 200);
    }
    let docs = endpoints.map(|s| serde_json::from_str::<Value>(s).unwrap());
    let mut current = docs[0].clone();
    let audit = s3v_commit::ObjectMetadata::new(store.clone(), "signed_assignment", None).unwrap();
    let mut cursor = 1;
    // Each offset is exercised in both directions. The prolonged projection
    // deliberately exceeds the arrival coverage of four parked writes.
    for (arm, (offset, lag)) in [
        (120, 600),
        (120, 600),
        (700, 600),
        (700, 600),
        (1250, 600),
        (1250, 600),
        (700, 2800),
        (700, 2800),
    ]
    .into_iter()
    .enumerate()
    {
        let source = arm % 2;
        let target = 1 - source;
        let revision = current["revision"].as_u64().unwrap();
        let row = &current["assignments"][0];
        let mut prepare = current.clone();
        prepare["revision"] = json!(revision + 1);
        prepare["finish_groups"] = json!({"tenant":hot.tenant,"index":hot.index});
        let mut pause = current.clone();
        pause["revision"] = json!(revision + 1);
        pause["assignments"][0]["paused"] = json!(true);
        let mut next = docs[target].clone();
        next["revision"] = json!(revision + 2);
        next["assignments"][0]["predecessor"] = json!({
            "owner":row["owner"], "epoch":row["predecessor"]["epoch"].as_u64().unwrap()+1});
        let start = Instant::now();
        let switch = start + Duration::from_millis(offset);
        let control = async {
            sleep_until(switch).await;
            owners[source]
                .drain_and_replace_json(&prepare.to_string())
                .await
                .unwrap();
            ingress
                .drain_and_replace_json(&pause.to_string())
                .await
                .unwrap();
            let next = next.to_string();
            // A lagging successor keeps ingress paused even when the incumbent has drained.
            owners[source].drain_and_replace_json(&next).await.unwrap();
            sleep(Duration::from_millis(lag)).await;
            owners[target].drain_and_replace_json(&next).await.unwrap();
            ingress.drain_and_replace_json(&next).await.unwrap();
            Instant::now()
        };
        let mut traffic = Vec::new();
        for tick in 0..WRITES * 2 {
            let at = start + Duration::from_millis(tick * 250);
            traffic.push(sample(app, arm, tick, "hot", at));
            if tick % 2 == 0 {
                traffic.push(sample(app, arm, tick, "quiet", at));
                traffic.push(sample(app, arm, tick, "put", at));
            }
        }
        let (end, rows) = tokio::join!(control, join_all(traffic));
        let mut ranges = Vec::new();
        for r in &rows {
            if let Some(id) = &r.receipt {
                let receipt = audit.lookup_request_receipt(hot, id).await.unwrap();
                if r.status == 200 {
                    let range = receipt.unwrap();
                    assert_eq!(range.last_sequence - range.first_sequence, 3);
                    ranges.push(range.first_sequence);
                } else {
                    assert!(receipt.is_none());
                }
            }
        }
        ranges.sort_unstable();
        for first in &ranges {
            assert_eq!(*first, cursor + 1);
            cursor += 4;
        }
        assert_eq!(audit.snapshot(hot).await.unwrap().cursor, cursor);
        let mut report = json!({"direction":format!("{}->{}",row["owner"].as_str().unwrap(),next["assignments"][0]["owner"].as_str().unwrap()),
                              "offset_ms":offset,"projection_ms":lag,"controller_ms":(end-switch).as_millis(),
                              "exact_reads_and_ranges":ranges.len()});
        for lane in ["put", "hot", "quiet"] {
            let full: Vec<_> = rows.iter().filter(|r| r.lane == lane).collect();
            let overlap: Vec<_> = full
                .iter()
                .copied()
                .filter(|r| r.offered <= end && r.ended >= switch)
                .collect();
            report[lane] = json!({"full":summary(&full),"switch":summary(&overlap)});
        }
        println!("SIGNED_HANDOFF_MATRIX {report}");
        if lag == 600 {
            assert_eq!(ranges.len(), WRITES as usize);
        } else {
            assert!(ranges.len() < WRITES as usize);
        }
        for lane in ["hot", "quiet"] {
            for window in ["switch", "full"] {
                assert!(report[lane][window]["p95_us"].as_u64().unwrap() < 750_000);
            }
        }
        current = next;
    }
}
