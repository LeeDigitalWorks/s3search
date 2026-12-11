//! Signed post-ACK visibility and query latency while writes change the selected WAL suffix.
use super::*;

const TAIL_BATCHES: usize = 162;
const SEED_ROWS: usize = 128;
const PUT_ROWS: usize = 4;
const SECONDS: usize = 30;
const INITIAL_CURSOR: usize = BASE + TAIL_BATCHES * SEED_ROWS;

struct WriteObservation {
    first: usize,
    id: String,
    status: u16,
    put: Sample,
    point: Option<Sample>,
    query: Option<Sample>,
}

async fn query_row(reader: &Router, credential: &str, row: usize, lane: &str) -> Result<()> {
    let expected = doc(row);
    let (id, status, body) = call(
        reader,
        credential,
        "/QueryVectors",
        json!({"topK":1,"queryVector":{"float32":expected.vector}}),
    )
    .await;
    eprintln!(
        "{}",
        json!({"event":"changing_cut_query","lane":lane,"request_id":id,"status":status})
    );
    success(status, &body)?;
    assert_eq!(body["vectors"], json!([{"key":expected.key}]));
    Ok(())
}

async fn timed(read: impl std::future::Future<Output = Result<()>>) -> Sample {
    let started = Instant::now();
    let error = read.await.err().map(|e| e.to_string());
    (started.elapsed().as_millis() as u64, error)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "signed exact reads after ACK on a changing 162-batch protected WAL tail"]
async fn signed_changing_cut_replay() {
    for sharing in [false, true] {
        let io = ImmutableIoBudget::default();
        let cpu = Arc::new(Semaphore::new(4));
        let waits = combined_candidate_settings();
        let tenant =
            |name| Tenant::with_admission(name, 1, &io, &cpu, waits, Duration::from_millis(5), 4);
        let mut hot = tenant("hot").await;
        let mut quiet = tenant("quiet").await;
        for i in 0..TAIL_BATCHES {
            let first = BASE + i * SEED_ROWS;
            let token = hot
                .writer
                .apply(
                    &hot.principal,
                    &hot.id,
                    &hot.token,
                    &format!("changing-seed-{i}"),
                    batch(first, SEED_ROWS),
                )
                .await
                .unwrap();
            assert_eq!(token.last_sequence, (first + SEED_ROWS) as u64);
        }
        let cut = hot.metadata.snapshot(&hot.id).await.unwrap();
        assert_eq!(cut.cursor, INITIAL_CURSOR as u64);
        assert_eq!(cut.manifest.as_ref().unwrap().indexed_through, BASE as u64);
        assert_eq!(
            cut.wal
                .iter()
                .filter(|w| w.token.last_sequence > BASE as u64)
                .count(),
            TAIL_BATCHES
        );
        let cpu_wait = Some(Duration::from_millis(50));
        hot = fresh_decode_reader(hot, true, false, sharing, waits, cpu_wait);
        quiet = fresh_decode_reader(quiet, true, false, sharing, waits, cpu_wait);
        let reader = router(&[&hot, &quiet], ServingRole::Reader);
        let writer = router(&[&hot], ServingRole::Backlog);
        let writes = Mutex::new(Vec::new());
        let latest = std::sync::atomic::AtomicUsize::new(INITIAL_CURSOR - 1);
        let before = hot.store.stats();
        let start = Instant::now() + Duration::from_millis(100);
        eprintln!(
            "{}",
            json!({"event":"changing_cut_start","sharing":sharing})
        );
        let (hot_lane, quiet_lane, write_lane) = tokio::join!(
            signed_arrivals(start, SECONDS, 4, |_| query_row(
                &reader,
                "TESTHOT",
                latest.load(std::sync::atomic::Ordering::Acquire),
                "hot"
            )),
            signed_arrivals(start, SECONDS, 2, |n| query_row(
                &reader,
                "TESTQUIET",
                n % BASE,
                "quiet"
            )),
            signed_arrivals(start, SECONDS, 2, |n| {
                let (reader, writer, writes, latest) = (&reader, &writer, &writes, &latest);
                async move {
                    let first = INITIAL_CURSOR + PUT_ROWS * n;
                    let vectors: Vec<_> = (first..first + PUT_ROWS)
                        .map(|i| {
                            let d = doc(i);
                            json!({"key":d.key,"data":{"float32":d.vector}})
                        })
                        .collect();
                    let (id, status, body) =
                        call(writer, "TESTHOT", "/PutVectors", json!({"vectors":vectors})).await;
                    let due = start + Duration::from_millis((n * 500) as u64);
                    let put = (
                        due.elapsed().as_millis() as u64,
                        success(status, &body).err().map(|e| e.to_string()),
                    );
                    let (point, query) = if status == 200 {
                        latest.store(first + PUT_ROWS - 1, std::sync::atomic::Ordering::Release);
                        let (p, q) = tokio::join!(
                            timed(fixed_tail_points(reader, "TESTHOT", first)),
                            timed(query_row(
                                reader,
                                "TESTHOT",
                                first + PUT_ROWS - 1,
                                "post_ack"
                            ))
                        );
                        (Some(p), Some(q))
                    } else {
                        (None, None)
                    };
                    writes.lock().unwrap().push(WriteObservation {
                        first,
                        id,
                        status,
                        put,
                        point,
                        query,
                    });
                    Ok(())
                }
            })
        );
        let after = hot.store.stats();
        assert_eq!(hot.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
        assert_eq!(quiet.reader.decoded_wal_batch_budget().reserved_bytes(), 0);
        let writes = writes.into_inner().unwrap();
        assert_eq!(writes.len(), 2 * SECONDS);
        let records = hot.reader.read(&hot.principal, &hot.id).await.unwrap();
        let schema = hot.metadata.schema(&hot.id).await.unwrap();
        let mut ranges = Vec::new();
        let mut committed_non_acks = 0;
        let mut acks = 0;
        let mut puts = Vec::new();
        let mut points = Vec::new();
        let mut queries = Vec::new();
        let mut both_immediate = 0;
        for write in writes {
            let (_, _, digest) = s3v_ingest::prepare_batch(
                &hot.id,
                &schema,
                &write.id,
                batch(write.first, PUT_ROWS),
            )
            .unwrap()
            .into_parts();
            let token = hot
                .metadata
                .lookup_request(&hot.id, &write.id, &digest)
                .await
                .unwrap();
            if write.status == 200 {
                acks += 1;
                assert!(token.is_some());
                let point = write.point.unwrap();
                let query = write.query.unwrap();
                both_immediate += usize::from(point.1.is_none() && query.1.is_none());
                points.push(point);
                queries.push(query);
            } else {
                assert!(write.status != 429 || token.is_none());
                committed_non_acks += usize::from(token.is_some());
            }
            puts.push(write.put);
            if let Some(token) = token {
                ranges.push(token.first_sequence);
                assert_eq!(
                    token.last_sequence + 1 - token.first_sequence,
                    PUT_ROWS as u64
                );
                for offset in 0..PUT_ROWS {
                    let d = doc(write.first + offset);
                    let stored = &records.records[&d.key];
                    assert_eq!(stored.document, d);
                    assert_eq!(stored.sequence, token.first_sequence + offset as u64);
                }
            } else {
                for i in write.first..write.first + PUT_ROWS {
                    assert!(!records.records.contains_key(&doc(i).key));
                }
            }
        }
        assert!(acks > 0, "no ACKs to test");
        ranges.sort_unstable();
        for (i, first) in ranges.iter().enumerate() {
            assert_eq!(*first, (INITIAL_CURSOR + PUT_ROWS * i + 1) as u64);
        }
        assert_eq!(
            records.cursor,
            (INITIAL_CURSOR + ranges.len() * PUT_ROWS) as u64
        );
        eprintln!(
            "changing_cut_summary {}",
            json!({
                "sharing":sharing,"seconds":SECONDS,"seed_batches":TAIL_BATCHES,"initial_cursor":INITIAL_CURSOR,
                "watermark":BASE,"final_cursor":records.cursor,"hot":summary(&hot_lane.0),"quiet":summary(&quiet_lane.0),
                "puts":summary(&puts),"point":summary(&points),"post_ack_query":summary(&queries),
                "both_immediate":both_immediate,"verified_acks":acks,"committed_non_acks":committed_non_acks,
                "arrival_lateness":{"hot":hot_lane.1,"quiet":quiet_lane.1,"write":write_lane.1},
                "put_rows":PUT_ROWS,"vectors_per_s":2*PUT_ROWS,"hot_store_wal_gets":after.slot_get_calls-before.slot_get_calls,
                "hot_store_get_bytes":after.get_response_bytes-before.get_response_bytes
            })
        );
    }
}
