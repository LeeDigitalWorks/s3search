use super::{signed_as, signed_demo::object_coordinator::TestStore};
use axum::{Router, body::to_bytes, http::StatusCode};
use s3search::{
    api::{Api, ApiConfig, WriterRoutes},
    auth::{LocalCredential, SigV4Verifier},
    catalog::{Catalog, ObjectCatalog},
    engine::Engine,
    http::ApiServer,
    metadata::object::ObjectMetadata,
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use std::{net::SocketAddr, sync::Arc, time::Duration};
use tower::ServiceExt;

const HOT: &str = "SYNTHETICKEY";
const PEER: &str = "PEERKEY";

async fn request(
    app: &Router,
    key: &str,
    operation: &str,
    input: Value,
) -> (StatusCode, String, Value) {
    let response = app
        .clone()
        .oneshot(signed_as(key, operation, &input.to_string()))
        .await
        .unwrap();
    let status = response.status();
    let id = response.headers()["x-amzn-requestid"]
        .to_str()
        .unwrap()
        .to_owned();
    let body = to_bytes(response.into_body(), 16_384).await.unwrap();
    (status, id, serde_json::from_slice(&body).unwrap())
}
fn put(key: &str) -> Value {
    json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","vectors":[{"key":key,"data":{"float32":[1,0]}}]})
}
fn assignment(
    id: &s3search::model::IndexId,
    owner: &str,
    endpoint: SocketAddr,
    from: &str,
    epoch: u64,
) -> Value {
    json!({"tenant":id.tenant,"index":id.index,"owner":owner,"endpoint":endpoint.to_string(),"predecessor":{"owner":from,"epoch":epoch}})
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signed_index_handoff_fences_inflight_writes_and_preserves_peer_and_receipts() {
    handoff(Move::ForcedBeforeFence).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn signed_index_handoff_preserves_selected_write_before_delayed_ack() {
    handoff(Move::ForcedAfterCommit).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planned_handoff_drains_old_put_and_resumes_waiter_on_successor() {
    tokio::time::timeout(Duration::from_secs(15), handoff(Move::Planned))
        .await
        .unwrap();
}

#[path = "handoff_matrix.rs"]
mod handoff_matrix;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "fixed-arrival local handoff matrix"]
async fn signed_prepared_handoff_matrix() {
    handoff(Move::Matrix).await;
}

#[path = "index_scale.rs"]
mod index_scale;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "local signed three-placement comparison"]
async fn signed_independent_index_placement() {
    for puts_per_second in [2, 4] {
        let layouts = if puts_per_second == 2 {
            [(1, false), (4, false), (4, true)]
        } else {
            [(4, true), (4, false), (1, false)]
        };
        for (indexes, split) in layouts {
            handoff(Move::Placement {
                indexes,
                split,
                workload: index_scale::Workload {
                    puts_per_second,
                    seconds: 12,
                    policy: index_scale::Policy::Backlog,
                    require_all_readbacks: true,
                },
            })
            .await;
        }
    }
    handoff(Move::Placement {
        indexes: 4,
        split: true,
        workload: index_scale::Workload {
            puts_per_second: 4,
            seconds: 12,
            policy: index_scale::Policy::Direct,
            require_all_readbacks: true,
        },
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "local signed same-index write-rate sweep"]
async fn signed_single_index_rate_sweep() {
    for puts_per_second in [8, 16, 32] {
        handoff(Move::Placement {
            indexes: 1,
            split: false,
            workload: index_scale::Workload {
                puts_per_second,
                seconds: 6,
                policy: index_scale::Policy::Backlog,
                require_all_readbacks: false,
            },
        })
        .await;
    }
}

enum Move {
    Placement {
        indexes: usize,
        split: bool,
        workload: index_scale::Workload,
    },
    Matrix,
    ForcedBeforeFence,
    ForcedAfterCommit,
    Planned,
}

async fn handoff(mode: Move) {
    let already_selected = matches!(mode, Move::ForcedAfterCommit);
    let planned = matches!(mode, Move::Planned);
    let matrix = matches!(mode, Move::Matrix);
    let (wide_vectors, waiter_limit) = match mode {
        Move::Matrix | Move::Placement { .. } => (true, 4),
        _ => (false, 4),
    };
    let store = Arc::new(TestStore::new());
    let namespace = "signed_assignment";
    let open = || Arc::new(ObjectMetadata::new(store.clone(), namespace, None).unwrap());
    let catalog = Arc::new(ObjectCatalog::new(store.clone(), namespace, None, open()).unwrap());
    let routes = || {
        Arc::new(
            WriterRoutes::from_json_with_wait_limit(
                r#"{"revision":1,"assignments":[]}"#,
                waiter_limit,
            )
            .unwrap(),
        )
    };
    let verifier = Arc::new(
        SigV4Verifier::new(
            "us-west-2".into(),
            [HOT, PEER]
                .into_iter()
                .map(|key| LocalCredential {
                    tenant: key.to_ascii_lowercase(),
                    access_key: key.into(),
                    secret_key: "synthetic-secret-for-local-testing".into(),
                })
                .collect(),
        )
        .unwrap(),
    );
    let api = |owner: &str, routes: Arc<WriterRoutes>| {
        let api = Api::new(
            Arc::new(Engine::new(
                open(),
                Arc::new(ObjectStoreBlob::new(store.clone())),
            )),
            catalog.clone(),
            ApiConfig {
                region: "us-west-2".into(),
                account_id: "000000000000".into(),
                writer_owner: owner.into(),
            },
        )
        .unwrap()
        .with_writer_routes(routes);
        Arc::new(match mode {
            Move::Placement { workload, .. } => workload.policy.configure(api),
            _ => api.with_group_commit_queue(
                Duration::from_millis(if matrix { 1400 } else { 5 }),
                262144,
            ),
        })
    };
    let ingress_routes = routes();
    let old_routes = routes();
    let new_routes = routes();
    let ingress = s3search::http::router(api("ingress", ingress_routes.clone()), verifier.clone());
    let bind = "127.0.0.1:0".parse().unwrap();
    let old_api = api("old", old_routes.clone());
    let old = ApiServer::bind(bind, true, old_api.clone(), verifier.clone())
        .await
        .unwrap();
    let new_api = api("new", new_routes.clone());
    let new = ApiServer::bind(bind, true, new_api.clone(), verifier.clone())
        .await
        .unwrap();
    for key in [HOT, PEER] {
        assert_eq!(
            request(
                &ingress,
                key,
                "/CreateVectorBucket",
                json!({"vectorBucketName":"demo-bucket"})
            )
            .await
            .0,
            200
        );
        assert_eq!(request(&ingress,key,"/CreateIndex",json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","dataType":"float32","dimension":if wide_vectors { 128 } else { 2 },"distanceMetric":"euclidean"})).await.0,200);
    }
    let hot = catalog
        .get_index(&HOT.to_ascii_lowercase(), "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    let peer = catalog
        .get_index(&PEER.to_ascii_lowercase(), "demo-bucket", "demo-index")
        .await
        .unwrap()
        .id;
    assert_eq!(
        request(&ingress, HOT, "/PutVectors", put("unassigned"))
            .await
            .0,
        503
    );
    if let Move::Placement {
        indexes,
        split,
        workload,
    } = mode
    {
        let mut hot_ids = vec![hot];
        for index in 1..indexes {
            let name = index_scale::name(index);
            assert_eq!(request(&ingress, HOT, "/CreateIndex", json!({"vectorBucketName":"demo-bucket","indexName":name,"dataType":"float32","dimension":128,"distanceMetric":"euclidean"})).await.0, 200);
            hot_ids.push(
                catalog
                    .get_index(&HOT.to_ascii_lowercase(), "demo-bucket", &name)
                    .await
                    .unwrap()
                    .id,
            );
        }
        let endpoints = [("old", old.local_addr()), ("new", new.local_addr())];
        let mut assignments: Vec<_> = hot_ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let (owner, endpoint) = endpoints[usize::from(split && i >= indexes / 2)];
                assignment(id, owner, endpoint, "index_initializer", 1)
            })
            .collect();
        assignments.push(assignment(
            &peer,
            "new",
            new.local_addr(),
            "index_initializer",
            1,
        ));
        let doc = json!({"revision":2,"assignments":assignments}).to_string();
        for routes in [&ingress_routes, &old_routes, &new_routes] {
            routes.replace_json(&doc).unwrap();
        }
        index_scale::run(
            &ingress,
            &store,
            &hot_ids,
            split,
            workload,
            [old_api.metrics(), new_api.metrics()],
        )
        .await;
        old.shutdown().await.unwrap();
        new.shutdown().await.unwrap();
        return;
    }
    let peer_assignment = assignment(&peer, "old", old.local_addr(), "index_initializer", 1);
    let initial = json!({"revision":2,"assignments":[assignment(&hot,"old",old.local_addr(),"index_initializer",1),peer_assignment]}).to_string();
    let moved = json!({"revision":3,"assignments":[assignment(&hot,"new",new.local_addr(),"old",2),peer_assignment]}).to_string();
    for routes in [&ingress_routes, &old_routes, &new_routes] {
        routes.replace_json(&initial).unwrap();
    }
    if matrix {
        handoff_matrix::run(
            &ingress,
            ingress_routes,
            [old_routes, new_routes],
            [&initial, &moved],
            &store,
            &hot,
        )
        .await;
        old.shutdown().await.unwrap();
        new.shutdown().await.unwrap();
        return;
    }
    let (status, before, _) = request(&ingress, HOT, "/PutVectors", put("before")).await;
    assert_eq!(status, 200);
    let control = s3v_format::layout::coordination_context(
        namespace,
        &hot,
        s3v_format::layout::CoordinationKind::SlotControl,
    )
    .unwrap();
    // Pause before the queued publisher reads its durable writer token. The HTTP
    // request is already forwarded, authenticated and admitted on the old owner.
    let gate = if already_selected {
        store.hold_applied_update_response(control.object_key.clone().into())
    } else {
        store.hold_get_at(control.object_key.clone().into(), 0)
    };
    let delayed = tokio::spawn({
        let app = ingress.clone();
        async move { request(&app, HOT, "/PutVectors", put("late")).await }
    });
    tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
        .await
        .unwrap();
    if planned {
        let mut paused: Value = serde_json::from_str(&initial).unwrap();
        paused["revision"] = json!(3);
        paused["assignments"][0]["paused"] = json!(true);
        let paused = paused.to_string();
        let mut final_route: Value = serde_json::from_str(&moved).unwrap();
        final_route["revision"] = json!(4);
        let final_route = final_route.to_string();
        let started = std::time::Instant::now();
        let trace = |event: &str| {
            eprintln!(
                "planned_handoff event={event} elapsed_us={}",
                started.elapsed().as_micros()
            )
        };
        trace("ingress_drain_started");
        let drain = ingress_routes.drain_and_replace_json(&paused);
        tokio::pin!(drain);
        // Poll the barrier while the old writer is blocked inside publication.
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut drain)
                .await
                .is_err()
        );
        let waiting = request(&ingress, HOT, "/PutVectors", put("waiting"));
        tokio::pin!(waiting);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut waiting)
                .await
                .is_err()
        );
        let quiet = request(&ingress, PEER, "/PutVectors", put("quiet")).await;
        assert_eq!(quiet.0, 200);
        let read = |key: &str| json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":[key]});
        assert_eq!(
            request(&ingress, HOT, "/GetVectors", read("before"))
                .await
                .2["vectors"],
            json!([{"key":"before"}])
        );
        trace("old_storage_unblocked");
        gate.release();
        let late = delayed.await.unwrap();
        assert_eq!(late.0, 200);
        assert_eq!(drain.await.unwrap(), 3);
        trace("old_ack_and_ingress_drained");
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut waiting)
                .await
                .is_err()
        );
        let second_routes = routes();
        second_routes.replace_json(&initial).unwrap();
        let second =
            s3search::http::router(api("ingress-b", second_routes.clone()), verifier.clone());
        let straggler = request(&second, HOT, "/PutVectors", put("straggler")).await;
        assert_eq!(straggler.0, 200);
        assert_eq!(
            second_routes.drain_and_replace_json(&paused).await.unwrap(),
            3
        );
        let deletion = request(&second, HOT, "/DeleteVectors", read("straggler"));
        tokio::pin!(deletion);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut deletion)
                .await
                .is_err()
        );
        for (routes, event) in [
            (&new_routes, "successor_route_applied"),
            (&old_routes, "incumbent_route_drained"),
            (&ingress_routes, "ingress_released"),
        ] {
            assert_eq!(
                routes.drain_and_replace_json(&final_route).await.unwrap(),
                4
            );
            trace(event);
        }
        let waiting = waiting.await;
        trace("first_successor_ack");
        assert_eq!(waiting.0, 200);
        assert_eq!(
            second_routes
                .drain_and_replace_json(&final_route)
                .await
                .unwrap(),
            4
        );
        let deletion = deletion.await;
        assert_eq!(deletion.0, 200);
        assert_eq!(
            request(&ingress, HOT, "/GetVectors", read("straggler"))
                .await
                .2["vectors"],
            json!([])
        );
        assert_eq!(
            request(&ingress, HOT, "/GetVectors", read("waiting"))
                .await
                .2["vectors"],
            json!([{"key":"waiting"}])
        );
        let audit = s3v_commit::ObjectMetadata::new(store.clone(), namespace, None).unwrap();
        for (index, receipt, seq) in [
            (&hot, &before, 1),
            (&hot, &late.1, 2),
            (&hot, &straggler.1, 3),
            (&hot, &waiting.1, 4),
            (&hot, &deletion.1, 5),
            (&peer, &quiet.1, 1),
        ] {
            let token = audit
                .lookup_request_receipt(index, receipt)
                .await
                .unwrap()
                .unwrap();
            assert_eq!((token.first_sequence, token.last_sequence), (seq, seq));
        }
        assert_eq!(audit.snapshot(&hot).await.unwrap().cursor, 5);
        // Once the FIFO takes a put, cancellation of the signed handler
        // releases its HTTP permit but must not acknowledge an owner drain.
        let owner = s3search::http::router(new_api, verifier);
        let gate = store.hold_get_at(control.object_key.into(), 0);
        let cancelled =
            tokio::spawn(
                async move { request(&owner, HOT, "/PutVectors", put("disconnected")).await },
            );
        gate.entered.notified().await;
        cancelled.abort();
        assert!(cancelled.await.unwrap_err().is_cancelled());
        let mut closing: Value = serde_json::from_str(&final_route).unwrap();
        closing["revision"] = json!(5);
        closing["assignments"][0]["paused"] = json!(true);
        let closing = closing.to_string();
        let owner_drain = new_routes.drain_and_replace_json(&closing);
        tokio::pin!(owner_drain);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut owner_drain)
                .await
                .is_err()
        );
        gate.release();
        assert_eq!(owner_drain.await.unwrap(), 5);
        assert_eq!(audit.snapshot(&hot).await.unwrap().cursor, 6);
        assert_eq!(
            request(&ingress, HOT, "/GetVectors", read("disconnected"))
                .await
                .2["vectors"],
            json!([{"key":"disconnected"}])
        );
        old.shutdown().await.unwrap();
        new.shutdown().await.unwrap();
        return;
    }
    let (status, peer_receipt, _) = request(&ingress, PEER, "/PutVectors", put("quiet")).await;
    assert_eq!(status, 200);
    // A lagging ingress sends to the former target exactly once. That owner
    // rejects the stale hop before admitting a mutation or forwarding again.
    for routes in [&old_routes, &new_routes] {
        routes.replace_json(&moved).unwrap();
    }
    let stale = request(&ingress, HOT, "/PutVectors", put("stale")).await;
    assert_eq!(stale.0, 503);
    ingress_routes.replace_json(&moved).unwrap();
    let (status, after, _) = request(&ingress, HOT, "/PutVectors", put("after")).await;
    assert_eq!(status, 200);
    gate.release();
    let late = delayed.await.unwrap();
    assert_eq!(late.0, if already_selected { 200 } else { 409 });
    let read = |keys: &[&str]| json!({"vectorBucketName":"demo-bucket","indexName":"demo-index","keys":keys});
    let (status, _, result) = request(
        &ingress,
        HOT,
        "/GetVectors",
        read(&["before", "after", "late", "stale", "quiet"]),
    )
    .await;
    assert_eq!(status, 200);
    let mut keys = result["vectors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["key"].as_str().unwrap())
        .collect::<Vec<_>>();
    keys.sort_unstable();
    if already_selected {
        assert_eq!(keys, ["after", "before", "late"]);
    } else {
        assert_eq!(keys, ["after", "before"]);
    }
    let result = request(
        &ingress,
        PEER,
        "/GetVectors",
        read(&["quiet", "before", "after"]),
    )
    .await;
    assert_eq!(result.0, 200);
    assert_eq!(result.2["vectors"], json!([{"key":"quiet"}]));
    let deleted = request(&ingress, HOT, "/DeleteVectors", read(&["after"])).await;
    assert_eq!(deleted.0, 200);
    let audited = s3v_commit::ObjectMetadata::new(store.clone(), namespace, None).unwrap();
    let extra = u64::from(already_selected);
    for (id, req, last) in [
        (&hot, &before, 1),
        (&peer, &peer_receipt, 1),
        (&hot, &after, 2 + extra),
        (&hot, &deleted.1, 3 + extra),
    ] {
        let token = audited
            .lookup_request_receipt(id, req)
            .await
            .unwrap()
            .unwrap();
        assert_eq!((token.first_sequence, token.last_sequence), (last, last));
    }
    assert!(
        audited
            .lookup_request_receipt(&hot, &stale.1)
            .await
            .unwrap()
            .is_none()
    );
    let late_ack = audited.lookup_request_receipt(&hot, &late.1).await.unwrap();
    assert_eq!(
        late_ack.map(|t| (t.first_sequence, t.last_sequence)),
        already_selected.then_some((2, 2))
    );
    assert_eq!(audited.snapshot(&hot).await.unwrap().cursor, 3 + extra);
    assert_eq!(audited.snapshot(&peer).await.unwrap().cursor, 1);
    assert!(ingress_routes.replace_json(&initial).is_err());
    if !already_selected {
        // Drop the forwarded response body after the owner has acknowledged.
        // The ingress must return an unknown outcome carrying the owner's
        // actual durable receipt ID, without replaying the put.
        let owner = s3search::http::router(new_api, verifier);
        let faulty = owner.layer(axum::middleware::map_response(
            |response: axum::response::Response| async move {
                assert_eq!(response.status(), 200);
                let (parts, _) = response.into_parts();
                let broken = axum::body::Body::from_stream(futures::stream::once(async {
                    Err::<bytes::Bytes, _>(std::io::Error::other("simulated lost ACK"))
                }));
                axum::response::Response::from_parts(parts, broken)
            },
        ));
        let socket = tokio::net::TcpListener::bind(bind).await.unwrap();
        let address = socket.local_addr().unwrap();
        let broken = tokio::spawn(async move { axum::serve(socket, faulty).await.unwrap() });
        let redirected = json!({"revision":4, "assignments":[assignment(&hot,"new",address,"old",2),peer_assignment]}).to_string();
        for routes in [&ingress_routes, &new_routes] {
            routes.replace_json(&redirected).unwrap();
        }
        let lost = request(&ingress, HOT, "/PutVectors", put("lost-response")).await;
        assert_eq!(lost.0, 408);
        let receipt = audited
            .lookup_request_receipt(&hot, &lost.1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!((receipt.first_sequence, receipt.last_sequence), (4, 4));
        assert_eq!(audited.snapshot(&hot).await.unwrap().cursor, 4);
        let observed = request(&ingress, HOT, "/GetVectors", read(&["lost-response"])).await;
        assert_eq!(observed.0, 200);
        assert_eq!(observed.2["vectors"], json!([{"key":"lost-response"}]));
        broken.abort();
        assert!(broken.await.unwrap_err().is_cancelled());
    }
    old.shutdown().await.unwrap();
    new.shutdown().await.unwrap();
}
