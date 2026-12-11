use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use s3search::{
    policy::{memory::MemoryPolicy, *},
    policy_service::{Command, Service},
    policy_transport::{self, RpcClient, RpcError, ServiceAuth},
};
use std::sync::Arc;
use tower::ServiceExt;

fn token(suffix: &str) -> String {
    format!("synthetic_policy_token_only_{suffix:0>16}")
}
fn auth() -> Arc<ServiceAuth> {
    Arc::new(ServiceAuth::from_json(&serde_json::to_vec(&serde_json::json!({"format_version":1,"credentials":[
        {"id":"admin_alpha","token":token("admin"),"tenant":"alpha","role":"admin","cell":null},
        {"id":"cell_alpha","token":token("alpha"),"tenant":"alpha","role":"cell","cell":"cell_a"},
        {"id":"cell_beta","token":token("beta"),"tenant":"beta","role":"cell","cell":"cell_b"}
    ]})).unwrap()).unwrap())
}
struct FixedClock(u64);
impl s3search::metadata::Clock for FixedClock {
    fn now_ms(&self) -> s3search::Result<u64> {
        Ok(self.0)
    }
}
async fn setup() -> Arc<MemoryPolicy> {
    // Success scenarios need a complete allocation window, independent of the
    // wall-clock minute. Near-window-end rejection is exercised separately.
    setup_at(120_000).await
}
async fn setup_at(now_ms: u64) -> Arc<MemoryPolicy> {
    let authority = Arc::new(MemoryPolicy::with_clock(Arc::new(FixedClock(now_ms))));
    let mut limits = Limits::development();
    limits.max_concurrency = 2;
    let change = |id: &str| AdminChange {
        operation_id: id.into(),
        actor: AdminActor {
            id: "admin_alpha".into(),
            tenant: Some("alpha".into()),
        },
        reason: "synthetic local wire test".into(),
    };
    let tier = TierDefinition {
        tier: TierRef {
            tenant: Some("alpha".into()),
            id: "synthetic".into(),
            version: 1,
        },
        limits,
    };
    authority
        .publish_tier(&change("publish"), &tier)
        .await
        .unwrap();
    authority
        .set_policy(
            &change("create"),
            "alpha",
            0,
            &TenantPolicy {
                tier: tier.tier,
                status: TenantStatus::Active,
                override_limits: None,
                revoked_access_keys: vec![],
            },
        )
        .await
        .unwrap();
    authority
}
fn request(tenant: &str, cell: &str) -> AllocationRequest {
    AllocationRequest {
        tenant: tenant.into(),
        cell: cell.into(),
        process: uuid::Uuid::new_v4().to_string(),
        allocation_id: uuid::Uuid::new_v4().to_string(),
        budget: BudgetClass::Query,
        units: 1,
        concurrency: 1,
        ttl_secs: 5,
    }
}
async fn raw(
    app: axum::Router,
    credential: Option<String>,
    body: &str,
) -> (u16, serde_json::Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/rpc")
        .header("content-type", "application/json");
    if let Some(token) = credential {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let response = app
        .oneshot(builder.body(Body::from(body.to_owned())).unwrap())
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}
#[tokio::test]
async fn strict_json_and_authenticated_actor_cell_are_enforced() {
    let authority = setup().await;
    let app = policy_transport::router(auth(), Arc::new(Service::new(authority.clone())));
    for (name, credential, body, status, error) in [
        ("missing_auth",None,r#"{"op":"get_policy"}"#.to_owned(),403,"unauthorized"),
        ("wrong_auth",Some(token("wrong")),r#"{"op":"get_policy"}"#.to_owned(),403,"unauthorized"),
        ("duplicate_op",Some(token("alpha")),r#"{"op":"get_policy","op":"get_policy"}"#.to_owned(),400,"invalid"),
        ("unknown_field",Some(token("alpha")),r#"{"op":"get_policy","tenant":"beta"}"#.to_owned(),400,"invalid"),
        ("truncated_json",Some(token("alpha")),r#"{"op":"get_policy""#.to_owned(),400,"invalid"),
        ("forged_actor",Some(token("admin")),r#"{"op":"set_policy","actor":"other","operation_id":"forged","reason":"synthetic","expected_revision":1,"config":{"tier":{"tenant":"alpha","id":"synthetic","version":1},"status":"active","override_limits":null,"revoked_access_keys":[]}}"#.to_owned(),400,"invalid"),
        ("cross_tenant",Some(token("alpha")),serde_json::to_string(&Command::Grant{request:request("beta","cell_a")}).unwrap(),403,"unauthorized"),
        ("cross_cell",Some(token("alpha")),serde_json::to_string(&Command::Grant{request:request("alpha","cell_b")}).unwrap(),403,"unauthorized"),
        ("admin_grant",Some(token("admin")),serde_json::to_string(&Command::Grant{request:request("alpha","cell_a")}).unwrap(),403,"unauthorized"),
    ] {
        let (actual, payload) = raw(app.clone(),credential,&body).await;
        assert_eq!(actual,status,"{name}"); assert_eq!(payload["error"],error,"{name}");
    }
    let (status, _) = raw(app, Some(token("alpha")), r#"{"op":"get_policy"}"#).await;
    assert_eq!(status, 200);
    assert_eq!(authority.get_policy("alpha").await.unwrap().revision, 1);
    assert_eq!(
        authority.audit(Some("alpha"), 0, 10).await.unwrap().len(),
        1
    );
}

#[tokio::test]
async fn real_loopback_client_preserves_grant_identity_and_rejects_cross_tenant() {
    let authority = setup().await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        axum::serve(
            listener,
            policy_transport::router(auth(), Arc::new(Service::new(authority))),
        )
        .with_graceful_shutdown(async {
            let _ = stopped.await;
        })
        .await
        .unwrap();
    });
    let alpha = RpcClient::new(address, token("alpha")).unwrap();
    let beta = RpcClient::new(address, token("beta")).unwrap();
    let request = request("alpha", "cell_a");
    let first: AllocationLease = serde_json::from_value(
        alpha
            .call(&Command::Grant {
                request: request.clone(),
            })
            .await
            .unwrap(),
    )
    .unwrap();
    let second: AllocationLease = serde_json::from_value(
        alpha
            .call(&Command::Grant {
                request: request.clone(),
            })
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(first, second);
    let denied = beta
        .call(&Command::Allocation {
            allocation_id: request.allocation_id.clone(),
        })
        .await
        .unwrap_err();
    assert!(
        matches!(denied, RpcError::Rejected { status: 404, .. }),
        "{denied:?}"
    );
    let mut changed = request.clone();
    changed.units = 2;
    assert!(matches!(
        alpha.call(&Command::Grant { request: changed }).await,
        Err(RpcError::Rejected { status: 409, .. })
    ));
    alpha
        .call(&Command::Release {
            allocation_id: request.allocation_id,
        })
        .await
        .unwrap();
    stop.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), task)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        alpha.call(&Command::GetPolicy {}).await,
        Err(RpcError::Unavailable)
    ));
}

#[tokio::test]
async fn five_second_grant_window_boundaries_have_exact_wire_outcomes() {
    for (name, at, remaining, accepted) in [
        ("above minimum", 174_999, 5_001, true),
        ("at minimum", 175_000, 5_000, true),
        ("below minimum", 175_001, 4_999, false),
        ("original failure", 178_422, 1_578, false),
    ] {
        let authority = setup_at(at).await;
        let app = policy_transport::router(auth(), Arc::new(Service::new(authority.clone())));
        let request = request("alpha", "cell_a");
        let body = serde_json::to_string(&Command::Grant {
            request: request.clone(),
        })
        .unwrap();
        let (status, payload) = raw(app, Some(token("alpha")), &body).await;
        if accepted {
            assert_eq!(status, 200, "{name}: {payload}");
            let lease: AllocationLease = serde_json::from_value(payload).unwrap();
            assert_eq!(lease.issued_at_ms, at, "{name}");
            assert_eq!(lease.expires_at_ms, at + 5_000, "{name}");
            assert_eq!(
                authority
                    .allocation("alpha", &request.allocation_id)
                    .await
                    .unwrap(),
                lease,
                "{name}"
            );
        } else {
            assert_eq!(status, 429, "{name}");
            assert_eq!(
                payload,
                serde_json::json!({"error":"exhausted","retry_after_ms":remaining}),
                "{name}"
            );
            assert!(
                matches!(
                    authority.allocation("alpha", &request.allocation_id).await,
                    Err(PolicyError::NotFound)
                ),
                "{name}: denied grant must not create an allocation receipt"
            );
        }
    }
}

struct IsolatedRpc {
    alpha_entered: Arc<tokio::sync::Semaphore>,
    beta_granted: Arc<tokio::sync::Semaphore>,
    beta_calls: Arc<std::sync::atomic::AtomicUsize>,
}
#[async_trait::async_trait]
impl policy_transport::PolicyRpc for IsolatedRpc {
    async fn handle(
        &self,
        identity: policy_transport::Identity,
        body: &[u8],
    ) -> (u16, serde_json::Value) {
        if identity.tenant == "alpha" {
            self.alpha_entered.add_permits(1);
            std::future::pending::<()>().await;
        }
        self.beta_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let policy = EffectivePolicy {
            tenant: "beta".into(),
            revision: 1,
            tier: TierRef {
                tenant: Some("beta".into()),
                id: "synthetic".into(),
                version: 1,
            },
            status: TenantStatus::Active,
            limits: Limits::development(),
            revoked_access_keys: vec![],
            effective_by_ms: 150000,
        };
        let command: Command = serde_json::from_slice(body).unwrap();
        let value = match command {
            Command::GetPolicy {} => serde_json::to_value(policy).unwrap(),
            Command::Grant { request } => {
                let wire = AllocationLease {
                    allocation_id: request.allocation_id,
                    tenant: request.tenant,
                    cell: request.cell,
                    process: request.process,
                    budget: request.budget,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 120000,
                    expires_at_ms: 150000,
                    window: 2,
                    units: request.units,
                    concurrency: request.concurrency,
                    policy,
                };
                self.beta_granted.add_permits(1);
                serde_json::to_value(wire).unwrap()
            }
            _ => panic!("unexpected test command"),
        };
        (200, value)
    }
}

#[tokio::test]
async fn blocked_tenant_refresh_does_not_stall_neighbor_and_service_outage_keeps_pool() {
    use s3search::{admission::AdmissionError, policy_refresh::RefreshRuntime};
    let entered = Arc::new(tokio::sync::Semaphore::new(0));
    let granted = Arc::new(tokio::sync::Semaphore::new(0));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    // Both tenants belong to one serving cell for this refresher fixture.
    let auth=Arc::new(ServiceAuth::from_json(&serde_json::to_vec(&serde_json::json!({"format_version":1,"credentials":[
        {"id":"alpha","token":token("alpha"),"tenant":"alpha","role":"cell","cell":"cell_a"},
        {"id":"beta","token":token("beta"),"tenant":"beta","role":"cell","cell":"cell_a"}
    ]})).unwrap()).unwrap());
    let app = policy_transport::router(
        auth,
        Arc::new(IsolatedRpc {
            alpha_entered: entered.clone(),
            beta_granted: granted.clone(),
            beta_calls: calls.clone(),
        }),
    );
    let service = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let config=serde_json::to_vec(&serde_json::json!({"format_version":1,"cell":"cell_a","credentials":[{"tenant":"alpha","token":token("alpha")},{"tenant":"beta","token":token("beta")}]})).unwrap();
    let runtime = RefreshRuntime::start(
        &config,
        address,
        vec!["alpha".into(), "beta".into()],
        vec![BudgetClass::Query],
        Arc::new(s3search::metrics::Metrics::default()),
    )
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(1), entered.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
    tokio::time::timeout(std::time::Duration::from_secs(1), granted.acquire())
        .await
        .expect("neighbor refresh must finish while alpha is blocked")
        .unwrap()
        .forget();
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            match runtime.admission.admit("beta", None, BudgetClass::Query, 1) {
                Ok(permit) => {
                    drop(permit);
                    break;
                }
                Err(AdmissionError::PolicyUnavailable) => tokio::task::yield_now().await,
                Err(error) => panic!("unexpected neighbor admission {error:?}"),
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(
        runtime
            .admission
            .admit("alpha", None, BudgetClass::Query, 1)
            .err(),
        Some(AdmissionError::PolicyUnavailable)
    );
    service.abort();
    let _ = service.await;
    let before = calls.load(std::sync::atomic::Ordering::SeqCst);
    for _ in 0..31 {
        drop(
            runtime
                .admission
                .admit("beta", None, BudgetClass::Query, 1)
                .unwrap(),
        );
    }
    assert_eq!(
        runtime
            .admission
            .admit("beta", None, BudgetClass::Query, 1)
            .err(),
        Some(AdmissionError::BudgetExhausted)
    );
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        before,
        "ordinary requests cannot contact policy service"
    );
    drop(runtime);
}

#[test]
fn policy_credential_ids_are_globally_unique() {
    for (name, id_b, token_b, valid) in [
        ("distinct_ids_tokens", "beta", token("beta"), true),
        ("duplicate_id", "alpha", token("beta"), false),
        ("duplicate_token", "beta", token("alpha"), false),
    ] {
        let bytes = serde_json::to_vec(&serde_json::json!({"format_version":1,"credentials":[
            {"id":"alpha","token":token("alpha"),"tenant":"alpha","role":"cell","cell":"cell_a"},
            {"id":id_b,"token":token_b,"tenant":"beta","role":"cell","cell":"cell_b"}
        ]}))
        .unwrap();
        assert_eq!(ServiceAuth::from_json(&bytes).is_ok(), valid, "{name}");
    }
}

#[tokio::test]
async fn rpc_attempt_metrics_count_connection_work_but_not_invalid_inputs() {
    use s3search::metrics::Metrics;
    let metrics = Arc::new(Metrics::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    let client = RpcClient::new(address, token("alpha"))
        .unwrap()
        .with_metrics(metrics.clone());
    assert!(matches!(
        client.call(&Command::GetPolicy {}).await,
        Err(RpcError::Unavailable)
    ));
    assert!(matches!(
        client.call(&"x".repeat(65537)).await,
        Err(RpcError::Invalid)
    ));
    let server =
        s3search::metrics::MetricsServer::bind("127.0.0.1:0".parse().unwrap(), metrics.clone())
            .await
            .unwrap();
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut socket = tokio::net::TcpStream::connect(server.local_addr())
        .await
        .unwrap();
    socket
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut bytes = Vec::new();
    let result = socket.read_to_end(&mut bytes).await;
    if let Err(error) = result {
        assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
    }
    let text = String::from_utf8(bytes).unwrap();
    server.shutdown().await.unwrap();
    assert!(
        text.contains(
            "s3search_policy_rpc_attempts_total{operation=\"get_policy\",outcome=\"unavailable\"} 1"
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "s3search_policy_rpc_attempts_total{operation=\"other\",outcome=\"invalid\"} 0"
        )
    );
    assert!(!text.contains(&token("alpha")));
}

#[tokio::test]
async fn partial_service_and_refresh_credentials_return_safe_configuration_errors() {
    for (name, bytes) in [
        ("later scope type", br#"{"format_version":1,"credentials":[{"id":"synthetic","token":"synthetic_secret_never_log_00000000","tenant":7,"role":"admin"}]}"#.as_slice()),
        ("later unknown field", br#"{"format_version":1,"credentials":[{"id":"synthetic","token":"synthetic_secret_never_log_00000000","tenant":"alpha","role":"admin","unexpected":true}]}"#.as_slice()),
    ] {
        let error = ServiceAuth::from_json(bytes).err().unwrap();
        assert!(matches!(error, s3search::Error::Invalid(_)), "{name}");
        assert!(!format!("{error:?} {error}").contains("synthetic_secret"), "{name}");
    }
    for (name, bytes) in [
        ("later tenant type", br#"{"format_version":1,"cell":"cell_a","credentials":[{"token":"synthetic_secret_never_log_00000000","tenant":7}]}"#.as_slice()),
        ("later unknown field", br#"{"format_version":1,"cell":"cell_a","credentials":[{"token":"synthetic_secret_never_log_00000000","tenant":"alpha","unexpected":true}]}"#.as_slice()),
    ] {
        let error = s3search::policy_refresh::RefreshRuntime::start(bytes,
            "127.0.0.1:9".parse().unwrap(), vec!["alpha".into()], vec![BudgetClass::Query],
            Arc::new(s3search::metrics::Metrics::default())).err().unwrap();
        assert!(matches!(error, s3search::Error::Invalid(_)), "{name}");
        assert!(!format!("{error:?} {error}").contains("synthetic_secret"), "{name}");
    }
}
