use s3search::{
    metadata::Clock,
    policy::{memory::MemoryPolicy, *},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
struct ManualClock(AtomicU64);
impl Clock for ManualClock {
    fn now_ms(&self) -> s3search::Result<u64> {
        Ok(self.0.load(Ordering::SeqCst))
    }
}
fn change(id: &str, tenant: Option<&str>) -> AdminChange {
    AdminChange {
        operation_id: id.into(),
        actor: AdminActor {
            id: "admin".into(),
            tenant: tenant.map(str::to_owned),
        },
        reason: "synthetic policy test".into(),
    }
}
fn tier() -> TierDefinition {
    let mut limits = Limits::development();
    limits.max_concurrency = 4;
    for b in &mut limits.budgets {
        b.units_per_window = 100;
        b.max_grant_units = 50;
        b.burst = 50;
    }
    TierDefinition {
        tier: TierRef {
            tenant: Some("tenant".into()),
            id: "development".into(),
            version: 1,
        },
        limits,
    }
}
fn config(t: &TierDefinition, status: TenantStatus) -> TenantPolicy {
    TenantPolicy {
        tier: t.tier.clone(),
        status,
        override_limits: None,
        revoked_access_keys: vec![],
    }
}
fn request(class: BudgetClass) -> AllocationRequest {
    AllocationRequest {
        tenant: "tenant".into(),
        cell: "cell_a".into(),
        process: uuid::Uuid::new_v4().to_string(),
        allocation_id: uuid::Uuid::new_v4().to_string(),
        budget: class,
        units: 50,
        concurrency: if class == BudgetClass::Maintenance {
            1
        } else {
            2
        },
        ttl_secs: 30,
    }
}
async fn contract(a: Arc<dyn PolicyAuthority>, clock: Arc<ManualClock>) {
    let tier = tier();
    assert!(matches!(
        a.get_policy("missing").await,
        Err(PolicyError::NotFound)
    ));
    assert!(matches!(
        a.publish_tier(&change("unauthorized", Some("other")), &tier)
            .await,
        Err(PolicyError::Unauthorized)
    ));
    a.publish_tier(&change("tier", Some("tenant")), &tier)
        .await
        .unwrap();
    assert_eq!(
        a.publish_tier(&change("tier", Some("tenant")), &tier)
            .await
            .unwrap(),
        tier
    );
    let mut changed = tier.clone();
    changed.limits.max_concurrency = 3;
    assert!(matches!(
        a.publish_tier(&change("tier", Some("tenant")), &changed)
            .await,
        Err(PolicyError::IdempotencyConflict)
    ));
    assert!(matches!(
        a.publish_tier(&change("different", Some("tenant")), &tier)
            .await,
        Err(PolicyError::Conflict)
    ));
    let cfg = config(&tier, TenantStatus::Active);
    let policy = a
        .set_policy(&change("create", Some("tenant")), "tenant", 0, &cfg)
        .await
        .unwrap();
    assert_eq!(policy.revision, 1);
    assert_eq!(policy.effective_by_ms, 150_000);
    assert_eq!(
        a.set_policy(&change("create", Some("tenant")), "tenant", 0, &cfg)
            .await
            .unwrap(),
        policy
    );
    assert!(matches!(
        a.set_policy(&change("wrong_actor", Some("other")), "tenant", 1, &cfg)
            .await,
        Err(PolicyError::Unauthorized)
    ));
    let mut invalid = cfg.clone();
    let mut bad = tier.limits.clone();
    bad.budgets[0].units_per_window = 0;
    invalid.override_limits = Some(bad);
    assert!(matches!(
        a.set_policy(&change("invalid", Some("tenant")), "tenant", 1, &invalid)
            .await,
        Err(PolicyError::Invalid(_))
    ));
    assert_eq!(a.get_policy("tenant").await.unwrap(), policy);
    let first = request(BudgetClass::Query);
    let mut second = request(BudgetClass::Query);
    second.cell = "cell_b".into();
    let (one, two) = tokio::join!(a.grant(&first), a.grant(&second));
    let one = one.unwrap();
    let two = two.unwrap();
    assert_ne!(one.epoch, two.epoch);
    assert_eq!(one.window, 2);
    assert_eq!(one.expires_at_ms, 150_000);
    assert_eq!(a.grant(&first).await.unwrap(), one);
    assert_eq!(
        a.allocation("tenant", &first.allocation_id).await.unwrap(),
        one
    );
    let mut altered = first.clone();
    altered.units = 1;
    assert!(matches!(
        a.grant(&altered).await,
        Err(PolicyError::IdempotencyConflict)
    ));
    assert!(matches!(
        a.grant(&request(BudgetClass::Query)).await,
        Err(PolicyError::Exhausted {
            retry_after_ms: 60_000
        })
    ));
    a.release("tenant", &first.allocation_id).await.unwrap();
    a.release("tenant", &first.allocation_id).await.unwrap();
    assert!(matches!(a.grant(&first).await, Err(PolicyError::Expired)));
    assert!(
        matches!(
            a.grant(&request(BudgetClass::Query)).await,
            Err(PolicyError::Exhausted { .. })
        ),
        "released attempt units must not refund"
    );
    clock.0.store(150_000, Ordering::SeqCst);
    assert!(matches!(
        a.grant(&request(BudgetClass::Query)).await,
        Err(PolicyError::Exhausted {
            retry_after_ms: 30_000
        })
    ));
    clock.0.store(149_999, Ordering::SeqCst);
    assert!(
        matches!(
            a.grant(&request(BudgetClass::Write)).await,
            Err(PolicyError::ClockRegression)
        ),
        "rejected call persists highwater"
    );
    clock.0.store(180_000, Ordering::SeqCst);
    let next = a.grant(&request(BudgetClass::Query)).await.unwrap();
    assert_eq!(next.window, 3);
    assert!(next.epoch > two.epoch);
    clock.0.store(179_999, Ordering::SeqCst);
    assert!(matches!(
        a.grant(&request(BudgetClass::Write)).await,
        Err(PolicyError::ClockRegression)
    ));
    clock.0.store(180_001, Ordering::SeqCst);
    let mut suspended = config(&tier, TenantStatus::Suspended);
    suspended.revoked_access_keys = vec!["revoked_key".into()];
    let updated = a
        .set_policy(&change("suspend", Some("tenant")), "tenant", 1, &suspended)
        .await
        .unwrap();
    assert_eq!(updated.revision, 2);
    assert_eq!(updated.effective_by_ms, 210_001);
    assert!(updated.permits(BudgetClass::Maintenance));
    assert!(!updated.permits(BudgetClass::Query));
    assert_eq!(updated.revoked_access_keys, vec!["revoked_key"]);
    assert!(matches!(
        a.grant(&request(BudgetClass::Write)).await,
        Err(PolicyError::Blocked)
    ));
    assert!(matches!(
        a.grant(&request(BudgetClass::Admin)).await,
        Err(PolicyError::Blocked)
    ));
    a.release("tenant", &next.allocation_id).await.unwrap();
    let maintenance = a.grant(&request(BudgetClass::Maintenance)).await.unwrap();
    assert_eq!(maintenance.policy_revision, 2);
    let ac = change("activate", Some("tenant"));
    let ro = change("readonly", Some("tenant"));
    let active = config(&tier, TenantStatus::Active);
    let readonly = config(&tier, TenantStatus::ReadOnly);
    let (x, y) = tokio::join!(
        a.set_policy(&ac, "tenant", 2, &active),
        a.set_policy(&ro, "tenant", 2, &readonly)
    );
    assert!(matches!(
        (&x, &y),
        (Ok(_), Err(PolicyError::Conflict)) | (Err(PolicyError::Conflict), Ok(_))
    ));
    let rows = a.audit(Some("tenant"), 0, 100).await.unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(
        rows.iter().map(|r| r.revision).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert!(
        rows.iter()
            .all(|r| r.actor == "admin" && r.reason == "synthetic policy test")
    );
    assert_eq!(a.audit(Some("tenant"), 1, 1).await.unwrap()[0].revision, 2);
    // Old exact admin acknowledgement remains authoritative after newer policies.
    assert_eq!(
        a.set_policy(&change("create", Some("tenant")), "tenant", 0, &cfg)
            .await
            .unwrap(),
        policy
    );
    assert_eq!(a.get_policy("tenant").await.unwrap().revision, 3);
}
#[tokio::test]
async fn memory_policy_cas_audit_partition_expiry_and_lost_ack_reconciliation() {
    let clock = Arc::new(ManualClock(AtomicU64::new(120_000)));
    contract(Arc::new(MemoryPolicy::with_clock(clock.clone())), clock).await;
}
#[tokio::test]
async fn limits_and_status_boundaries() {
    let mut zero = Limits::development();
    zero.quotas = s3search::quota::QuotaLimits {
        max_indexes: 0,
        max_live_records: 0,
        max_logical_bytes: 0,
        max_reserved_physical_bytes: 0,
        max_index_records: 0,
        max_index_logical_bytes: 0,
    };
    zero.validate()
        .expect("zero ceilings deny growth without invalidating a tier");
    zero.quotas.max_index_records = 1;
    assert!(matches!(zero.validate(), Err(PolicyError::Invalid(_))));
    for (status, expected) in [
        (TenantStatus::Active, [true, true, true, true, true]),
        (TenantStatus::ReadOnly, [true, false, false, true, true]),
        (TenantStatus::WriteBlocked, [true, false, true, true, true]),
        (TenantStatus::Suspended, [false, false, false, false, true]),
    ] {
        for (class, value) in [
            BudgetClass::Query,
            BudgetClass::Write,
            BudgetClass::Admin,
            BudgetClass::Work,
            BudgetClass::Maintenance,
        ]
        .into_iter()
        .zip(expected)
        {
            assert_eq!(status.permits(class), value, "{status:?}/{class:?}")
        }
    }
    let clock = Arc::new(ManualClock(AtomicU64::new(120_000)));
    let a = MemoryPolicy::with_clock(clock);
    let t = tier();
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("policy", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    for (case, ttl, units, concurrency) in [
        ("ttl_low", 4, 1, 1),
        ("ttl_high", 31, 1, 1),
        ("units_zero", 5, 0, 1),
        ("slots_zero", 5, 1, 0),
        ("units_high", 5, 51, 1),
        ("slots_high", 5, 1, 5),
    ] {
        let mut r = request(BudgetClass::Query);
        r.ttl_secs = ttl;
        r.units = units;
        r.concurrency = concurrency;
        assert!(
            matches!(a.grant(&r).await, Err(PolicyError::Invalid(_))),
            "{case}"
        )
    }
    let r = request(BudgetClass::Query);
    assert_eq!(
        a.grant(&r).await.unwrap().epoch,
        1,
        "invalid requests mutate no ledger"
    );
}

#[tokio::test]
async fn shared_process_pool_allows_class_switch_and_maintenance_when_foreground_full() {
    let clock = Arc::new(ManualClock(AtomicU64::new(120_000)));
    let a = MemoryPolicy::with_clock(clock);
    let mut t = tier();
    t.limits.max_concurrency = 1;
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("policy", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    let process = uuid::Uuid::new_v4().to_string();
    for class in [
        BudgetClass::Query,
        BudgetClass::Write,
        BudgetClass::Admin,
        BudgetClass::Work,
    ] {
        let mut r = request(class);
        r.process = process.clone();
        r.concurrency = 1;
        a.grant(&r).await.unwrap();
    }
    let mut other = request(BudgetClass::Write);
    other.concurrency = 1;
    assert!(matches!(
        a.grant(&other).await,
        Err(PolicyError::Exhausted { .. })
    ));
    a.grant(&request(BudgetClass::Maintenance)).await.unwrap();
    assert_eq!(
        a.audit_tiers(Some("tenant"), 0, 100).await.unwrap()[0].action,
        "publish_tier"
    );
}
#[tokio::test]
async fn rejected_allocation_persists_clock_highwater_and_boundary_wait() {
    let clock = Arc::new(ManualClock(AtomicU64::new(120_000)));
    let a = MemoryPolicy::with_clock(clock.clone());
    let t = tier();
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("policy", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    clock.0.store(179_999, Ordering::SeqCst);
    assert!(matches!(
        a.grant(&request(BudgetClass::Query)).await,
        Err(PolicyError::Exhausted { retry_after_ms: 1 })
    ));
    clock.0.store(170_000, Ordering::SeqCst);
    assert!(matches!(
        a.grant(&request(BudgetClass::Write)).await,
        Err(PolicyError::ClockRegression)
    ));
}
#[tokio::test]
async fn active_allocation_bound_is_exact_and_expiry_frees_slots_without_refunding_tokens() {
    let clock = Arc::new(ManualClock(AtomicU64::new(120_000)));
    let a = MemoryPolicy::with_clock(clock.clone());
    let mut t = tier();
    t.limits.max_concurrency = 100;
    for b in &mut t.limits.budgets {
        b.units_per_window = 1000;
        b.max_grant_units = 1000;
        b.burst = 1000;
    }
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("policy", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    for _ in 0..MAX_ACTIVE_ALLOCATIONS {
        let mut r = request(BudgetClass::Maintenance);
        r.units = 1;
        a.grant(&r).await.unwrap();
    }
    let mut extra = request(BudgetClass::Maintenance);
    extra.units = 1;
    assert!(matches!(a.grant(&extra).await, Err(PolicyError::Capacity)));
    clock.0.store(150_000, Ordering::SeqCst);
    assert_eq!(a.grant(&extra).await.unwrap().epoch, 65);
}

#[tokio::test]
async fn quota_policy_guard_serializes_changes_through_final_mutation_decision() {
    use futures::FutureExt;
    let a = MemoryPolicy::with_clock(Arc::new(ManualClock(AtomicU64::new(120_000))));
    let t = tier();
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("create", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    let guard = a.policy_guard("tenant").await.unwrap();
    let ch = change("blocked", Some("tenant"));
    let suspended = config(&t, TenantStatus::Suspended);
    let mut future = Box::pin(a.set_policy(&ch, "tenant", 1, &suspended));
    assert!(
        future.as_mut().now_or_never().is_none(),
        "policy update must wait for quota decision guard"
    );
    assert!(guard.policy().permits(BudgetClass::Write));
    drop(guard);
    assert_eq!(future.await.unwrap().status, TenantStatus::Suspended);
}

#[tokio::test]
async fn memory_history_full_preserves_retry_and_reserved_admin_maintenance() {
    use s3search::history::{HistoryClass, MAIN_HISTORY_BYTES};
    let a = MemoryPolicy::with_clock(Arc::new(ManualClock(AtomicU64::new(120_000))));
    let t = tier();
    a.publish_tier(&change("tier", Some("tenant")), &t)
        .await
        .unwrap();
    a.set_policy(
        &change("create", Some("tenant")),
        "tenant",
        0,
        &config(&t, TenantStatus::Active),
    )
    .await
    .unwrap();
    let original = request(BudgetClass::Query);
    let lease = a.grant(&original).await.unwrap();
    let mut guard = a.policy_guard("tenant").await.unwrap();
    let usage = guard.history_usage();
    guard
        .reserve_history(HistoryClass::Main, MAIN_HISTORY_BYTES - usage.main_bytes)
        .unwrap();
    drop(guard);
    let mut denied = request(BudgetClass::Query);
    denied.units = 1;
    denied.concurrency = 1;
    assert!(matches!(a.grant(&denied).await, Err(PolicyError::Capacity)));
    assert!(matches!(
        a.allocation("tenant", &denied.allocation_id).await,
        Err(PolicyError::NotFound)
    ));
    assert_eq!(a.grant(&original).await.unwrap(), lease);
    let mut maint = request(BudgetClass::Maintenance);
    maint.units = 1;
    a.grant(&maint).await.unwrap();
    a.set_policy(
        &change("suspend", Some("tenant")),
        "tenant",
        1,
        &config(&t, TenantStatus::Suspended),
    )
    .await
    .unwrap();
    a.release("tenant", &original.allocation_id).await.unwrap();
    assert_eq!(
        a.get_policy("tenant").await.unwrap().status,
        TenantStatus::Suspended
    );
}
