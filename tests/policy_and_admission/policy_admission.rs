use s3search::{
    admission::{AdmissionClock, AdmissionConfig, AdmissionError, LocalAdmission, RefreshAttempt},
    policy::{AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
#[derive(Default)]
struct Clock(AtomicU64);
impl Clock {
    fn set(&self, millis: u64) {
        self.0.store(millis, Ordering::SeqCst);
    }
}
impl AdmissionClock for Clock {
    fn now(&self) -> Duration {
        Duration::from_millis(self.0.load(Ordering::SeqCst))
    }
}
fn fixture(ceiling: u32) -> (Arc<LocalAdmission>, Arc<Clock>) {
    let clock = Arc::new(Clock::default());
    let cache = LocalAdmission::new(
        AdmissionConfig {
            cell: "synthetic_cell".into(),
            process: uuid::Uuid::new_v4().to_string(),
            tenants: vec!["alpha".into(), "beta".into()],
            tenant_foreground_concurrency: ceiling,
            tenant_maintenance_concurrency: 1,
            refresh_concurrency: 2,
            clock_uncertainty: Duration::from_secs(1),
        },
        clock.clone(),
    )
    .unwrap();
    (Arc::new(cache), clock)
}
#[derive(Clone, Copy)]
struct GrantParameters {
    units: u64,
    burst: u64,
    epoch: u64,
    revision: u64,
    concurrency: u32,
    status: TenantStatus,
}
fn lease(
    cache: &LocalAdmission,
    attempt: &RefreshAttempt,
    parameters: GrantParameters,
) -> AllocationLease {
    let GrantParameters {
        units,
        burst,
        epoch,
        revision,
        concurrency,
        status,
    } = parameters;
    let mut limits = Limits::development();
    for limit in &mut limits.budgets {
        limit.units_per_window = 60;
        limit.max_grant_units = 60;
        limit.burst = burst;
    }
    limits.max_concurrency = 8;
    AllocationLease {
        allocation_id: attempt.allocation_id().into(),
        tenant: attempt.tenant().into(),
        cell: cache.cell().into(),
        process: cache.process().into(),
        budget: attempt.budget(),
        epoch,
        policy_revision: revision,
        issued_at_ms: 60_000,
        expires_at_ms: 70_000,
        window: 1,
        units,
        concurrency,
        policy: EffectivePolicy {
            tenant: attempt.tenant().into(),
            revision,
            tier: TierRef {
                tenant: None,
                id: "synthetic".into(),
                version: 1,
            },
            status,
            limits,
            revoked_access_keys: vec![],
            effective_by_ms: 30_000,
        },
    }
}
fn install(cache: &LocalAdmission, tenant: &str, class: BudgetClass, parameters: GrantParameters) {
    let attempt = cache.begin_refresh(tenant, class).unwrap();
    let grant = lease(cache, &attempt, parameters);
    cache.install(&attempt, grant).unwrap();
}
fn error(cache: &LocalAdmission, tenant: &str, class: BudgetClass) -> AdmissionError {
    cache
        .admit(tenant, Some("SYNTHETICKEY"), class, 1)
        .err()
        .expect("must reject")
}
#[test]
fn valid_lease_continues_through_outage_then_exhaustion_and_expiry() {
    let (cache, clock) = fixture(2);
    assert_eq!(
        error(&cache, "missing", BudgetClass::Query),
        AdmissionError::UnknownTenant
    );
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::PolicyUnavailable
    );
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 3,
            burst: 3,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    drop(
        cache
            .admit("alpha", Some("SYNTHETICKEY"), BudgetClass::Query, 1)
            .unwrap(),
    );
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    cache.refresh_failed(&attempt).unwrap();
    drop(attempt);
    clock.set(2_000);
    for _ in 0..2 {
        drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    }
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::BudgetExhausted
    );
    clock.set(9_000);
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::LeaseExpired
    );
    assert_eq!(cache.snapshot().unwrap().active_requests, 0);
}
#[test]
fn replay_never_restores_budget_or_extends_deadline() {
    let (cache, clock) = fixture(2);
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let grant = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 2,
            burst: 2,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    cache.install(&attempt, grant.clone()).unwrap();
    for _ in 0..2 {
        drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    }
    cache.install(&attempt, grant.clone()).unwrap();
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::BudgetExhausted
    );
    clock.set(9_000);
    assert_eq!(
        cache.install(&attempt, grant),
        Err(AdmissionError::LeaseExpired)
    );
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::LeaseExpired
    );
}
#[test]
fn retry_preserves_original_identity_and_full_rpc_elapsed() {
    let (cache, clock) = fixture(2);
    let first = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let id = first.allocation_id().to_owned();
    cache.refresh_failed(&first).unwrap();
    drop(first);
    clock.set(2_000);
    let retry = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    assert_eq!(retry.allocation_id(), id);
    assert_eq!(retry.first_started(), Duration::ZERO);
    let mut grant = lease(
        &cache,
        &retry,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    grant.expires_at_ms = 65_000;
    cache.install(&retry, grant).unwrap();
    clock.set(3_999);
    drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    clock.set(4_000);
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::LeaseExpired
    );
}
#[test]
fn burst_refill_is_bounded_by_finite_pool_and_renewal_preserves_burst() {
    let (cache, clock) = fixture(2);
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 10,
            burst: 2,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    for _ in 0..2 {
        drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    }
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::RateLimited {
            retry_after_ms: 1_000
        }
    );
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 10,
            burst: 2,
            epoch: 2,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::RateLimited {
            retry_after_ms: 1_000
        }
    );
    clock.set(999);
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::RateLimited { retry_after_ms: 1 }
    );
    clock.set(1_000);
    drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::RateLimited {
            retry_after_ms: 1_000
        }
    );
}
#[test]
fn shared_foreground_pool_and_independent_maintenance_preserve_fairness() {
    let (cache, _) = fixture(8);
    for (epoch, class) in [
        (1, BudgetClass::Query),
        (2, BudgetClass::Write),
        (3, BudgetClass::Maintenance),
    ] {
        install(
            &cache,
            "alpha",
            class,
            GrantParameters {
                units: 5,
                burst: 5,
                epoch,
                revision: 1,
                concurrency: 1,
                status: TenantStatus::Active,
            },
        );
    }
    install(
        &cache,
        "beta",
        BudgetClass::Query,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    let query = cache.admit("alpha", None, BudgetClass::Query, 1).unwrap();
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Write),
        AdmissionError::TenantConcurrency
    );
    let maintenance = cache
        .admit("alpha", None, BudgetClass::Maintenance, 1)
        .unwrap();
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Maintenance),
        AdmissionError::TenantConcurrency
    );
    let neighbor = cache.admit("beta", None, BudgetClass::Query, 1).unwrap();
    assert_eq!(cache.snapshot().unwrap().active_requests, 3);
    drop(query);
    let write = cache.admit("alpha", None, BudgetClass::Write, 1).unwrap();
    drop((maintenance, neighbor, write));
    assert_eq!(cache.snapshot().unwrap().active_requests, 0);
}
#[test]
fn policy_transition_blocks_and_revokes_with_explicit_maintenance() {
    let (cache, _) = fixture(2);
    install(
        &cache,
        "alpha",
        BudgetClass::Write,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    let old = cache.admit("alpha", None, BudgetClass::Write, 1).unwrap();
    let attempt = cache
        .begin_refresh("alpha", BudgetClass::Maintenance)
        .unwrap();
    let mut grant = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 2,
            revision: 2,
            concurrency: 1,
            status: TenantStatus::Suspended,
        },
    );
    grant.policy.revoked_access_keys = vec!["REVOKED".into()];
    cache.install(&attempt, grant).unwrap();
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Write),
        AdmissionError::Blocked
    );
    assert_eq!(
        cache
            .admit("alpha", Some("REVOKED"), BudgetClass::Maintenance, 1)
            .err()
            .unwrap(),
        AdmissionError::CredentialRevoked
    );
    drop(
        cache
            .admit("alpha", Some("SYNTHETICKEY"), BudgetClass::Maintenance, 1)
            .unwrap(),
    );
    assert_eq!(
        cache.snapshot().unwrap().active_requests,
        1,
        "already admitted work can finish"
    );
    drop(old);
}
#[test]
fn new_policy_does_not_reactivate_old_allocations() {
    let (cache, _) = fixture(2);
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    install(
        &cache,
        "alpha",
        BudgetClass::Maintenance,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 2,
            revision: 2,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::StaleLease
    );
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 3,
            revision: 2,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
}
#[test]
fn refresh_backoff_is_tenant_isolated_and_globally_bounded() {
    let (cache, clock) = fixture(2);
    let plan = cache.refresh_plan().unwrap();
    assert_eq!(
        plan.iter()
            .map(|target| target.tenant.as_str())
            .collect::<Vec<_>>(),
        vec!["alpha", "beta"]
    );
    let alpha = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let beta = cache.begin_refresh("beta", BudgetClass::Query).unwrap();
    assert!(cache.refresh_plan().unwrap().is_empty());
    assert_eq!(
        cache
            .begin_refresh("alpha", BudgetClass::Write)
            .err()
            .unwrap(),
        AdmissionError::RefreshBusy
    );
    cache.refresh_failed(&alpha).unwrap();
    drop(alpha);
    let grant = lease(
        &cache,
        &beta,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    cache.install(&beta, grant).unwrap();
    drop(beta);
    assert_eq!(
        cache
            .begin_refresh("alpha", BudgetClass::Query)
            .err()
            .unwrap(),
        AdmissionError::RefreshBusy
    );
    drop(cache.admit("beta", None, BudgetClass::Query, 1).unwrap());
    clock.set(300);
    assert!(cache.begin_refresh("alpha", BudgetClass::Query).is_ok());
}
#[test]
fn clock_regression_fails_closed_and_restart_cannot_reuse_grant() {
    let (cache, clock) = fixture(2);
    clock.set(1_000);
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let grant = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    cache.install(&attempt, grant.clone()).unwrap();
    clock.set(999);
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::ClockUncertain
    );
    clock.set(1_000);
    drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    let (restart, _) = fixture(2);
    assert_eq!(
        restart.install(&attempt, grant.clone()),
        Err(AdmissionError::InvalidLease)
    );
    let restarted = restart.begin_refresh("alpha", BudgetClass::Query).unwrap();
    assert_eq!(
        restart.install(&restarted, grant),
        Err(AdmissionError::InvalidLease)
    );
    assert_eq!(
        error(&restart, "alpha", BudgetClass::Query),
        AdmissionError::PolicyUnavailable
    );
}
#[test]
fn malformed_leases_fail_without_activation() {
    for (name, kind) in [
        ("cell", 0),
        ("process", 1),
        ("tenant", 2),
        ("id", 3),
        ("class", 4),
        ("epoch", 5),
        ("units", 6),
        ("concurrency", 7),
        ("short ttl", 8),
        ("long ttl", 9),
        ("window", 10),
        ("revision", 11),
        ("blocked", 12),
    ] {
        let (cache, _) = fixture(2);
        let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
        let mut grant = lease(
            &cache,
            &attempt,
            GrantParameters {
                units: 5,
                burst: 5,
                epoch: 1,
                revision: 1,
                concurrency: 2,
                status: TenantStatus::Active,
            },
        );
        match kind {
            0 => grant.cell = "other".into(),
            1 => grant.process = uuid::Uuid::new_v4().to_string(),
            2 => grant.tenant = "beta".into(),
            3 => grant.allocation_id = uuid::Uuid::new_v4().to_string(),
            4 => grant.budget = BudgetClass::Write,
            5 => grant.epoch = 0,
            6 => grant.units = 0,
            7 => grant.concurrency = 0,
            8 => grant.expires_at_ms = 64_999,
            9 => grant.expires_at_ms = 90_001,
            10 => grant.window = 2,
            11 => grant.policy_revision = 2,
            12 => grant.policy.status = TenantStatus::Suspended,
            _ => unreachable!(),
        };
        assert_eq!(
            cache.install(&attempt, grant),
            Err(AdmissionError::InvalidLease),
            "{name}"
        );
        assert_eq!(cache.snapshot().unwrap().active_leases, 0, "{name}");
    }
}
#[tokio::test]
async fn cancellation_releases_slot_but_spends_attempt_token() {
    let (cache, _) = fixture(1);
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 2,
            burst: 2,
            epoch: 1,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    let entered = Arc::new(tokio::sync::Semaphore::new(0));
    let task = tokio::spawn({
        let cache = cache.clone();
        let entered = entered.clone();
        async move {
            let _permit = cache.admit("alpha", None, BudgetClass::Query, 1).unwrap();
            entered.add_permits(1);
            std::future::pending::<()>().await;
        }
    });
    entered.acquire().await.unwrap().forget();
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::TenantConcurrency
    );
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(cache.snapshot().unwrap().active_requests, 0);
    drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    assert_eq!(
        error(&cache, "alpha", BudgetClass::Query),
        AdmissionError::BudgetExhausted
    );
}
#[test]
fn concurrent_admission_cannot_overspend_slots() {
    let (cache, _) = fixture(2);
    install(
        &cache,
        "alpha",
        BudgetClass::Query,
        GrantParameters {
            units: 20,
            burst: 20,
            epoch: 1,
            revision: 1,
            concurrency: 2,
            status: TenantStatus::Active,
        },
    );
    let barrier = Arc::new(std::sync::Barrier::new(11));
    let outcomes = std::thread::scope(|scope| {
        let threads = (0..10)
            .map(|_| {
                let cache = cache.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    barrier.wait();
                    cache.admit("alpha", None, BudgetClass::Query, 1)
                })
            })
            .collect::<Vec<_>>();
        barrier.wait();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 2);
    assert_eq!(
        outcomes
            .iter()
            .filter_map(|result| result.as_ref().err())
            .copied()
            .collect::<Vec<_>>(),
        vec![AdmissionError::TenantConcurrency; 8]
    );
    drop(outcomes);
    assert_eq!(cache.snapshot().unwrap().active_requests, 0);
}

#[test]
fn configuration_limits_are_explicit() {
    for (name, tenants, foreground, maintenance, refresh, uncertainty, valid) in [
        ("maximum", 64, 8, 1, 16, 5_000, true),
        ("tenant_overflow", 65, 8, 1, 16, 5_000, false),
        ("empty_tenants", 0, 8, 1, 16, 5_000, false),
        (
            "foreground_at_max",
            1,
            s3search::admission::MAX_TENANT_FOREGROUND_CONCURRENCY,
            1,
            16,
            5_000,
            true,
        ),
        (
            "foreground_overflow",
            1,
            s3search::admission::MAX_TENANT_FOREGROUND_CONCURRENCY + 1,
            1,
            16,
            5_000,
            false,
        ),
        ("foreground_zero", 1, 0, 1, 16, 5_000, false),
        ("maintenance_overflow", 1, 8, 2, 16, 5_000, false),
        ("maintenance_zero", 1, 8, 0, 16, 5_000, false),
        ("refresh_overflow", 1, 8, 1, 17, 5_000, false),
        ("refresh_zero", 1, 8, 1, 0, 5_000, false),
        ("uncertainty_overflow", 1, 8, 1, 16, 5_001, false),
    ] {
        let result = LocalAdmission::new(
            AdmissionConfig {
                cell: "synthetic".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: (0..tenants).map(|i| format!("tenant_{i}")).collect(),
                tenant_foreground_concurrency: foreground,
                tenant_maintenance_concurrency: maintenance,
                refresh_concurrency: refresh,
                clock_uncertainty: Duration::from_millis(uncertainty),
            },
            Arc::new(Clock::default()),
        );
        assert_eq!(result.is_ok(), valid, "{name}");
        if !valid {
            assert_eq!(result.err(), Some(AdmissionError::InvalidInput), "{name}");
        }
    }
}

#[test]
fn slow_response_and_changed_replay_fail_without_new_budget() {
    let (cache, clock) = fixture(1);
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let original = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 5,
            burst: 2,
            epoch: 1,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    clock.set(9_000);
    assert_eq!(
        cache.install(&attempt, original.clone()),
        Err(AdmissionError::LeaseExpired)
    );
    assert_eq!(cache.snapshot().unwrap().active_leases, 0);
    drop(attempt);
    clock.set(30_000);
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let original = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 5,
            burst: 2,
            epoch: 2,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    cache.install(&attempt, original.clone()).unwrap();
    let mut changed = original;
    changed.units = 6;
    assert_eq!(
        cache.install(&attempt, changed),
        Err(AdmissionError::InvalidLease)
    );
    assert_eq!(
        cache.admit("alpha", None, BudgetClass::Query, 3).err(),
        Some(AdmissionError::WeightExceedsLimit)
    );
    for _ in 0..2 {
        drop(cache.admit("alpha", None, BudgetClass::Query, 1).unwrap());
    }
    assert_eq!(
        cache.admit("alpha", None, BudgetClass::Query, 1).err(),
        Some(AdmissionError::RateLimited {
            retry_after_ms: 1_000
        })
    );
}

#[test]
fn old_refresh_completion_cannot_rollback_policy_or_clear_new_refresh() {
    let (cache, clock) = fixture(1);
    let old = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let old_wire = lease(
        &cache,
        &old,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 1,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    install(
        &cache,
        "alpha",
        BudgetClass::Maintenance,
        GrantParameters {
            units: 5,
            burst: 5,
            epoch: 2,
            revision: 2,
            concurrency: 1,
            status: TenantStatus::Suspended,
        },
    );
    assert_eq!(
        cache.install(&old, old_wire),
        Err(AdmissionError::StaleLease)
    );
    cache.refresh_failed(&old).unwrap();
    drop(old);
    clock.set(300);
    let newer = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    assert_eq!(
        cache.admit("alpha", None, BudgetClass::Query, 1).err(),
        Some(AdmissionError::Blocked)
    );
    assert_eq!(cache.snapshot().unwrap().refreshes, 1);
    drop(newer);
    assert_eq!(cache.snapshot().unwrap().refreshes, 0);
}

#[test]
#[ignore = "synthetic local admission microbenchmark; no transport or storage"]
fn local_decision_latency_benchmark() {
    let (cache, _) = fixture(1);
    let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
    let mut wire = lease(
        &cache,
        &attempt,
        GrantParameters {
            units: 100_000,
            burst: 100_000,
            epoch: 1,
            revision: 1,
            concurrency: 1,
            status: TenantStatus::Active,
        },
    );
    for limit in &mut wire.policy.limits.budgets {
        limit.units_per_window = 100_000;
        limit.max_grant_units = 100_000;
        limit.burst = 100_000;
    }
    cache.install(&attempt, wire).unwrap();
    drop(attempt);
    let mut samples = Vec::with_capacity(100_000);
    let started = std::time::Instant::now();
    for _ in 0..100_000 {
        let start = std::time::Instant::now();
        drop(
            cache
                .admit("alpha", Some("synthetic_key"), BudgetClass::Query, 1)
                .unwrap(),
        );
        samples.push(start.elapsed().as_nanos());
    }
    let elapsed = started.elapsed();
    assert_eq!(
        cache.admit("alpha", None, BudgetClass::Query, 1).err(),
        Some(AdmissionError::BudgetExhausted)
    );
    assert_eq!(cache.snapshot().unwrap().active_requests, 0);
    samples.sort_unstable();
    println!(
        "synthetic single-thread warm cache, 100000 successful admit+drop, fixed injected monotonic clock; wall_us={} p50_ns={} p95_ns={} p99_ns={} max_ns={}",
        elapsed.as_micros(),
        samples[50_000],
        samples[95_000],
        samples[99_000],
        samples[99_999]
    );
}

proptest::proptest! {
    #[test]
    fn arbitrary_wire_timestamps_never_panic_or_activate_invalid_deadlines(
        issued in proptest::prelude::any::<u64>(),
        expires in proptest::prelude::any::<u64>(),
        window in proptest::prelude::any::<u64>(),
    ) {
        let (cache, _) = fixture(1);
        let attempt = cache.begin_refresh("alpha", BudgetClass::Query).unwrap();
        let mut wire = lease(&cache,&attempt, GrantParameters {units:1,burst:1,epoch:1,revision:1,concurrency:1,status:TenantStatus::Active});
        wire.issued_at_ms = issued;
        wire.expires_at_ms = expires;
        wire.window = window;
        let expected_valid = expires.checked_sub(issued).is_some_and(|ttl| (5_000..=30_000).contains(&ttl))
            && window == issued / 60_000
            && window.checked_add(1).and_then(|w| w.checked_mul(60_000)).is_some_and(|end| expires <= end);
        let result = cache.install(&attempt, wire);
        proptest::prop_assert_eq!(result.is_ok(), expected_valid);
        proptest::prop_assert_eq!(cache.snapshot().unwrap().active_leases, usize::from(expected_valid));
    }
}
