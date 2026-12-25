//! Request-scoped admission work classification, unit estimation, and exactly-once
//! reconciliation guards for S3 Vectors and Native HTTP routes.

use super::{AdmissionWorkloadClass, deserialize_seq_len};
use serde::Deserialize;
use serde_json::Value;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

tokio::task_local! {
    pub(in crate::api) static ACTIVE_WORK_ACCOUNTING: crate::admission::WorkAccountingHandle;
}

tokio::task_local! {
    pub(crate) static ACTIVE_REQUEST_RESOURCES: Arc<RequestResourceUsage>;
}

/// Plain, copyable snapshot of observation-only per-request resource usage.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestResourceSnapshot {
    pub(crate) cpu_permit_wait_us: u64,
    pub(crate) io_acquisitions: u64,
    pub(crate) io_wait_us: u64,
    pub(crate) storage_read_bytes: u64,
    pub(crate) lexical_delta_overlay_loads: u64,
    pub(crate) result_empty: bool,
}

/// Lightweight, bounded, atomic per-request resource accumulator (observation-only).
///
/// Uses relaxed, saturating updates so concurrent subtasks inside one request scope
/// can record resource costs with O(1) overhead and no wraparound or contention spikes.
#[derive(Debug, Default)]
pub(crate) struct RequestResourceUsage {
    cpu_permit_wait_us: AtomicU64,
    io_acquisitions: AtomicU64,
    io_wait_us: AtomicU64,
    storage_read_bytes: AtomicU64,
    lexical_delta_overlay_loads: AtomicU64,
    result_empty: AtomicBool,
}

#[inline]
fn saturating_fetch_add(counter: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_add(delta))
    });
}

impl RequestResourceUsage {
    #[inline]
    pub(crate) fn record_cpu_wait_us(&self, wait_us: u64) {
        saturating_fetch_add(&self.cpu_permit_wait_us, wait_us);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn record_io_wait_us(&self, wait_us: u64) {
        saturating_fetch_add(&self.io_acquisitions, 1);
        saturating_fetch_add(&self.io_wait_us, wait_us);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn record_storage_read_bytes(&self, bytes: u64) {
        saturating_fetch_add(&self.storage_read_bytes, bytes);
    }

    #[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
    #[inline]
    pub(crate) fn record_lexical_delta_load(&self) {
        saturating_fetch_add(&self.lexical_delta_overlay_loads, 1);
    }

    #[inline]
    pub(crate) fn mark_result_empty(&self) {
        self.result_empty.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn snapshot(&self) -> RequestResourceSnapshot {
        RequestResourceSnapshot {
            cpu_permit_wait_us: self.cpu_permit_wait_us.load(Ordering::Relaxed),
            io_acquisitions: self.io_acquisitions.load(Ordering::Relaxed),
            io_wait_us: self.io_wait_us.load(Ordering::Relaxed),
            storage_read_bytes: self.storage_read_bytes.load(Ordering::Relaxed),
            lexical_delta_overlay_loads: self.lexical_delta_overlay_loads.load(Ordering::Relaxed),
            result_empty: self.result_empty.load(Ordering::Relaxed),
        }
    }
}

/// Runs `fut` with `usage` installed as the active request resource accumulator.
pub(crate) fn scope_active_request_resources<F: Future>(
    usage: Arc<RequestResourceUsage>,
    fut: F,
) -> impl Future<Output = F::Output> {
    ACTIVE_REQUEST_RESOURCES.scope(usage, fut)
}

/// Records CPU permit wait duration (microseconds) against the active request, if any.
#[inline]
pub(crate) fn record_active_request_cpu_wait_us(wait_us: u64) {
    let _ = ACTIVE_REQUEST_RESOURCES.try_with(|usage| usage.record_cpu_wait_us(wait_us));
}

/// Records one IO acquisition and its wait duration (microseconds) against the active request, if any.
#[cfg(test)]
#[inline]
pub(crate) fn record_active_request_io_wait_us(wait_us: u64) {
    let _ = ACTIVE_REQUEST_RESOURCES.try_with(|usage| usage.record_io_wait_us(wait_us));
}

/// Records storage bytes read against the active request, if any.
#[cfg(test)]
#[inline]
pub(crate) fn record_active_request_storage_read_bytes(bytes: u64) {
    let _ = ACTIVE_REQUEST_RESOURCES.try_with(|usage| usage.record_storage_read_bytes(bytes));
}

/// Records one lexical delta overlay load against the active request, if any.
#[cfg_attr(not(feature = "lexical-search"), allow(dead_code))]
#[inline]
pub(crate) fn record_active_request_lexical_delta_load() {
    let _ = ACTIVE_REQUEST_RESOURCES.try_with(|usage| usage.record_lexical_delta_load());
}

/// Marks the active request's result set as empty, if any request scope is active.
#[inline]
pub(crate) fn mark_active_request_result_empty() {
    let _ = ACTIVE_REQUEST_RESOURCES.try_with(|usage| usage.mark_result_empty());
}

#[cfg(test)]
tokio::task_local! {
    pub(in crate::api) static ACTUAL_S3V_WORK_UNITS_TEST_CALLS: Arc<std::sync::atomic::AtomicU64>;
}

/// Charges extra work units discovered during execution against the active request permit.
pub(in crate::api) fn charge_active_request_work(units: u64) {
    let _ = ACTIVE_WORK_ACCOUNTING.try_with(|handle| handle.charge_extra(units));
}

/// Ensures every admitted request reconciles its permit exactly once across normal
/// completion, early returns, and cancellation/drop paths.
pub(in crate::api) struct AdmissionReconcileGuard {
    permit: crate::admission::AdmissionPermit,
    metrics: Arc<crate::metrics::Metrics>,
    workload_label: &'static str,
    started_at: std::time::Instant,
    resources: Arc<RequestResourceUsage>,
    reconciled: bool,
}

impl AdmissionReconcileGuard {
    #[cfg(test)]
    pub(in crate::api) fn new(
        permit: crate::admission::AdmissionPermit,
        metrics: Arc<crate::metrics::Metrics>,
    ) -> Self {
        Self::new_with_workload(permit, metrics, "unknown")
    }

    pub(in crate::api) fn new_with_workload(
        permit: crate::admission::AdmissionPermit,
        metrics: Arc<crate::metrics::Metrics>,
        workload_label: &'static str,
    ) -> Self {
        Self {
            permit,
            metrics,
            workload_label,
            started_at: std::time::Instant::now(),
            resources: Arc::new(RequestResourceUsage::default()),
            reconciled: false,
        }
    }

    pub(in crate::api) fn estimated_units(&self) -> u64 {
        self.permit.estimated_units()
    }

    pub(in crate::api) fn work_handle(&self) -> crate::admission::WorkAccountingHandle {
        self.permit.work_handle()
    }

    pub(in crate::api) fn resource_handle(&self) -> Arc<RequestResourceUsage> {
        Arc::clone(&self.resources)
    }

    #[cfg(test)]
    pub(in crate::api) fn resource_snapshot(&self) -> RequestResourceSnapshot {
        self.resources.snapshot()
    }

    pub(in crate::api) fn used_borrowed_slot(&self) -> bool {
        self.permit.used_borrowed_slot()
    }

    pub(in crate::api) fn finish(self, actual_units: u64) {
        self.finish_with_downstream_outcome(
            actual_units,
            crate::admission::DownstreamOutcome::None,
        );
    }

    pub(in crate::api) fn finish_with_downstream_outcome(
        self,
        actual_units: u64,
        downstream_outcome: crate::admission::DownstreamOutcome,
    ) {
        let _ = self.finish_with_downstream_outcome_and_resources(actual_units, downstream_outcome);
    }

    pub(in crate::api) fn finish_with_downstream_outcome_and_resources(
        mut self,
        actual_units: u64,
        downstream_outcome: crate::admission::DownstreamOutcome,
    ) -> RequestResourceSnapshot {
        let summary = self
            .permit
            .reconcile_actual_with_downstream_outcome(actual_units, downstream_outcome);
        self.metrics.observe_admission_reconcile(&summary);
        if !summary.already_reconciled {
            self.metrics.observe_admission_measured(
                self.workload_label,
                summary.estimated_units,
                summary.effective_actual_units,
                self.started_at.elapsed(),
            );
        }
        self.reconciled = true;
        self.resources.snapshot()
    }
}

impl Drop for AdmissionReconcileGuard {
    fn drop(&mut self) {
        if !self.reconciled {
            let uncompensated_units = self.permit.cancel_unreconciled();
            self.metrics.observe_admission_cancelled_unreconciled(
                self.permit.estimated_units(),
                uncompensated_units,
            );
        }
    }
}

#[derive(Deserialize)]
struct S3vQueryWorkloadPeek {
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct S3vQueryEstimatePeek {
    #[serde(default)]
    filter: Option<serde::de::IgnoredAny>,
    #[serde(default, rename = "topK")]
    top_k: Option<usize>,
    #[serde(default, rename = "returnMetadata")]
    return_metadata: bool,
}

#[derive(Deserialize)]
struct S3vPutWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    vectors: usize,
}

#[derive(Deserialize)]
struct S3vDeleteWorkloadPeek {
    #[serde(default, deserialize_with = "deserialize_seq_len")]
    keys: usize,
}

pub(in crate::api) fn estimate_s3v_work_units(
    operation: &str,
    body: &[u8],
    workload: AdmissionWorkloadClass,
) -> u64 {
    let op = operation.strip_prefix('/').unwrap_or(operation);
    match op {
        "QueryVectors" => {
            if let Ok(peek) = serde_json::from_slice::<S3vQueryEstimatePeek>(body) {
                let base = if peek.filter.is_some() { 4u64 } else { 1u64 };
                let top_k_extra = peek.top_k.unwrap_or(10).saturating_sub(10).div_ceil(25) as u64;
                let meta_extra = u64::from(peek.return_metadata);
                (base + top_k_extra + meta_extra).clamp(1, 16)
            } else {
                workload.units()
            }
        }
        "GetVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vDeleteWorkloadPeek>(body).map_or(1, |peek| peek.keys);
            u64::try_from(batch_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        _ => workload.units(),
    }
}

pub(in crate::api) fn actual_s3v_work_units(
    operation: &str,
    status: u16,
    response_body: Option<&Value>,
    estimated_units: u64,
    request_body: &[u8],
) -> u64 {
    #[cfg(test)]
    {
        let _ = ACTUAL_S3V_WORK_UNITS_TEST_CALLS
            .try_with(|calls| calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    }
    if (400..500).contains(&status) {
        return 1;
    }
    if status >= 500 {
        return estimated_units.max(1);
    }
    let op = operation.strip_prefix('/').unwrap_or(operation);
    match op {
        "QueryVectors" => {
            let hits_len = response_body
                .and_then(|v| v.get("vectors"))
                .and_then(Value::as_array)
                .map_or(0usize, Vec::len);
            if hits_len == 0 {
                return 1;
            }
            let peek = serde_json::from_slice::<S3vQueryEstimatePeek>(request_body).ok();
            let filtered = peek.as_ref().is_some_and(|p| p.filter.is_some());
            let meta = peek.as_ref().is_some_and(|p| p.return_metadata);
            let base = if filtered { 4u64 } else { 1u64 };
            let hit_cost = hits_len.saturating_sub(10).div_ceil(25) as u64;
            let meta_cost = u64::from(meta && hits_len > 0);
            (base + hit_cost + meta_cost).clamp(1, 16)
        }
        "GetVectors" | "ListVectors" => {
            let hits_len = response_body
                .and_then(|v| v.get("vectors"))
                .and_then(Value::as_array)
                .map_or(0usize, Vec::len);
            u64::try_from(hits_len.max(1).div_ceil(16))
                .unwrap_or(16)
                .clamp(1, 16)
        }
        "PutVectors" | "DeleteVectors" => estimated_units.max(1),
        _ => 1,
    }
}

pub(in crate::api) fn classify_s3v_operation(
    operation: &str,
    body: &[u8],
) -> (crate::policy::BudgetClass, AdmissionWorkloadClass) {
    let op = operation.strip_prefix('/').unwrap_or(operation);
    let class = operation_budget(op);
    let workload = match op {
        "GetVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => AdmissionWorkloadClass::PointRead,
        "ListVectors" => AdmissionWorkloadClass::VectorQuery,
        "QueryVectors" => {
            if serde_json::from_slice::<S3vQueryWorkloadPeek>(body)
                .ok()
                .is_some_and(|peek| peek.filter.is_some())
            {
                AdmissionWorkloadClass::FilteredOrHybridQuery
            } else {
                AdmissionWorkloadClass::VectorQuery
            }
        }
        "PutVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vPutWorkloadPeek>(body).map_or(1, |peek| peek.vectors);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        "DeleteVectors" => {
            let batch_len =
                serde_json::from_slice::<S3vDeleteWorkloadPeek>(body).map_or(1, |peek| peek.keys);
            AdmissionWorkloadClass::Mutation { batch_len }
        }
        _ => AdmissionWorkloadClass::Admin,
    };
    (class, workload)
}

pub(in crate::api) fn operation_budget(operation: &str) -> crate::policy::BudgetClass {
    use crate::policy::BudgetClass as B;
    match operation.strip_prefix('/').unwrap_or(operation) {
        "GetVectors"
        | "QueryVectors"
        | "ListVectors"
        | "GetVectorBucket"
        | "GetIndex"
        | "ListVectorBuckets"
        | "ListIndexes"
        | "GetVectorBucketPolicy"
        | "ListTagsForResource" => B::Query,
        "PutVectors" => B::Write,
        "DeleteVectors"
        | "DeleteIndex"
        | "DeleteVectorBucket"
        | "DeleteVectorBucketPolicy"
        | "UntagResource" => B::Maintenance,
        _ => B::Admin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::{AdmissionClock, AdmissionConfig, LocalAdmission};
    use crate::metrics::Metrics;
    use crate::policy::{
        AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef,
    };
    use std::time::Duration;

    #[derive(Default)]
    struct ZeroClock;
    impl AdmissionClock for ZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    fn test_controller() -> LocalAdmission {
        let proc_id = uuid::Uuid::new_v4().to_string();
        let admission = LocalAdmission::new(
            AdmissionConfig {
                cell: "cell_aa".into(),
                process: proc_id.clone(),
                tenants: vec!["t1".into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(ZeroClock),
        )
        .unwrap();
        let attempt = admission.begin_refresh("t1", BudgetClass::Query).unwrap();
        let mut limits = Limits::development();
        limits.max_concurrency = 4;
        limits.budgets[BudgetClass::Query.index()].burst = 20;
        limits.budgets[BudgetClass::Query.index()].max_grant_units = 20;
        admission
            .install(
                &attempt,
                AllocationLease {
                    allocation_id: attempt.allocation_id().into(),
                    tenant: "t1".into(),
                    cell: "cell_aa".into(),
                    process: proc_id,
                    budget: BudgetClass::Query,
                    epoch: 1,
                    policy_revision: 1,
                    issued_at_ms: 60_000,
                    expires_at_ms: 90_000,
                    window: 1,
                    units: 20,
                    concurrency: 4,
                    policy: EffectivePolicy {
                        tenant: "t1".into(),
                        revision: 1,
                        tier: TierRef {
                            tenant: None,
                            id: "std".into(),
                            version: 1,
                        },
                        status: TenantStatus::Active,
                        limits,
                        revoked_access_keys: vec![],
                        effective_by_ms: 30_000,
                    },
                },
            )
            .unwrap();
        admission
    }

    #[test]
    fn guard_reconciles_exactly_once_on_finish_and_early_drop() {
        let metrics = Arc::new(Metrics::default());
        let controller = test_controller();

        // Normal completion via finish() reconciles once (refund 2) and must NOT double-cancel on drop.
        let p_ok = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 4)
            .unwrap();
        let g_ok = AdmissionReconcileGuard::new(p_ok, Arc::clone(&metrics));
        assert_eq!(g_ok.estimated_units(), 4);
        g_ok.finish(2);
        assert_eq!(
            controller
                .remaining_units("t1", BudgetClass::Query)
                .unwrap(),
            Some(18)
        );

        // Early return / cancellation drops without finish() and emits cancelled_unreconciled once.
        let p_drop = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 3)
            .unwrap();
        {
            let g_drop = AdmissionReconcileGuard::new(p_drop, Arc::clone(&metrics));
            g_drop.work_handle().charge_extra(2);
        }

        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            rendered.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 1"#),
            "expected refund reconcile metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                r#"s3search_admission_reconcile_total{outcome="cancelled_unreconciled"} 1"#
            ),
            "expected cancelled_unreconciled reconcile metric in:\n{rendered}"
        );
        assert_eq!(controller.snapshot().unwrap().active_requests, 0);
    }

    #[test]
    fn s3v_classification_and_actual_units_table() {
        let q_plain = br#"{"topK":10}"#;
        let q_filt = br#"{"filter":{"k":"v"},"topK":60,"returnMetadata":true}"#;
        let (c1, w1) = classify_s3v_operation("QueryVectors", q_plain);
        assert_eq!(c1, BudgetClass::Query);
        assert_eq!(estimate_s3v_work_units("QueryVectors", q_plain, w1), 1);

        let (c2, w2) = classify_s3v_operation("QueryVectors", q_filt);
        assert_eq!(c2, BudgetClass::Query);
        assert_eq!(estimate_s3v_work_units("QueryVectors", q_filt, w2), 7);

        // Client 4xx returns 1 unit; 5xx preserves estimate.
        assert_eq!(
            actual_s3v_work_units("QueryVectors", 400, None, 7, q_filt),
            1
        );
        assert_eq!(
            actual_s3v_work_units("QueryVectors", 500, None, 7, q_filt),
            7
        );
        assert_eq!(
            actual_s3v_work_units(
                "QueryVectors",
                200,
                Some(&serde_json::json!({"vectors": []})),
                7,
                q_filt
            ),
            1
        );
    }

    #[test]
    fn guard_observes_estimate_drift_and_cost_ratio_by_workload() {
        let metrics = Arc::new(Metrics::default());
        let controller = test_controller();

        // Underestimated: vector_query est=2, actual=4 (ratio 2.0).
        let p_under = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 2)
            .unwrap();
        AdmissionReconcileGuard::new_with_workload(p_under, Arc::clone(&metrics), "vector_query")
            .finish(4);

        // Exact: filtered_or_hybrid_query est=3, actual=3 (ratio 1.0).
        let p_exact = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 3)
            .unwrap();
        AdmissionReconcileGuard::new_with_workload(
            p_exact,
            Arc::clone(&metrics),
            "filtered_or_hybrid_query",
        )
        .finish(3);

        // Overestimated: batch_query est=4, actual=2 (ratio 0.5).
        let p_over = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 4)
            .unwrap();
        AdmissionReconcileGuard::new_with_workload(p_over, Arc::clone(&metrics), "batch_query")
            .finish(2);

        // Default constructor falls back to "unknown".
        let p_unknown = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 2)
            .unwrap();
        AdmissionReconcileGuard::new(p_unknown, Arc::clone(&metrics)).finish(2);

        // Unrecognized workload label is clamped to "unknown" to preserve low cardinality.
        let p_clamped = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 1)
            .unwrap();
        AdmissionReconcileGuard::new_with_workload(
            p_clamped,
            Arc::clone(&metrics),
            "high-cardinality-sentinel",
        )
        .finish(2);

        // Observation-only: reconciliation budget accounting is unchanged (20 - 4 - 3 - 2 - 2 - 2 = 7).
        assert_eq!(
            controller
                .remaining_units("t1", BudgetClass::Query)
                .unwrap(),
            Some(7)
        );

        // Cancelled drop without finish() does not record measured drift/ratio.
        let p_cancel = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 1)
            .unwrap();
        drop(AdmissionReconcileGuard::new_with_workload(
            p_cancel,
            Arc::clone(&metrics),
            "vector_query",
        ));

        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        for expected in [
            r#"s3search_admission_estimate_drift_total{direction="underestimated",workload="vector_query"} 1"#,
            r#"s3search_admission_estimate_drift_total{direction="exact",workload="filtered_or_hybrid_query"} 1"#,
            r#"s3search_admission_estimate_drift_total{direction="overestimated",workload="batch_query"} 1"#,
            r#"s3search_admission_estimate_drift_total{direction="exact",workload="unknown"} 1"#,
            r#"s3search_admission_estimate_drift_total{direction="underestimated",workload="unknown"} 1"#,
            r#"s3search_admission_cost_ratio_count{workload="vector_query"} 1"#,
            r#"s3search_admission_cost_ratio_sum{workload="vector_query"} 2"#,
            r#"s3search_admission_cost_ratio_count{workload="filtered_or_hybrid_query"} 1"#,
            r#"s3search_admission_cost_ratio_sum{workload="filtered_or_hybrid_query"} 1"#,
            r#"s3search_admission_cost_ratio_count{workload="batch_query"} 1"#,
            r#"s3search_admission_cost_ratio_sum{workload="batch_query"} 0.5"#,
            r#"s3search_admission_cost_ratio_count{workload="unknown"} 2"#,
            r#"s3search_admission_cost_ratio_sum{workload="unknown"} 3"#,
            r#"s3search_admission_request_duration_seconds_count{workload="vector_query"} 1"#,
            r#"s3search_admission_request_duration_seconds_count{workload="filtered_or_hybrid_query"} 1"#,
            r#"s3search_admission_request_duration_seconds_count{workload="batch_query"} 1"#,
            r#"s3search_admission_request_duration_seconds_count{workload="unknown"} 2"#,
            r#"s3search_admission_reconcile_total{outcome="cancelled_unreconciled"} 1"#,
        ] {
            assert!(
                rendered.contains(expected),
                "missing expected metric line `{expected}` in:\n{rendered}"
            );
        }
        assert!(
            !rendered.contains("high-cardinality-sentinel"),
            "unexpected high-cardinality label leaked into metrics:\n{rendered}"
        );
        assert_eq!(controller.snapshot().unwrap().active_requests, 0);
    }

    #[tokio::test]
    async fn request_resource_helpers_noop_outside_active_scope() {
        record_active_request_cpu_wait_us(123);
        record_active_request_io_wait_us(456);
        record_active_request_storage_read_bytes(4096);
        record_active_request_lexical_delta_load();
        mark_active_request_result_empty();

        // A nested scope created afterward must start clean.
        let usage = Arc::new(RequestResourceUsage::default());
        scope_active_request_resources(Arc::clone(&usage), async {}).await;
        assert_eq!(usage.snapshot(), RequestResourceSnapshot::default());
    }

    #[tokio::test]
    async fn request_resource_usage_accumulates_across_await_points_and_saturates() {
        let usage = Arc::new(RequestResourceUsage::default());

        scope_active_request_resources(Arc::clone(&usage), async {
            record_active_request_cpu_wait_us(15);
            record_active_request_io_wait_us(0);
            tokio::task::yield_now().await;

            record_active_request_cpu_wait_us(25);
            record_active_request_io_wait_us(70);
            record_active_request_storage_read_bytes(1024);
            record_active_request_lexical_delta_load();
            tokio::task::yield_now().await;

            record_active_request_storage_read_bytes(2048);
            record_active_request_lexical_delta_load();
            mark_active_request_result_empty();
        })
        .await;

        assert_eq!(
            usage.snapshot(),
            RequestResourceSnapshot {
                cpu_permit_wait_us: 40,
                io_acquisitions: 2,
                io_wait_us: 70,
                storage_read_bytes: 3072,
                lexical_delta_overlay_loads: 2,
                result_empty: true,
            }
        );

        // Saturating arithmetic prevents u64 wraparound.
        usage.record_cpu_wait_us(u64::MAX);
        usage.record_cpu_wait_us(10);
        usage.record_storage_read_bytes(u64::MAX);
        usage.record_storage_read_bytes(1);
        let snap = usage.snapshot();
        assert_eq!(snap.cpu_permit_wait_us, u64::MAX);
        assert_eq!(snap.storage_read_bytes, u64::MAX);
    }

    #[tokio::test]
    async fn guard_returns_resource_snapshot_without_altering_reconciliation_or_drop() {
        let metrics = Arc::new(Metrics::default());
        let controller = test_controller();

        let p_ok = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 5)
            .unwrap();
        let g_ok =
            AdmissionReconcileGuard::new_with_workload(p_ok, Arc::clone(&metrics), "vector_query");
        let handle = g_ok.resource_handle();
        scope_active_request_resources(handle, async {
            record_active_request_cpu_wait_us(50);
            tokio::task::yield_now().await;
            record_active_request_io_wait_us(120);
            record_active_request_storage_read_bytes(8192);
            record_active_request_lexical_delta_load();
            mark_active_request_result_empty();
        })
        .await;

        let expected = RequestResourceSnapshot {
            cpu_permit_wait_us: 50,
            io_acquisitions: 1,
            io_wait_us: 120,
            storage_read_bytes: 8192,
            lexical_delta_overlay_loads: 1,
            result_empty: true,
        };
        assert_eq!(g_ok.resource_snapshot(), expected);

        let finished_snapshot = g_ok.finish_with_downstream_outcome_and_resources(
            2,
            crate::admission::DownstreamOutcome::None,
        );
        assert_eq!(finished_snapshot, expected);
        // Observation-only: refund still matches estimate (5) - actual (2) = 3 => 20 - 2 = 18.
        assert_eq!(
            controller
                .remaining_units("t1", BudgetClass::Query)
                .unwrap(),
            Some(18)
        );

        // Early drop after recording resources still cancels unreconciled exactly once.
        let p_drop = controller
            .admit_estimated("t1", Some("c1"), BudgetClass::Query, 3)
            .unwrap();
        let g_drop = AdmissionReconcileGuard::new_with_workload(
            p_drop,
            Arc::clone(&metrics),
            "vector_query",
        );
        let drop_handle = g_drop.resource_handle();
        scope_active_request_resources(Arc::clone(&drop_handle), async {
            record_active_request_io_wait_us(10);
        })
        .await;
        drop(g_drop);
        assert_eq!(drop_handle.snapshot().io_acquisitions, 1);

        let rendered = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(
            rendered.contains(r#"s3search_admission_reconcile_total{outcome="refund"} 1"#),
            "expected single refund reconcile metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                r#"s3search_admission_reconcile_total{outcome="cancelled_unreconciled"} 1"#
            ),
            "expected single cancelled_unreconciled metric in:\n{rendered}"
        );
        assert_eq!(controller.snapshot().unwrap().active_requests, 0);
    }
}
