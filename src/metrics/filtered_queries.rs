use super::collectors::ShardedQueryTelemetry;
use crate::{Error, Result};
use prometheus::{
    Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, Opts, Registry,
};
use s3v_query::snapshot::{
    CostModelEstimate, FilteredQueryPlan, QueryRouteActual, QueryRouteChoiceReason,
    QueryRouteDecision, QueryRouteEstimate, QueryRouteWork,
};
use serde::Serialize;
use std::sync::{Arc, RwLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FilteredQueryRoute {
    Unselected,
    PackedExact,
    FixedAnn,
    MaterializedExact,
}

impl FilteredQueryRoute {
    const LABELS: [&str; 4] = [
        "unselected",
        "packed_exact",
        "fixed_ann",
        "materialized_exact",
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FilteredQueryOutcome {
    Ok,
    Capacity,
    Corrupt,
    Dependency,
    Error,
    Cancelled,
}

impl FilteredQueryOutcome {
    const LABELS: [&str; 6] = [
        "ok",
        "capacity",
        "corrupt",
        "dependency",
        "error",
        "cancelled",
    ];

    fn from_result<T>(result: &Result<T>) -> Self {
        match result {
            Ok(_) => Self::Ok,
            Err(Error::Capacity(_)) => Self::Capacity,
            Err(Error::Corrupt(_)) => Self::Corrupt,
            Err(Error::Dependency(_) | Error::ObjectStorage { .. }) => Self::Dependency,
            #[cfg(feature = "lexical-search")]
            Err(Error::TextIndex { .. }) => Self::Dependency,
            Err(_) => Self::Error,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FilteredQueryReport {
    pub route: FilteredQueryRoute,
    pub outcome: FilteredQueryOutcome,
    pub actual: QueryRouteActual,
    pub packed_estimate: Option<QueryRouteEstimate>,
    pub ann_estimate: Option<QueryRouteEstimate>,
    pub decision: Option<QueryRouteDecision>,
    pub reason: Option<QueryRouteChoiceReason>,
    pub shadow_cost: Option<CostModelEstimate>,
}

#[doc(hidden)]
pub type FilteredQueryObserver = Arc<dyn Fn(FilteredQueryReport) + Send + Sync>;

pub(super) struct FilteredQueryMetrics {
    results: [[IntCounter; FilteredQueryOutcome::LABELS.len()]; FilteredQueryRoute::LABELS.len()],
    planner_decisions:
        [[IntCounter; QueryRouteChoiceReason::LABELS.len()]; QueryRouteDecision::LABELS.len()],
    packed: RouteHistograms,
    ann: RouteHistograms,
    observer: Arc<RwLock<Option<FilteredQueryObserver>>>,
}

struct RouteHistograms {
    probe_groups: Histogram,
    pages: Histogram,
    bytes: Histogram,
}

impl FilteredQueryMetrics {
    pub(super) fn new(registry: &Registry) -> Self {
        let results = IntCounterVec::new(
            Opts::new(
                "s3search_filtered_query_routes_total",
                "Filtered vector queries by selected route and final engine outcome.",
            ),
            &["route", "outcome"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(results.clone()))
            .expect("unique metric");
        let results = FilteredQueryRoute::LABELS.map(|route| {
            FilteredQueryOutcome::LABELS.map(|outcome| results.with_label_values(&[route, outcome]))
        });
        let planner_decisions = IntCounterVec::new(
            Opts::new(
                "s3search_filtered_query_planner_decisions_total",
                "Filtered vector query planner route decisions and choice reasons.",
            ),
            &["decision", "reason"],
        )
        .expect("static metric descriptor");
        registry
            .register(Box::new(planner_decisions.clone()))
            .expect("unique metric");
        let planner_decisions = QueryRouteDecision::LABELS.map(|decision| {
            QueryRouteChoiceReason::LABELS
                .map(|reason| planner_decisions.with_label_values(&[decision, reason]))
        });
        let count_buckets = [
            0., 1., 4., 16., 64., 128., 256., 512., 1024., 4096., 16_384.,
        ];
        let group_hist = route_histogram(
            registry,
            "s3search_filtered_query_probe_groups",
            "Fully scored posting groups in successful filtered vector queries.",
            &count_buckets,
        );
        let page_hist = route_histogram(
            registry,
            "s3search_filtered_query_pages",
            "Canonical or full-precision posting pages used by successful filtered vector queries.",
            &count_buckets,
        );
        let byte_hist = route_histogram(
            registry,
            "s3search_filtered_query_page_bytes",
            "Stored bytes referenced by those canonical or posting pages, including cache hits.",
            &[
                0.,
                4096.,
                65_536.,
                262_144.,
                1_048_576.,
                4_194_304.,
                16_777_216.,
                67_108_864.,
                268_435_456.,
                1_073_741_824.,
                4_294_967_296.,
            ],
        );
        let histograms = |route: FilteredQueryRoute| {
            let labels = &[FilteredQueryRoute::LABELS[route as usize]];
            RouteHistograms {
                probe_groups: group_hist.with_label_values(labels),
                pages: page_hist.with_label_values(labels),
                bytes: byte_hist.with_label_values(labels),
            }
        };
        Self {
            results,
            planner_decisions,
            packed: histograms(FilteredQueryRoute::PackedExact),
            ann: histograms(FilteredQueryRoute::FixedAnn),
            observer: Arc::default(),
        }
    }

    pub(super) fn set_observer(&self, observer: Option<FilteredQueryObserver>) {
        *self
            .observer
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = observer;
    }

    pub(super) fn start<'a>(
        &'a self,
        filtered: bool,
        sharded_telemetry: &'a ShardedQueryTelemetry,
    ) -> Option<FilteredQueryObservation<'a>> {
        let observer = self
            .observer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        (filtered || observer.is_some()).then(|| FilteredQueryObservation {
            metrics: self,
            sharded_telemetry,
            filtered,
            route: FilteredQueryRoute::Unselected,
            work: QueryRouteWork::default(),
            observer,
            packed_estimate: None,
            ann_estimate: None,
            decision: None,
            reason: None,
            shadow_cost: None,
            finished: false,
        })
    }

    fn observe_planner_decision(
        &self,
        decision: QueryRouteDecision,
        reason: QueryRouteChoiceReason,
    ) {
        self.planner_decisions[decision as usize][reason as usize].inc();
    }

    fn observe(
        &self,
        route: FilteredQueryRoute,
        outcome: FilteredQueryOutcome,
        actual: QueryRouteActual,
    ) {
        self.results[route as usize][outcome as usize].inc();
        if outcome != FilteredQueryOutcome::Ok {
            return;
        }
        let histograms = match route {
            FilteredQueryRoute::PackedExact => &self.packed,
            FilteredQueryRoute::FixedAnn => &self.ann,
            _ => return,
        };
        histograms.probe_groups.observe(actual.probe_groups as f64);
        histograms.pages.observe(actual.pages as f64);
        histograms.bytes.observe(actual.page_bytes as f64);
    }
}

fn route_histogram(registry: &Registry, name: &str, help: &str, buckets: &[f64]) -> HistogramVec {
    let histogram = HistogramVec::new(
        HistogramOpts::new(name, help).buckets(buckets.to_vec()),
        &["route"],
    )
    .expect("static metric descriptor");
    registry
        .register(Box::new(histogram.clone()))
        .expect("unique metric");
    histogram
}

pub(crate) struct FilteredQueryObservation<'a> {
    metrics: &'a FilteredQueryMetrics,
    sharded_telemetry: &'a ShardedQueryTelemetry,
    filtered: bool,
    route: FilteredQueryRoute,
    work: QueryRouteWork,
    observer: Option<FilteredQueryObserver>,
    packed_estimate: Option<QueryRouteEstimate>,
    ann_estimate: Option<QueryRouteEstimate>,
    decision: Option<QueryRouteDecision>,
    reason: Option<QueryRouteChoiceReason>,
    shadow_cost: Option<CostModelEstimate>,
    finished: bool,
}

impl FilteredQueryObservation<'_> {
    pub(crate) fn set_route(&mut self, route: FilteredQueryRoute) {
        self.route = route;
    }

    pub(crate) fn work(&self) -> &QueryRouteWork {
        &self.work
    }

    pub(crate) fn set_estimates(&mut self, plan: &FilteredQueryPlan<'_>) {
        let decision = plan.decision();
        let reason = plan.reason();
        self.metrics.observe_planner_decision(decision, reason);
        if let Some(proposed) = plan.shadow_decision() {
            self.sharded_telemetry
                .observe_query_route_shadow(decision, proposed);
        }
        if self.observer.is_some() {
            self.packed_estimate = plan.packed;
            self.ann_estimate = plan.ann;
            self.decision = Some(decision);
            self.reason = Some(reason);
            self.shadow_cost = plan.shadow_cost;
        }
    }

    pub(crate) fn finish<T>(mut self, result: &Result<T>) {
        self.finished = true;
        self.record(FilteredQueryOutcome::from_result(result));
    }

    fn record(&mut self, outcome: FilteredQueryOutcome) {
        let actual = self.work.actual();
        if self.filtered {
            self.metrics.observe(self.route, outcome, actual);
        }
        if let Some(observer) = self.observer.take() {
            observer(FilteredQueryReport {
                route: self.route,
                outcome,
                actual,
                packed_estimate: self.packed_estimate,
                ann_estimate: self.ann_estimate,
                decision: self.decision,
                reason: self.reason,
                shadow_cost: self.shadow_cost,
            });
        }
    }
}

impl Drop for FilteredQueryObservation<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.record(FilteredQueryOutcome::Cancelled);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::Metrics;

    #[test]
    fn reports_route_work_and_fixed_series_without_exporting_query_details() {
        let metrics = Metrics::default();
        let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = reports.clone();
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            observed.lock().unwrap().push(report);
        })));

        let mut packed = metrics.filtered_query(true).unwrap();
        packed.set_route(FilteredQueryRoute::PackedExact);
        packed.finish(&Ok::<_, Error>(()));
        let mut ann = metrics.filtered_query(true).unwrap();
        ann.set_route(FilteredQueryRoute::FixedAnn);
        ann.work().start_object_get();
        ann.finish(&Err::<(), _>(Error::Capacity("private context".into())));
        drop(metrics.filtered_query(true).unwrap());
        metrics
            .filtered_query(false)
            .unwrap()
            .finish(&Ok::<_, Error>(()));

        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        let samples: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("s3search_filtered_query_"))
            .collect();
        assert_eq!(samples.len(), 132);
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="capacity",route="fixed_ann"} 1"#
        ));
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="cancelled",route="unselected"} 1"#
        ));
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="ok",route="unselected"} 0"#
        ));
        assert!(samples.contains(
            &r#"s3search_filtered_query_planner_decisions_total{decision="packed_exact",reason="packed_zero_pages"} 0"#
        ));
        assert!(
            samples
                .contains(&r#"s3search_filtered_query_probe_groups_count{route="packed_exact"} 1"#)
        );
        assert!(samples.contains(&r#"s3search_filtered_query_pages_count{route="fixed_ann"} 0"#));
        assert!(!text.contains("private context"));
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 4);
        assert_eq!(reports[1].actual.object_gets, 1);
        assert_eq!(reports[1].actual.object_bytes, 0);
        assert!(reports[0].decision.is_none());
        assert!(reports[0].reason.is_none());
    }

    #[tokio::test]
    async fn records_planner_decisions_counter_and_report_with_zero_pii() {
        use crate::{
            model::{FORMAT_VERSION, IndexId, IndexSchema, Metric, Snapshot},
            query::{CentroidQuery, Filter},
            storage::ObjectStoreBlob,
        };
        use object_store::memory::InMemory;

        let metrics = Arc::new(Metrics::default());
        let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = reports.clone();
        metrics.set_filtered_query_observer(Some(Arc::new(move |report| {
            observed.lock().unwrap().push(report);
        })));

        let blobs = ObjectStoreBlob::new(Arc::new(InMemory::new()));
        let cache = crate::query::snapshot::SnapshotCache::new(1024 * 1024, metrics.clone());
        let id = IndexId {
            tenant: "secret-tenant-name".into(),
            index: "secret-index-name".into(),
        };
        let snapshot = Snapshot {
            wal_floor: 0,
            schema: IndexSchema {
                version: FORMAT_VERSION,
                dimension: 4,
                metric: Metric::Euclidean,
            },
            manifest: None,
            wal: Vec::new(),
            cursor: 0,
            slot_cut: None,
        };
        let filter = Filter::Eq {
            field: "secret-field".into(),
            value: serde_json::Value::String("secret-filter-value".into()),
        };
        let query_vec = [0.0_f32; 4];

        let fallback_plan = crate::query::snapshot::plan_filtered_query(
            &blobs,
            &id,
            &snapshot,
            &cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes: 4,
                filter: Some(&filter),
            },
            None,
        )
        .await
        .unwrap();
        let mut obs_fallback = metrics.filtered_query(true).unwrap();
        obs_fallback.set_estimates(&fallback_plan);
        obs_fallback.set_route(FilteredQueryRoute::FixedAnn);
        obs_fallback.finish(&Ok::<_, Error>(()));

        let unfiltered_plan = crate::query::snapshot::plan_filtered_query(
            &blobs,
            &id,
            &snapshot,
            &cache,
            CentroidQuery {
                vector: &query_vec,
                top_k: 5,
                probes: 4,
                filter: None,
            },
            None,
        )
        .await
        .unwrap();
        let mut obs_unfiltered = metrics.filtered_query(false).unwrap();
        obs_unfiltered.set_estimates(&unfiltered_plan);
        obs_unfiltered.set_route(FilteredQueryRoute::FixedAnn);
        obs_unfiltered.finish(&Ok::<_, Error>(()));

        let text = String::from_utf8(metrics.encode_for_test().unwrap()).unwrap();
        assert!(text.contains(
            r#"s3search_filtered_query_planner_decisions_total{decision="fallback_safe",reason="missing_stats_fallback"} 1"#
        ));
        assert!(text.contains(
            r#"s3search_filtered_query_planner_decisions_total{decision="unfiltered_ann",reason="unfiltered"} 1"#
        ));
        // Plans with no shadow cost estimate must not synthesize false route agreement.
        assert!(text.contains(
            r#"s3search_query_route_shadow_total{actual="fallback_safe",proposed="fallback_safe"} 0"#
        ));
        assert!(text.contains(
            r#"s3search_query_route_shadow_total{actual="unfiltered_ann",proposed="unfiltered_ann"} 0"#
        ));
        assert!(!text.contains("secret-tenant-name"));
        assert!(!text.contains("secret-index-name"));
        assert!(!text.contains("secret-field"));
        assert!(!text.contains("secret-filter-value"));

        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 2);
        assert_eq!(reports[0].decision, Some(QueryRouteDecision::FallbackSafe));
        assert_eq!(
            reports[0].reason,
            Some(QueryRouteChoiceReason::MissingStatsFallback)
        );
        assert_eq!(reports[1].decision, Some(QueryRouteDecision::UnfilteredAnn));
        assert_eq!(reports[1].reason, Some(QueryRouteChoiceReason::Unfiltered));
    }
}
