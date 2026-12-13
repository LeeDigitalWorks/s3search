use crate::{Error, Result};
use prometheus::{
    Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, Opts, Registry,
};
use s3v_query::snapshot::{
    FilteredQueryPlan, QueryRouteActual, QueryRouteEstimate, QueryRouteWork,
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
}

#[doc(hidden)]
pub type FilteredQueryObserver = Arc<dyn Fn(FilteredQueryReport) + Send + Sync>;

pub(super) struct FilteredQueryMetrics {
    results: [[IntCounter; FilteredQueryOutcome::LABELS.len()]; FilteredQueryRoute::LABELS.len()],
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

    pub(super) fn start(&self, filtered: bool) -> Option<FilteredQueryObservation<'_>> {
        let observer = self
            .observer
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        (filtered || observer.is_some()).then(|| FilteredQueryObservation {
            metrics: self,
            filtered,
            route: FilteredQueryRoute::Unselected,
            work: QueryRouteWork::default(),
            observer,
            packed_estimate: None,
            ann_estimate: None,
            finished: false,
        })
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
    filtered: bool,
    route: FilteredQueryRoute,
    work: QueryRouteWork,
    observer: Option<FilteredQueryObserver>,
    packed_estimate: Option<QueryRouteEstimate>,
    ann_estimate: Option<QueryRouteEstimate>,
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
        if self.observer.is_some() {
            self.packed_estimate = plan.packed;
            self.ann_estimate = plan.ann;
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
        assert_eq!(samples.len(), 108);
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="capacity",route="fixed_ann"} 1"#
        ));
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="cancelled",route="unselected"} 1"#
        ));
        assert!(samples.contains(
            &r#"s3search_filtered_query_routes_total{outcome="ok",route="unselected"} 0"#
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
    }
}
