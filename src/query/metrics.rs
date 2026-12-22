//! Concrete Root Metrics observer for protected snapshot execution.
use crate::metrics::Metrics;
use s3v_query::snapshot::SnapshotObserver;
use std::sync::Arc;

pub(super) struct QueryMetrics(pub(super) Arc<Metrics>);

impl SnapshotObserver for QueryMetrics {
    fn observe_checkpoint_load(&self, kind: &'static str) {
        self.0.observe_checkpoint_load(kind);
    }

    fn observe_centroid_page_lookup(&self, cache_hit: bool) {
        self.0.observe_centroid_page_lookup(cache_hit);
    }

    fn observe_centroid_page_read(&self, encoded_bytes: usize) {
        self.0.observe_centroid_page_read(encoded_bytes);
    }

    fn observe_decoded_centroid_page(&self, outcome: &'static str) {
        self.0.observe_decoded_centroid_page(outcome);
    }

    fn set_decoded_centroid_page_gauge(&self, kind: &'static str, value: usize) {
        self.0.set_decoded_centroid_page_gauge(kind, value);
    }

    fn adjust_decoded_centroid_page_reserved(&self, delta: i64) {
        self.0.adjust_decoded_centroid_page_reserved(delta);
    }

    fn observe_centroid_page_scratch(&self, outcome: &'static str) {
        self.0.observe_centroid_page_scratch(outcome);
    }

    fn set_centroid_page_scratch_gauge(&self, kind: &'static str, value: usize) {
        self.0.set_centroid_page_scratch_gauge(kind, value);
    }

    fn adjust_centroid_page_scratch_reserved(&self, delta: i64) {
        self.0.adjust_centroid_page_scratch_reserved(delta);
    }

    fn observe_compact_page_read(&self, kind: &'static str) {
        self.0.observe_compact_page_read(kind);
    }

    fn observe_filtered_page_lookup(&self, cache_hit: bool) {
        self.0.observe_filtered_page_lookup(cache_hit);
    }

    fn observe_posting_filter_lookup(&self, source: &'static str, outcome: &'static str) {
        self.0.observe_posting_filter_lookup(source, outcome);
    }

    fn set_decoded_wal_batch_gauge(&self, kind: &'static str, value: usize) {
        self.0.set_decoded_wal_batch_gauge(kind, value);
    }

    fn adjust_decoded_wal_batch_reserved(&self, delta: i64) {
        self.0.adjust_decoded_wal_batch_reserved(delta);
    }

    fn observe_decoded_wal_batch(&self, outcome: &'static str) {
        self.0.observe_decoded_wal_batch(outcome);
    }

    fn set_compact_workspace_gauge(&self, kind: &'static str, value: usize) {
        self.0.set_compact_workspace_gauge(kind, value);
    }

    fn adjust_compact_workspace_reserved(&self, delta: i64) {
        self.0.adjust_compact_workspace_reserved(delta);
    }

    fn observe_compact_workspace(&self, outcome: &'static str) {
        self.0.observe_compact_workspace(outcome);
    }

    fn observe_centroid_query_route(&self, route: &'static str) {
        self.0.observe_centroid_query_route(route);
    }

    fn observe_cpu_permit_event(&self, stage: &'static str, outcome: &'static str) {
        self.0.observe_cpu_permit_event(stage, outcome);
    }

    fn observe_cpu_scoring_permit_event(&self, path: &'static str, outcome: &'static str) {
        self.0.observe_cpu_scoring_permit_event(path, outcome);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_metrics_exports_posting_scoring_cpu_permit_stage_not_other() {
        let metrics = Arc::new(Metrics::default());
        let observer = QueryMetrics(Arc::clone(&metrics));
        observer.observe_cpu_permit_event("posting_scoring", "immediate");
        observer.observe_cpu_permit_event("posting_scoring", "timeout");
        let rendered = metrics.render_prometheus_text().expect("render metrics");
        assert!(
            rendered.contains(
                "s3search_cpu_permit_events_total{outcome=\"immediate\",stage=\"posting_scoring\"} 1"
            ) || rendered.contains(
                "s3search_cpu_permit_events_total{stage=\"posting_scoring\",outcome=\"immediate\"} 1"
            ),
            "expected posting_scoring immediate counter in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "s3search_cpu_permit_events_total{outcome=\"timeout\",stage=\"posting_scoring\"} 1"
            ) || rendered.contains(
                "s3search_cpu_permit_events_total{stage=\"posting_scoring\",outcome=\"timeout\"} 1"
            ),
            "expected posting_scoring timeout counter in:\n{rendered}"
        );
        for line in rendered.lines() {
            if line.starts_with("s3search_cpu_permit_events_total{")
                && line.contains("stage=\"other\"")
            {
                assert!(
                    line.ends_with(" 0"),
                    "posting_scoring must not increment stage=\"other\": {line}"
                );
            }
        }
    }

    #[test]
    fn query_metrics_exports_scoring_wait_breakdown_reconciled_with_aggregate() {
        let metrics = Arc::new(Metrics::default());
        let observer = QueryMetrics(Arc::clone(&metrics));
        observer.observe_cpu_permit_event("posting_scoring", "waited");
        observer.observe_cpu_scoring_permit_event("posting_scoring", "waited");
        observer.observe_cpu_permit_event("posting_scoring", "cancelled");
        observer.observe_cpu_scoring_permit_event("bundle_scoring", "cancelled");
        observer.observe_cpu_scoring_permit_event("unexpected_path", "weird_outcome");
        let rendered = metrics.render_prometheus_text().expect("render metrics");
        assert!(
            rendered.contains(
                "s3search_cpu_scoring_permit_events_total{outcome=\"waited\",path=\"posting_scoring\"} 1"
            ),
            "missing posting_scoring breakdown:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "s3search_cpu_scoring_permit_events_total{outcome=\"cancelled\",path=\"bundle_scoring\"} 1"
            ),
            "missing bundle_scoring cancelled breakdown:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "s3search_cpu_scoring_permit_events_total{outcome=\"other\",path=\"other\"} 1"
            ),
            "unknown labels must collapse to other:\n{rendered}"
        );
        assert!(!rendered.contains("unexpected_path"));
        assert!(!rendered.contains("weird_outcome"));
    }
}
