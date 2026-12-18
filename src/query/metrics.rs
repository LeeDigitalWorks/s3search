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
}
