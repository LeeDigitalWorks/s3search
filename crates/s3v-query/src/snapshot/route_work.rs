use super::ObjectRef;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Per-query work observed by the protected reader and its storage adapter.
#[derive(Default)]
pub struct QueryRouteWork {
    probe_groups: AtomicU64,
    pages: AtomicU64,
    page_bytes: AtomicU64,
    object_gets: AtomicU64,
    object_bytes: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct QueryRouteActual {
    pub probe_groups: u64,
    pub pages: u64,
    pub page_bytes: u64,
    pub object_gets: u64,
    pub object_bytes: u64,
}

impl QueryRouteWork {
    pub(super) fn complete_group(&self) {
        self.probe_groups.fetch_add(1, Relaxed);
    }

    pub(super) fn read_page(&self, bytes: u64) {
        self.pages.fetch_add(1, Relaxed);
        self.page_bytes.fetch_add(bytes, Relaxed);
    }

    pub fn start_object_get(&self) {
        self.object_gets.fetch_add(1, Relaxed);
    }

    pub fn complete_object_get(&self, reference: &ObjectRef) {
        self.object_bytes.fetch_add(reference.bytes, Relaxed);
    }

    pub fn complete_object_range_get(&self, bytes: u64) {
        self.object_bytes.fetch_add(bytes, Relaxed);
    }

    pub fn actual(&self) -> QueryRouteActual {
        QueryRouteActual {
            probe_groups: self.probe_groups.load(Relaxed),
            pages: self.pages.load(Relaxed),
            page_bytes: self.page_bytes.load(Relaxed),
            object_gets: self.object_gets.load(Relaxed),
            object_bytes: self.object_bytes.load(Relaxed),
        }
    }
}
