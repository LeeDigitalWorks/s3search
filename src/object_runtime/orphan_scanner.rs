use crate::{Result, maintenance::OrphanScanner as InnerOrphanScanner, storage::ObjectStoreBlob};
use std::{sync::Arc, time::Duration};

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrphanScanReport {
    pub scanned: usize,
    pub candidates: usize,
    pub deleted: usize,
    pub skipped_young: usize,
    pub skipped_protected: usize,
    pub truncated: bool,
}

#[doc(hidden)]
pub struct OrphanScanner {
    inner: InnerOrphanScanner,
}

impl OrphanScanner {
    pub fn new(
        blobs: Arc<ObjectStoreBlob>,
        metadata: Arc<dyn crate::metadata::Metadata>,
        namespace: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self {
            inner: InnerOrphanScanner::new(blobs, metadata, namespace)?,
        })
    }

    pub fn with_max_listed_per_prefix(mut self, max: usize) -> Self {
        self.inner = self.inner.with_max_listed_per_prefix(max);
        self
    }

    pub fn with_max_deletes_per_scan(mut self, max: usize) -> Self {
        self.inner = self.inner.with_max_deletes_per_scan(max);
        self
    }

    pub fn with_scan_timeout(mut self, timeout: Duration) -> Self {
        self.inner = self.inner.with_scan_timeout(timeout);
        self
    }

    pub async fn scan_index(
        &self,
        id: &crate::model::IndexId,
        now_ms: u64,
    ) -> Result<OrphanScanReport> {
        let report = self.inner.scan_index(id, now_ms).await?;
        Ok(OrphanScanReport {
            scanned: report.scanned,
            candidates: report.candidates,
            deleted: report.deleted,
            skipped_young: report.skipped_young,
            skipped_protected: report.skipped_protected,
            truncated: report.truncated,
        })
    }
}
