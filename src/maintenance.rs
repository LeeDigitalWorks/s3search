//! Bounded, fair continuation through the object catalog.
//!
//! These cursors schedule visits only. They neither assert a complete catalog
//! snapshot nor authorize publication or deletion. Index/work generation and
//! object identity remain fenced by the ordinary Engine and Root transitions.
use crate::{
    Error,
    catalog::{Catalog, CatalogError, CatalogResult, ListRequest, Page},
    engine::{CheckpointCadence, Engine, Principal},
    model::IndexId,
};
use std::{future::Future, time::Duration};
use tokio::{sync::watch, time::Instant};

const CATALOG_PAGE: usize = 100;

#[derive(Clone, Copy, Debug)]
struct MaintenanceBudget {
    items: usize,
    catalog_pages: usize,
    item_timeout: Duration,
    pass_timeout: Duration,
}
impl Default for MaintenanceBudget {
    fn default() -> Self {
        Self {
            items: 8,
            catalog_pages: 24,
            item_timeout: Duration::from_secs(30),
            pass_timeout: Duration::from_secs(90),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MaintenanceKind {
    Indexing,
    Cleanup,
    Retirement,
}
impl MaintenanceKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Indexing => "indexing",
            Self::Cleanup => "cleanup",
            Self::Retirement => "retirement",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MaintenanceOutcome {
    EndOfCatalog,
    StorageBackoff,
    WorkLimit,
    TimeLimit,
    Stopped,
    CatalogError,
}
impl MaintenanceOutcome {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::StorageBackoff => "storage_backoff",
            Self::EndOfCatalog => "end_of_catalog",
            Self::WorkLimit => "work_limit",
            Self::TimeLimit => "time_limit",
            Self::Stopped => "stopped",
            Self::CatalogError => "catalog_error",
        }
    }
}

#[derive(Default, Debug)]
pub(crate) struct MaintenanceReport {
    pub(crate) list_pages: usize,
    pub(crate) visited: usize,
    pub(crate) attempted: usize,
    pub(crate) succeeded: usize,
    pub(crate) empty_buckets: usize,
    pub(crate) failed: usize,
    pub(crate) timed_out: usize,
    pub(crate) elapsed: Duration,
}

#[derive(Default, Debug, serde::Deserialize, serde::Serialize)]
struct ActiveCursor {
    bucket: Option<String>,
    index: Option<String>,
    bucket_done: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    retry_index: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    next_shard: Option<usize>,
}

#[derive(Default)]
pub(crate) struct MaintenanceScheduler {
    budget: MaintenanceBudget,
    active: ActiveCursor,
    pub(crate) retry_index_on_storage_pressure: bool,
    pub(crate) revisit_after_checkpoint: bool,
    #[cfg(test)]
    pub(crate) collect_revisit: bool,
    #[cfg(test)]
    pub(crate) revisit_hint: Option<(String, String, IndexId)>,
    #[cfg(test)]
    pub(crate) observed_backlog_index: Option<IndexId>,
    #[cfg(test)]
    pub(crate) transient_revisit_hint: Option<(String, String, IndexId)>,
    retired: Option<IndexId>,
    pub(crate) orphan_scanner: Option<std::sync::Arc<OrphanScanner>>,
}

#[derive(Clone, Copy)]
pub(crate) enum ActiveWork<'a> {
    Index {
        writer_owner: &'a str,
        cadence: CheckpointCadence,
    },
    Delete,
}

struct MaintenanceContext<'a> {
    engine: &'a Engine,
    catalog: &'a dyn Catalog,
    principal: &'a Principal,
}

impl MaintenanceScheduler {
    /// Bound each directory tenant turn while allowing normal
    /// checkpoint builds to use the full item deadline.
    pub(crate) fn limit_directory_slice(&mut self, items: usize) {
        self.budget.items = items;
        self.budget.pass_timeout = Duration::from_secs(35);
    }

    pub(crate) fn hint(&self) -> crate::Result<Vec<u8>> {
        Ok(serde_json::to_vec(&(1u32, &self.active, &self.retired))?)
    }

    pub(crate) fn from_hint(tenant: &str, bytes: &[u8]) -> crate::Result<Self> {
        let (version, active, retired): (u32, ActiveCursor, Option<IndexId>) =
            serde_json::from_slice(bytes)?;
        if version != 1
            || (active.retry_index
                && (active.bucket.is_none() || active.index.is_none() || active.bucket_done))
            || active.next_shard.is_some_and(|s| {
                s >= s3v_format::sharding::MAX_LOGICAL_SHARDS
                    || active.bucket.is_none()
                    || active.index.is_none()
                    || active.bucket_done
            })
            || retired
                .as_ref()
                .is_some_and(|id| id.tenant != tenant || crate::query::validate_id(id).is_err())
            || active
                .bucket
                .as_deref()
                .is_some_and(|b| s3v_catalog::validate_bucket_name(b).is_err())
            || active
                .index
                .as_deref()
                .is_some_and(|i| s3v_catalog::validate_index_name(i).is_err())
        {
            return Err(crate::Error::Corrupt("invalid maintenance cursor".into()));
        }
        Ok(Self {
            active,
            retired,
            ..Self::default()
        })
    }

    fn effective_active_budget(&self, engine: &Engine, work: ActiveWork<'_>) -> MaintenanceBudget {
        let mut budget = self.budget;
        if matches!(work, ActiveWork::Index { .. })
            && budget.item_timeout >= Duration::from_secs(30)
        {
            budget.item_timeout = budget
                .item_timeout
                .max(engine.indexing_item_timeout() + Duration::from_secs(10));
            budget.pass_timeout = budget
                .pass_timeout
                .max(budget.item_timeout + Duration::from_secs(15));
        }
        budget
    }

    fn control_with_budget(
        &self,
        budget: MaintenanceBudget,
        started: Instant,
        deadline: Instant,
        report: &MaintenanceReport,
        stopped: &watch::Receiver<bool>,
    ) -> Option<MaintenanceOutcome> {
        if *stopped.borrow() {
            return Some(MaintenanceOutcome::Stopped);
        }
        if started.elapsed() >= budget.pass_timeout || Instant::now() >= deadline {
            return Some(MaintenanceOutcome::TimeLimit);
        }
        if report.visited >= budget.items || report.list_pages >= budget.catalog_pages {
            return Some(MaintenanceOutcome::WorkLimit);
        }
        None
    }

    fn control(
        &self,
        started: Instant,
        deadline: Instant,
        report: &MaintenanceReport,
        stopped: &watch::Receiver<bool>,
    ) -> Option<MaintenanceOutcome> {
        self.control_with_budget(self.budget, started, deadline, report, stopped)
    }

    fn item_deadline_with_budget(budget: MaintenanceBudget, deadline: Instant) -> Instant {
        deadline.min(Instant::now() + budget.item_timeout)
    }

    async fn bounded_with_budget<T>(
        budget: MaintenanceBudget,
        deadline: Instant,
        operation: impl Future<Output = T>,
    ) -> Option<T> {
        tokio::time::timeout_at(Self::item_deadline_with_budget(budget, deadline), operation)
            .await
            .ok()
    }

    async fn bounded<T>(&self, deadline: Instant, operation: impl Future<Output = T>) -> Option<T> {
        Self::bounded_with_budget(self.budget, deadline, operation).await
    }

    async fn catalog_page_with_budget<T>(
        budget: MaintenanceBudget,
        deadline: Instant,
        report: &mut MaintenanceReport,
        operation: impl Future<Output = CatalogResult<Page<T>>>,
    ) -> CatalogResult<Page<T>> {
        report.list_pages += 1;
        match crate::read_trace::time(
            "catalog_page",
            Self::bounded_with_budget(budget, deadline, operation),
        )
        .await
        {
            Some(result) => result,
            None => Err(CatalogError::Dependency(Box::new(Error::Dependency(
                "maintenance catalog read deadline exceeded".into(),
            )))),
        }
    }

    async fn catalog_page<T>(
        &self,
        deadline: Instant,
        report: &mut MaintenanceReport,
        operation: impl Future<Output = CatalogResult<Page<T>>>,
    ) -> CatalogResult<Page<T>> {
        Self::catalog_page_with_budget(self.budget, deadline, report, operation).await
    }

    /// Visit at most one bounded work slice. A result carries scheduler progress,
    /// not a claim that every visited index has reached a published checkpoint.
    pub(crate) async fn maintain_active(
        &mut self,
        engine: &Engine,
        catalog: &dyn Catalog,
        principal: &Principal,
        work: ActiveWork<'_>,
        stopped: &watch::Receiver<bool>,
    ) -> CatalogResult<()> {
        let kind = match work {
            ActiveWork::Index { .. } => MaintenanceKind::Indexing,
            ActiveWork::Delete => MaintenanceKind::Cleanup,
        };
        let budget = self.effective_active_budget(engine, work);
        let started = Instant::now();
        let deadline = started + budget.pass_timeout;
        let mut report = MaintenanceReport::default();
        let result = self
            .visit_active_with_budget(
                MaintenanceContext {
                    engine,
                    catalog,
                    principal,
                },
                work,
                budget,
                stopped,
                deadline,
                started,
                &mut report,
            )
            .await;
        let outcome = match &result {
            Ok(outcome) => *outcome,
            Err(_) => MaintenanceOutcome::CatalogError,
        };
        report.elapsed = started.elapsed();
        crate::read_trace::event(outcome.label());
        engine.observe_maintenance_pass(kind, outcome, &report);
        result.map(|_| ())
    }

    #[cfg(test)]
    async fn visit_active(
        &mut self,
        context: MaintenanceContext<'_>,
        work: ActiveWork<'_>,
        stopped: &watch::Receiver<bool>,
        deadline: Instant,
        started: Instant,
        report: &mut MaintenanceReport,
    ) -> CatalogResult<MaintenanceOutcome> {
        self.visit_active_with_budget(
            context,
            work,
            self.budget,
            stopped,
            deadline,
            started,
            report,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn visit_active_with_budget(
        &mut self,
        context: MaintenanceContext<'_>,
        work: ActiveWork<'_>,
        budget: MaintenanceBudget,
        stopped: &watch::Receiver<bool>,
        deadline: Instant,
        started: Instant,
        report: &mut MaintenanceReport,
    ) -> CatalogResult<MaintenanceOutcome> {
        let kind = match work {
            ActiveWork::Index { .. } => MaintenanceKind::Indexing,
            ActiveWork::Delete => MaintenanceKind::Cleanup,
        };
        let mut revisit_available = self.revisit_after_checkpoint;
        let mut bucket_page = None;
        loop {
            if let Some(outcome) =
                self.control_with_budget(budget, started, deadline, report, stopped)
            {
                return Ok(outcome);
            }
            let buckets = Self::catalog_page_with_budget(
                budget,
                deadline,
                report,
                context.catalog.list_buckets(
                    context.principal.tenant(),
                    ListRequest {
                        prefix: "",
                        max_results: CATALOG_PAGE,
                        next_token: bucket_page.as_deref(),
                    },
                ),
            )
            .await?;
            for bucket in buckets.items {
                if let Some(outcome) =
                    self.control_with_budget(budget, started, deadline, report, stopped)
                {
                    return Ok(outcome);
                }
                let previous = self.active.bucket.as_deref();
                if previous.is_some_and(|previous| bucket.name.as_str() < previous)
                    || (previous == Some(bucket.name.as_str()) && self.active.bucket_done)
                {
                    continue;
                }
                if previous != Some(bucket.name.as_str()) {
                    self.active = ActiveCursor {
                        bucket: Some(bucket.name.clone()),
                        ..ActiveCursor::default()
                    };
                }
                let mut index_page = None;
                loop {
                    if let Some(outcome) =
                        self.control_with_budget(budget, started, deadline, report, stopped)
                    {
                        return Ok(outcome);
                    }
                    let indexes = Self::catalog_page_with_budget(
                        budget,
                        deadline,
                        report,
                        context.catalog.list_indexes(
                            context.principal.tenant(),
                            &bucket.name,
                            ListRequest {
                                prefix: "",
                                max_results: CATALOG_PAGE,
                                next_token: index_page.as_deref(),
                            },
                        ),
                    )
                    .await?;

                    if indexes.items.is_empty() && indexes.next_token.is_none() {
                        if let Some(outcome) =
                            self.control_with_budget(budget, started, deadline, report, stopped)
                        {
                            return Ok(outcome);
                        }
                        report.visited += 1;
                        report.empty_buckets += 1;
                    }
                    for index in indexes.items {
                        let resuming_pressure = self.retry_index_on_storage_pressure
                            && matches!(work, ActiveWork::Index { .. })
                            && self.active.retry_index
                            && self.active.index.as_ref() == Some(&index.name);
                        let continuing_shards = self.active.index.as_ref() == Some(&index.name)
                            && self.active.next_shard.is_some();
                        if !resuming_pressure
                            && !continuing_shards
                            && self
                                .active
                                .index
                                .as_ref()
                                .is_some_and(|previous| &index.name <= previous)
                        {
                            continue;
                        }
                        let start_shard = if resuming_pressure || continuing_shards {
                            self.active.next_shard.unwrap_or(0)
                        } else {
                            0
                        };
                        let shards = index.effective_shards();
                        if start_shard >= shards.len() {
                            self.active.retry_index = false;
                            self.active.index = Some(index.name.clone());
                            self.active.next_shard = None;
                            continue;
                        }
                        let orphan_scanner = self.orphan_scanner.clone();
                        for (offset, shard_id) in shards[start_shard..].iter().enumerate() {
                            let shard_pos = start_shard + offset;
                            if let Some(outcome) =
                                self.control_with_budget(budget, started, deadline, report, stopped)
                            {
                                return Ok(outcome);
                            }
                            let shard_resuming = resuming_pressure && shard_pos == start_shard;
                            self.active.retry_index = false;
                            self.active.index = Some(index.name.clone());
                            self.active.next_shard = if shards.len() > 1 {
                                Some(shard_pos)
                            } else {
                                None
                            };
                            let mut revisiting = false;
                            let item_deadline = Self::item_deadline_with_budget(budget, deadline);
                            loop {
                                report.visited += 1;
                                report.attempted += 1;
                                let orphan_scanner = orphan_scanner.clone();
                                let operation = async {
                                    match work {
                                        ActiveWork::Index {
                                            writer_owner,
                                            cadence,
                                        } => context
                                            .engine
                                            .open_worker_cycle_observed(
                                                context.principal,
                                                shard_id,
                                                writer_owner,
                                                Some(cadence),
                                            )
                                            .await
                                            .map(|(_, behind)| behind),
                                        ActiveWork::Delete => {
                                            let drained = context
                                                .engine
                                                .drain_pending_batch(
                                                    context.principal,
                                                    shard_id,
                                                    false,
                                                    Some(stopped),
                                                )
                                                .await?;
                                            // Only scan for orphans once retirement tickets are clear
                                            // and enough item deadline remains so ticket drains are never
                                            // delayed or timed out by orphan prefix scans.
                                            if drained == 0
                                                && !*stopped.borrow()
                                                && item_deadline
                                                    .saturating_duration_since(Instant::now())
                                                    >= Duration::from_secs(6)
                                                && let Some(scanner) = &orphan_scanner
                                                && let Some(now_ms) = orphan_scan_clock_ms(shard_id)
                                            {
                                                match scanner
                                                    .scan_index_with_stop(
                                                        shard_id,
                                                        now_ms,
                                                        Some(stopped),
                                                    )
                                                    .await
                                                {
                                                    Ok(scan) => {
                                                        if scan.deleted > 0 || scan.truncated {
                                                            eprintln!(
                                                                "orphan cleanup {} ({}): scanned={} candidates={} deleted={} skipped_young={} skipped_protected={} truncated={}",
                                                                shard_id.tenant,
                                                                shard_id.index,
                                                                scan.scanned,
                                                                scan.candidates,
                                                                scan.deleted,
                                                                scan.skipped_young,
                                                                scan.skipped_protected,
                                                                scan.truncated
                                                            );
                                                        }
                                                    }
                                                    Err(
                                                        Error::RecoveryProtected
                                                        | Error::GenerationConflict
                                                        | Error::Dependency(_),
                                                    ) => {}
                                                    Err(error) => {
                                                        eprintln!(
                                                            "orphan cleanup scan {}: {error}",
                                                            shard_id.index
                                                        );
                                                    }
                                                }
                                            }
                                            Ok(false)
                                        }
                                    }
                                };
                                let Some(result) = crate::read_trace::time(
                                    "active_item",
                                    // The item can contain a complete checkpoint build. Keep it
                                    // outside the scheduler and timeout future state machines.
                                    Self::bounded_with_budget(
                                        budget,
                                        deadline,
                                        Box::pin(operation),
                                    ),
                                )
                                .await
                                else {
                                    report.timed_out += 1;
                                    crate::read_trace::event("active_item_timeout");
                                    break;
                                };
                                match result {
                                    Ok(behind) => {
                                        report.succeeded += 1;
                                        context.engine.observe_maintenance_item_success(kind);
                                        #[cfg(test)]
                                        if behind
                                            && self.collect_revisit
                                            && self.revisit_hint.is_none()
                                        {
                                            self.revisit_hint = Some((
                                                bucket.name.clone(),
                                                index.name.clone(),
                                                shard_id.clone(),
                                            ));
                                        }
                                        if behind
                                            && revisit_available
                                            && !shard_resuming
                                            && self
                                                .control_with_budget(
                                                    budget, started, deadline, report, stopped,
                                                )
                                                .is_none()
                                        {
                                            revisit_available = false;
                                            revisiting = true;
                                            crate::read_trace::event("targeted_checkpoint_revisit");
                                            continue;
                                        }
                                    }
                                    Err(error) => {
                                        report.failed += 1;
                                        crate::observability::emit_operational_log(
                                            "warn",
                                            "object_maintenance_cycle_error",
                                            error.to_string(),
                                            serde_json::json!({}),
                                        );
                                        #[cfg(test)]
                                        if self.observed_backlog_index.as_ref() == Some(shard_id)
                                            && matches!(work, ActiveWork::Index { .. })
                                            && matches!(&error, Error::Capacity(reason)
                                                if reason == "storage pending operation limit"
                                                    || reason == s3v_commit::SLOT_CONTROL_CONTENTION
                                                    || reason == s3v_commit::COMPACTION_OWNER_DEADLINE)
                                        {
                                            self.transient_revisit_hint = Some((
                                                bucket.name.clone(),
                                                index.name.clone(),
                                                shard_id.clone(),
                                            ));
                                        }
                                        if self.retry_index_on_storage_pressure
                                            && matches!(work, ActiveWork::Index { .. })
                                            && !revisiting
                                            && !shard_resuming
                                            && matches!(&error, Error::Capacity(reason) if reason == "storage pending operation limit")
                                        {
                                            // Resume this catalog entry once on the next scheduled
                                            // visit. Repeated pressure must let later indexes advance.
                                            self.active.retry_index = true;
                                            self.active.next_shard = if shards.len() > 1 {
                                                Some(shard_pos)
                                            } else {
                                                None
                                            };
                                            return Ok(MaintenanceOutcome::StorageBackoff);
                                        }
                                    }
                                }
                                break;
                            }
                            self.active.next_shard = if shard_pos + 1 < shards.len() {
                                Some(shard_pos + 1)
                            } else {
                                None
                            };
                        }
                    }
                    match indexes.next_token {
                        Some(token) => index_page = Some(token),
                        None => {
                            self.active.index = None;
                            self.active.retry_index = false;
                            self.active.next_shard = None;
                            self.active.bucket_done = true;
                            break;
                        }
                    }
                }
            }
            match buckets.next_token {
                Some(token) => bucket_page = Some(token),
                None => {
                    self.active = ActiveCursor::default();
                    return Ok(MaintenanceOutcome::EndOfCatalog);
                }
            }
        }
    }

    /// Retirements use index-ID ordering rather than bucket/name ordering.
    /// Only a reported fully drained Root is offered to catalog completion.
    pub(crate) async fn maintain_retired(
        &mut self,
        engine: &Engine,
        catalog: &dyn Catalog,
        principal: &Principal,
        stopped: &watch::Receiver<bool>,
    ) -> CatalogResult<()> {
        let start = Instant::now();
        let deadline = start + self.budget.pass_timeout;
        let mut report = MaintenanceReport::default();
        let result = self
            .visit_retired(
                MaintenanceContext {
                    engine,
                    catalog,
                    principal,
                },
                stopped,
                deadline,
                start,
                &mut report,
            )
            .await;
        let outcome = match &result {
            Ok(outcome) => *outcome,
            Err(_) => MaintenanceOutcome::CatalogError,
        };
        report.elapsed = start.elapsed();
        engine.observe_maintenance_pass(MaintenanceKind::Retirement, outcome, &report);
        result.map(|_| ())
    }

    async fn visit_retired(
        &mut self,
        context: MaintenanceContext<'_>,
        stopped: &watch::Receiver<bool>,
        deadline: Instant,
        started: Instant,
        report: &mut MaintenanceReport,
    ) -> CatalogResult<MaintenanceOutcome> {
        let mut page_token = None;
        loop {
            if let Some(outcome) = self.control(started, deadline, report, stopped) {
                return Ok(outcome);
            }
            let page = self
                .catalog_page(
                    deadline,
                    report,
                    context.catalog.list_retired_indexes(
                        context.principal.tenant(),
                        ListRequest {
                            prefix: "",
                            max_results: CATALOG_PAGE,
                            next_token: page_token.as_deref(),
                        },
                    ),
                )
                .await?;
            for index in page.items {
                if self
                    .retired
                    .as_ref()
                    .is_some_and(|previous| index.id.index <= previous.index)
                {
                    continue;
                }
                if let Some(outcome) = self.control(started, deadline, report, stopped) {
                    return Ok(outcome);
                }
                report.visited += 1;
                self.retired = Some(index.id.clone());
                report.attempted += 1;
                let cleanup = match self
                    .bounded(
                        deadline,
                        context.engine.retired_worker_cycle_with_stop(
                            context.principal,
                            &index.id,
                            Some(stopped),
                        ),
                    )
                    .await
                {
                    Some(Ok(cleanup)) => {
                        report.succeeded += 1;
                        context
                            .engine
                            .observe_maintenance_item_success(MaintenanceKind::Retirement);
                        cleanup
                    }
                    Some(Err(error)) => {
                        report.failed += 1;
                        crate::observability::emit_operational_log(
                            "warn",
                            "object_retirement_cycle_error",
                            error.to_string(),
                            serde_json::json!({}),
                        );
                        continue;
                    }
                    None => {
                        report.timed_out += 1;
                        continue;
                    }
                };
                if !cleanup.completed {
                    continue;
                }
                // Finish this resource before advancing to an independent
                // one; completion rechecks the current drained lifecycle.
                report.attempted += 1;
                match self
                    .bounded(
                        deadline,
                        context
                            .catalog
                            .complete_index_retirement(context.principal.tenant(), &index.id),
                    )
                    .await
                {
                    Some(Ok(())) => {
                        report.succeeded += 1;
                        context
                            .engine
                            .observe_maintenance_item_success(MaintenanceKind::Retirement);
                    }
                    Some(Err(error)) => {
                        report.failed += 1;
                        crate::observability::emit_operational_log(
                            "warn",
                            "object_retirement_completion_error",
                            error.to_string(),
                            serde_json::json!({}),
                        );
                    }
                    None => report.timed_out += 1,
                }
            }
            match page.next_token {
                Some(token) => page_token = Some(token),
                None => {
                    self.retired = None;
                    return Ok(MaintenanceOutcome::EndOfCatalog);
                }
            }
        }
    }
}

fn orphan_scan_clock_ms(id: &IndexId) -> Option<u64> {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => match u64::try_from(duration.as_millis()) {
            Ok(ms) => Some(ms),
            Err(error) => {
                eprintln!(
                    "orphan cleanup {} ({}): clock overflow: {error}",
                    id.tenant, id.index
                );
                None
            }
        },
        Err(error) => {
            eprintln!(
                "orphan cleanup {} ({}): clock unavailable: {error}",
                id.tenant, id.index
            );
            None
        }
    }
}

/// Bounded scan-and-reclaim pass for abandoned pre-CAS / orphaned objects under an index.
pub(crate) struct OrphanScanner {
    blobs: std::sync::Arc<crate::storage::ObjectStoreBlob>,
    metadata: std::sync::Arc<dyn crate::metadata::Metadata>,
    namespace: String,
    max_listed_per_prefix: usize,
    max_deletes_per_scan: usize,
    scan_timeout: Duration,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OrphanScanReport {
    pub(crate) scanned: usize,
    pub(crate) candidates: usize,
    pub(crate) deleted: usize,
    pub(crate) skipped_young: usize,
    pub(crate) skipped_protected: usize,
    pub(crate) truncated: bool,
}

impl OrphanScanner {
    pub(crate) fn new(
        blobs: std::sync::Arc<crate::storage::ObjectStoreBlob>,
        metadata: std::sync::Arc<dyn crate::metadata::Metadata>,
        namespace: impl Into<String>,
    ) -> crate::Result<Self> {
        let namespace = namespace.into();
        s3v_format::layout::validate_coordination_namespace(&namespace)?;
        Ok(Self {
            blobs,
            metadata,
            namespace,
            max_listed_per_prefix: 10_000,
            max_deletes_per_scan: 256,
            scan_timeout: Duration::from_secs(30),
        })
    }

    pub(crate) fn with_max_listed_per_prefix(mut self, max: usize) -> Self {
        self.max_listed_per_prefix = max.max(1);
        self
    }

    pub(crate) fn with_max_deletes_per_scan(mut self, max: usize) -> Self {
        self.max_deletes_per_scan = max;
        self
    }

    pub(crate) fn with_scan_timeout(mut self, timeout: Duration) -> Self {
        self.scan_timeout = timeout;
        self
    }

    fn is_stopped(stopped: Option<&watch::Receiver<bool>>) -> bool {
        stopped.is_some_and(|stop| *stop.borrow())
    }

    pub(crate) async fn scan_index(
        &self,
        id: &IndexId,
        now_ms: u64,
    ) -> crate::Result<OrphanScanReport> {
        self.scan_index_with_stop(id, now_ms, None).await
    }

    pub(crate) async fn scan_index_with_stop(
        &self,
        id: &IndexId,
        now_ms: u64,
        stopped: Option<&watch::Receiver<bool>>,
    ) -> crate::Result<OrphanScanReport> {
        s3v_format::layout::validate_index_id(id)?;
        s3v_format::layout::validate_coordination_namespace(&self.namespace)?;
        tokio::time::timeout(
            self.scan_timeout,
            self.scan_index_inner(id, now_ms, stopped),
        )
        .await
        .map_err(|_| Error::Dependency("orphan scan deadline exceeded".into()))?
    }

    async fn scan_index_inner(
        &self,
        id: &IndexId,
        now_ms: u64,
        stopped: Option<&watch::Receiver<bool>>,
    ) -> crate::Result<OrphanScanReport> {
        use object_store::path::Path;
        use s3v_format::layout::{checksum, request_coordination_context};
        use s3v_proto::{CutMember, JobPhase, RequestDecision};
        use std::collections::{BTreeMap, HashSet};

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PrefixKind {
            Wal,
            Checkpoints,
            Requests,
            RequestMembers,
        }

        let wal_prefix = format!("v1/tenants/{}/indexes/{}/wal/", id.tenant, id.index);
        let cp_prefix = format!("v1/tenants/{}/indexes/{}/checkpoints/", id.tenant, id.index);
        let req_prefix = format!(
            "s3search-coordination/v1/{}/{}/requests/{}/",
            self.namespace, id.tenant, id.index
        );
        let member_prefix = format!(
            "s3search-coordination/v1/{}/{}/request-members/{}/",
            self.namespace, id.tenant, id.index
        );

        let prefixes = [
            (
                PrefixKind::Wal,
                format!("v1/tenants/{}/indexes/{}/wal", id.tenant, id.index),
                &wal_prefix,
            ),
            (
                PrefixKind::Checkpoints,
                format!("v1/tenants/{}/indexes/{}/checkpoints", id.tenant, id.index),
                &cp_prefix,
            ),
            (
                PrefixKind::Requests,
                format!(
                    "s3search-coordination/v1/{}/{}/requests/{}",
                    self.namespace, id.tenant, id.index
                ),
                &req_prefix,
            ),
            (
                PrefixKind::RequestMembers,
                format!(
                    "s3search-coordination/v1/{}/{}/request-members/{}",
                    self.namespace, id.tenant, id.index
                ),
                &member_prefix,
            ),
        ];

        let mut report = OrphanScanReport::default();
        let mut aged = Vec::new();
        for (kind, list_root, exact_prefix) in prefixes {
            if Self::is_stopped(stopped) {
                return Ok(report);
            }
            let Some(rows) = self
                .blobs
                .list_prefix_complete(&Path::from(list_root), self.max_listed_per_prefix)
                .await?
            else {
                // Any truncated prefix listing forbids all orphan deletions in this pass.
                return Ok(OrphanScanReport {
                    scanned: report.scanned,
                    truncated: true,
                    ..Default::default()
                });
            };
            for row in rows {
                let key = row.location.to_string();
                if !key.starts_with(exact_prefix) {
                    continue;
                }
                report.scanned += 1;
                let last_modified_ms: u64 = row
                    .last_modified
                    .timestamp_millis()
                    .try_into()
                    .map_err(|_| Error::Corrupt("invalid object timestamp".into()))?;
                if now_ms < last_modified_ms
                    || now_ms - last_modified_ms < crate::storage::ORPHAN_GRACE_MS
                {
                    report.skipped_young += 1;
                    continue;
                }
                aged.push((kind, key, last_modified_ms));
            }
        }

        report.candidates = aged.len();
        if aged.is_empty() {
            return Ok(report);
        }

        // Re-read authoritative recovery/slot/lifecycle authority before any deletion.
        self.metadata.ensure_deletion_allowed(id).await?;
        let closure = self.metadata.slot_closure(id).await?;
        let snapshot = self.metadata.snapshot(id).await?;
        let lifecycle = self.metadata.lifecycle_view(id).await?;
        if lifecycle.revision != closure.lifecycle.revision {
            return Err(Error::GenerationConflict);
        }

        let mut protected_keys = HashSet::new();
        let mut protected_cp_prefixes = HashSet::new();
        let mut protected_request_digests = HashSet::new();
        let mut protected_manifests: BTreeMap<(String, u64), crate::model::ManifestRef> =
            BTreeMap::new();

        fn extract_cp_prefix(cp_prefix: &str, key: &str) -> Option<String> {
            let rest = key.strip_prefix(cp_prefix)?;
            let uuid = rest.split('/').next()?;
            Some(format!("{cp_prefix}{uuid}/"))
        }
        fn protect_manifest(
            manifest: &crate::model::ManifestRef,
            cp_prefix: &str,
            protected_keys: &mut HashSet<String>,
            protected_cp_prefixes: &mut HashSet<String>,
            protected_manifests: &mut BTreeMap<(String, u64), crate::model::ManifestRef>,
        ) {
            protected_keys.insert(manifest.object.key.clone());
            if let Some(prefix) = extract_cp_prefix(cp_prefix, &manifest.object.key) {
                protected_cp_prefixes.insert(prefix);
            }
            protected_manifests
                .entry((manifest.object.key.clone(), manifest.indexed_through))
                .or_insert_with(|| manifest.clone());
        }
        fn insert_request_digests(digests: &mut HashSet<String>, request_id: &str) {
            digests.insert(checksum(request_id.as_bytes()));
            if let Some(members) = s3v_format::queued_group::decode(request_id) {
                for (member, _) in members {
                    digests.insert(checksum(member.as_bytes()));
                }
            } else if let Some(rest) = request_id.strip_prefix("g1_") {
                let parts: Vec<_> = rest.split('_').collect();
                if parts.len() == 4 {
                    digests.insert(checksum(parts[0].as_bytes()));
                    digests.insert(checksum(parts[2].as_bytes()));
                }
            }
        }
        fn protect_snapshot(
            snap: &crate::model::Snapshot,
            cp_prefix: &str,
            protected_keys: &mut HashSet<String>,
            protected_cp_prefixes: &mut HashSet<String>,
            protected_request_digests: &mut HashSet<String>,
            protected_manifests: &mut BTreeMap<(String, u64), crate::model::ManifestRef>,
        ) {
            if let Some(m) = &snap.manifest {
                protect_manifest(
                    m,
                    cp_prefix,
                    protected_keys,
                    protected_cp_prefixes,
                    protected_manifests,
                );
            }
            for wal in &snap.wal {
                protected_keys.insert(wal.object.key.clone());
                insert_request_digests(protected_request_digests, &wal.request_id);
            }
        }

        protect_snapshot(
            &snapshot,
            &cp_prefix,
            &mut protected_keys,
            &mut protected_cp_prefixes,
            &mut protected_request_digests,
            &mut protected_manifests,
        );
        protect_snapshot(
            &lifecycle.current,
            &cp_prefix,
            &mut protected_keys,
            &mut protected_cp_prefixes,
            &mut protected_request_digests,
            &mut protected_manifests,
        );
        for pin in &lifecycle.pins {
            protect_snapshot(
                &pin.snapshot,
                &cp_prefix,
                &mut protected_keys,
                &mut protected_cp_prefixes,
                &mut protected_request_digests,
                &mut protected_manifests,
            );
        }
        let mut has_active_job = false;
        for job in &lifecycle.jobs {
            if matches!(job.record.phase, JobPhase::Queued | JobPhase::Running) {
                has_active_job = true;
            }
            if let Some(m) = &job.record.base.manifest {
                protect_manifest(
                    m,
                    &cp_prefix,
                    &mut protected_keys,
                    &mut protected_cp_prefixes,
                    &mut protected_manifests,
                );
            }
            if let Some(m) = &job.record.completed {
                protect_manifest(
                    m,
                    &cp_prefix,
                    &mut protected_keys,
                    &mut protected_cp_prefixes,
                    &mut protected_manifests,
                );
            }
            if let Some(snap) = &job.snapshot {
                protect_snapshot(
                    snap,
                    &cp_prefix,
                    &mut protected_keys,
                    &mut protected_cp_prefixes,
                    &mut protected_request_digests,
                    &mut protected_manifests,
                );
            }
        }
        for m in &lifecycle.retained_manifests {
            protect_manifest(
                m,
                &cp_prefix,
                &mut protected_keys,
                &mut protected_cp_prefixes,
                &mut protected_manifests,
            );
        }
        for ticket in &lifecycle.pending_tickets {
            for obj in &ticket.objects {
                protected_keys.insert(obj.key.clone());
                if let Some(prefix) = extract_cp_prefix(&cp_prefix, &obj.key) {
                    protected_cp_prefixes.insert(prefix);
                }
            }
        }
        fn protect_cut_member(
            member: &CutMember,
            protected_keys: &mut HashSet<String>,
            protected_request_digests: &mut HashSet<String>,
        ) {
            match member {
                CutMember::Fence { object, .. } => {
                    protected_keys.insert(object.key.clone());
                }
                CutMember::Data { plan, object, .. } => {
                    protected_keys.insert(object.key.clone());
                    insert_request_digests(protected_request_digests, &plan.request_id);
                }
            }
        }
        fn protect_sealed_cut(
            cut: &s3v_proto::SealedCut,
            cp_prefix: &str,
            protected_keys: &mut HashSet<String>,
            protected_cp_prefixes: &mut HashSet<String>,
            protected_request_digests: &mut HashSet<String>,
            protected_manifests: &mut BTreeMap<(String, u64), crate::model::ManifestRef>,
        ) {
            if let s3v_proto::CutBody::Compacted { checkpoint, .. }
            | s3v_proto::CutBody::BulkSeeded { checkpoint, .. } = &cut.body
            {
                protect_manifest(
                    checkpoint,
                    cp_prefix,
                    protected_keys,
                    protected_cp_prefixes,
                    protected_manifests,
                );
            }
            for member in s3v_format::control::cut_members(cut) {
                protect_cut_member(member, protected_keys, protected_request_digests);
            }
        }
        protect_sealed_cut(
            &closure.cut,
            &cp_prefix,
            &mut protected_keys,
            &mut protected_cp_prefixes,
            &mut protected_request_digests,
            &mut protected_manifests,
        );
        for ev in &closure.requests {
            protect_cut_member(
                &ev.member,
                &mut protected_keys,
                &mut protected_request_digests,
            );
            if let Some(record) = &ev.record {
                insert_request_digests(&mut protected_request_digests, &record.request_id);
            }
            if let Some(cut) = &ev.cut {
                protect_sealed_cut(
                    cut,
                    &cp_prefix,
                    &mut protected_keys,
                    &mut protected_cp_prefixes,
                    &mut protected_request_digests,
                    &mut protected_manifests,
                );
            }
        }

        if aged
            .iter()
            .any(|(kind, _, _)| matches!(kind, PrefixKind::Checkpoints))
        {
            // Delta/reused checkpoints reference child pages (packed-records, centers,
            // postings, lexical packs) under earlier checkpoint UUID prefixes. Fail
            // closed if any protected manifest cannot be read/authenticated.
            for manifest in protected_manifests.values() {
                if Self::is_stopped(stopped) {
                    return Ok(report);
                }
                let references = crate::checkpoint::checkpoint_references(
                    self.blobs.as_ref(),
                    id,
                    &snapshot.schema,
                    manifest.indexed_through,
                    &manifest.object,
                )
                .await?;
                for obj in references {
                    protected_keys.insert(obj.key);
                }
            }
        }

        for (kind, key, last_modified_ms) in aged {
            if Self::is_stopped(stopped) || report.deleted >= self.max_deletes_per_scan {
                break;
            }
            if protected_keys.contains(&key) {
                report.skipped_protected += 1;
                continue;
            }
            let group_request_key = match kind {
                PrefixKind::Wal => {
                    if s3v_format::layout::slot_ordinal(id, &key)
                        .is_ok_and(|slot| slot <= closure.control.sealed_cut.terminal_slot)
                    {
                        report.skipped_protected += 1;
                        continue;
                    }
                    None
                }
                PrefixKind::Checkpoints => {
                    if has_active_job
                        || protected_cp_prefixes
                            .iter()
                            .any(|prefix| key.starts_with(prefix))
                    {
                        report.skipped_protected += 1;
                        continue;
                    }
                    None
                }
                PrefixKind::Requests => {
                    let digest = key.strip_prefix(&req_prefix).unwrap_or("");
                    if protected_request_digests.contains(digest) {
                        report.skipped_protected += 1;
                        continue;
                    }
                    let Some(bytes) = self
                        .blobs
                        .read_coordination_bytes(id, &self.namespace, &key)
                        .await?
                    else {
                        continue;
                    };
                    let Ok(record) = s3v_format::slot::decode_request(
                        &bytes,
                        &self.namespace,
                        id,
                        &snapshot.schema,
                        &key,
                    ) else {
                        report.skipped_protected += 1;
                        continue;
                    };
                    if !matches!(record.decision, RequestDecision::Planned { .. }) {
                        report.skipped_protected += 1;
                        continue;
                    }
                    None
                }
                PrefixKind::RequestMembers => {
                    let digest = key.strip_prefix(&member_prefix).unwrap_or("");
                    if protected_request_digests.contains(digest) {
                        report.skipped_protected += 1;
                        continue;
                    }
                    let Some(bytes) = self
                        .blobs
                        .read_coordination_bytes(id, &self.namespace, &key)
                        .await?
                    else {
                        continue;
                    };
                    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                        report.skipped_protected += 1;
                        continue;
                    };
                    let Some(group_id) = value.get("group_id").and_then(|v| v.as_str()) else {
                        report.skipped_protected += 1;
                        continue;
                    };
                    if protected_request_digests.contains(&checksum(group_id.as_bytes())) {
                        report.skipped_protected += 1;
                        continue;
                    }
                    let Ok(group_ctx) = request_coordination_context(&self.namespace, id, group_id)
                    else {
                        report.skipped_protected += 1;
                        continue;
                    };
                    if let Some(group_bytes) = self
                        .blobs
                        .read_coordination_bytes(id, &self.namespace, &group_ctx.object_key)
                        .await?
                    {
                        let Ok(record) = s3v_format::slot::decode_request(
                            &group_bytes,
                            &self.namespace,
                            id,
                            &snapshot.schema,
                            &group_ctx.object_key,
                        ) else {
                            report.skipped_protected += 1;
                            continue;
                        };
                        if !matches!(record.decision, RequestDecision::Planned { .. }) {
                            report.skipped_protected += 1;
                            continue;
                        }
                    }
                    Some(group_ctx.object_key)
                }
            };
            if Self::is_stopped(stopped) {
                break;
            }
            let proof = crate::storage::VerifiedOrphanProof::new(
                id.clone(),
                snapshot.schema.clone(),
                &self.namespace,
                closure.control.revision,
                key,
                last_modified_ms,
                now_ms,
                group_request_key,
            )?;
            self.blobs.delete_orphan(id, &proof).await?;
            report.deleted += 1;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests;
