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
        let policy = engine.resource_policy().maintenance;
        if matches!(work, ActiveWork::Index { .. })
            && budget.item_timeout >= policy.indexing_item_timeout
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

    fn effective_retirement_budget(&self, engine: &Engine) -> MaintenanceBudget {
        let mut budget = self.budget;
        let policy = engine.resource_policy().maintenance;
        // Use the larger of the explicit cursor budget and hardware-derived retirement policy
        // when the cursor is using the default timeout, allowing long drains to stop cleanly
        // between tickets at `soft_deadline` instead of hitting a hard 30s cancel.
        if budget.item_timeout == Duration::from_secs(30) {
            budget.item_timeout = policy.retirement_item_timeout;
        }
        if budget.pass_timeout == Duration::from_secs(90) {
            budget.pass_timeout = policy.pass_timeout.max(budget.item_timeout);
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
                        let scan_global_tree = index.is_sharded();
                        let logical_id = &index.id;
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
                                let scan_global_tree_here =
                                    scan_global_tree && shard_pos + 1 == shards.len();
                                enum ActiveItemOutcome {
                                    Succeeded { behind: bool },
                                    OrphanTimedOut,
                                }
                                let operation = async {
                                    match work {
                                        ActiveWork::Index {
                                            writer_owner,
                                            cadence,
                                        } => {
                                            let effective_cadence = if revisiting {
                                                CheckpointCadence {
                                                    min_batches: cadence.min_batches,
                                                    flush: false,
                                                }
                                            } else {
                                                cadence
                                            };
                                            context
                                                .engine
                                                .open_worker_cycle_observed(
                                                    context.principal,
                                                    shard_id,
                                                    writer_owner,
                                                    Some(effective_cadence),
                                                )
                                                .await
                                                .map(|(_, behind)| ActiveItemOutcome::Succeeded {
                                                    behind,
                                                })
                                        }
                                        ActiveWork::Delete => {
                                            let margin = context
                                                .engine
                                                .resource_policy()
                                                .maintenance
                                                .safety_margin_for(budget.item_timeout);
                                            let soft_deadline = item_deadline
                                                .checked_sub(margin)
                                                .unwrap_or(item_deadline);
                                            let drain = context
                                                .engine
                                                .drain_active_cleanup_batch_with_deadline(
                                                    context.principal,
                                                    shard_id,
                                                    Some(stopped),
                                                    soft_deadline,
                                                )
                                                .await?;
                                            if drain.deferred_grace {
                                                crate::read_trace::event("cleanup_grace_deferred");
                                            }
                                            if drain.hit_soft_deadline {
                                                crate::read_trace::event("cleanup_soft_deadline");
                                            }
                                            // Only scan for orphans when the ticket queue is actually
                                            // clear (not merely drained == 0 due to deferral or deadline).
                                            if drain.queue_clear
                                                && !*stopped.borrow()
                                                && soft_deadline
                                                    .saturating_duration_since(Instant::now())
                                                    >= Duration::from_secs(6)
                                                && let Some(scanner) = &orphan_scanner
                                                && let Some(now_ms) = orphan_scan_clock_ms(shard_id)
                                            {
                                                match scanner
                                                    .scan_index_with_deadline(
                                                        shard_id,
                                                        now_ms,
                                                        Some(stopped),
                                                        soft_deadline,
                                                    )
                                                    .await
                                                {
                                                    Ok(Some(scan)) => {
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
                                                    Ok(None) => {
                                                        crate::observability::emit_operational_log(
                                                            "warn",
                                                            "orphan_cleanup_soft_deadline",
                                                            "orphan shard scan reached soft deadline",
                                                            serde_json::json!({
                                                                "scope": "shard",
                                                            }),
                                                        );
                                                        return Ok(
                                                            ActiveItemOutcome::OrphanTimedOut,
                                                        );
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
                                                if scan_global_tree_here
                                                    && !*stopped.borrow()
                                                    && soft_deadline
                                                        .saturating_duration_since(Instant::now())
                                                        >= Duration::from_secs(3)
                                                {
                                                    match scanner
                                                        .scan_global_tree_orphans_with_deadline(
                                                            logical_id,
                                                            now_ms,
                                                            soft_deadline,
                                                        )
                                                        .await
                                                    {
                                                        Ok(Some(tree_scan)) => {
                                                            if tree_scan.deleted > 0
                                                                || tree_scan.truncated
                                                            {
                                                                eprintln!(
                                                                    "global tree orphan cleanup {} ({}): scanned={} deleted={} skipped_young={} skipped_protected={} truncated={}",
                                                                    logical_id.tenant,
                                                                    logical_id.index,
                                                                    tree_scan.scanned,
                                                                    tree_scan.deleted,
                                                                    tree_scan.skipped_young,
                                                                    tree_scan.skipped_protected,
                                                                    tree_scan.truncated
                                                                );
                                                            }
                                                        }
                                                        Ok(None) => {
                                                            crate::observability::emit_operational_log(
                                                                "warn",
                                                                "orphan_cleanup_soft_deadline",
                                                                "global tree orphan scan reached soft deadline",
                                                                serde_json::json!({
                                                                    "scope": "global_tree",
                                                                }),
                                                            );
                                                            return Ok(
                                                                ActiveItemOutcome::OrphanTimedOut,
                                                            );
                                                        }
                                                        Err(
                                                            Error::RecoveryProtected
                                                            | Error::GenerationConflict
                                                            | Error::Dependency(_),
                                                        ) => {}
                                                        Err(error) => {
                                                            eprintln!(
                                                                "global tree orphan cleanup {}: {error}",
                                                                logical_id.index
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                            Ok(ActiveItemOutcome::Succeeded { behind: false })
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
                                    Ok(ActiveItemOutcome::OrphanTimedOut) => {
                                        report.timed_out += 1;
                                        crate::read_trace::event("active_item_timeout");
                                    }
                                    Ok(ActiveItemOutcome::Succeeded { behind }) => {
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
        let budget = self.effective_retirement_budget(engine);
        let start = Instant::now();
        let deadline = start + budget.pass_timeout;
        let mut report = MaintenanceReport::default();
        let result = self
            .visit_retired(
                MaintenanceContext {
                    engine,
                    catalog,
                    principal,
                },
                budget,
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
        budget: MaintenanceBudget,
        stopped: &watch::Receiver<bool>,
        deadline: Instant,
        started: Instant,
        report: &mut MaintenanceReport,
    ) -> CatalogResult<MaintenanceOutcome> {
        let policy = context.engine.resource_policy().maintenance;
        let mut page_token = None;
        loop {
            if let Some(outcome) =
                self.control_with_budget(budget, started, deadline, report, stopped)
            {
                return Ok(outcome);
            }
            let page = Self::catalog_page_with_budget(
                budget,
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
                if let Some(outcome) =
                    self.control_with_budget(budget, started, deadline, report, stopped)
                {
                    return Ok(outcome);
                }
                report.visited += 1;
                self.retired = Some(index.id.clone());
                report.attempted += 1;
                let item_deadline = Self::item_deadline_with_budget(budget, deadline);
                let margin = policy.safety_margin_for(budget.item_timeout);
                let soft_deadline = item_deadline.checked_sub(margin).unwrap_or(item_deadline);
                let cleanup_ready = match tokio::time::timeout_at(
                    item_deadline,
                    context.engine.retired_worker_cycle_with_deadline(
                        context.principal,
                        &index.id,
                        Some(stopped),
                        Some(soft_deadline),
                    ),
                )
                .await
                .ok()
                {
                    Some(Ok(cleanup)) => {
                        report.succeeded += 1;
                        context
                            .engine
                            .observe_maintenance_item_success(MaintenanceKind::Retirement);
                        cleanup.completed
                    }
                    Some(Err(Error::Invalid(_) | Error::NotFound)) => true,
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
                if !cleanup_ready {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefixKind {
    Wal,
    Checkpoints,
    Requests,
    RequestMembers,
}

/// Accumulates all blob keys, checkpoint UUID prefixes, request digests, and manifests
/// referenced by the authoritative snapshot, lifecycle view, and slot closure.
struct OrphanProtectionSet {
    cp_prefix: String,
    keys: std::collections::HashSet<String>,
    cp_prefixes: std::collections::HashSet<String>,
    request_digests: std::collections::HashSet<String>,
    manifests: std::collections::BTreeMap<(String, u64), crate::model::ManifestRef>,
}

impl OrphanProtectionSet {
    fn new(cp_prefix: impl Into<String>) -> Self {
        Self {
            cp_prefix: cp_prefix.into(),
            keys: std::collections::HashSet::new(),
            cp_prefixes: std::collections::HashSet::new(),
            request_digests: std::collections::HashSet::new(),
            manifests: std::collections::BTreeMap::new(),
        }
    }

    fn extract_cp_prefix(cp_prefix: &str, key: &str) -> Option<String> {
        let rest = key.strip_prefix(cp_prefix)?;
        let uuid = rest.split('/').next()?;
        Some(format!("{cp_prefix}{uuid}/"))
    }

    fn insert_key(&mut self, key: String) {
        self.keys.insert(key);
    }

    fn protect_key_and_cp_prefix(&mut self, key: &str) {
        self.keys.insert(key.to_owned());
        if let Some(prefix) = Self::extract_cp_prefix(&self.cp_prefix, key) {
            self.cp_prefixes.insert(prefix);
        }
    }

    fn protect_manifest(&mut self, manifest: &crate::model::ManifestRef) {
        self.protect_key_and_cp_prefix(&manifest.object.key);
        self.manifests
            .entry((manifest.object.key.clone(), manifest.indexed_through))
            .or_insert_with(|| manifest.clone());
    }

    fn insert_request_digests(&mut self, request_id: &str) {
        self.request_digests
            .insert(s3v_format::layout::checksum(request_id.as_bytes()));
        if let Some(members) = s3v_format::queued_group::decode(request_id) {
            for (member, _) in members {
                self.request_digests
                    .insert(s3v_format::layout::checksum(member.as_bytes()));
            }
        } else if let Some(rest) = request_id.strip_prefix("g1_") {
            let parts: Vec<_> = rest.split('_').collect();
            if parts.len() == 4 {
                self.request_digests
                    .insert(s3v_format::layout::checksum(parts[0].as_bytes()));
                self.request_digests
                    .insert(s3v_format::layout::checksum(parts[2].as_bytes()));
            }
        }
    }

    fn protect_snapshot(&mut self, snap: &crate::model::Snapshot) {
        if let Some(m) = &snap.manifest {
            self.protect_manifest(m);
        }
        for wal in &snap.wal {
            self.keys.insert(wal.object.key.clone());
            self.insert_request_digests(&wal.request_id);
        }
    }

    fn protect_cut_member(&mut self, member: &s3v_proto::CutMember) {
        match member {
            s3v_proto::CutMember::Fence { object, .. } => {
                self.keys.insert(object.key.clone());
            }
            s3v_proto::CutMember::Data { plan, object, .. } => {
                self.keys.insert(object.key.clone());
                self.insert_request_digests(&plan.request_id);
            }
        }
    }

    fn protect_sealed_cut(&mut self, cut: &s3v_proto::SealedCut) {
        if let s3v_proto::CutBody::Compacted { checkpoint, .. }
        | s3v_proto::CutBody::BulkSeeded { checkpoint, .. } = &cut.body
        {
            self.protect_manifest(checkpoint);
        }
        for member in s3v_format::control::cut_members(cut) {
            self.protect_cut_member(member);
        }
    }

    fn protect_lifecycle(&mut self, lifecycle: &crate::model::LifecycleView) -> bool {
        self.protect_snapshot(&lifecycle.current);
        for pin in &lifecycle.pins {
            self.protect_snapshot(&pin.snapshot);
        }
        let mut has_active_job = false;
        for job in &lifecycle.jobs {
            if matches!(
                job.record.phase,
                s3v_proto::JobPhase::Queued | s3v_proto::JobPhase::Running
            ) {
                has_active_job = true;
            }
            if let Some(m) = &job.record.base.manifest {
                self.protect_manifest(m);
            }
            if let Some(m) = &job.record.completed {
                self.protect_manifest(m);
            }
            if let Some(snap) = &job.snapshot {
                self.protect_snapshot(snap);
            }
        }
        for m in &lifecycle.retained_manifests {
            self.protect_manifest(m);
        }
        for ticket in &lifecycle.pending_tickets {
            for obj in &ticket.objects {
                self.protect_key_and_cp_prefix(&obj.key);
            }
        }
        has_active_job
    }

    fn protect_closure(&mut self, closure: &s3v_proto::SlotClosureObservation) {
        self.protect_sealed_cut(&closure.cut);
        for ev in &closure.requests {
            self.protect_cut_member(&ev.member);
            if let Some(record) = &ev.record {
                self.insert_request_digests(&record.request_id);
            }
            if let Some(cut) = &ev.cut {
                self.protect_sealed_cut(cut);
            }
        }
    }

    fn take_manifests(
        &mut self,
    ) -> std::collections::BTreeMap<(String, u64), crate::model::ManifestRef> {
        std::mem::take(&mut self.manifests)
    }

    fn contains_key(&self, key: &str) -> bool {
        self.keys.contains(key)
    }

    fn has_protected_cp_prefix(&self, key: &str) -> bool {
        self.cp_prefixes
            .iter()
            .any(|prefix| key.starts_with(prefix))
    }

    fn contains_request_digest(&self, digest: &str) -> bool {
        self.request_digests.contains(digest)
    }

    fn is_request_id_protected(&self, request_id: &str) -> bool {
        self.contains_request_digest(&s3v_format::layout::checksum(request_id.as_bytes()))
    }
}

const MAX_ORPHAN_SCAN_CURSORS: usize = 4_096;
const MAX_ORPHAN_LIST_PAGE: usize = 256;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct OrphanScanCursor {
    prefix_idx: usize,
    after_key: Option<String>,
}

enum OrphanPageEntryOutcome {
    SkippedProtected,
    AlreadyAbsent,
    Deleted,
    Stopped,
}

struct PageEvaluationContext<'a> {
    id: &'a IndexId,
    schema: &'a crate::model::IndexSchema,
    now_ms: u64,
    last_modified_ms: u64,
    slot_control_revision: u64,
    terminal_slot: u64,
    has_active_job: bool,
    req_prefix: &'a str,
    member_prefix: &'a str,
    protected: &'a OrphanProtectionSet,
    stopped: Option<&'a watch::Receiver<bool>>,
    soft_deadline: Instant,
}

/// Bounded resumable scan-and-reclaim pass for abandoned pre-CAS / orphaned objects under an index.
pub(crate) struct OrphanScanner {
    blobs: std::sync::Arc<crate::storage::ObjectStoreBlob>,
    metadata: std::sync::Arc<dyn crate::metadata::Metadata>,
    namespace: String,
    max_listed_per_prefix: usize,
    max_deletes_per_scan: usize,
    scan_timeout: Duration,
    cursors: parking_lot::Mutex<std::collections::HashMap<IndexId, OrphanScanCursor>>,
    global_tree_cursors: parking_lot::Mutex<std::collections::HashMap<IndexId, String>>,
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
            cursors: parking_lot::Mutex::new(std::collections::HashMap::new()),
            global_tree_cursors: parking_lot::Mutex::new(std::collections::HashMap::new()),
        })
    }

    fn load_cursor(&self, id: &IndexId) -> OrphanScanCursor {
        self.cursors.lock().get(id).cloned().unwrap_or_default()
    }

    fn store_cursor(&self, id: &IndexId, cursor: OrphanScanCursor) {
        let mut cursors = self.cursors.lock();
        if !cursors.contains_key(id) && cursors.len() >= MAX_ORPHAN_SCAN_CURSORS {
            let victim = cursors
                .iter()
                .find(|(_, c)| c.prefix_idx == 0 && c.after_key.is_none())
                .map(|(k, _)| k.clone())
                .or_else(|| cursors.keys().next().cloned());
            if let Some(key) = victim {
                cursors.remove(&key);
            }
        }
        cursors.insert(id.clone(), cursor);
    }

    #[cfg(test)]
    pub(crate) async fn scan_global_tree_orphans(
        &self,
        logical_id: &IndexId,
        now_ms: u64,
    ) -> crate::Result<crate::checkpoint::global_read_tree::GlobalTreeOrphanScanReport> {
        self.scan_global_tree_orphans_with_deadline(
            logical_id,
            now_ms,
            Instant::now() + self.scan_timeout,
        )
        .await?
        .ok_or_else(|| Error::Dependency("global tree orphan scan deadline exceeded".into()))
    }

    fn soft_deadline_for(now: Instant, effective_timeout: Duration) -> Instant {
        // Reserve a small cooperative margin before the hard timeout so page loops can
        // stop cleanly and persist their cursor instead of hitting Elapsed.
        let margin = (effective_timeout / 5).min(Duration::from_secs(2));
        now + effective_timeout.saturating_sub(margin)
    }

    fn deadline_reached(deadline: Instant) -> bool {
        Instant::now() >= deadline
    }

    pub(crate) async fn scan_global_tree_orphans_with_deadline(
        &self,
        logical_id: &IndexId,
        now_ms: u64,
        deadline: Instant,
    ) -> crate::Result<Option<crate::checkpoint::global_read_tree::GlobalTreeOrphanScanReport>>
    {
        let now = Instant::now();
        let remaining = deadline.saturating_duration_since(now);
        let effective_timeout = self.scan_timeout.min(remaining);
        if effective_timeout.is_zero() {
            return Ok(None);
        }
        let soft_deadline = Self::soft_deadline_for(now, effective_timeout);
        let initial_after = self.global_tree_cursors.lock().get(logical_id).cloned();
        let report = match tokio::time::timeout(
            effective_timeout,
            crate::checkpoint::global_read_tree::scan_global_tree_orphans_from_with_deadline(
                self.blobs.as_ref(),
                &logical_id.tenant,
                &logical_id.index,
                now_ms,
                self.max_listed_per_prefix,
                self.max_deletes_per_scan,
                initial_after.as_deref(),
                Some(soft_deadline),
            ),
        )
        .await
        {
            Ok(Ok(report)) => report,
            Ok(Err(err)) => {
                // Reset cursor on scan failure so a persistent error cannot strand the scanner.
                self.global_tree_cursors.lock().remove(logical_id);
                return Err(err);
            }
            Err(_) => {
                // Reset cursor on hard timeout so subsequent passes do not stay wedged at one prefix.
                self.global_tree_cursors.lock().remove(logical_id);
                return Ok(None);
            }
        };
        let mut cursors = self.global_tree_cursors.lock();
        match &report.next_after {
            Some(next) => {
                if !cursors.contains_key(logical_id)
                    && cursors.len() >= MAX_ORPHAN_SCAN_CURSORS
                    && let Some(victim) = cursors.keys().next().cloned()
                {
                    cursors.remove(&victim);
                }
                cursors.insert(logical_id.clone(), next.clone());
            }
            None => {
                // Also clears any prior cursor if a backend returned an unordered page
                // (truncated = true, next_after = None) so the next scan restarts cleanly.
                cursors.remove(logical_id);
            }
        }
        Ok(Some(report))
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
        self.scan_index_with_deadline(id, now_ms, stopped, Instant::now() + self.scan_timeout)
            .await?
            .ok_or_else(|| Error::Dependency("orphan scan deadline exceeded".into()))
    }

    pub(crate) async fn scan_index_with_deadline(
        &self,
        id: &IndexId,
        now_ms: u64,
        stopped: Option<&watch::Receiver<bool>>,
        deadline: Instant,
    ) -> crate::Result<Option<OrphanScanReport>> {
        s3v_format::layout::validate_index_id(id)?;
        s3v_format::layout::validate_coordination_namespace(&self.namespace)?;
        let now = Instant::now();
        let remaining = deadline.saturating_duration_since(now);
        let effective_timeout = self.scan_timeout.min(remaining);
        if effective_timeout.is_zero() {
            return Ok(None);
        }
        let soft_deadline = Self::soft_deadline_for(now, effective_timeout);
        match tokio::time::timeout(
            effective_timeout,
            self.scan_index_inner(id, now_ms, stopped, soft_deadline),
        )
        .await
        {
            Ok(Ok(report)) => Ok(Some(report)),
            Ok(Err(err)) => {
                // Preserve cursor on transient list/read errors so the next pass retries
                // from the exact same offset without restarting from prefix 0.
                Err(err)
            }
            Err(_) => {
                // Reset cursor on hard timeout so subsequent passes do not stay wedged at one prefix.
                self.cursors.lock().remove(id);
                Ok(None)
            }
        }
    }

    async fn evaluate_and_delete_page_entry(
        &self,
        kind: PrefixKind,
        key: String,
        ctx: &PageEvaluationContext<'_>,
    ) -> crate::Result<OrphanPageEntryOutcome> {
        use s3v_format::layout::request_coordination_context;
        use s3v_proto::RequestDecision;

        if ctx.protected.contains_key(&key) {
            return Ok(OrphanPageEntryOutcome::SkippedProtected);
        }
        let group_request_key = match kind {
            PrefixKind::Wal => {
                if s3v_format::layout::slot_ordinal(ctx.id, &key)
                    .is_ok_and(|slot| slot <= ctx.terminal_slot)
                {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                None
            }
            PrefixKind::Checkpoints => {
                if ctx.has_active_job || ctx.protected.has_protected_cp_prefix(&key) {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                None
            }
            PrefixKind::Requests => {
                let digest = key.strip_prefix(ctx.req_prefix).unwrap_or("");
                if ctx.protected.contains_request_digest(digest) {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                let Some(bytes) = self
                    .blobs
                    .read_coordination_bytes(ctx.id, &self.namespace, &key)
                    .await?
                else {
                    return Ok(OrphanPageEntryOutcome::AlreadyAbsent);
                };
                let Ok(record) = s3v_format::slot::decode_request(
                    &bytes,
                    &self.namespace,
                    ctx.id,
                    ctx.schema,
                    &key,
                ) else {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                };
                if !matches!(record.decision, RequestDecision::Planned { .. }) {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                None
            }
            PrefixKind::RequestMembers => {
                let digest = key.strip_prefix(ctx.member_prefix).unwrap_or("");
                if ctx.protected.contains_request_digest(digest) {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                let Some(bytes) = self
                    .blobs
                    .read_coordination_bytes(ctx.id, &self.namespace, &key)
                    .await?
                else {
                    return Ok(OrphanPageEntryOutcome::AlreadyAbsent);
                };
                let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                };
                let Some(group_id) = value.get("group_id").and_then(|v| v.as_str()) else {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                };
                if ctx.protected.is_request_id_protected(group_id) {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                }
                let Ok(group_ctx) = request_coordination_context(&self.namespace, ctx.id, group_id)
                else {
                    return Ok(OrphanPageEntryOutcome::SkippedProtected);
                };
                if let Some(group_bytes) = self
                    .blobs
                    .read_coordination_bytes(ctx.id, &self.namespace, &group_ctx.object_key)
                    .await?
                {
                    let Ok(record) = s3v_format::slot::decode_request(
                        &group_bytes,
                        &self.namespace,
                        ctx.id,
                        ctx.schema,
                        &group_ctx.object_key,
                    ) else {
                        return Ok(OrphanPageEntryOutcome::SkippedProtected);
                    };
                    if !matches!(record.decision, RequestDecision::Planned { .. }) {
                        return Ok(OrphanPageEntryOutcome::SkippedProtected);
                    }
                }
                Some(group_ctx.object_key)
            }
        };
        if Self::is_stopped(ctx.stopped) || Self::deadline_reached(ctx.soft_deadline) {
            return Ok(OrphanPageEntryOutcome::Stopped);
        }
        let proof = crate::storage::VerifiedOrphanProof::new(
            ctx.id.clone(),
            ctx.schema.clone(),
            &self.namespace,
            ctx.slot_control_revision,
            key,
            ctx.last_modified_ms,
            ctx.now_ms,
            group_request_key,
        )?;
        self.blobs.delete_orphan(ctx.id, &proof).await?;
        Ok(OrphanPageEntryOutcome::Deleted)
    }

    fn page_has_aged_candidates(
        entries: &[object_store::ObjectMeta],
        exact_prefix: &str,
        now_ms: u64,
    ) -> crate::Result<bool> {
        for row in entries {
            if !row.location.as_ref().starts_with(exact_prefix) {
                continue;
            }
            let last_modified_ms: u64 = row
                .last_modified
                .timestamp_millis()
                .try_into()
                .map_err(|_| Error::Corrupt("invalid object timestamp".into()))?;
            if now_ms >= last_modified_ms
                && now_ms - last_modified_ms >= crate::storage::ORPHAN_GRACE_MS
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    async fn scan_index_inner(
        &self,
        id: &IndexId,
        now_ms: u64,
        stopped: Option<&watch::Receiver<bool>>,
        soft_deadline: Instant,
    ) -> crate::Result<OrphanScanReport> {
        use object_store::path::Path;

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

        let initial_cursor = self.load_cursor(id);
        let (mut prefix_idx, mut after_key) = if initial_cursor.prefix_idx < prefixes.len() {
            (initial_cursor.prefix_idx, initial_cursor.after_key)
        } else {
            (0, None)
        };
        let mut remaining_budget = self.max_listed_per_prefix;
        let mut report = OrphanScanReport::default();
        // Cache immutable checkpoint_references closures per manifest within a single pass
        // so multi-page aged checkpoint scans do not re-fetch identical manifest closures.
        let mut manifest_refs_cache: std::collections::HashMap<
            (u64, crate::model::ObjectRef),
            Vec<String>,
        > = std::collections::HashMap::new();

        while prefix_idx < prefixes.len() {
            if Self::is_stopped(stopped)
                || Self::deadline_reached(soft_deadline)
                || remaining_budget == 0
                || (report.deleted > 0 && report.deleted >= self.max_deletes_per_scan)
            {
                break;
            }
            let (kind, list_root, exact_prefix) = &prefixes[prefix_idx];
            let after_path = after_key
                .as_deref()
                .map(Path::parse)
                .transpose()
                .map_err(|_| Error::Corrupt("invalid orphan cursor path".into()))?;
            let batch_limit = remaining_budget.min(MAX_ORPHAN_LIST_PAGE);
            let page = self
                .blobs
                .list_prefix_page(
                    &Path::from(list_root.as_str()),
                    after_path.as_ref(),
                    batch_limit,
                )
                .await?;
            remaining_budget = remaining_budget.saturating_sub(page.entries.len());

            if page.entries.is_empty() {
                prefix_idx += 1;
                after_key = None;
                continue;
            }

            // Exclusive-offset cursor pagination relies on ascending UTF-8 key order across pages
            // (provided by S3/Spaces ListObjectsV2, InMemory, and StripedObjectStore::merge_list_streams);
            // the page_ordered check catches within-page violations and resets to None instead of advancing.
            let page_ordered = after_path
                .as_ref()
                .is_none_or(|a| page.entries[0].location.as_ref() > a.as_ref())
                && page
                    .entries
                    .windows(2)
                    .all(|w| w[0].location.as_ref() < w[1].location.as_ref());

            if Self::deadline_reached(soft_deadline) {
                if !page_ordered {
                    after_key = None;
                }
                break;
            }

            if !Self::page_has_aged_candidates(&page.entries, exact_prefix, now_ms)? {
                let mut last_key = None;
                for row in &page.entries {
                    let key = row.location.to_string();
                    if key.starts_with(exact_prefix.as_str()) {
                        report.scanned += 1;
                        report.skipped_young += 1;
                    }
                    last_key = Some(key);
                }
                if page.has_more {
                    if !page_ordered {
                        after_key = None;
                        break;
                    }
                    after_key = last_key;
                } else {
                    prefix_idx += 1;
                    after_key = None;
                }
                continue;
            }

            // Re-read authoritative recovery/slot/lifecycle authority for this page before any deletion.
            self.metadata.ensure_deletion_allowed(id).await?;
            let closure = self.metadata.slot_closure(id).await?;
            let snapshot = self.metadata.snapshot(id).await?;
            let lifecycle = self.metadata.lifecycle_view(id).await?;
            if lifecycle.revision != closure.lifecycle.revision {
                return Err(Error::GenerationConflict);
            }

            let mut protected = OrphanProtectionSet::new(cp_prefix.as_str());
            protected.protect_snapshot(&snapshot);
            let has_active_job = protected.protect_lifecycle(&lifecycle);
            protected.protect_closure(&closure);

            if matches!(kind, PrefixKind::Checkpoints) {
                // Delta/reused checkpoints reference child pages (packed-records, centers,
                // postings, lexical packs) under earlier checkpoint UUID prefixes. Fail
                // closed if any protected manifest cannot be read/authenticated.
                let mut stopped_before_manifests = false;
                for manifest in protected.take_manifests().into_values() {
                    if Self::is_stopped(stopped) || Self::deadline_reached(soft_deadline) {
                        stopped_before_manifests = true;
                        break;
                    }
                    let cache_key = (manifest.indexed_through, manifest.object.clone());
                    if let Some(cached_keys) = manifest_refs_cache.get(&cache_key) {
                        for key in cached_keys {
                            protected.insert_key(key.clone());
                        }
                        continue;
                    }
                    let references = crate::checkpoint::checkpoint_references(
                        self.blobs.as_ref(),
                        id,
                        &snapshot.schema,
                        manifest.indexed_through,
                        &manifest.object,
                    )
                    .await?;
                    let mut keys = Vec::with_capacity(references.len());
                    for obj in references {
                        protected.insert_key(obj.key.clone());
                        keys.push(obj.key);
                    }
                    manifest_refs_cache.insert(cache_key, keys);
                }
                if stopped_before_manifests {
                    if !page_ordered {
                        after_key = None;
                    }
                    break;
                }
            }

            let mut page_aborted = false;
            let mut last_inspected_key: Option<String> = None;
            for row in page.entries {
                if Self::is_stopped(stopped)
                    || Self::deadline_reached(soft_deadline)
                    || report.deleted >= self.max_deletes_per_scan
                {
                    page_aborted = true;
                    break;
                }
                let key = row.location.to_string();
                if !key.starts_with(exact_prefix.as_str()) {
                    last_inspected_key = Some(key);
                    continue;
                }
                let last_modified_ms: u64 = row
                    .last_modified
                    .timestamp_millis()
                    .try_into()
                    .map_err(|_| Error::Corrupt("invalid object timestamp".into()))?;
                report.scanned += 1;
                if now_ms < last_modified_ms
                    || now_ms - last_modified_ms < crate::storage::ORPHAN_GRACE_MS
                {
                    report.skipped_young += 1;
                    last_inspected_key = Some(key);
                    continue;
                }
                report.candidates += 1;
                let ctx = PageEvaluationContext {
                    id,
                    schema: &snapshot.schema,
                    now_ms,
                    last_modified_ms,
                    slot_control_revision: closure.control.revision,
                    terminal_slot: closure.control.sealed_cut.terminal_slot,
                    has_active_job,
                    req_prefix: &req_prefix,
                    member_prefix: &member_prefix,
                    protected: &protected,
                    stopped,
                    soft_deadline,
                };
                match self
                    .evaluate_and_delete_page_entry(*kind, key.clone(), &ctx)
                    .await?
                {
                    OrphanPageEntryOutcome::Deleted => {
                        report.deleted += 1;
                        last_inspected_key = Some(key);
                    }
                    OrphanPageEntryOutcome::SkippedProtected => {
                        report.skipped_protected += 1;
                        last_inspected_key = Some(key);
                    }
                    OrphanPageEntryOutcome::AlreadyAbsent => {
                        last_inspected_key = Some(key);
                    }
                    OrphanPageEntryOutcome::Stopped => {
                        page_aborted = true;
                        break;
                    }
                }
            }

            if page_aborted {
                if !page_ordered {
                    after_key = None;
                } else if let Some(last_key) = last_inspected_key {
                    after_key = Some(last_key);
                }
                break;
            }

            if page.has_more {
                if !page_ordered {
                    after_key = None;
                    break;
                }
                after_key = last_inspected_key;
            } else {
                prefix_idx += 1;
                after_key = None;
            }
        }

        let next_cursor = if prefix_idx >= prefixes.len() {
            report.truncated = false;
            OrphanScanCursor {
                prefix_idx: 0,
                after_key: None,
            }
        } else {
            report.truncated = true;
            OrphanScanCursor {
                prefix_idx,
                after_key,
            }
        };
        self.store_cursor(id, next_cursor);
        Ok(report)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::model::{
        CommitToken, IndexSchema, JobBase, JobPhase, JobRecord, JobView, LifecycleView,
        ManifestRef, Metric, ObjectRef, PinKind, PinToken, RetirementKind, RetirementTicket,
        Snapshot, SnapshotPin, WalRef,
    };
    use s3v_format::layout::checksum;
    use s3v_proto::{
        CutBase, CutBody, CutMember, DataDisposition, RequestDecision, RequestRecord, SealedCut,
        SlotAllocation, SlotClosureObservation, SlotControl, SlotCutIdentity, SlotFence,
        SlotFrontier, SlotHeader, SlotKind, SlotPlan, SlotRequestEvidence, WriterAttempt,
    };

    fn test_index() -> IndexId {
        IndexId {
            tenant: "bucket".into(),
            index: "idx".into(),
        }
    }

    fn test_obj(key: &str) -> ObjectRef {
        ObjectRef {
            key: key.into(),
            sha256: "0".repeat(64),
            bytes: 64,
        }
    }

    fn test_manifest(key: &str, indexed_through: u64) -> ManifestRef {
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through,
            object: test_obj(key),
        }
    }

    fn test_schema() -> IndexSchema {
        IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Cosine,
        }
    }

    fn test_snapshot(manifest_key: Option<&str>, wal_key: &str, req_id: &str) -> Snapshot {
        Snapshot {
            wal_floor: 1,
            schema: test_schema(),
            cursor: 1,
            wal: vec![WalRef {
                object: test_obj(wal_key),
                token: CommitToken {
                    first_sequence: 1,
                    last_sequence: 1,
                },
                request_id: req_id.into(),
                digest: "d".repeat(64),
                slot: Some(1),
            }],
            manifest: manifest_key.map(|k| test_manifest(k, 1)),
            slot_cut: None,
        }
    }

    fn test_frontier(cut_id: &str) -> SlotFrontier {
        SlotFrontier {
            cut_id: cut_id.into(),
            last_sealed_slot: 1,
            next_sequence: 2,
            nearest_fence_epoch: 1,
            nearest_attempt_id: None,
            compaction_generation: 0,
        }
    }

    fn test_plan(slot: u64, request_id: &str) -> SlotPlan {
        SlotPlan {
            header: SlotHeader {
                slot_format_version: 1,
                index: test_index(),
                slot,
                kind: SlotKind::Data,
                epoch: 1,
                owner: "writer".into(),
                attempt_id: "att-1".into(),
            },
            schema_version: 1,
            request_id: request_id.into(),
            batch_digest: "b".repeat(64),
            token: CommitToken {
                first_sequence: slot,
                last_sequence: slot,
            },
        }
    }

    #[test]
    fn extract_cp_prefix_matches_uuid_directory_only() {
        let cp_prefix = "v1/tenants/bucket/indexes/idx/checkpoints/";
        assert_eq!(
            OrphanProtectionSet::extract_cp_prefix(
                cp_prefix,
                "v1/tenants/bucket/indexes/idx/checkpoints/abc-123/manifest.json",
            )
            .as_deref(),
            Some("v1/tenants/bucket/indexes/idx/checkpoints/abc-123/")
        );
        assert_eq!(
            OrphanProtectionSet::extract_cp_prefix(
                cp_prefix,
                "v1/tenants/bucket/indexes/idx/wal/0001",
            ),
            None
        );
    }

    #[test]
    fn insert_request_digests_covers_single_g1_and_queued_groups() {
        let cp_prefix = "v1/tenants/bucket/indexes/idx/checkpoints/";
        let mut set = OrphanProtectionSet::new(cp_prefix);

        let m1 = uuid::Uuid::from_u128(1).to_string();
        let m2 = uuid::Uuid::from_u128(2).to_string();
        let queued = s3v_format::queued_group::encode([(&*m1, 1), (&*m2, 2)]).unwrap();
        set.insert_request_digests(&queued);
        assert!(set.is_request_id_protected(&queued));
        assert!(set.is_request_id_protected(&m1));
        assert!(set.is_request_id_protected(&m2));

        set.insert_request_digests("g1_reqA_1_reqB_2");
        assert!(set.is_request_id_protected("g1_reqA_1_reqB_2"));
        assert!(set.is_request_id_protected("reqA"));
        assert!(set.is_request_id_protected("reqB"));

        set.insert_request_digests("g1_malformed_only_three");
        assert!(set.is_request_id_protected("g1_malformed_only_three"));
        assert!(!set.is_request_id_protected("malformed"));
        assert!(!set.contains_request_digest(&checksum(b"unprotected")));
    }

    #[test]
    fn protect_lifecycle_and_closure_collect_all_referenced_artifacts() {
        let cp_prefix = "v1/tenants/bucket/indexes/idx/checkpoints/";
        let mut set = OrphanProtectionSet::new(cp_prefix);

        let current = test_snapshot(
            Some("v1/tenants/bucket/indexes/idx/checkpoints/cp-cur/manifest.json"),
            "v1/tenants/bucket/indexes/idx/wal/0001",
            "req-cur",
        );
        let pinned = test_snapshot(
            Some("v1/tenants/bucket/indexes/idx/checkpoints/cp-pin/manifest.json"),
            "v1/tenants/bucket/indexes/idx/wal/0002",
            "req-pin",
        );
        let job_snap = test_snapshot(
            Some("v1/tenants/bucket/indexes/idx/checkpoints/cp-job-snap/manifest.json"),
            "v1/tenants/bucket/indexes/idx/wal/0003",
            "req-job-snap",
        );

        let lifecycle = LifecycleView {
            revision: 7,
            pending_tickets: vec![RetirementTicket {
                next_object: 0,
                kind: RetirementKind::Manifests,
                ticket_id: "t-1".into(),
                index: test_index(),
                revision: 6,
                wal_floor: 1,
                generations: vec![1],
                objects: vec![test_obj(
                    "v1/tenants/bucket/indexes/idx/checkpoints/cp-ticket/packed-records/0",
                )],
                completed: false,
            }],
            current,
            retained_manifests: vec![test_manifest(
                "v1/tenants/bucket/indexes/idx/checkpoints/cp-ret/manifest.json",
                5,
            )],
            jobs: vec![JobView {
                record: JobRecord {
                    job_id: "job-1".into(),
                    phase: JobPhase::Running,
                    base: JobBase {
                        schema: test_schema(),
                        cursor: 1,
                        manifest: Some(test_manifest(
                            "v1/tenants/bucket/indexes/idx/checkpoints/cp-base/manifest.json",
                            2,
                        )),
                        expected_generation: 1,
                        slot_cut: None,
                    },
                    claim: None,
                    completed: Some(test_manifest(
                        "v1/tenants/bucket/indexes/idx/checkpoints/cp-done/manifest.json",
                        4,
                    )),
                    failure: None,
                },
                snapshot: Some(job_snap),
            }],
            pins: vec![SnapshotPin {
                token: PinToken {
                    index: test_index(),
                    pin_id: "pin-1".into(),
                    slot: 0,
                    epoch: 1,
                    kind: PinKind::Reader,
                    expires_at_ms: 1000,
                },
                snapshot: pinned,
            }],
        };

        assert!(set.protect_lifecycle(&lifecycle));

        let publisher = WriterAttempt {
            epoch: 1,
            owner: "writer".into(),
            attempt_id: "att-1".into(),
        };
        let cut_base = CutBase {
            identity: SlotCutIdentity {
                cut_id: "cut-0".into(),
                terminal_slot: 0,
                compaction_generation: 0,
                object: test_obj("v1/tenants/bucket/indexes/idx/cuts/0"),
            },
            frontier: test_frontier("cut-0"),
        };
        let compacted_cut = SealedCut {
            cut_version: 1,
            index: test_index(),
            schema_version: 1,
            cut_id: "cut-1".into(),
            compaction_generation: 1,
            body: CutBody::Compacted {
                publisher: publisher.clone(),
                base: Box::new(cut_base.clone()),
                checkpoint: test_manifest(
                    "v1/tenants/bucket/indexes/idx/checkpoints/cp-cut/manifest.json",
                    6,
                ),
                wal_floor: 2,
                frontier: test_frontier("cut-1"),
                members: vec![
                    CutMember::Fence {
                        object: test_obj("v1/tenants/bucket/indexes/idx/wal/0004"),
                        fence: SlotFence {
                            header: SlotHeader {
                                slot_format_version: 1,
                                index: test_index(),
                                slot: 4,
                                kind: SlotKind::Fence,
                                epoch: 1,
                                owner: "writer".into(),
                                attempt_id: "att-1".into(),
                            },
                            predecessor_frontier: test_frontier("cut-0"),
                        },
                    },
                    CutMember::Data {
                        object: test_obj("v1/tenants/bucket/indexes/idx/wal/0005"),
                        plan: test_plan(5, "req-cut-member"),
                        disposition: DataDisposition::Included,
                    },
                ],
            },
        };
        let ev_cut = SealedCut {
            cut_version: 1,
            index: test_index(),
            schema_version: 1,
            cut_id: "cut-ev".into(),
            compaction_generation: 1,
            body: CutBody::BulkSeeded {
                publisher,
                base: Box::new(cut_base),
                checkpoint: test_manifest(
                    "v1/tenants/bucket/indexes/idx/checkpoints/cp-ev/manifest.json",
                    7,
                ),
                wal_floor: 3,
                frontier: test_frontier("cut-ev"),
                members: vec![],
            },
        };
        let closure = SlotClosureObservation {
            observation_version: 1,
            control: SlotControl {
                control_version: 1,
                index: test_index(),
                schema_version: 1,
                revision: 7,
                allocation: SlotAllocation::Vacant {},
                sealed_cut: SlotCutIdentity {
                    cut_id: "cut-1".into(),
                    terminal_slot: 5,
                    compaction_generation: 1,
                    object: test_obj("v1/tenants/bucket/indexes/idx/cuts/1"),
                },
                root: None,
            },
            cut: compacted_cut,
            lifecycle: lifecycle.clone(),
            resource_closed: false,
            requests: vec![SlotRequestEvidence {
                member: CutMember::Data {
                    object: test_obj("v1/tenants/bucket/indexes/idx/wal/0006"),
                    plan: test_plan(6, "req-ev-member"),
                    disposition: DataDisposition::Excluded,
                },
                record: Some(RequestRecord {
                    request_record_version: 1,
                    index: test_index(),
                    request_id: "req-ev-record".into(),
                    batch_digest: "r".repeat(64),
                    decision: RequestDecision::Planned {
                        plan: test_plan(6, "req-ev-record"),
                    },
                }),
                cut: Some(ev_cut),
            }],
        };

        set.protect_closure(&closure);

        for cp in [
            "cp-cur",
            "cp-pin",
            "cp-job-snap",
            "cp-ticket",
            "cp-ret",
            "cp-base",
            "cp-done",
            "cp-cut",
            "cp-ev",
        ] {
            assert!(
                set.has_protected_cp_prefix(&format!(
                    "v1/tenants/bucket/indexes/idx/checkpoints/{cp}/packed-records/99"
                )),
                "missing cp prefix for {cp}"
            );
        }
        assert!(!set.has_protected_cp_prefix(
            "v1/tenants/bucket/indexes/idx/checkpoints/cp-orphan/packed-records/0"
        ));
        for wal in ["0001", "0002", "0003", "0004", "0005", "0006"] {
            assert!(set.contains_key(&format!("v1/tenants/bucket/indexes/idx/wal/{wal}")));
        }
        for req in [
            "req-cur",
            "req-pin",
            "req-job-snap",
            "req-cut-member",
            "req-ev-member",
            "req-ev-record",
        ] {
            assert!(set.is_request_id_protected(req), "missing request {req}");
        }
        let manifests = set.take_manifests();
        assert_eq!(manifests.len(), 8);
        assert!(set.take_manifests().is_empty());
    }
}
