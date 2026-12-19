//! Bounded, read-only discovery for the native slot coordinator.
//!
//! Raw key paths are never treated as publication evidence. Each resource is
//! reauthenticated through the ordinary immutable Root loader, and each request
//! through the normal request decoder and receipt proof. A partial page is not
//! a complete inventory; the serving adapter composes complete comparison walks.
use super::slots::{Loaded, SlotRuntime};
use crate::{CommitError, IndexState, Result};
use futures::{StreamExt, TryStreamExt};
use object_store::{ObjectMeta, path::Path};
use s3v_format::{control, layout};
use s3v_objstore::BlobStore;
use s3v_proto::{
    CutMember, IndexId, ObjectRef, RequestDecision, RequestRecord, SLOT_INVENTORY_MAX_RESOURCES,
    SLOT_INVENTORY_MAX_ROWS, SLOT_INVENTORY_PAGE_SIZE, SLOT_INVENTORY_TTL_MS, SealedCut,
    SlotClosureObservation, SlotCutIdentity, SlotInventoryRequest, SlotInventoryResource,
    SlotRecord, SlotRecoveryCapture, SlotRecoveryCaptureManifest, SlotRecoveryHistoryPage,
    SlotRecoveryProjection, SlotRecoveryRecord, SlotRootIdentity,
};
pub use s3v_proto::{SlotInventoryPage, SlotInventoryUsage};
use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Clone, serde::Serialize)]
pub struct SlotRootObservation {
    pub root: SlotRootIdentity,
    /// Exact immutable retirement metadata needed to reconstruct this Root.
    pub retirement_pages: Vec<ObjectRef>,
    pub cut: SealedCut,
    pub state: IndexState,
    pub recovery: Option<SlotRecoveryProjection>,
    /// Selection is meaningful only for the Root named by current slot control.
    pub selected: bool,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotCutObservation {
    pub identity: SlotCutIdentity,
    pub cut: SealedCut,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotObjectObservation {
    pub ordinal: u64,
    pub object: ObjectRef,
    pub record: s3v_proto::SlotRecord,
    pub referenced_by_roots: Vec<SlotRootIdentity>,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotJobObservation {
    pub object: ObjectRef,
    pub record: crate::StoredJob,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotTicketObservation {
    pub object: ObjectRef,
    pub record: crate::StoredTicket,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotRetirementPageObservation {
    pub object: ObjectRef,
    pub referenced_by_roots: Vec<SlotRootIdentity>,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotRecoveryObservation {
    pub record: SlotRecoveryRecord,
    pub capture: SlotRecoveryCapture,
    pub manifest: SlotRecoveryCaptureManifest,
    /// Released captures are evidence, not restored hold authority.
    pub released: bool,
}

#[derive(Clone, Copy, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SlotRecoveryArtifactKind {
    Capture,
    Page,
    History,
}

/// A physically present but not necessarily Root-selected archive descriptor.
/// It never reconstructs hold authority from an unselected upload.
#[derive(Clone, serde::Serialize)]
pub struct SlotRecoveryArtifactObservation {
    pub object: ObjectRef,
    pub kind: SlotRecoveryArtifactKind,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotRequestObservation {
    pub object_key: String,
    pub record: RequestRecord,
    /// True only after the normal receipt proof; planned and interrupted
    /// Committing records explicitly lack acknowledgment authority.
    pub receipt_proven: bool,
    pub last_modified_ms: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct SlotPhysicalInventory {
    pub index: IndexId,
    pub current: SlotClosureObservation,
    pub roots: Vec<SlotRootObservation>,
    pub cuts: Vec<SlotCutObservation>,
    pub slots: Vec<SlotObjectObservation>,
    pub jobs: Vec<SlotJobObservation>,
    pub tickets: Vec<SlotTicketObservation>,
    pub retirement_pages: Vec<SlotRetirementPageObservation>,
    pub captures: Vec<SlotRecoveryObservation>,
    pub history: Vec<SlotRecoveryHistoryPage>,
    pub recovery_artifacts: Vec<SlotRecoveryArtifactObservation>,
    pub requests: Vec<SlotRequestObservation>,
    pub usage: SlotInventoryUsage,
}

/// Maximum concurrent per-resource loads within one inventory page.
///
/// Clamped to the runtime's configured active immutable-I/O concurrency so
/// inventory never self-saturates pending admission on tightly bounded stores.
/// At 1,024 resources (2 verification walks, 5 GETs per visit = 10,240 GETs),
/// bounded concurrency of 8-16 keeps typical 10-20 ms remote GET latency
/// within the 30 s `SLOT_INVENTORY_TTL_MS` window without weakening any
/// per-resource control reread or budget check.
const INVENTORY_LOAD_MAX_CONCURRENCY: usize = 16;

fn capacity() -> CommitError {
    CommitError::Capacity("native recovery inventory scan".into())
}
fn charge_usage(budget: &mut SlotInventoryUsage, bytes: u64) -> Result<()> {
    budget
        .try_charge_scan(bytes)
        .then_some(())
        .ok_or_else(capacity)
}
fn charge_metadata(budget: &mut SlotInventoryUsage, row: &ObjectMeta) -> Result<()> {
    charge_usage(budget, metadata_bytes(row)?)
}
fn metadata_bytes(row: &ObjectMeta) -> Result<u64> {
    let mut bytes = u64::try_from(row.location.as_ref().len())
        .map_err(|_| capacity())?
        .checked_add(row.size)
        .ok_or_else(capacity)?;
    for value in [&row.e_tag, &row.version].into_iter().flatten() {
        bytes = bytes.checked_add(value.len() as u64).ok_or_else(capacity)?;
    }
    Ok(bytes)
}
fn charge_body(budget: &mut SlotInventoryUsage, key: &str, size: u64) -> Result<()> {
    let len = u64::try_from(key.len()).map_err(|_| capacity())?;
    charge_usage(budget, len.checked_add(size).ok_or_else(capacity)?)
}
fn bad(message: &str) -> CommitError {
    CommitError::Corrupt(message.into())
}

fn redacted_provider_error(category: &'static str) -> s3v_objstore::Error {
    s3v_objstore::Error::ObjectStorage {
        category,
        source: object_store::Error::Generic {
            store: "s3v_objstore native inventory",
            source: Box::new(std::io::Error::other("object storage dependency failure")),
        },
    }
}

pub(super) fn sanitize_inventory_error(error: CommitError) -> CommitError {
    match error {
        CommitError::Object(s3v_objstore::Error::Capacity(message)) => {
            CommitError::Capacity(message)
        }
        CommitError::Object(s3v_objstore::Error::ObjectStorage { category, .. }) => {
            CommitError::Object(redacted_provider_error(category))
        }
        other => other,
    }
}
fn expired() -> CommitError {
    CommitError::GenerationConflict
}

pub(super) struct InventoryBudget(Mutex<SlotInventoryUsage>);

impl InventoryBudget {
    #[cfg(test)]
    pub(super) fn new_for_test() -> Self {
        Self(Mutex::new(SlotInventoryUsage::default()))
    }

    fn finish(&self) -> Result<SlotInventoryUsage> {
        self.0
            .lock()
            .map(|usage| *usage)
            .map_err(|_| CommitError::Dependency("native inventory read accounting".into()))
    }

    fn charge(&self, key: &str, bytes: u64) -> Result<()> {
        s3v_objstore::StorageReadObserver::observe_storage_read(self, key, bytes)
            .map_err(Into::into)
    }

    fn charge_metadata(&self, row: &ObjectMeta) -> Result<()> {
        self.charge(row.location.as_ref(), metadata_bytes(row)?)
    }

    fn charge_usage(&self, delta: SlotInventoryUsage) -> Result<()> {
        let mut usage = self
            .0
            .lock()
            .map_err(|_| bad("inventory accounting lock"))?;
        let next = SlotInventoryUsage {
            rows: usage.rows.checked_add(delta.rows).ok_or_else(capacity)?,
            bytes: usage.bytes.checked_add(delta.bytes).ok_or_else(capacity)?,
        };
        if !next.valid() {
            return Err(capacity());
        }
        *usage = next;
        Ok(())
    }

    // A decoded page is copied into each returned Root, including on an exact
    // reference cache hit. Charge that expansion before copying any rows.
    pub(super) fn charge_expansion(&self, rows: usize, bytes: usize) -> Result<()> {
        let mut usage = self
            .0
            .lock()
            .map_err(|_| bad("inventory accounting lock"))?;
        let next = SlotInventoryUsage {
            rows: usage.rows.checked_add(rows as u64).ok_or_else(capacity)?,
            bytes: usage.bytes.checked_add(bytes as u64).ok_or_else(capacity)?,
        };
        if !next.valid() {
            return Err(capacity());
        }
        *usage = next;
        Ok(())
    }
}

impl s3v_objstore::StorageReadObserver for InventoryBudget {
    fn observe_storage_read(&self, _key: &str, bytes: u64) -> s3v_objstore::Result<()> {
        let mut usage = self.0.lock().map_err(|_| {
            s3v_objstore::Error::Dependency("native inventory read accounting".into())
        })?;
        if usage.try_charge_scan(bytes) {
            Ok(())
        } else {
            Err(s3v_objstore::Error::Capacity(
                "native recovery inventory scan".into(),
            ))
        }
    }
}

fn modified_ms(row: &ObjectMeta) -> Result<u64> {
    row.last_modified
        .timestamp_millis()
        .try_into()
        .map_err(|_| bad("native inventory timestamp"))
}

impl SlotRuntime {
    async fn within_inventory_deadline<T>(
        &self,
        deadline_ms: u64,
        work: impl Future<Output = Result<T>> + Send,
    ) -> Result<T>
    where
        T: Send,
    {
        let now = self.clock.now_ms()?;
        if now >= deadline_ms {
            return Err(expired());
        }
        let remaining = Duration::from_millis(deadline_ms - now);
        let result = tokio::time::timeout(remaining, work)
            .await
            .map_err(|_| expired())??;
        if self.clock.now_ms()? >= deadline_ms {
            Err(expired())
        } else {
            Ok(result)
        }
    }

    pub(super) fn inventory_clock(&self) -> Result<u64> {
        self.clock.now_ms()
    }

    pub(super) fn inventory_deadline(&self) -> Result<u64> {
        self.clock
            .now_ms()?
            .checked_add(SLOT_INVENTORY_TTL_MS)
            .ok_or_else(|| CommitError::Capacity("native inventory deadline".into()))
    }

    fn coordination_prefix(&self, tenant: &str, kind: &str) -> Result<Path> {
        layout::validate_coordination_namespace(self.namespace())?;
        layout::validate_index_id(&IndexId {
            tenant: tenant.into(),
            index: "inventory".into(),
        })?;
        if !matches!(kind, "head" | "slot-control" | "requests") {
            return Err(CommitError::Invalid("inventory listing kind".into()));
        }
        let base = format!(
            "s3search-coordination/v1/{}/{tenant}/{kind}",
            self.namespace()
        );
        layout::checked_path(&base)?;
        Ok(Path::from(format!("{base}/")))
    }

    pub(super) async fn verify_slot_namespace(&self, tenant: &str) -> Result<()> {
        let deadline = self.inventory_deadline()?;
        self.within_inventory_deadline(deadline, async {
            self.reject_legacy_metadata(tenant, &mut SlotInventoryUsage::default())
                .await
        })
        .await
        .map_err(sanitize_inventory_error)
    }

    async fn reject_legacy_metadata(
        &self,
        tenant: &str,
        budget: &mut SlotInventoryUsage,
    ) -> Result<()> {
        let prefix = self.coordination_prefix(tenant, "head")?;
        let (_, rows) = self.metadata_page(&prefix, &prefix, budget).await?;
        if rows.is_empty() {
            Ok(())
        } else {
            Err(CommitError::AlreadyExists)
        }
    }

    /// Return at most 64 sorted rows and whether another row was observed.
    /// The next offset is the last returned key, so an injected row behind a
    /// cursor requires the confirmation pass before claiming completeness.
    async fn metadata_page(
        &self,
        prefix: &Path,
        after: &Path,
        budget: &mut SlotInventoryUsage,
    ) -> Result<(Option<Path>, Vec<ObjectMeta>)> {
        self.metadata_page_with(prefix, after, |row| charge_metadata(budget, row))
            .await
    }

    pub(super) async fn metadata_page_with<F>(
        &self,
        prefix: &Path,
        after: &Path,
        mut charge: F,
    ) -> Result<(Option<Path>, Vec<ObjectMeta>)>
    where
        F: FnMut(&ObjectMeta) -> Result<()> + Send,
    {
        let mut stream = self
            .blobs
            .inventory_list_with_offset(Some(prefix), after)
            .await
            .map_err(|error| match error {
                s3v_objstore::Error::Capacity(message) => CommitError::Capacity(message),
                other => CommitError::Object(other),
            })?;
        let mut rows: Vec<ObjectMeta> = Vec::with_capacity(SLOT_INVENTORY_PAGE_SIZE);
        let mut next = None;
        let mut previous: Option<String> = None;
        while let Some(row) = stream
            .try_next()
            .await
            .map_err(|_| redacted_provider_error("native inventory listing"))?
        {
            let key = row.location.as_ref();
            if !key.starts_with(prefix.as_ref())
                || key.len() <= prefix.as_ref().len()
                || key <= after.as_ref()
                || previous.as_ref().is_some_and(|prior| prior.as_str() >= key)
            {
                return Err(bad("native inventory listing order or scope"));
            }
            charge(&row)?;
            previous = Some(key.into());
            if rows.len() == SLOT_INVENTORY_PAGE_SIZE {
                // The look-ahead proves another page exists, but this exclusive
                // cursor must be the last returned row or exactly one row is lost.
                next = rows.last().map(|row| row.location.clone());
                break;
            }
            rows.push(row);
        }
        Ok((next, rows))
    }

    fn control_index(&self, tenant: &str, key: &str) -> Result<IndexId> {
        let parts = key.split('/').collect::<Vec<_>>();
        let [
            "s3search-coordination",
            "v1",
            namespace,
            actual_tenant,
            "slot-control",
            index,
        ] = parts.as_slice()
        else {
            return Err(bad("native inventory control path"));
        };
        if self.namespace() != *namespace || tenant != *actual_tenant {
            return Err(CommitError::Unauthorized);
        }
        let id = IndexId {
            tenant: tenant.into(),
            index: (*index).into(),
        };
        let expected = layout::coordination_context(
            self.namespace(),
            &id,
            layout::CoordinationKind::SlotControl,
        )
        .map_err(|_| bad("native inventory index identity"))?;
        if expected.object_key != key {
            return Err(bad("native inventory control path"));
        }
        Ok(id)
    }

    fn resource_after(&self, tenant: &str, after: &str) -> Result<Path> {
        let context = layout::coordination_context(
            self.namespace(),
            &IndexId {
                tenant: tenant.into(),
                index: after.into(),
            },
            layout::CoordinationKind::SlotControl,
        )?;
        Ok(Path::from(context.object_key.as_str()))
    }

    /// Fetch one page, retaining the caller's absolute deadline and usage.
    /// A caller-visible complete inventory still requires a verification walk.
    pub(super) async fn inventory_resource_page(
        &self,
        tenant: &str,
        after: Option<&str>,
        deadline_ms: u64,
        budget: &mut SlotInventoryUsage,
    ) -> Result<SlotInventoryPage<SlotInventoryResource>> {
        if !budget.valid() {
            return Err(capacity());
        }
        self.within_inventory_deadline(deadline_ms, async {
            self.reject_legacy_metadata(tenant, budget).await?;
            let prefix = self.coordination_prefix(tenant, "slot-control")?;
            let offset = match after {
                Some(after) => self.resource_after(tenant, after)?,
                None => prefix.clone(),
            };
            let (next, rows) = self.metadata_page(&prefix, &offset, budget).await?;
            let ids = rows
                .iter()
                .map(|row| self.control_index(tenant, row.location.as_ref()))
                .collect::<Result<Vec<_>>>()?;
            let next_after = next
                .filter(|_| !ids.is_empty())
                .and_then(|_| ids.last().map(|id| id.index.clone()));
            let resources = self.load_inventory_resources(ids, budget).await?;
            Ok(SlotInventoryPage {
                items: resources,
                next_after,
                usage: *budget,
            })
        })
        .await
    }

    fn inventory_load_concurrency(&self) -> usize {
        let (active, _pending) = self.blobs.io_budget().capacity();
        active.clamp(1, INVENTORY_LOAD_MAX_CONCURRENCY)
    }

    async fn load_inventory_resources(
        &self,
        ids: Vec<IndexId>,
        budget: &mut SlotInventoryUsage,
    ) -> Result<Vec<SlotInventoryResource>> {
        if ids.len() > SLOT_INVENTORY_MAX_RESOURCES {
            return Err(capacity());
        }
        let page_budget = InventoryBudget(Mutex::new(*budget));
        let concurrency = self.inventory_load_concurrency();
        let mut indexed = Vec::with_capacity(ids.len());
        let mut stream = futures::stream::iter(ids.into_iter().enumerate())
            .map(|(position, id)| {
                let page_budget = &page_budget;
                async move {
                    let mut local_budget = SlotInventoryUsage::default();
                    let loaded = self.load_rooted(&id, &mut local_budget).await?;
                    let resource = self.inventory_resource(&loaded, &mut local_budget)?;
                    page_budget.charge_usage(local_budget)?;
                    Ok::<_, CommitError>((position, resource))
                }
            })
            .buffer_unordered(concurrency);
        while let Some(item) = stream.next().await {
            indexed.push(item?);
        }
        indexed.sort_by_key(|(position, _)| *position);
        *budget = page_budget.finish()?;
        Ok(indexed.into_iter().map(|(_, resource)| resource).collect())
    }

    /// One full scan from the optional cursor. It intentionally is not labelled
    /// a complete inventory without a successful verify_metadata pass.
    pub(super) async fn inventory_resources_walk(
        &self,
        tenant: &str,
        after: Option<&str>,
        deadline_ms: u64,
        budget: &mut SlotInventoryUsage,
    ) -> Result<Vec<SlotInventoryResource>> {
        let mut items = Vec::new();
        let mut after = after.map(str::to_owned);
        loop {
            let page = self
                .inventory_resource_page(tenant, after.as_deref(), deadline_ms, budget)
                .await?;
            items.extend(page.items);
            if items.len() > SLOT_INVENTORY_MAX_RESOURCES {
                return Err(capacity());
            }
            let Some(next) = page.next_after else {
                return Ok(items);
            };
            after = Some(next);
        }
    }

    /// Repeated complete, independent scans detect observable drift, including
    /// insertion behind a consumed cursor. They are not a fleet-wide writer freeze.
    pub(super) async fn verify_metadata(
        &self,
        tenant: &str,
        deadline_ms: u64,
        budget: &mut SlotInventoryUsage,
    ) -> Result<Vec<SlotInventoryResource>> {
        self.within_inventory_deadline(deadline_ms, async {
            let first = self
                .inventory_resources_walk(tenant, None, deadline_ms, budget)
                .await?;
            let second = self
                .inventory_resources_walk(tenant, None, deadline_ms, budget)
                .await?;
            if first != second {
                return Err(CommitError::GenerationConflict);
            }
            Ok(first)
        })
        .await
    }

    /// A partially authenticated Root may name every selected object. Reread
    /// the control statement so that it cannot borrow a stale control revision
    /// as a complete, current recovery observation.
    async fn load_rooted(&self, id: &IndexId, budget: &mut SlotInventoryUsage) -> Result<Loaded> {
        let loaded = self.load(id).await?;
        let observed = self.selected(id).await?;
        let raw = observed
            .raw
            .as_ref()
            .ok_or_else(|| bad("native inventory requires live slot control"))?;
        if observed.control != loaded.selected.control
            || raw.bytes.as_ref() != loaded.selected.bytes()?.as_ref()
        {
            return Err(CommitError::GenerationConflict);
        }
        let control = layout::coordination_context(
            self.namespace(),
            id,
            layout::CoordinationKind::SlotControl,
        )
        .map_err(|_| bad("native inventory control path"))?;
        charge_body(budget, &control.object_key, raw.bytes.len() as u64)?;
        Ok(loaded)
    }

    fn inventory_resource(
        &self,
        loaded: &Loaded,
        budget: &mut SlotInventoryUsage,
    ) -> Result<SlotInventoryResource> {
        let id = &loaded.id;
        let state = &loaded.state;
        state.lifecycle.integrity(state)?;
        crate::validate_schema(&state.schema).map_err(|_| bad("native inventory schema"))?;
        if state.cursor > i64::MAX as u64
            || state.wal_floor > state.cursor
            || state
                .resource_retirement
                .as_ref()
                .is_some_and(|receipt| receipt.index != *id)
        {
            return Err(bad("native inventory coordination state"));
        }
        if state.quota_enrolled() {
            // There is no durable quota ledger on this adapter to enumerate.
            // That must not masquerade as a complete quota-free inventory.
            return Err(CommitError::Invalid(
                "native inventory requires complete durable quota enumeration".into(),
            ));
        }
        self.charge_root(loaded, budget)?;
        Ok(SlotInventoryResource {
            index: id.clone(),
            schema: state.schema.clone(),
            cursor: state.cursor,
            revision: state.revision,
            retirement: state.resource_retirement.clone(),
            quota_enrolled: state.quota_enrolled(),
            encryption_required: state.encryption_required,
        })
    }

    fn charge_root(&self, loaded: &Loaded, budget: &mut SlotInventoryUsage) -> Result<()> {
        let state = &loaded.state;
        state.lifecycle.integrity(state)?;
        crate::validate_schema(&state.schema).map_err(|_| bad("native inventory schema"))?;
        let cut = state
            .slot_cut
            .as_ref()
            .ok_or_else(|| bad("native inventory cut"))?;
        // `load_rooted` loads the immutable Root and rereads live control.
        // Each of those real selections authenticates the sealed cut through a
        // separate BlobStore GET, even when both select the same object.
        for _ in 0..2 {
            charge_body(budget, &cut.object.key, cut.object.bytes)?;
        }
        if let Some(raw) = &loaded.selected.raw {
            let control = layout::coordination_context(
                self.namespace(),
                &loaded.id,
                layout::CoordinationKind::SlotControl,
            )
            .map_err(|_| bad("native inventory control path"))?;
            charge_body(budget, &control.object_key, raw.bytes.len() as u64)?;
        }
        let root = loaded
            .selected
            .control
            .root
            .as_ref()
            .ok_or_else(|| bad("native inventory Root is missing"))?;
        charge_body(budget, &root.object.key, root.object.bytes)?;
        for page in &loaded.retirement_pages {
            charge_body(budget, &page.key, page.bytes)?;
        }
        Ok(())
    }

    pub(super) async fn inventory_requests(
        &self,
        id: &IndexId,
        deadline_ms: u64,
        budget: &mut SlotInventoryUsage,
    ) -> Result<Vec<SlotInventoryRequest>> {
        if !budget.valid() {
            return Err(capacity());
        }
        self.within_inventory_deadline(deadline_ms, self.inventory_requests_once(id, budget))
            .await
    }

    async fn inventory_requests_once(
        &self,
        id: &IndexId,
        budget: &mut SlotInventoryUsage,
    ) -> Result<Vec<SlotInventoryRequest>> {
        let loaded = self.load_rooted(id, budget).await?;
        self.charge_root(&loaded, budget)?;
        let prefix = self.request_prefix(id)?;
        let mut after = Path::from(prefix.as_ref());
        let mut raw_keys = Vec::new();
        loop {
            let (next, rows) = self.metadata_page(&prefix, &after, budget).await?;
            raw_keys.extend(rows.into_iter().map(|row| row.location.to_string()));
            let Some(next) = next else { break };
            after = next;
            if raw_keys.len() as u64 > SLOT_INVENTORY_MAX_ROWS {
                return Err(capacity());
            }
        }
        let mut requests = Vec::with_capacity(raw_keys.len());
        let mut historical = Vec::new();
        let mut historical_bytes = 0;
        for key in raw_keys {
            let Some(context) = self.request_context_key(id, &key)? else {
                continue;
            };
            let (raw, record) = self
                .request_context(id, &loaded.state.schema, context)
                .await?
                .ok_or_else(|| bad("request disappeared during native inventory"))?;
            charge_body(budget, &key, raw.bytes.len() as u64)?;
            requests.push(
                self.request_inventory_item(
                    &loaded,
                    record,
                    budget,
                    &mut historical,
                    &mut historical_bytes,
                )
                .await?,
            );
        }
        requests.sort_by(|a, b| a.request_id.cmp(&b.request_id));
        let mut seen = BTreeSet::new();
        if !requests
            .iter()
            .all(|record| seen.insert(record.request_id.clone()))
        {
            return Err(bad("duplicate native request identity"));
        }
        Ok(requests)
    }

    fn request_prefix(&self, id: &IndexId) -> Result<Path> {
        let prefix = self.coordination_prefix(&id.tenant, "requests")?;
        let base = format!("{}/{}", prefix.as_ref(), id.index);
        layout::checked_path(&base).map_err(|_| bad("native request inventory prefix"))?;
        Ok(Path::from(format!("{base}/")))
    }

    fn request_context_key(
        &self,
        id: &IndexId,
        key: &str,
    ) -> Result<Option<layout::ScopedContext>> {
        let prefix = format!("{}/", self.request_prefix(id)?.as_ref());
        let Some(digest) = key.strip_prefix(&prefix) else {
            // `Path` has no trailing delimiter; another index may share this
            // name as a prefix. Its listing rows were charged, not treated as
            // this index's request evidence.
            return Ok(None);
        };
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(bad("native request inventory path"));
        }
        if !layout::valid_coordination_context(id, key) {
            return Err(CommitError::Unauthorized);
        }
        Ok(Some(layout::ScopedContext {
            index: id.clone(),
            object_key: key.into(),
        }))
    }

    async fn request_inventory_item(
        &self,
        loaded: &Loaded,
        record: s3v_proto::RequestRecord,
        budget: &mut SlotInventoryUsage,
        historical: &mut Vec<(SlotCutIdentity, SealedCut)>,
        historical_bytes: &mut usize,
    ) -> Result<SlotInventoryRequest> {
        let (plan, slot, identity) = match &record.decision {
            RequestDecision::Committed {
                plan,
                slot,
                sealed_cut,
            } => (plan, slot, sealed_cut),
            RequestDecision::Committing {
                plan,
                slot,
                sealed_cut,
            } if sealed_cut == &loaded.selected.control.sealed_cut
                && Self::sealed_slot(&loaded.selected.cut, plan) == Some(slot) =>
            {
                (plan, slot, sealed_cut)
            }
            _ => return Err(bad("uncommitted native request membership")),
        };
        let prior_count = historical.len();
        let cut = self
            .evidence_cut(loaded, identity, historical, historical_bytes)
            .await?;
        if historical.len() != prior_count {
            // The helper fetches only a new historical reference. Cache hits and
            // the selected cut reuse providers already charged by this scan.
            charge_body(budget, &identity.object.key, identity.object.bytes)?;
        }
        self.verify_receipt_cut(loaded, plan, slot, identity, &cut)?;
        Ok(SlotInventoryRequest {
            request_id: record.request_id,
            digest: record.batch_digest,
            token: plan.token.clone(),
        })
    }

    /// A complete per-index physical observation, not reachability or
    /// deletion authority. One budget covers metadata, control, and body reads.
    pub(super) async fn inventory_physical(
        &self,
        id: &IndexId,
        deadline_ms: u64,
        budget: &mut SlotInventoryUsage,
    ) -> Result<SlotPhysicalInventory> {
        if !budget.valid() {
            return Err(capacity());
        }
        self.within_inventory_deadline(deadline_ms, async {
            let accounting = Arc::new(InventoryBudget(Mutex::new(*budget)));
            let reader = self.inventory_reader(accounting.clone())?;
            let mut inventory = reader.physical_once(id, &accounting).await?;
            inventory.usage = accounting.finish()?;
            *budget = inventory.usage;
            Ok(inventory)
        })
        .await
        .map_err(sanitize_inventory_error)
    }

    async fn physical_roots(
        &self,
        id: &IndexId,
        schema: &s3v_proto::IndexSchema,
        selected: &SlotRootIdentity,
        rows: &[ObjectMeta],
    ) -> Result<Vec<SlotRootObservation>> {
        let mut roots = Vec::with_capacity(rows.len());
        for row in rows {
            let mut root = self.load_root_object(id, row.location.as_ref()).await?;
            root.selected = root.root == *selected;
            if root.state.schema != *schema || root.state.slot_cut.is_none() {
                return Err(bad("physical Root schema or cut"));
            }
            root.state.lifecycle.integrity(&root.state)?;
            roots.push(root);
        }
        if roots.iter().filter(|root| root.selected).count() != 1 {
            return Err(bad("physical Root selection"));
        }
        Ok(roots)
    }

    async fn physical_cuts(
        &self,
        id: &IndexId,
        schema: &s3v_proto::IndexSchema,
        roots: &[SlotRootObservation],
        rows: &[ObjectMeta],
    ) -> Result<Vec<SlotCutObservation>> {
        let mut cuts = Vec::with_capacity(rows.len());
        for row in rows {
            let mut cut = self
                .load_cut_object(id, schema, row.location.as_ref())
                .await?;
            cut.last_modified_ms = modified_ms(row)?;
            cuts.push(cut);
        }
        let by_key = cuts
            .iter()
            .map(|cut| (cut.identity.object.key.as_str(), cut))
            .collect::<BTreeMap<_, _>>();
        for root in roots {
            let identity = root
                .state
                .slot_cut
                .as_ref()
                .ok_or_else(|| bad("physical Root cut"))?;
            let Some(actual) = by_key.get(identity.object.key.as_str()) else {
                return Err(bad("physical Root cut is absent"));
            };
            if actual.identity != *identity || actual.cut != root.cut {
                return Err(bad("physical Root cut changed"));
            }
        }
        Ok(cuts)
    }

    async fn physical_slots(
        &self,
        id: &IndexId,
        schema: &s3v_proto::IndexSchema,
        roots: &[SlotRootObservation],
        cuts: &[SlotCutObservation],
        rows: &[ObjectMeta],
    ) -> Result<Vec<SlotObjectObservation>> {
        let mut slots = Vec::with_capacity(rows.len());
        for row in rows {
            let key = row.location.as_ref();
            let (object, body) = self
                .blobs
                .observe_object(key.into())
                .await?
                .ok_or_else(|| bad("physical slot disappeared"))?;
            let record = s3v_format::slot::decode_slot(&body, id, schema, key)
                .map_err(crate::slot_claim::codec)?;
            let ordinal = match &record {
                SlotRecord::Data(data) => data.plan.header.slot,
                SlotRecord::Fence(fence) => fence.header.slot,
            };
            let referenced_by_roots = roots
                .iter()
                .filter(|root| {
                    control::cut_members(&root.cut).iter().any(|member| {
                        let reference = match member {
                            CutMember::Fence { object, .. } | CutMember::Data { object, .. } => {
                                object
                            }
                        };
                        reference == &object
                    })
                })
                .map(|root| root.root.clone())
                .collect();
            slots.push(SlotObjectObservation {
                ordinal,
                object,
                record,
                referenced_by_roots,
                last_modified_ms: modified_ms(row)?,
            });
        }
        let by_key = slots
            .iter()
            .map(|slot| (slot.object.key.as_str(), slot))
            .collect::<BTreeMap<_, _>>();
        for cut in cuts {
            for member in control::cut_members(&cut.cut) {
                let object = match member {
                    CutMember::Fence { object, .. } | CutMember::Data { object, .. } => object,
                };
                let observation = by_key
                    .get(object.key.as_str())
                    .ok_or_else(|| bad("physical cut references a missing slot"))?;
                let matches = match (member, &observation.record) {
                    (CutMember::Fence { fence, .. }, SlotRecord::Fence(actual)) => fence == actual,
                    (CutMember::Data { plan, .. }, SlotRecord::Data(actual)) => {
                        plan == &actual.plan
                    }
                    _ => false,
                };
                if observation.object != *object || !matches {
                    return Err(bad("physical cut differs from its slot"));
                }
            }
        }
        Ok(slots)
    }

    async fn physical_archives(
        &self,
        id: &IndexId,
        families: &[(layout::SlotObjectFamily, Vec<ObjectMeta>)],
    ) -> Result<(Vec<SlotJobObservation>, Vec<SlotTicketObservation>)> {
        let mut jobs = Vec::new();
        for row in Self::physical_rows(families, layout::SlotObjectFamily::Jobs) {
            let (object, record) = self.load_job_object(id, row.location.as_ref()).await?;
            jobs.push(SlotJobObservation {
                object,
                record,
                last_modified_ms: modified_ms(row)?,
            });
        }
        let mut tickets = Vec::new();
        for row in Self::physical_rows(families, layout::SlotObjectFamily::Tickets) {
            let (object, record) = self.load_ticket_object(id, row.location.as_ref()).await?;
            tickets.push(SlotTicketObservation {
                object,
                record,
                last_modified_ms: modified_ms(row)?,
            });
        }
        Ok((jobs, tickets))
    }

    async fn physical_recovery_captures(
        &self,
        id: &IndexId,
        roots: &[SlotRootObservation],
        cuts: &[SlotCutObservation],
    ) -> Result<(Vec<SlotRecoveryObservation>, Vec<SlotRecoveryHistoryPage>)> {
        let selected = roots
            .iter()
            .find(|root| root.selected)
            .ok_or_else(|| bad("physical recovery Root"))?;
        let Some(projection) = selected.recovery.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let replay = self.replay_recovery_history(id, projection).await?;
        let mut records = replay.released;
        records.extend(
            projection
                .active
                .iter()
                .map(|(point, record)| (point.clone(), record.clone())),
        );
        let mut captures = Vec::with_capacity(records.len());
        for record in records.values() {
            let capture = self
                .read_recovery_record_checked(record, record.hold.released)
                .await?;
            let manifest: SlotRecoveryCaptureManifest =
                serde_json::from_slice(&self.blobs.get(&record.archive).await?)
                    .map_err(|_| bad("physical recovery manifest"))?;
            let source_root = roots.iter().find(|root| root.root == manifest.source_root);
            if source_root.is_none()
                && roots
                    .iter()
                    .any(|root| root.root.object.key == manifest.source_root.object.key)
            {
                return Err(bad("physical recovery source Root object identity"));
            }
            let source_root = source_root.ok_or_else(|| {
                CommitError::Corrupt(format!(
                    "physical recovery source Root {} at {} is absent",
                    manifest.source_root.root_id, manifest.source_root.object.key
                ))
            })?;
            let source_cut = cuts
                .iter()
                .find(|cut| cut.identity == capture.source.control.sealed_cut)
                .ok_or_else(|| bad("physical recovery source cut"))?;
            if manifest.index != *id
                || manifest.point_id != record.hold.point_id
                || manifest.source_root != record.source_root
                || capture.source.control.root.as_ref() != Some(&source_root.root)
                || source_cut.cut != capture.source.cut
            {
                return Err(bad("physical recovery provenance"));
            }
            captures.push(SlotRecoveryObservation {
                record: record.clone(),
                capture,
                manifest,
                released: record.hold.released,
            });
        }
        let history = replay.pages.into_iter().map(|(_, page)| page).collect();
        Ok((captures, history))
    }

    async fn physical_recovery_artifacts(
        &self,
        id: &IndexId,
        rows: &[ObjectMeta],
    ) -> Result<Vec<SlotRecoveryArtifactObservation>> {
        let prefix = layout::slot_object_prefix(id, layout::SlotObjectFamily::Recovery)?;
        let mut artifacts = Vec::with_capacity(rows.len());
        for row in rows {
            let key = row.location.as_ref();
            let (object, _body) = self
                .blobs
                .observe_object(key.into())
                .await?
                .ok_or_else(|| bad("physical recovery artifact disappeared"))?;
            let kind = match key
                .strip_prefix(&prefix)
                .and_then(|key| key.split('/').next())
            {
                Some("captures") => SlotRecoveryArtifactKind::Capture,
                Some("pages") => SlotRecoveryArtifactKind::Page,
                Some("history") => SlotRecoveryArtifactKind::History,
                _ => return Err(bad("physical recovery artifact family")),
            };
            s3v_format::slot::validate_immutable_reference(id, &object, key)
                .map_err(crate::slot_claim::codec)?;
            artifacts.push(SlotRecoveryArtifactObservation {
                object,
                kind,
                last_modified_ms: modified_ms(row)?,
            });
        }
        Ok(artifacts)
    }

    async fn physical_retirement_pages(
        &self,
        id: &IndexId,
        roots: &[SlotRootObservation],
        rows: &[ObjectMeta],
    ) -> Result<Vec<SlotRetirementPageObservation>> {
        let mut expected = BTreeMap::new();
        for root in roots {
            for page in &root.retirement_pages {
                let (reference, owners) = expected
                    .entry(page.key.as_str())
                    .or_insert_with(|| (page, Vec::new()));
                if *reference != page {
                    return Err(bad("conflicting retirement page identities"));
                }
                owners.push(root.root.clone());
            }
        }
        let mut pages = Vec::with_capacity(rows.len());
        for row in rows {
            let key = row.location.as_ref();
            let (object, referenced_by_roots) = match expected.remove(key) {
                // Hydration already verified these exact ciphertext bytes during
                // this scan, between its two physical membership observations.
                Some((reference, owners)) if reference.bytes == row.size => {
                    (reference.clone(), owners)
                }
                Some(_) => return Err(bad("physical retirement page identity")),
                None => {
                    let (object, body) = self
                        .blobs
                        .observe_object(key.into())
                        .await?
                        .ok_or_else(|| bad("physical retirement page disappeared"))?;
                    super::slots::validate_retirement_page(id, key, &body)?;
                    (object, Vec::new())
                }
            };
            pages.push(SlotRetirementPageObservation {
                object,
                referenced_by_roots,
                last_modified_ms: modified_ms(row)?,
            });
        }
        if !expected.is_empty() {
            return Err(bad("physical Root retirement page is missing"));
        }
        Ok(pages)
    }

    fn charge_physical_closure(
        &self,
        loaded: &Loaded,
        current: &SlotClosureObservation,
        accounting: &InventoryBudget,
    ) -> Result<()> {
        // observe_loaded rereads control after the request reads. BlobStore
        // accounting does not include that conditional-state read.
        let control = layout::coordination_context(
            self.namespace(),
            &loaded.id,
            layout::CoordinationKind::SlotControl,
        )?;
        let bytes = control::encode_control(&current.control, &loaded.id, &loaded.state.schema)
            .map_err(crate::slot_claim::codec)?;
        accounting.charge(&control.object_key, bytes.len() as u64)?;
        for record in current
            .requests
            .iter()
            .filter_map(|evidence| evidence.record.as_ref())
        {
            let bytes = s3v_format::slot::encode_request(record, &loaded.id, &loaded.state.schema)
                .map_err(crate::slot_claim::codec)?;
            let context = layout::request_coordination_context(
                self.namespace(),
                &loaded.id,
                &record.request_id,
            )?;
            accounting.charge(&context.object_key, bytes.len() as u64)?;
        }
        Ok(())
    }

    async fn physical_requests(
        &self,
        id: &IndexId,
        loaded: &Loaded,
        cuts: &[SlotCutObservation],
        slots: &[SlotObjectObservation],
        rows: &[ObjectMeta],
        accounting: &InventoryBudget,
    ) -> Result<Vec<SlotRequestObservation>> {
        let slots = slots
            .iter()
            .map(|slot| (slot.object.key.as_str(), slot))
            .collect::<BTreeMap<_, _>>();
        let cuts = cuts
            .iter()
            .map(|cut| (cut.identity.object.key.as_str(), cut))
            .collect::<BTreeMap<_, _>>();
        let mut requests = Vec::with_capacity(rows.len());
        for row in rows {
            let key = row.location.as_ref();
            let Some(context) = self.request_context_key(id, key)? else {
                // A neighboring index can share a request-name prefix. Its rows
                // remain charged, but never become this resource's evidence.
                continue;
            };
            let (raw, record) = self
                .request_context(id, &loaded.state.schema, context)
                .await?
                .ok_or_else(|| bad("physical request disappeared"))?;
            accounting.charge(key, raw.bytes.len() as u64)?;
            let key = layout::slot_key(id, record.plan().header.slot)?;
            let slot = slots
                .get(key.as_str())
                .ok_or_else(|| bad("physical request slot is missing"))?;
            if !matches!(&slot.record, SlotRecord::Data(data) if &data.plan == record.plan()) {
                return Err(bad("physical request differs from its slot"));
            }
            let mut receipt_proven = false;
            match &record.decision {
                RequestDecision::Planned { .. } => {}
                RequestDecision::Committing {
                    slot: receipt_slot,
                    sealed_cut,
                    ..
                } => {
                    if receipt_slot != &slot.object {
                        return Err(bad("physical request slot identity"));
                    }
                    let cut = cuts
                        .get(sealed_cut.object.key.as_str())
                        .ok_or_else(|| bad("physical request cut is missing"))?;
                    if cut.identity != *sealed_cut {
                        return Err(bad("physical request cut identity"));
                    }
                    // This candidate can belong to a newer sealed cut that lost
                    // control publication. It is evidence, never a receipt.
                }
                RequestDecision::Committed {
                    plan,
                    slot: receipt_slot,
                    sealed_cut,
                } => {
                    if receipt_slot != &slot.object {
                        return Err(bad("physical request slot identity"));
                    }
                    let cut = cuts
                        .get(sealed_cut.object.key.as_str())
                        .ok_or_else(|| bad("physical request cut is missing"))?;
                    if cut.identity != *sealed_cut {
                        return Err(bad("physical request cut identity"));
                    }
                    self.verify_receipt_cut(loaded, plan, receipt_slot, sealed_cut, &cut.cut)?;
                    receipt_proven = true;
                }
            }
            requests.push(SlotRequestObservation {
                object_key: row.location.to_string(),
                record,
                receipt_proven,
                last_modified_ms: modified_ms(row)?,
            });
        }
        Ok(requests)
    }

    async fn physical_once(
        &self,
        id: &IndexId,
        accounting: &InventoryBudget,
    ) -> Result<SlotPhysicalInventory> {
        use layout::SlotObjectFamily;
        let before = self.physical_families(id, accounting).await?;
        let loaded = self.physical_load_rooted(id, accounting).await?;
        if loaded.state.quota_enrolled() {
            return Err(CommitError::Invalid(
                "native physical inventory requires complete durable quota enumeration".into(),
            ));
        }
        let current = self.observe_loaded(&loaded).await?;
        self.charge_physical_closure(&loaded, &current, accounting)?;
        let request_rows = self.physical_request_rows(id, accounting).await?;
        let selected_root = loaded
            .selected
            .control
            .root
            .as_ref()
            .ok_or_else(|| bad("physical inventory requires a Root"))?;
        let roots = self
            .physical_roots(
                id,
                &loaded.state.schema,
                selected_root,
                Self::physical_rows(&before, SlotObjectFamily::Roots),
            )
            .await?;
        let cuts = self
            .physical_cuts(
                id,
                &loaded.state.schema,
                &roots,
                Self::physical_rows(&before, SlotObjectFamily::Cuts),
            )
            .await?;
        let slots = self
            .physical_slots(
                id,
                &loaded.state.schema,
                &roots,
                &cuts,
                Self::physical_rows(&before, SlotObjectFamily::Slots),
            )
            .await?;
        let (jobs, tickets) = self.physical_archives(id, &before).await?;
        let retirement_pages = self
            .physical_retirement_pages(
                id,
                &roots,
                Self::physical_rows(&before, SlotObjectFamily::Retirements),
            )
            .await?;
        let (captures, history) = self.physical_recovery_captures(id, &roots, &cuts).await?;
        let recovery_artifacts = self
            .physical_recovery_artifacts(
                id,
                Self::physical_rows(&before, SlotObjectFamily::Recovery),
            )
            .await?;
        let requests = self
            .physical_requests(id, &loaded, &cuts, &slots, &request_rows, accounting)
            .await?;

        // Repeat only metadata, not every large archive body. This detects
        // insertion, deletion and provider-observable metadata changes without
        // turning another full body pass into a prerequisite for completion.
        let after = self.physical_families(id, accounting).await?;
        let final_requests = self.physical_request_rows(id, accounting).await?;
        if before != after || request_rows != final_requests {
            return Err(CommitError::GenerationConflict);
        }
        let selected = self.selected(id).await?;
        let raw = selected
            .raw
            .as_ref()
            .ok_or_else(|| bad("physical final control"))?;
        if selected.control != loaded.selected.control
            || raw.bytes.as_ref() != loaded.selected.bytes()?.as_ref()
        {
            return Err(CommitError::GenerationConflict);
        }
        let control = layout::coordination_context(
            self.namespace(),
            id,
            layout::CoordinationKind::SlotControl,
        )?;
        accounting.charge(&control.object_key, raw.bytes.len() as u64)?;
        Ok(SlotPhysicalInventory {
            index: id.clone(),
            current,
            roots,
            cuts,
            slots,
            jobs,
            tickets,
            retirement_pages,
            captures,
            history,
            recovery_artifacts,
            requests,
            usage: accounting.finish()?,
        })
    }

    async fn physical_load_rooted(
        &self,
        id: &IndexId,
        accounting: &InventoryBudget,
    ) -> Result<Loaded> {
        let loaded = self.load(id).await?;
        let observed = self.selected(id).await?;
        let raw = observed
            .raw
            .as_ref()
            .ok_or_else(|| bad("native physical inventory requires live control"))?;
        if observed.control != loaded.selected.control
            || raw.bytes.as_ref() != loaded.selected.bytes()?.as_ref()
        {
            return Err(CommitError::GenerationConflict);
        }
        let control = layout::coordination_context(
            self.namespace(),
            id,
            layout::CoordinationKind::SlotControl,
        )?;
        for value in [loaded.selected.raw.as_ref(), Some(raw)]
            .into_iter()
            .flatten()
        {
            accounting.charge(&control.object_key, value.bytes.len() as u64)?;
        }
        Ok(loaded)
    }

    async fn physical_families(
        &self,
        id: &IndexId,
        accounting: &InventoryBudget,
    ) -> Result<Vec<(layout::SlotObjectFamily, Vec<ObjectMeta>)>> {
        use layout::SlotObjectFamily::*;
        let families = [Roots, Cuts, Slots, Jobs, Tickets, Recovery, Retirements];
        let mut observations = Vec::with_capacity(families.len());
        for family in families {
            let prefix = Path::from(layout::slot_object_prefix(id, family)?);
            let mut after = prefix.clone();
            let mut rows = Vec::new();
            loop {
                let (next, page) = self
                    .metadata_page_with(&prefix, &after, |row| accounting.charge_metadata(row))
                    .await?;
                rows.extend(page);
                let Some(next) = next else { break };
                after = next;
            }
            observations.push((family, rows));
        }
        Ok(observations)
    }

    fn physical_rows(
        families: &[(layout::SlotObjectFamily, Vec<ObjectMeta>)],
        expected: layout::SlotObjectFamily,
    ) -> &[ObjectMeta] {
        families
            .iter()
            .find(|(family, _)| *family == expected)
            .map(|(_, rows)| rows.as_slice())
            .expect("all physical families are declared")
    }

    async fn physical_request_rows(
        &self,
        id: &IndexId,
        accounting: &InventoryBudget,
    ) -> Result<Vec<ObjectMeta>> {
        let prefix = self.request_prefix(id)?;
        let mut after = Path::from(prefix.as_ref());
        let mut rows = Vec::new();
        loop {
            let (next, page) = self
                .metadata_page_with(&prefix, &after, |row| accounting.charge_metadata(row))
                .await?;
            for row in page {
                if self
                    .request_context_key(id, row.location.as_ref())?
                    .is_some()
                {
                    rows.push(row);
                }
            }
            let Some(next) = next else { return Ok(rows) };
            after = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use s3v_proto::SLOT_INVENTORY_MAX_BYTES;

    async fn rooted_fixture() -> (SlotRuntime, IndexId) {
        let runtime = SlotRuntime::new(
            Arc::new(object_store::memory::InMemory::new()),
            "inventory_read_accounting",
            None,
            false,
        )
        .unwrap();
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        runtime
            .create_index(
                &id,
                &s3v_proto::IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: s3v_proto::Metric::Euclidean,
                },
            )
            .await
            .unwrap();
        (runtime, id)
    }

    #[test]
    fn repeated_retirement_page_expansion_obeys_both_scan_limits() {
        let budget = InventoryBudget(Mutex::new(SlotInventoryUsage {
            rows: SLOT_INVENTORY_MAX_ROWS - 2,
            bytes: SLOT_INVENTORY_MAX_BYTES - 100,
        }));
        budget.charge_expansion(1, 50).unwrap();
        let remaining = budget.finish().unwrap();
        for (rows, bytes) in [(2, 50), (1, 51)] {
            assert!(matches!(
                budget.charge_expansion(rows, bytes),
                Err(CommitError::Capacity(_))
            ));
            assert_eq!(budget.finish().unwrap(), remaining);
        }
        budget.charge_expansion(1, 50).unwrap();
        assert_eq!(budget.finish().unwrap().bytes, SLOT_INVENTORY_MAX_BYTES);
        assert_eq!(budget.finish().unwrap().rows, SLOT_INVENTORY_MAX_ROWS);
    }

    #[tokio::test]
    async fn physical_reader_charges_each_actual_cut_and_root_read() {
        let (runtime, id) = rooted_fixture().await;
        let schema = runtime.schema(&id).await.unwrap();
        let budget = Arc::new(InventoryBudget(Mutex::new(SlotInventoryUsage::default())));
        let reader = runtime.inventory_reader(budget.clone()).unwrap();
        let selected = reader.selected(&id).await.unwrap();
        let cut_bytes = selected.control.sealed_cut.object.bytes;
        let root_bytes = selected.control.root.as_ref().unwrap().object.bytes;
        assert!(cut_bytes > 0 && root_bytes > 0);
        assert_eq!(
            budget.finish().unwrap(),
            SlotInventoryUsage {
                rows: 1,
                bytes: cut_bytes,
            }
        );

        // Immutable recovery-source authentication uses this separate claims
        // path but must charge through the same real immutable-read budget.
        let reconstructed = reader
            .claims
            .decoded_control(&id, &schema, selected.control.clone())
            .await
            .unwrap();
        assert!(reconstructed.raw.is_none());
        assert_eq!(
            budget.finish().unwrap(),
            SlotInventoryUsage {
                rows: 2,
                bytes: cut_bytes * 2,
            }
        );

        let loaded = reader.load(&id).await.unwrap();
        assert_eq!(loaded.state.schema, schema);
        assert_eq!(
            budget.finish().unwrap(),
            SlotInventoryUsage {
                rows: 4,
                bytes: cut_bytes * 3 + root_bytes,
            }
        );

        // Exhausted byte accounting rejects the actual cut read and preserves
        // the public typed capacity outcome through the inventory facade.
        let exhausted = Arc::new(InventoryBudget(Mutex::new(SlotInventoryUsage {
            rows: 0,
            bytes: SLOT_INVENTORY_MAX_BYTES,
        })));
        let reader = runtime.inventory_reader(exhausted).unwrap();
        let Err(error) = reader.selected(&id).await else {
            panic!("exhausted byte accounting accepted a sealed cut");
        };
        assert!(matches!(
            sanitize_inventory_error(error),
            CommitError::Capacity(_)
        ));
    }

    #[tokio::test]
    async fn rooted_inventory_charges_both_control_selections_exactly() {
        let (runtime, id) = rooted_fixture().await;
        let mut usage = SlotInventoryUsage::default();
        let loaded = runtime.load_rooted(&id, &mut usage).await.unwrap();
        runtime.charge_root(&loaded, &mut usage).unwrap();

        // Both resource and request inventories call load_rooted and then
        // charge_root: two actual cut GETs, one Root GET, and two conditional
        // control bodies. Manual charges also include canonical key bytes,
        // unlike the physical reader's observed body-only accounting above.
        // This expected value is independent of prior usage.
        let cut = &loaded.state.slot_cut.as_ref().unwrap().object;
        let root = &loaded.selected.control.root.as_ref().unwrap().object;
        let control_key = layout::coordination_context(
            runtime.namespace(),
            &id,
            layout::CoordinationKind::SlotControl,
        )
        .expect("test control path")
        .object_key;
        let cut_charge = cut.bytes + u64::try_from(cut.key.len()).unwrap();
        let root_charge = root.bytes + u64::try_from(root.key.len()).unwrap();
        let control_charge = u64::try_from(loaded.selected.bytes().unwrap().len()).unwrap()
            + u64::try_from(control_key.len()).unwrap();
        assert_eq!(
            usage,
            SlotInventoryUsage {
                rows: 5,
                bytes: cut_charge * 2 + root_charge + control_charge * 2,
            }
        );
    }

    struct TokioClock {
        origin: tokio::time::Instant,
        base_ms: u64,
    }

    impl TokioClock {
        fn new() -> Self {
            Self {
                origin: tokio::time::Instant::now(),
                base_ms: 1_700_000_000_000,
            }
        }
    }

    impl super::super::Clock for TokioClock {
        fn now_ms(&self) -> Result<u64> {
            let elapsed_ms = u64::try_from(self.origin.elapsed().as_millis())
                .map_err(|_| CommitError::Capacity("test clock overflow".into()))?;
            self.base_ms
                .checked_add(elapsed_ms)
                .ok_or_else(|| CommitError::Capacity("test clock overflow".into()))
        }
    }

    struct InFlightGuard<'a> {
        current: &'a std::sync::atomic::AtomicUsize,
    }

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.current
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    struct DelayedInMemory {
        inner: object_store::memory::InMemory,
        latency_ms: std::sync::atomic::AtomicU64,
        in_flight: std::sync::atomic::AtomicUsize,
        peak_in_flight: std::sync::atomic::AtomicUsize,
    }

    impl DelayedInMemory {
        fn new() -> Self {
            Self {
                inner: object_store::memory::InMemory::new(),
                latency_ms: std::sync::atomic::AtomicU64::new(0),
                in_flight: std::sync::atomic::AtomicUsize::new(0),
                peak_in_flight: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn set_latency_ms(&self, ms: u64) {
            self.latency_ms
                .store(ms, std::sync::atomic::Ordering::SeqCst);
            self.peak_in_flight
                .store(0, std::sync::atomic::Ordering::SeqCst);
        }

        fn peak_in_flight(&self) -> usize {
            self.peak_in_flight
                .load(std::sync::atomic::Ordering::SeqCst)
        }

        fn enter(&self) -> InFlightGuard<'_> {
            let active = self
                .in_flight
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.peak_in_flight
                .fetch_max(active, std::sync::atomic::Ordering::SeqCst);
            InFlightGuard {
                current: &self.in_flight,
            }
        }

        async fn delay(&self) {
            let ms = self.latency_ms.load(std::sync::atomic::Ordering::SeqCst);
            if ms > 0 {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
        }
    }

    impl std::fmt::Debug for DelayedInMemory {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("DelayedInMemory")
        }
    }

    impl std::fmt::Display for DelayedInMemory {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("DelayedInMemory")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for DelayedInMemory {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            opts: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let _guard = self.enter();
            self.delay().await;
            self.inner.get_opts(location, opts).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            let ms = self.latency_ms.load(std::sync::atomic::Ordering::SeqCst);
            let stream = self.inner.list(prefix);
            if ms == 0 {
                return stream;
            }
            futures::stream::once(async move {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            })
            .filter_map(|_| async { None })
            .chain(stream)
            .boxed()
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.delay().await;
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }
    }

    async fn seeded_latency_runtime(
        count: usize,
        concurrency: usize,
    ) -> (Arc<DelayedInMemory>, SlotRuntime) {
        let store = Arc::new(DelayedInMemory::new());
        let io_budget = s3v_objstore::ImmutableIoBudget::with_concurrency(concurrency).unwrap();
        let mut runtime = SlotRuntime::new(store.clone(), "inventory_latency", None, false)
            .unwrap()
            .with_shared_io_budget(&io_budget);
        runtime.clock = Arc::new(TokioClock::new());
        let schema = s3v_proto::IndexSchema {
            version: 1,
            dimension: 2,
            metric: s3v_proto::Metric::Euclidean,
        };
        for ordinal in 0..count {
            let id = IndexId {
                tenant: "tenant".into(),
                index: format!("idx-{ordinal:04}"),
            };
            runtime.create_index(&id, &schema).await.unwrap();
        }
        (store, runtime)
    }

    #[tokio::test(start_paused = true)]
    async fn verify_metadata_completes_1024_resources_under_latency_with_bounded_concurrency() {
        let cases = [
            (
                "default_concurrency_8_at_10ms",
                s3v_objstore::ImmutableIoBudget::DEFAULT_CONCURRENCY,
                10u64,
                8usize,
            ),
            ("max_concurrency_16_at_20ms", 16usize, 20u64, 16usize),
        ];
        for (name, concurrency, latency_ms, expected_cap) in cases {
            let (store, runtime) =
                seeded_latency_runtime(SLOT_INVENTORY_MAX_RESOURCES, concurrency).await;
            store.set_latency_ms(latency_ms);
            let started = tokio::time::Instant::now();
            let deadline = runtime.inventory_deadline().unwrap();
            let mut usage = SlotInventoryUsage::default();
            let resources = runtime
                .verify_metadata("tenant", deadline, &mut usage)
                .await
                .unwrap_or_else(|err| panic!("{name}: verify_metadata failed: {err:?}"));
            let elapsed = started.elapsed();
            assert_eq!(resources.len(), SLOT_INVENTORY_MAX_RESOURCES, "{name}");
            assert!(
                resources
                    .windows(2)
                    .all(|pair| pair[0].index < pair[1].index),
                "{name}: resources must preserve sorted order"
            );
            assert!(
                elapsed < Duration::from_millis(SLOT_INVENTORY_TTL_MS),
                "{name}: elapsed {elapsed:?} must stay under {SLOT_INVENTORY_TTL_MS}ms"
            );
            let peak = store.peak_in_flight();
            assert!(
                (2..=expected_cap).contains(&peak),
                "{name}: expected peak concurrency in 2..={expected_cap}, got {peak}"
            );
            assert!(usage.valid(), "{name}: usage must remain within bounds");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn verify_metadata_fails_closed_when_latency_exceeds_deadline() {
        let (store, runtime) = seeded_latency_runtime(
            SLOT_INVENTORY_MAX_RESOURCES,
            s3v_objstore::ImmutableIoBudget::DEFAULT_CONCURRENCY,
        )
        .await;
        // At 30 ms per GET with concurrency 8, 256 waves * 5 RTT = ~38.4 s > 30 s TTL.
        store.set_latency_ms(30);
        let deadline = runtime.inventory_deadline().unwrap();
        let mut usage = SlotInventoryUsage::default();
        let result = runtime
            .verify_metadata("tenant", deadline, &mut usage)
            .await;
        assert!(matches!(result, Err(CommitError::GenerationConflict)));
        assert!(store.peak_in_flight() <= s3v_objstore::ImmutableIoBudget::DEFAULT_CONCURRENCY);
    }

    #[tokio::test(start_paused = true)]
    async fn verify_metadata_clamps_concurrency_to_tight_io_budget() {
        let (store, runtime) = seeded_latency_runtime(8, 1).await;
        store.set_latency_ms(5);
        let deadline = runtime.inventory_deadline().unwrap();
        let mut usage = SlotInventoryUsage::default();
        let resources = runtime
            .verify_metadata("tenant", deadline, &mut usage)
            .await
            .expect("single-permit io budget must not self-saturate pending admission");
        assert_eq!(resources.len(), 8);
        assert_eq!(store.peak_in_flight(), 1);
    }
}
