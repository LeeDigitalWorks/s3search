//! Closed-resource preparation. Only revision-fenced metadata tickets authorize deletion.
use crate::{
    Error, Result, checkpoint,
    lifecycle::{add_object, validate_manifest, validate_retirement_ticket, validate_snapshot},
    model::{IndexId, JobPhase, LifecycleView, ObjectRef},
    query,
    storage::BlobStore,
};
use futures::StreamExt;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const CLOSED_GENERATIONS_PER_CYCLE: usize = 8;
const CLOSED_MANIFEST_READS: usize = 4;

#[derive(Debug, Serialize)]
pub struct ClosedRetirementPlan {
    pub observed_revision: u64,
    pub eligible_generations: Vec<u64>,
    pub wal_through: u64,
    pub protected: Vec<ObjectRef>,
    pub remaining_generations: usize,
    pub remaining_wal_batches: usize,
    pub pending_ticket_ids: Vec<String>,
    pub completed: bool,
}

/// Requires the authoritative `retired_lifecycle_view`, never a live-index view.
/// No wall-clock expiry is inferred here: every occupied pin remains a root.
pub async fn plan_closed_retirement(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &LifecycleView,
) -> Result<ClosedRetirementPlan> {
    let closure = inspect(store, id, view).await?;
    Ok(closure.plan)
}

/// Complete closed-resource recovery closure. Authenticate every ticket, but
/// require only its undeleted suffix; confirmed deletions cannot be revived.
pub async fn recovery_closed_objects(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &LifecycleView,
) -> Result<Vec<ObjectRef>> {
    let mut objects = inspect(store, id, view).await?.objects;
    for ticket in &view.pending_tickets {
        for object in &ticket.objects[ticket.next_object..] {
            add_object(&mut objects, object)?;
        }
    }
    if objects.len() > crate::recovery::inventory::MAX_INVENTORY_UPLOADS {
        return Err(Error::Capacity("closed recovery object closure".into()));
    }
    Ok(objects.into_values().collect())
}

/// Expand one retained generation before a closed-index revision-CAS transaction.
/// Shared references belong to the last surviving generation, even if both are eligible.
pub async fn prepare_closed_retirement(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &LifecycleView,
    generation: u64,
) -> Result<Vec<ObjectRef>> {
    closed_retirement_objects(store, id, view, generation, 256).await
}

/// A closure computed from every retained root in one closed lifecycle view.
/// Only the planner can mint this authorization for cross-generation pages.
pub struct VerifiedClosedRetirement<'a> {
    id: &'a IndexId,
    revision: u64,
    generations: Vec<u64>,
    objects: Vec<ObjectRef>,
}

impl VerifiedClosedRetirement<'_> {
    pub(crate) fn request<'a>(
        &'a self,
        ticket_id: &'a str,
    ) -> crate::metadata::RetirementRequest<'a> {
        crate::metadata::RetirementRequest {
            id: self.id,
            ticket_id,
            expected_revision: self.revision,
            generations: &self.generations,
            objects: &self.objects,
        }
    }
}

pub(crate) enum ClosedRetirementPlanOutcome<'a> {
    Planned {
        wal_through: u64,
        closure: Option<VerifiedClosedRetirement<'a>>,
    },
    DeadlineExceeded,
}

pub(crate) async fn plan_verified_closed_retirement<'a>(
    store: &dyn BlobStore,
    id: &'a IndexId,
    view: &LifecycleView,
) -> Result<(u64, Option<VerifiedClosedRetirement<'a>>)> {
    match plan_verified_closed_retirement_with_deadline(store, id, view, None).await? {
        ClosedRetirementPlanOutcome::Planned {
            wal_through,
            closure,
        } => Ok((wal_through, closure)),
        ClosedRetirementPlanOutcome::DeadlineExceeded => Err(Error::Dependency(
            "closed lifecycle deadline exceeded".into(),
        )),
    }
}

pub(crate) async fn plan_verified_closed_retirement_with_deadline<'a>(
    store: &dyn BlobStore,
    id: &'a IndexId,
    view: &LifecycleView,
    deadline: Option<tokio::time::Instant>,
) -> Result<ClosedRetirementPlanOutcome<'a>> {
    let Some(closure) = inspect_with_deadline(store, id, view, deadline).await? else {
        return Ok(ClosedRetirementPlanOutcome::DeadlineExceeded);
    };
    let wal_through = closure.plan.wal_through;
    let mut generations: Vec<_> = closure
        .plan
        .eligible_generations
        .iter()
        .copied()
        .take(CLOSED_GENERATIONS_PER_CYCLE)
        .collect();
    if generations.is_empty() {
        return Ok(ClosedRetirementPlanOutcome::Planned {
            wal_through,
            closure: None,
        });
    }
    let mut objects = closure.exclusive_objects(&generations);
    while objects.len() > crate::lifecycle::MAX_TREE_RETIREMENT_OBJECTS && generations.len() > 1 {
        generations.truncate(generations.len() / 2);
        objects = closure.exclusive_objects(&generations);
    }
    if objects.len() > crate::lifecycle::MAX_TREE_RETIREMENT_OBJECTS {
        return Err(Error::Capacity(
            "closed retirement exceeds object limit".into(),
        ));
    }
    Ok(ClosedRetirementPlanOutcome::Planned {
        wal_through,
        closure: Some(VerifiedClosedRetirement {
            id,
            revision: view.revision,
            generations,
            objects,
        }),
    })
}

async fn closed_retirement_objects(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &LifecycleView,
    generation: u64,
    limit: usize,
) -> Result<Vec<ObjectRef>> {
    // Reject an occupied pin or nonexistent generation before any object I/O.
    if !view
        .retained_manifests
        .iter()
        .any(|m| m.generation == generation)
        || view.pins.iter().any(|p| {
            p.snapshot
                .manifest
                .as_ref()
                .is_some_and(|m| m.generation == generation)
        })
    {
        return Err(Error::GenerationConflict);
    }
    let closure = inspect(store, id, view).await?;
    if !closure.plan.eligible_generations.contains(&generation) {
        return Err(Error::GenerationConflict);
    }
    let objects = closure.exclusive_objects(&[generation]);
    if objects.len() > limit {
        return Err(Error::Capacity(
            "closed retirement exceeds object limit".into(),
        ));
    }
    Ok(objects)
}

struct Closure {
    plan: ClosedRetirementPlan,
    objects: BTreeMap<String, ObjectRef>,
    origins: BTreeMap<String, BTreeSet<u64>>,
}

impl Closure {
    fn exclusive_objects(&self, generations: &[u64]) -> Vec<ObjectRef> {
        self.origins
            .iter()
            .filter(|(_, origins)| origins.iter().all(|origin| generations.contains(origin)))
            .map(|(key, _)| self.objects[key].clone())
            .collect()
    }
}
fn corrupt(message: &str) -> Error {
    Error::Corrupt(format!("closed lifecycle {message}"))
}
async fn inspect(store: &dyn BlobStore, id: &IndexId, view: &LifecycleView) -> Result<Closure> {
    inspect_with_deadline(store, id, view, None)
        .await?
        .ok_or_else(|| Error::Dependency("closed lifecycle deadline exceeded".into()))
}

async fn inspect_with_deadline(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &LifecycleView,
    deadline: Option<tokio::time::Instant>,
) -> Result<Option<Closure>> {
    if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
        return Ok(None);
    }
    query::validate_id(id)?;
    query::validate_schema(&view.current.schema).map_err(|_| corrupt("invalid schema"))?;
    if view.revision == 0
        || view.retained_manifests.len() > 256
        || view.pins.len() > 128
        || view.jobs.len() > 64
        || view.pending_tickets.len() > s3v_commit::MAX_PENDING_RETIREMENT_TICKETS
    {
        return Err(corrupt("view exceeds bounds"));
    }
    // A tombstone permanently fences queued/running work. Terminal job bases are receipts,
    // not roots: their manifests may already be deleted and must never be fetched.
    if view.jobs.iter().any(|job| {
        job.snapshot.is_some()
            || !matches!(job.record.phase, JobPhase::Completed | JobPhase::Failed)
    }) {
        return Err(corrupt("closed resource contains an active job"));
    }
    let mut objects = BTreeMap::new();
    validate_snapshot(
        id,
        &view.current,
        &view.current.schema,
        view.current.cursor,
        &mut objects,
    )?;
    let mut generations = BTreeMap::new();
    let mut watermarks = BTreeMap::new();
    for manifest in &view.retained_manifests {
        validate_manifest(id, &view.current, manifest, &mut objects)?;
        if generations.insert(manifest.generation, manifest).is_some()
            || watermarks
                .insert(&manifest.object.key, manifest.indexed_through)
                .is_some_and(|prior| prior != manifest.indexed_through)
        {
            return Err(corrupt("duplicate or conflicting manifest identity"));
        }
    }
    let mut previous = 0;
    for manifest in generations.values() {
        if manifest.indexed_through < previous {
            return Err(corrupt("manifest lineage"));
        }
        previous = manifest.indexed_through;
    }
    // Closed cleanup may have retired the latest pointer while older pinned roots remain.
    if view
        .current
        .manifest
        .as_ref()
        .is_some_and(|m| generations.get(&m.generation).copied() != Some(m))
    {
        return Err(corrupt("current pointer is not retained"));
    }
    let mut protected_generations = BTreeSet::new();
    let mut protected = BTreeSet::new();
    let mut slots = BTreeSet::new();
    let mut wal_through = view.current.cursor;
    for pin in &view.pins {
        if pin.token.index != *id
            || pin.token.slot >= 128
            || pin.token.epoch == 0
            || pin.token.expires_at_ms == 0
            || !slots.insert(pin.token.slot)
            || uuid::Uuid::parse_str(&pin.token.pin_id)
                .ok()
                .is_none_or(|v| v.to_string() != pin.token.pin_id)
        {
            return Err(corrupt("invalid occupied pin identity"));
        }
        validate_snapshot(
            id,
            &pin.snapshot,
            &view.current.schema,
            view.current.cursor,
            &mut objects,
        )?;
        let watermark = pin
            .snapshot
            .manifest
            .as_ref()
            .map_or(0, |m| m.indexed_through);
        if watermark < view.current.wal_floor
            || pin.snapshot.wal_floor != view.current.wal_floor
            || pin
                .snapshot
                .wal
                .iter()
                .any(|w| !view.current.wal.contains(w))
        {
            return Err(corrupt("pin requires unretained WAL"));
        }
        wal_through = wal_through.min(watermark);
        for wal in &pin.snapshot.wal {
            if wal.token.last_sequence > watermark {
                protected.insert(wal.object.key.clone());
            }
        }
        if let Some(manifest) = &pin.snapshot.manifest {
            if generations.get(&manifest.generation).copied() != Some(manifest) {
                return Err(corrupt("pin generation identity mismatch"));
            }
            protected_generations.insert(manifest.generation);
        }
    }
    // The coordinator preserves an entire contiguous suffix, including writes newer
    // than a pin cursor, rather than introducing holes in retained membership.
    for wal in &view.current.wal {
        if wal.token.last_sequence > wal_through {
            protected.insert(wal.object.key.clone());
        }
    }
    let mut pending = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for ticket in &view.pending_tickets {
        validate_retirement_ticket(id, ticket)?;
        if ticket.completed
            || ticket.revision > view.revision
            || ticket.wal_floor > view.current.wal_floor
            || !ids.insert(ticket.ticket_id.clone())
            || ticket
                .generations
                .iter()
                .any(|g| generations.contains_key(g))
        {
            return Err(corrupt("invalid pending ticket"));
        }
        for object in &ticket.objects {
            add_object(&mut pending, object)?;
        }
    }
    if pending.keys().any(|key| objects.contains_key(key)) {
        return Err(corrupt("ticket overlaps retained roots"));
    }
    let (timeout, is_soft_deadline) = match deadline {
        Some(d) => {
            let remaining = d.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            let cap = std::time::Duration::from_secs(30);
            if remaining <= cap {
                (remaining, true)
            } else {
                (cap, false)
            }
        }
        None => (std::time::Duration::from_secs(30), false),
    };
    let timed = tokio::time::timeout(timeout, async {
        let mut origins: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let unique = generations
            .values()
            .map(|manifest| (manifest.object.key.clone(), (*manifest).clone()))
            .collect::<BTreeMap<_, _>>();
        let mut fetched: BTreeMap<String, Vec<ObjectRef>> = BTreeMap::new();
        let mut stream = futures::stream::iter(unique)
            .map(|(key, manifest)| async move {
                let references = checkpoint::checkpoint_references(
                    store,
                    id,
                    &view.current.schema,
                    manifest.indexed_through,
                    &manifest.object,
                )
                .await?;
                Ok::<_, Error>((key, references))
            })
            .buffer_unordered(CLOSED_MANIFEST_READS);
        loop {
            if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                return Ok(None);
            }
            match stream.next().await {
                Some(item) => {
                    let (key, references) = item?;
                    fetched.insert(key, references);
                }
                None => break,
            }
        }
        for manifest in generations.values() {
            for reference in &fetched[&manifest.object.key] {
                add_object(&mut objects, reference)?;
                origins
                    .entry(reference.key.clone())
                    .or_default()
                    .insert(manifest.generation);
                if protected_generations.contains(&manifest.generation) {
                    protected.insert(reference.key.clone());
                }
            }
        }
        if pending.keys().any(|key| objects.contains_key(key)) {
            return Err(corrupt("ticket overlaps retained descendants"));
        }
        let plan = ClosedRetirementPlan {
            observed_revision: view.revision,
            eligible_generations: generations
                .keys()
                .filter(|g| !protected_generations.contains(g))
                .copied()
                .collect(),
            wal_through,
            protected: protected
                .into_iter()
                .map(|key| objects[&key].clone())
                .collect(),
            remaining_generations: generations.len(),
            remaining_wal_batches: view.current.wal.len(),
            pending_ticket_ids: view
                .pending_tickets
                .iter()
                .map(|t| t.ticket_id.clone())
                .collect(),
            completed: generations.is_empty()
                && view.current.wal.is_empty()
                && view.pending_tickets.is_empty()
                && view.pins.is_empty(),
        };
        Ok(Some(Closure {
            plan,
            objects,
            origins,
        }))
    })
    .await;
    match timed {
        Ok(result) => result,
        Err(_) if is_soft_deadline => Ok(None),
        Err(_) => Err(Error::Dependency(
            "closed lifecycle deadline exceeded".into(),
        )),
    }
}
