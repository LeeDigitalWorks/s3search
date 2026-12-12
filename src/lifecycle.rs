//! Reference-only dry-run reachability. No method here deletes or authorizes deletion.
use crate::{
    Error, Result, checkpoint,
    model::{
        FORMAT_VERSION, IndexId, IndexSchema, MAX_MANIFEST_GENERATIONS, MAX_MUTATIONS,
        MAX_TAIL_BYTES, MAX_WAL_BATCHES, ManifestRef, ObjectRef, Snapshot,
    },
    query,
    storage::{BlobStore, ENVELOPE_HEADER_BYTES, MAX_OBJECT_BYTES, checked_path, deletion_path},
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

const MAX_PINS: usize = 128;
const MAX_JOBS: usize = 64;
pub(crate) const MAX_RETIREMENT_OBJECTS: usize = s3v_commit::MAX_RETIREMENT_OBJECTS;
pub(crate) const MAX_TREE_RETIREMENT_OBJECTS: usize = s3v_commit::MAX_TREE_RETIREMENT_OBJECTS;
const REPORT_DEADLINE: Duration = Duration::from_secs(30);
const WARNING: &str = "Dry-run view only; not deletion authorization. Metadata may change after this view. Descendant payload existence/integrity is unverified. Actual reclamation requires atomic retirement fencing new pins/jobs and revision-checked protection plus retention grace.";

#[derive(Debug, Serialize)]
pub struct CandidateReason {
    pub key: String,
    pub generations: Vec<u64>,
    pub reason: String,
}
#[derive(Debug, Serialize)]
pub struct GcCounts {
    pub protected_objects: usize,
    pub candidate_objects: usize,
    pub retained_generations: usize,
    pub active_pins: usize,
    pub jobs: usize,
    pub pending_tickets: usize,
    pub pending_objects: usize,
}
#[derive(Debug, Serialize)]
pub struct GcReport {
    pub observed_cursor: u64,
    pub observed_revision: u64,
    pub pending_deletions: Vec<ObjectRef>,
    pub retireable_generations: Vec<u64>,
    #[serde(skip)]
    pub(crate) selected_cut_generation: Option<u64>,
    pub protected: Vec<ObjectRef>,
    pub candidates: Vec<ObjectRef>,
    pub candidate_reasons: Vec<CandidateReason>,
    pub counts: GcCounts,
    pub stale_view_warning: String,
    pub deletion_authorized: bool,
}

/// A native slot Root protected by authenticated request/cut evidence, together
/// with the normal reference-only lifecycle plan. This is not a durable hold,
/// a complete inventory, or a retirement ticket. Unlisted uploads are not
/// candidates and their absence cannot be inferred from this report.
#[derive(Debug, Serialize)]
pub struct SlotClosureGcReport {
    pub observation: s3v_proto::SlotClosureObservation,
    pub report: GcReport,
    pub protected_slot_closure: Vec<ObjectRef>,
}

pub(crate) async fn plan_slot_closure(
    store: &dyn BlobStore,
    id: &IndexId,
    observation: &s3v_proto::SlotClosureObservation,
) -> Result<SlotClosureGcReport> {
    use s3v_proto::{CutMember, DataDisposition, RequestDecision};

    let view = &observation.lifecycle;
    let control = &observation.control;
    if observation.observation_version != s3v_proto::SLOT_CLOSURE_OBSERVATION_VERSION {
        return Err(corrupt("unsupported slot closure observation"));
    }
    s3v_format::control::validate_control(control, id, &view.current.schema)
        .map_err(|_| corrupt("invalid slot closure control"))?;
    let root = control
        .root
        .as_ref()
        .ok_or_else(|| corrupt("slot closure has no Root identity"))?;
    if root.revision != view.revision
        || view.current.slot_cut.as_ref() != Some(&control.sealed_cut)
        || s3v_format::layout::slot_root_key(id, root)
            .map_err(|_| corrupt("invalid slot closure Root key"))?
            != root.object.key
    {
        return Err(corrupt("slot closure Root/view identity mismatch"));
    }
    immutable_reference(&root.object)?;
    if observation.requests.len() > s3v_proto::MAX_CUT_MEMBERS {
        return Err(corrupt("slot closure request evidence exceeds membership"));
    }
    let report = plan_gc(store, id, view).await?;
    let mut protected = BTreeMap::new();
    for reference in &report.protected {
        add_object(&mut protected, reference)?;
    }
    immutable_reference(&root.object)?;
    add_object(&mut protected, &root.object)?;
    collect_cut_evidence(
        id,
        view,
        &control.sealed_cut,
        &observation.cut,
        None,
        &mut protected,
    )?;
    for pin in &view.pins {
        let identity = pin
            .snapshot
            .slot_cut
            .as_ref()
            .ok_or_else(|| corrupt("native pin lacks its sealed cut"))?;
        collect_cut_identity(id, identity, &mut protected)?;
    }
    for job in &view.jobs {
        let identity = job
            .record
            .base
            .slot_cut
            .as_ref()
            .ok_or_else(|| corrupt("native job lacks its sealed cut"))?;
        collect_cut_identity(id, identity, &mut protected)?;
    }
    let members: Vec<_> = s3v_format::control::cut_members(&observation.cut)
        .iter()
        .filter(|member| matches!(member, CutMember::Data { .. }))
        .collect();
    if members.len() != observation.requests.len() {
        return Err(corrupt("slot closure request coverage is incomplete"));
    }
    for (member, evidence) in members.into_iter().zip(&observation.requests) {
        let CutMember::Data {
            object,
            plan,
            disposition,
        } = member
        else {
            return Err(corrupt("request evidence is not data membership"));
        };
        if &evidence.member != member {
            return Err(corrupt("request evidence differs from selected membership"));
        }
        let Some(record) = &evidence.record else {
            if evidence.cut.is_some() || *disposition == DataDisposition::Included {
                return Err(corrupt("slot closure has an eligible missing request"));
            }
            continue;
        };
        if record.plan() != plan {
            return Err(corrupt("request evidence plan differs from membership"));
        }
        let (slot, identity) = match &record.decision {
            RequestDecision::Committing {
                slot, sealed_cut, ..
            }
            | RequestDecision::Committed {
                slot, sealed_cut, ..
            } => (slot, sealed_cut),
            RequestDecision::Planned { .. } => {
                if *disposition == DataDisposition::Included || evidence.cut.is_some() {
                    return Err(corrupt("planned request has incompatible receipt evidence"));
                }
                continue;
            }
        };
        if slot != object {
            return Err(corrupt("request evidence slot differs from membership"));
        }
        let cut = evidence
            .cut
            .as_ref()
            .ok_or_else(|| corrupt("request receipt lacks its authenticated cut"))?;
        collect_cut_evidence(id, view, identity, cut, Some(slot), &mut protected)?;
    }
    if (report.candidates.iter().chain(&report.pending_deletions))
        .any(|candidate| protected.contains_key(&candidate.key))
    {
        return Err(corrupt("slot closure protects a retirement candidate"));
    }
    Ok(SlotClosureGcReport {
        observation: observation.clone(),
        report,
        protected_slot_closure: protected.into_values().collect(),
    })
}

fn collect_cut_evidence(
    id: &IndexId,
    view: &crate::model::LifecycleView,
    identity: &s3v_proto::SlotCutIdentity,
    cut: &s3v_proto::SealedCut,
    receipt: Option<&ObjectRef>,
    protected: &mut BTreeMap<String, ObjectRef>,
) -> Result<()> {
    let frontier = s3v_format::control::validate_cut(cut, id, &view.current.schema)
        .map_err(|_| corrupt("invalid slot closure cut"))?;
    if cut.cut_id != identity.cut_id
        || cut.compaction_generation != identity.compaction_generation
        || frontier.last_sealed_slot != identity.terminal_slot
    {
        return Err(corrupt("slot closure cut identity mismatch"));
    }
    collect_cut_identity(id, identity, protected)?;
    let mut receipt_found = receipt.is_none();
    for member in s3v_format::control::cut_members(cut) {
        match member {
            s3v_proto::CutMember::Data {
                object,
                disposition: s3v_proto::DataDisposition::Included,
                ..
            } if receipt.is_some_and(|expected| expected == object) => {
                if receipt_found {
                    return Err(corrupt("receipt has duplicate sealed membership"));
                }
                receipt_found = true;
                add_object(protected, object)?;
            }
            s3v_proto::CutMember::Fence { object, .. }
            | s3v_proto::CutMember::Data { object, .. }
                if receipt.is_none() =>
            {
                add_object(protected, object)?;
            }
            _ => {}
        }
    }
    if !receipt_found {
        return Err(corrupt("receipt is absent from Included sealed membership"));
    }
    match &cut.body {
        s3v_proto::CutBody::Origin {} => {}
        s3v_proto::CutBody::Sealed { base, .. } | s3v_proto::CutBody::Observed { base, .. } => {
            collect_cut_identity(id, &base.identity, protected)?;
        }
        s3v_proto::CutBody::Compacted {
            base, checkpoint, ..
        }
        | s3v_proto::CutBody::BulkSeeded {
            base, checkpoint, ..
        } => {
            collect_cut_identity(id, &base.identity, protected)?;
            // A historical receipt needs its exact Included member, not every
            // WAL object or checkpoint that its old cut once protected. Pins
            // separately carry the complete snapshot needed by old readers.
            if receipt.is_none() {
                validate_manifest(id, &view.current, checkpoint, protected)?;
            }
        }
    }
    if let s3v_proto::CutBody::Observed { admission, .. } = &cut.body {
        collect_cut_identity(id, &admission.identity, protected)?;
    }
    add_object(protected, &identity.object)
}

fn collect_cut_identity(
    id: &IndexId,
    identity: &s3v_proto::SlotCutIdentity,
    protected: &mut BTreeMap<String, ObjectRef>,
) -> Result<()> {
    let expected = s3v_format::control::identity_key(id, identity)
        .map_err(|_| corrupt("invalid slot closure cut identity"))?;
    if expected != identity.object.key {
        return Err(corrupt("slot closure cut descriptor key mismatch"));
    }
    immutable_reference(&identity.object)?;
    add_object(protected, &identity.object)
}

/// Derive exact refs before metadata's revision-CAS retirement transaction.
/// This preparation alone never authorizes deletion.
pub async fn prepare_retirement(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &crate::model::LifecycleView,
    selected: &[u64],
) -> Result<Vec<ObjectRef>> {
    if selected.is_empty() || selected.len() > MAX_MANIFEST_GENERATIONS as usize {
        return Err(Error::Invalid(
            "retirement requires 1..256 generations".into(),
        ));
    }
    let selected_set: BTreeSet<_> = selected.iter().copied().collect();
    if selected_set.len() != selected.len() {
        return Err(Error::Invalid("duplicate retirement generation".into()));
    }
    let selected = selected_set;
    for generation in &selected {
        if !view
            .retained_manifests
            .iter()
            .any(|m| m.generation == *generation)
            || view
                .current
                .manifest
                .as_ref()
                .is_some_and(|m| m.generation == *generation)
            || view.pins.iter().any(|p| {
                p.snapshot
                    .manifest
                    .as_ref()
                    .is_some_and(|m| m.generation == *generation)
            })
            || view
                .jobs
                .iter()
                .filter_map(|j| j.snapshot.as_ref())
                .any(|s| {
                    s.manifest
                        .as_ref()
                        .is_some_and(|m| m.generation == *generation)
                })
        {
            return Err(Error::GenerationConflict);
        }
    }
    let report = plan_gc(store, id, view).await?;
    let keys: BTreeSet<_> = report
        .candidate_reasons
        .iter()
        .filter(|reason| {
            reason
                .generations
                .iter()
                .all(|generation| selected.contains(generation))
        })
        .map(|reason| reason.key.as_str())
        .collect();
    let objects: Vec<_> = report
        .candidates
        .into_iter()
        .filter(|object| keys.contains(object.key.as_str()))
        .collect();
    if objects.len() > MAX_TREE_RETIREMENT_OBJECTS {
        return Err(Error::Capacity(
            "retirement closure exceeds object limit".into(),
        ));
    }
    Ok(objects)
}

/// Validate a durable ticket before the engine's grace interval and any deletion.
pub fn validate_retirement_ticket(
    id: &IndexId,
    ticket: &crate::model::RetirementTicket,
) -> Result<()> {
    query::validate_id(id)?;
    if ticket.index != *id {
        return Err(Error::Unauthorized);
    }
    if uuid::Uuid::parse_str(&ticket.ticket_id)
        .ok()
        .is_none_or(|value| value.to_string() != ticket.ticket_id)
    {
        return Err(corrupt("invalid retirement ticket identity"));
    }
    let max_objects = match ticket.kind {
        crate::model::RetirementKind::WalCompaction => 256,
        crate::model::RetirementKind::Manifests => MAX_RETIREMENT_OBJECTS,
    };
    if ticket.revision == 0
        || ticket.objects.len() > max_objects
        || ticket.generations.len() > 256
        || ticket.next_object > ticket.objects.len()
        || (ticket.completed && ticket.next_object != ticket.objects.len())
        || (ticket.objects.is_empty() && !ticket.completed)
    {
        return Err(corrupt("invalid retirement ticket bounds"));
    }
    if match ticket.kind {
        crate::model::RetirementKind::WalCompaction => !ticket.generations.is_empty(),
        crate::model::RetirementKind::Manifests => ticket.generations.is_empty(),
    } {
        return Err(corrupt("retirement kind disagrees with generations"));
    }
    let mut keys = BTreeSet::new();
    let mut generations = BTreeSet::new();
    for generation in &ticket.generations {
        if *generation == 0 || !generations.insert(*generation) {
            return Err(corrupt("duplicate retirement generation"));
        }
    }
    for object in &ticket.objects {
        deletion_path(id, object).map_err(|_| corrupt("invalid retirement object scope"))?;
        let kind = match ticket.kind {
            crate::model::RetirementKind::WalCompaction => "wal",
            crate::model::RetirementKind::Manifests => "checkpoints",
        };
        let prefix = format!("v1/tenants/{}/indexes/{}/{kind}/", id.tenant, id.index);
        if !object.key.starts_with(&prefix) {
            return Err(corrupt("retirement kind disagrees with object namespace"));
        }
        if !keys.insert(&object.key) {
            return Err(corrupt("duplicate retirement object"));
        }
    }
    Ok(())
}

pub async fn plan_gc(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &crate::model::LifecycleView,
) -> Result<GcReport> {
    query::validate_id(id)?;
    if view.pins.len() > MAX_PINS
        || view.jobs.len() > MAX_JOBS
        || view.pending_tickets.len() > s3v_commit::MAX_PENDING_RETIREMENT_TICKETS
        || view.retained_manifests.len() > MAX_MANIFEST_GENERATIONS as usize
    {
        return Err(corrupt("metadata view exceeds lifecycle bounds"));
    }
    let mut sources = Vec::with_capacity(view.pins.len() + view.jobs.len());
    let mut pin_slots = BTreeSet::new();
    let mut job_ids = BTreeSet::new();
    for pin in &view.pins {
        if pin.token.index != *id
            || usize::from(pin.token.slot) >= MAX_PINS
            || pin.token.epoch == 0
            || pin.token.expires_at_ms == 0
            || query::validate_request_id(&pin.token.pin_id).is_err()
            || !pin_slots.insert(pin.token.slot)
        {
            return Err(corrupt("invalid or cross-index pin identity"));
        }
        if pin.snapshot.slot_cut.is_some() != view.current.slot_cut.is_some() {
            return Err(corrupt("pin snapshot protocol mode differs from its Root"));
        }
        sources.push((&pin.snapshot, true));
    }
    for job in &view.jobs {
        let record = &job.record;
        let valid_phase = match record.phase {
            crate::model::JobPhase::Queued => {
                record.claim.is_none() && record.completed.is_none() && record.failure.is_none()
            }
            crate::model::JobPhase::Running => {
                record.claim.is_some() && record.completed.is_none() && record.failure.is_none()
            }
            crate::model::JobPhase::Completed => {
                record.claim.is_some() && record.completed.is_some() && record.failure.is_none()
            }
            crate::model::JobPhase::Failed => {
                record.claim.is_some() && record.completed.is_none() && record.failure.is_some()
            }
        };
        if !valid_phase
            || record.claim.as_ref().is_some_and(|claim| {
                query::validate_request_id(&claim.owner).is_err()
                    || claim.epoch == 0
                    || claim.expires_at_ms == 0
            })
        {
            return Err(corrupt("job phase or claim identity is inconsistent"));
        }
        if query::validate_request_id(&record.job_id).is_err()
            || !job_ids.insert(&record.job_id)
            || record.base.schema != view.current.schema
            || record.base.cursor > view.current.cursor
            || record.base.expected_generation
                != record.base.manifest.as_ref().map_or(0, |m| m.generation)
        {
            return Err(corrupt("invalid job base identity"));
        }
        if record.base.slot_cut.is_some() != view.current.slot_cut.is_some() {
            return Err(corrupt("job protocol mode differs from its Root"));
        }
        if let Some(completed) = &record.completed {
            scope(id, &completed.object, "checkpoints")?;
            if completed.format_version != FORMAT_VERSION
                || completed.indexed_through != record.base.cursor
                || record.base.expected_generation.checked_add(1) != Some(completed.generation)
            {
                return Err(corrupt("completed job output disagrees with base"));
            }
        }
        let pending = matches!(
            record.phase,
            crate::model::JobPhase::Queued | crate::model::JobPhase::Running
        );
        match (&job.snapshot, pending) {
            (Some(snapshot), true)
                if record.base.schema == snapshot.schema
                    && record.base.cursor == snapshot.cursor
                    && record.base.manifest == snapshot.manifest
                    && record.base.slot_cut == snapshot.slot_cut =>
            {
                sources.push((snapshot, true))
            }
            (None, false) => {}
            _ => return Err(corrupt("job snapshot disagrees with phase or base")),
        }
    }
    let mut pending_objects = BTreeMap::new();
    let mut ticket_ids = BTreeSet::new();
    for ticket in &view.pending_tickets {
        validate_retirement_ticket(id, ticket)?;
        if ticket.completed
            || !ticket_ids.insert(&ticket.ticket_id)
            || ticket.revision > view.revision
            || ticket.wal_floor > view.current.wal_floor
            || ticket
                .generations
                .iter()
                .any(|g| view.retained_manifests.iter().any(|m| m.generation == *g))
        {
            return Err(corrupt("invalid pending retirement ticket"));
        }
        for object in &ticket.objects {
            add_object(&mut pending_objects, object)?;
        }
    }
    plan_from_snapshots(store, id, view, &sources, pending_objects).await
}

async fn plan_from_snapshots(
    store: &dyn BlobStore,
    id: &IndexId,
    view: &crate::model::LifecycleView,
    protected_snapshots: &[(&Snapshot, bool)],
    pending_objects: BTreeMap<String, ObjectRef>,
) -> Result<GcReport> {
    let snapshot = &view.current;
    let manifests = &view.retained_manifests;
    let pins_count = view.pins.len();
    let jobs_count = view.jobs.len();
    let revision = view.revision;
    let tickets_count = view.pending_tickets.len();
    query::validate_id(id)?;
    if manifests.len() > MAX_MANIFEST_GENERATIONS as usize
        || pins_count > MAX_PINS
        || jobs_count > MAX_JOBS
    {
        return Err(corrupt("metadata view exceeds lifecycle bounds"));
    }
    query::validate_schema(&snapshot.schema).map_err(|_| corrupt("invalid schema"))?;
    let mut all_objects = BTreeMap::new();
    let mut protected = BTreeSet::new();
    validate_snapshot(
        id,
        snapshot,
        &snapshot.schema,
        snapshot.cursor,
        &mut all_objects,
    )?;
    for wal in &snapshot.wal {
        protected.insert(wal.object.key.clone());
    }
    let mut generations = BTreeMap::new();
    let mut watermarks = BTreeMap::new();
    for manifest in manifests {
        validate_manifest(id, snapshot, manifest, &mut all_objects)?;
        if watermarks
            .insert(&manifest.object.key, manifest.indexed_through)
            .is_some_and(|cursor| cursor != manifest.indexed_through)
        {
            return Err(corrupt("one manifest object has conflicting watermarks"));
        }
        if generations.insert(manifest.generation, manifest).is_some() {
            return Err(corrupt("duplicate retained generation"));
        }
    }
    let mut previous_cursor = 0;
    for manifest in generations.values() {
        if manifest.indexed_through < previous_cursor {
            return Err(corrupt("retained generation lineage mismatch"));
        }
        previous_cursor = manifest.indexed_through;
    }
    if snapshot.manifest.as_ref() != generations.last_key_value().map(|(_, manifest)| *manifest) {
        return Err(corrupt(
            "current pointer disagrees with retained generations",
        ));
    }
    let mut protected_generations = BTreeSet::new();
    if let Some(manifest) = &snapshot.manifest {
        protected_generations.insert(manifest.generation);
    }
    for &(pinned, protects) in protected_snapshots {
        validate_snapshot(
            id,
            pinned,
            &snapshot.schema,
            snapshot.cursor,
            &mut all_objects,
        )?;
        for wal in &pinned.wal {
            if !snapshot.wal.contains(wal) {
                return Err(corrupt("protected snapshot WAL is not retained"));
            }
            if protects {
                protected.insert(wal.object.key.clone());
            }
        }
        if let Some(manifest) = &pinned.manifest {
            validate_manifest(id, snapshot, manifest, &mut all_objects)?;
            if generations.get(&manifest.generation).copied() != Some(manifest) {
                return Err(corrupt("protected snapshot generation identity mismatch"));
            }
            if protects {
                protected_generations.insert(manifest.generation);
            }
        }
    }
    // Every top-level scope/conflicting reference is checked before the first GET.
    if pending_objects
        .keys()
        .any(|key| all_objects.contains_key(key))
    {
        return Err(corrupt(
            "retirement ticket overlaps live checkpoint or WAL references",
        ));
    }
    tokio::time::timeout(REPORT_DEADLINE, async {
        let mut origins: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let mut closures: BTreeMap<String, Vec<ObjectRef>> = BTreeMap::new();
        for manifest in generations.values() {
            let references = match closures.get(&manifest.object.key) {
                Some(references) => references.clone(),
                None => {
                    let references = checkpoint::checkpoint_references(store, id, &snapshot.schema, manifest.indexed_through, &manifest.object).await?;
                    closures.insert(manifest.object.key.clone(), references.clone());
                    references
                }
            };
            for reference in references {
                add_object(&mut all_objects, &reference)?;
                origins.entry(reference.key.clone()).or_default().insert(manifest.generation);
                if protected_generations.contains(&manifest.generation) { protected.insert(reference.key); }
            }
        }
        if pending_objects.keys().any(|key| all_objects.contains_key(key)) {
            return Err(corrupt("retirement ticket overlaps live checkpoint or WAL references"));
        }
        let mut protected_objects = Vec::new();
        let mut candidates = Vec::new();
        let mut reasons = Vec::new();
        for (key, reference) in all_objects {
            if protected.contains(&key) {
                protected_objects.push(reference);
            } else {
                let generations = origins.get(&key).ok_or_else(|| corrupt("unclassified reference"))?.iter().copied().collect();
                reasons.push(CandidateReason { key, generations, reason: "Historical checkpoint output is absent from current, active pin and job-base closure in this observed view; no deletion permitted.".into() });
                candidates.push(reference);
            }
        }
        let counts = GcCounts { protected_objects: protected_objects.len(), candidate_objects: candidates.len(), retained_generations: manifests.len(), active_pins: pins_count, jobs: jobs_count, pending_tickets: tickets_count, pending_objects: pending_objects.len() };
        Ok(GcReport { selected_cut_generation: snapshot.slot_cut.as_ref().map(|cut| cut.compaction_generation), observed_cursor: snapshot.cursor, observed_revision: revision, retireable_generations: generations.keys().filter(|generation| !protected_generations.contains(generation)).copied().collect(), pending_deletions: pending_objects.into_values().collect(), protected: protected_objects, candidates, candidate_reasons: reasons, counts, stale_view_warning: WARNING.into(), deletion_authorized: false })
    }).await.map_err(|_| Error::Dependency("lifecycle report deadline exceeded".into()))?
}

fn corrupt(message: &str) -> Error {
    Error::Corrupt(format!("lifecycle {message}"))
}
pub(crate) fn add_object(
    objects: &mut BTreeMap<String, ObjectRef>,
    reference: &ObjectRef,
) -> Result<()> {
    if let Some(prior) = objects.get(&reference.key) {
        if prior != reference {
            return Err(corrupt("one immutable key has conflicting references"));
        }
    } else {
        objects.insert(reference.key.clone(), reference.clone());
    }
    Ok(())
}
pub(crate) fn scope(id: &IndexId, reference: &ObjectRef, kind: &str) -> Result<()> {
    let prefix = format!("v1/tenants/{}/indexes/{}/{kind}/", id.tenant, id.index);
    let unique = reference
        .key
        .strip_prefix(&prefix)
        .ok_or_else(|| corrupt("object crosses index scope"))?;
    let unique = if kind == "checkpoints" {
        unique
            .strip_suffix("/manifest")
            .ok_or_else(|| corrupt("invalid checkpoint key"))?
    } else {
        unique
    };
    if uuid::Uuid::parse_str(unique)
        .map(|uuid| uuid.to_string())
        .ok()
        .as_deref()
        != Some(unique)
    {
        return Err(corrupt("invalid immutable reference"));
    }
    immutable_reference(reference)
}

fn immutable_reference(reference: &ObjectRef) -> Result<()> {
    if checked_path(&reference.key).is_err()
        || reference.bytes < ENVELOPE_HEADER_BYTES as u64
        || reference.bytes > MAX_OBJECT_BYTES as u64
        || reference.sha256.len() != 64
        || !reference
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(corrupt("invalid immutable reference"));
    }
    Ok(())
}

fn validate_wal_reference(id: &IndexId, wal: &crate::model::WalRef) -> Result<()> {
    let Some(slot) = wal.slot else {
        return scope(id, &wal.object, "wal");
    };
    // The path is the physical slot index, not a UUID-looking string. Bind it
    // to this membership's declared ordinal through the canonical packer.
    let expected = s3v_format::layout::slot_key(id, slot)
        .map_err(|_| corrupt("invalid native slot reference"))?;
    if expected != wal.object.key {
        return Err(corrupt("slot membership disagrees with its object key"));
    }
    immutable_reference(&wal.object)
}
pub(crate) fn validate_snapshot(
    id: &IndexId,
    snapshot: &Snapshot,
    schema: &IndexSchema,
    max_cursor: u64,
    objects: &mut BTreeMap<String, ObjectRef>,
) -> Result<()> {
    if snapshot.schema != *schema
        || snapshot.cursor > max_cursor
        || snapshot.wal.len() > MAX_WAL_BATCHES
    {
        return Err(corrupt("invalid protected snapshot"));
    }
    let native = snapshot.slot_cut.is_some();
    if snapshot.wal.iter().any(|wal| wal.slot.is_some() != native) {
        return Err(corrupt("protocol mode differs from WAL membership"));
    }
    if let Some(cut) = &snapshot.slot_cut {
        let expected = s3v_format::control::identity_key(id, cut)
            .map_err(|_| corrupt("invalid sealed cut identity"))?;
        if expected != cut.object.key {
            return Err(corrupt("sealed cut identity disagrees with its object key"));
        }
        immutable_reference(&cut.object)?;
    }
    let mut bytes = 0u64;
    let mut cursor = snapshot.wal_floor;
    if snapshot.wal_floor > snapshot.cursor {
        return Err(corrupt("WAL floor exceeds cursor"));
    }
    let mut request_ids = BTreeSet::new();
    for wal in &snapshot.wal {
        validate_wal_reference(id, wal)?;
        bytes = bytes
            .checked_add(wal.object.bytes)
            .ok_or_else(|| corrupt("WAL size overflow"))?;
        if bytes > MAX_TAIL_BYTES
            || wal.token.first_sequence
                != cursor
                    .checked_add(1)
                    .ok_or_else(|| corrupt("WAL cursor overflow"))?
            || wal.token.last_sequence < wal.token.first_sequence
            || wal.token.last_sequence - wal.token.first_sequence >= MAX_MUTATIONS as u64
            || s3v_format::layout::validate_write_id(&wal.request_id).is_err()
            || !request_ids.insert(&wal.request_id)
            || wal.digest.len() != 64
            || !wal
                .digest
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(corrupt("invalid retained WAL membership"));
        }
        cursor = wal.token.last_sequence;
        add_object(objects, &wal.object)?;
    }
    if cursor != snapshot.cursor {
        return Err(corrupt("WAL does not reach protected cursor"));
    }
    if let Some(manifest) = &snapshot.manifest {
        validate_manifest(id, snapshot, manifest, objects)?;
    }
    Ok(())
}
pub(crate) fn validate_manifest(
    id: &IndexId,
    snapshot: &Snapshot,
    manifest: &ManifestRef,
    objects: &mut BTreeMap<String, ObjectRef>,
) -> Result<()> {
    scope(id, &manifest.object, "checkpoints")?;
    if manifest.format_version != FORMAT_VERSION
        || manifest.generation == 0
        || manifest.indexed_through > snapshot.cursor
        || (manifest.indexed_through > snapshot.wal_floor
            && !snapshot
                .wal
                .iter()
                .any(|wal| wal.token.last_sequence == manifest.indexed_through))
    {
        return Err(corrupt("manifest boundary/version mismatch"));
    }
    add_object(objects, &manifest.object)
}

#[cfg(test)]
mod wal_reference_tests {
    use super::*;
    use crate::model::{CommitToken, WalRef};

    #[test]
    fn wal_reference_accepts_legacy_or_exact_native_membership_only() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let legacy =
            "v1/tenants/tenant/indexes/index/wal/550e8400-e29b-41d4-a716-446655440000".to_string();
        let slot = |number| s3v_format::layout::slot_key(&id, number).unwrap();
        let other = IndexId {
            tenant: "tenant".into(),
            index: "other".into(),
        };
        let other_key = s3v_format::layout::slot_key(&other, 1).unwrap();
        let cases = [
            ("legacy_uuid", legacy.clone(), None, true),
            ("canonical_native_slot", slot(1), Some(1), true),
            ("another_canonical_native_slot", slot(20), Some(20), true),
            ("physical_slot_requires_ordinal", slot(1), None, false),
            ("legacy_uuid_forbids_slot_ordinal", legacy, Some(1), false),
            ("ordinal_matches_path", slot(1), Some(2), false),
            ("zero_is_not_a_slot", String::new(), Some(0), false),
            ("slot_belongs_to_this_index", other_key, Some(1), false),
            (
                "slot_ordinal_is_not_truncated",
                "v1/tenants/tenant/indexes/index/wal/slots/1".into(),
                Some(1),
                false,
            ),
        ];
        for (name, key, ordinal, valid) in cases {
            let wal = WalRef {
                object: ObjectRef {
                    key,
                    sha256: "0".repeat(64),
                    bytes: ENVELOPE_HEADER_BYTES as u64,
                },
                token: CommitToken {
                    first_sequence: 1,
                    last_sequence: 1,
                },
                request_id: "request".into(),
                digest: "0".repeat(64),
                slot: ordinal,
            };
            let result = validate_wal_reference(&id, &wal);
            assert_eq!(result.is_ok(), valid, "{name}: {result:?}");
            if !valid {
                assert!(
                    matches!(result, Err(Error::Corrupt(_))),
                    "{name}: {result:?}"
                );
            }
        }

        let mut wal = WalRef {
            object: ObjectRef {
                key: slot(1),
                sha256: "0".repeat(64),
                bytes: ENVELOPE_HEADER_BYTES as u64,
            },
            token: CommitToken {
                first_sequence: 1,
                last_sequence: 1,
            },
            request_id: "request".into(),
            digest: "0".repeat(64),
            slot: Some(1),
        };
        wal.object.sha256.clear();
        assert!(matches!(
            validate_wal_reference(&id, &wal),
            Err(Error::Corrupt(_))
        ));
        wal.object.sha256 = "0".repeat(64);
        wal.object.bytes = 0;
        assert!(matches!(
            validate_wal_reference(&id, &wal),
            Err(Error::Corrupt(_))
        ));
        wal.object.bytes = MAX_OBJECT_BYTES as u64 + 1;
        assert!(matches!(
            validate_wal_reference(&id, &wal),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn cut_identity_preserves_the_origin_layout() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let cut_id = uuid::Uuid::nil().to_string();
        let key = s3v_format::layout::origin_cut_key(&id, &cut_id).unwrap();
        let mut identity = s3v_proto::SlotCutIdentity {
            cut_id,
            terminal_slot: 0,
            compaction_generation: 0,
            object: ObjectRef {
                key: key.clone(),
                sha256: "0".repeat(64),
                bytes: ENVELOPE_HEADER_BYTES as u64,
            },
        };
        assert_eq!(
            s3v_format::control::identity_key(&id, &identity).unwrap(),
            key
        );
        let mut protected = BTreeMap::new();
        collect_cut_identity(&id, &identity, &mut protected).unwrap();
        assert_eq!(protected.len(), 1);

        identity.terminal_slot = 1;
        assert!(matches!(
            collect_cut_identity(&id, &identity, &mut protected),
            Err(Error::Corrupt(_))
        ));
        assert_eq!(protected.len(), 1);
    }
}
