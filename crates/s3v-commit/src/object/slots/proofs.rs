//! Membership proofs, compaction verification state, archive envelopes, and Root serialization.
use super::recovery::validate_recovery_record;
use super::*;
use std::sync::atomic::AtomicBool;
use tokio::sync::{OwnedMutexGuard, Semaphore};
use tokio::time::Instant;

#[derive(Clone, Copy)]
pub(in super::super) enum Selection<'a> {
    OnOwner {
        owner: &'a SlotRuntime,
        claim: &'a crate::state::CompactionClaim,
        // None leaves receipt verification on the owner. Some(0) starts a fresh
        // worker pass. A positive length is valid for one checked append chain
        // or same-cut lifecycle successor.
        verified_prefix: Option<usize>,
        retry_turn: Option<&'a OwnerRetryTurn>,
    },
    Ordinary,
    LockedCompaction {
        expires_at_ms: Option<u64>,
        verified_prefix: Option<usize>,
    },
    PreparedCompaction {
        expires_at_ms: Option<u64>,
        verified_prefix: Option<usize>,
    },
}

// Possession proves this retry still has the writer's per-index publication
// guard. The outer deadline also covers worker-side immutable preparation.
pub(in super::super) struct OwnerRetryTurn {
    pub(super) _guard: root_trace::PublicationGuard<OwnedMutexGuard<()>>,
    pub(super) predecessor_cas: bool,
    pub(super) deadline: Instant,
    pub(super) submitted: AtomicBool,
}

pub(in super::super) enum CompactionAttempt {
    Selected(RetirementTicket),
    Retry,
    Exhausted,
}

// Retain only exact authenticated membership facts. Every call rereads the
// mutable request decision and fences publication on the selected control.
pub(super) struct MembershipProof {
    visit: u64,
    schema: IndexSchema,
    plan: SlotPlan,
    slot: ObjectRef,
    cut: SlotCutIdentity,
}

pub(in super::super) struct CompactionVerification {
    pub(super) proofs: Option<Arc<CompactionProofs>>,
    pub(super) visit: u64,
    pub(super) admission_refused: bool,
}

#[derive(Clone, Copy, Default)]
pub(in super::super) struct MembershipChecks<'a> {
    pub(super) store_wait: Duration,
    pub(super) historical_reads: Option<&'a Semaphore>,
    pub(super) proofs: Option<&'a CompactionProofs>,
    pub(super) visit: u64,
}

impl<'a> MembershipChecks<'a> {
    pub(super) fn verify(
        self,
        runtime: &'a SlotRuntime,
        loaded: &'a Loaded,
        plan: &'a SlotPlan,
        slot: &'a ObjectRef,
        cut: &'a SlotCutIdentity,
    ) -> impl Future<Output = Result<()>> + 'a {
        // Owner-side reconciliation nests inside the publication future. Keep one
        // heap-owned proof operation for both the bounded and ordinary paths.
        let proof = Box::pin(async move {
            let _permit = if let Some(limit) = self.historical_reads {
                let wait = root_trace::MembershipPermitWait::start();
                let permit = limit
                    .acquire()
                    .await
                    .expect("runtime keeps proof admission open");
                if let Some(wait) = wait {
                    wait.granted();
                }
                Some(permit)
            } else {
                None
            };
            let span = root_trace::MembershipSpan::start(slot, &cut.object);
            let result = s3v_objstore::with_snapshot_pending_wait(
                self.store_wait,
                runtime.verify_candidate_membership(loaded, plan, slot, cut),
            )
            .await;
            if let Some(span) = span {
                span.finish(result.is_ok());
            }
            result
        });
        let timeout = self
            .historical_reads
            .map(|_| runtime.blobs.operation_timeout());
        async move {
            match timeout {
                // The owner-turn timeout, where applicable, can cancel this scope earlier.
                Some(timeout) => tokio::time::timeout(timeout, proof)
                    .await
                    .map_err(|_| CommitError::Capacity(HISTORICAL_MEMBERSHIP_DEADLINE.into()))?,
                None => proof.await,
            }
        }
    }
}

#[derive(Default)]
pub(in super::super) struct ProofEntriesLock(parking_lot::Mutex<ProofEntries>);

impl ProofEntriesLock {
    /// Compatibility shim for callers in `slots::tests` that invoke `.lock().unwrap()`.
    #[cfg(test)]
    pub(super) fn lock(
        &self,
    ) -> std::result::Result<parking_lot::MutexGuard<'_, ProofEntries>, std::convert::Infallible>
    {
        Ok(self.0.lock())
    }
}

#[derive(Default)]
pub(in super::super) struct CompactionProofs {
    pub(super) entries: ProofEntriesLock,
    pub(super) next_visit: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
pub(super) struct ProofEntries {
    pub(super) by_slot: BTreeMap<(IndexId, u64), MembershipProof>,
    pub(super) insertion_order: std::collections::VecDeque<(IndexId, u64)>,
}

impl CompactionProofs {
    pub(super) fn verified_visit(
        &self,
        schema: &IndexSchema,
        plan: &SlotPlan,
        slot: &ObjectRef,
        cut: &SlotCutIdentity,
    ) -> Option<u64> {
        self.entries
            .0
            .lock()
            .by_slot
            .get(&(plan.header.index.clone(), plan.token.first_sequence))
            .filter(|proof| {
                &proof.schema == schema
                    && &proof.plan == plan
                    && &proof.slot == slot
                    && &proof.cut == cut
            })
            .map(|proof| proof.visit)
    }

    pub(super) fn verified(
        &self,
        visit: u64,
        schema: &IndexSchema,
        plan: &SlotPlan,
        slot: &ObjectRef,
        cut: &SlotCutIdentity,
    ) {
        let mut proofs = self.entries.0.lock();
        // Only a process-local optimization. Mutable receipt and exact plan are
        // checked on every visit, including index/owner/epoch in the plan header.
        let key = (plan.header.index.clone(), plan.token.first_sequence);
        let present = proofs.by_slot.contains_key(&key);
        if !present && proofs.by_slot.len() >= MAX_CUT_MEMBERS {
            if visit == 0 {
                return;
            }
            let oldest = proofs
                .insertion_order
                .pop_front()
                .expect("full proof cache");
            proofs.by_slot.remove(&oldest);
        }
        if visit != 0 && !present {
            proofs.insertion_order.push_back(key.clone());
        }
        proofs.by_slot.insert(
            key,
            MembershipProof {
                visit,
                schema: schema.clone(),
                plan: plan.clone(),
                slot: slot.clone(),
                cut: cut.clone(),
            },
        );
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct SlotJobArchive {
    pub(in super::super) format: u32,
    pub(in super::super) index: IndexId,
    pub(in super::super) job_id: String,
    pub(in super::super) record: crate::StoredJob,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct SlotTicketArchive {
    pub(in super::super) format: u32,
    pub(in super::super) index: IndexId,
    pub(in super::super) ticket_id: String,
    pub(in super::super) record: crate::StoredTicket,
}

#[derive(Clone, Copy)]
pub(in super::super) enum Restore<'a> {
    Job(&'a str),
    Ticket(&'a str),
}

pub(in super::super) fn reject_slot_as_manifest(
    id: &IndexId,
    manifest: &ManifestRef,
) -> Result<()> {
    if layout::slot_ordinal(id, &manifest.object.key).is_ok() {
        return Err(CommitError::GenerationConflict);
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct SlotRoot {
    pub(super) format: u32,
    pub(super) index: IndexId,
    pub(super) revision: u64,
    pub(super) cut: SlotCutIdentity,
    pub(super) core: IndexState,
    pub(super) manifest: Option<ManifestRef>,
    pub(super) manifests: BTreeMap<u64, ManifestRef>,
    pub(super) lifecycle: crate::LifecycleState,
    pub(super) retired: BTreeMap<u64, ManifestRef>,
    pub(super) retired_objects: BTreeMap<String, ObjectRef>,
    pub(super) tickets: BTreeMap<String, crate::StoredTicket>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) retirement_pages: Vec<ObjectRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) recovery: Option<SlotRecoveryProjection>,
}

impl SlotRoot {
    pub(super) fn from_state(id: &IndexId, mut state: IndexState) -> Self {
        state.wal.clear();
        state.requests.clear();
        let cut = state
            .slot_cut
            .clone()
            .expect("slot roots require an immutable cut");
        // A sealed frontier already prevents reallocation of earlier WAL
        // ordinals. Tickets and archived receipts retain deletion evidence.
        state.retired_objects.retain(|key, _| {
            !layout::slot_ordinal(id, key).is_ok_and(|slot| slot <= cut.terminal_slot)
        });
        Self {
            format: ROOT_FORMAT,
            index: id.clone(),
            revision: state.revision,
            cut,
            manifest: state.manifest.take(),
            manifests: std::mem::take(&mut state.manifests),
            lifecycle: std::mem::take(&mut state.lifecycle),
            retired: std::mem::take(&mut state.retired),
            retired_objects: std::mem::take(&mut state.retired_objects),
            tickets: std::mem::take(&mut state.tickets),
            core: state,
            recovery: None,
            retirement_pages: Vec::new(),
        }
    }

    pub(super) fn into_cached_state(
        self,
    ) -> (IndexState, Option<SlotRecoveryProjection>, Vec<ObjectRef>) {
        let recovery = self.recovery;
        let retirement_pages = self.retirement_pages;
        let mut state = self.core;
        state.revision = self.revision;
        state.manifest = self.manifest;
        state.manifests = self.manifests;
        state.lifecycle = self.lifecycle;
        state.retired = self.retired;
        state.retired_objects = self.retired_objects;
        state.tickets = self.tickets;
        (state, recovery, retirement_pages)
    }

    // Borrow the encoded values so the diagnostic measures the rejected wire
    // document, including escapes, without retaining payloads or reserializing it.
    pub(super) fn size_breakdown(&self, body: &[u8]) -> Option<serde_json::Value> {
        use serde_json::{json, value::RawValue};
        let fields: BTreeMap<&str, &RawValue> = serde_json::from_slice(body).ok()?;
        let mut sizes = serde_json::Map::new();
        let mut values_bytes = 0;
        for (name, raw) in fields {
            // Counts are logical records per field. Scalars and embedded singleton
            // projections count as one, absent optional records count as zero.
            let records = match name {
                "format" | "index" | "revision" | "cut" | "core" => 1,
                "manifest" => usize::from(self.manifest.is_some()),
                "manifests" => self.manifests.len(),
                "lifecycle" => {
                    self.lifecycle.jobs.len()
                        + self.lifecycle.archived.len()
                        + self.lifecycle.pins.len()
                }
                "retired" => self.retired.len(),
                "retired_objects" => self.retired_objects.len(),
                "tickets" => self.tickets.len(),
                "retirement_pages" => self.retirement_pages.len(),
                "recovery" => usize::from(self.recovery.is_some()),
                _ => return None,
            };
            let bytes = raw.get().len();
            values_bytes += bytes;
            sizes.insert(name.into(), json!({"bytes":bytes, "records":records}));
        }
        let mut wal_objects = 0;
        let mut manifest_objects = 0;
        let mut pending = 0;
        for stored in self.tickets.values() {
            pending += usize::from(!stored.ticket.completed);
            match stored.ticket.kind {
                RetirementKind::WalCompaction => wal_objects += stored.ticket.objects.len(),
                RetirementKind::Manifests => manifest_objects += stored.ticket.objects.len(),
            }
        }
        Some(
            json!({"bytes":body.len(), "limit":MAX_BATCH_BYTES, "fields":sizes,
            "framing_bytes":body.len().checked_sub(values_bytes)?,
            "pending_tickets":pending, "wal_ticket_objects":wal_objects,
            "manifest_ticket_objects":manifest_objects}),
        )
    }

    pub(super) fn with_recovery(
        &mut self,
        id: &IndexId,
        recovery: Option<SlotRecoveryProjection>,
    ) -> Result<()> {
        self.format = if recovery.is_some() {
            RECOVERY_ROOT_FORMAT
        } else {
            ROOT_FORMAT
        };
        self.recovery = recovery;
        self.validate_recovery(id)
    }

    pub(super) fn validate_recovery(&self, id: &IndexId) -> Result<()> {
        let Some(projection) = &self.recovery else {
            return if self.format == ROOT_FORMAT {
                Ok(())
            } else {
                Err(CommitError::Corrupt(
                    "recovery root lost its projection".into(),
                ))
            };
        };
        let corrupt = || CommitError::Corrupt("invalid slot recovery projection".into());
        if self.index != *id {
            return Err(CommitError::Corrupt("recovery root index".into()));
        }
        if projection.projection_version != SLOT_RECOVERY_PROJECTION_VERSION {
            return Err(CommitError::Corrupt("recovery projection version".into()));
        }
        if projection.active.len() > SLOT_RECOVERY_ACTIVE_HOLDS {
            return Err(CommitError::Capacity("recovery active holds".into()));
        }
        if projection.history_entries > SLOT_RECOVERY_HISTORY_ENTRIES
            || projection.history_bytes > SLOT_RECOVERY_HISTORY_BYTES
        {
            return Err(CommitError::Capacity("recovery history budget".into()));
        }
        if !projection.active.is_empty()
            && self.tickets.values().any(|ticket| !ticket.ticket.completed)
        {
            return Err(CommitError::Corrupt(
                "active recovery holds have pending tickets".into(),
            ));
        }
        let active_count = projection.active.len() as u64;
        let released_count = projection
            .history_entries
            .checked_sub(active_count)
            .ok_or_else(corrupt)?;
        match (&projection.released_history, released_count) {
            (None, 0) => {}
            (Some(history), released) if released > 0 => {
                let key = layout::slot_archive_path(
                    id,
                    layout::SlotArchiveKind::RecoveryHistory,
                    &released.to_string(),
                )
                .map_err(|_| corrupt())?;
                slot::validate_immutable_reference(id, history, &key.object_key)
                    .map_err(crate::slot_claim::codec)?;
            }
            _ => return Err(corrupt()),
        }
        let mut active_bytes = 0u64;
        for (point, record) in &projection.active {
            if record.hold.point_id != *point {
                return Err(CommitError::Corrupt("recovery point map identity".into()));
            }
            validate_recovery_record(id, record, false)?;
            active_bytes = active_bytes
                .checked_add(record.serialized_capture_bytes)
                .ok_or_else(corrupt)?;
        }
        if (released_count == 0 && projection.history_bytes != active_bytes)
            || (released_count > 0 && projection.history_bytes <= active_bytes)
        {
            return Err(CommitError::Corrupt(
                "recovery cumulative byte accounting".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn decode(
        self,
        id: &IndexId,
        identity: &SlotRootIdentity,
        selected: &SlotCutIdentity,
        encryption_required: bool,
    ) -> Result<(IndexState, Option<SlotRecoveryProjection>)> {
        self.validate_recovery(id)?;
        if self.index != *id
            || self.cut != *selected
            || self.revision != identity.revision
            || self.core.slot_cut != Some(selected.clone())
            || !matches!(
                (self.format, self.recovery.is_some()),
                (ROOT_FORMAT, false) | (RECOVERY_ROOT_FORMAT, true)
            )
        {
            return Err(CommitError::Corrupt(
                "slot lifecycle root identity mismatch".into(),
            ));
        }
        let recovery = self.recovery;
        let mut state = self.core;
        state.revision = self.revision;
        state.manifest = self.manifest;
        state.manifests = self.manifests;
        state.lifecycle = self.lifecycle;
        state.retired = self.retired;
        state.retired_objects = self.retired_objects;
        state.tickets = self.tickets;
        state.check_encryption(encryption_required)?;
        Ok((state, recovery))
    }
}
