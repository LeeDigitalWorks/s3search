//! Non-durable root adapter. Production never falls back to this adapter.
//!
//! Index membership and lifecycle execute in s3v-commit. This adapter composes
//! those candidates with root-only history, recovery and quota sidecars.
use super::{
    Clock, CommitRequest, Metadata, PublishManifestRequest, RetirementRequest,
    SeedBulkManifestRequest, SystemClock,
};
use crate::history::HistoryClass;
use crate::{Error, Result, model::*};
use async_trait::async_trait;
use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    sync::Arc,
    time::Duration,
};
use tokio::sync::Mutex;

pub struct MemoryMetadata {
    state: Mutex<BTreeMap<IndexId, State>>,
    clock: Arc<dyn Clock>,
    encryption_required: bool,
    quota_policy: Option<Arc<crate::policy::memory::MemoryPolicy>>,
    quota: Mutex<crate::quota::memory::Ledger>,
}

#[derive(Clone)]
struct State {
    core: s3v_commit::IndexState,
    history_rows: BTreeMap<Vec<u8>, usize>,
    recovery_holds: BTreeMap<String, crate::recovery::RecoveryCapture>,
    recovery_capture_bytes: u64,
}

impl State {
    fn new(schema: IndexSchema) -> Self {
        Self {
            core: s3v_commit::IndexState::new(schema, false),
            history_rows: BTreeMap::new(),
            recovery_holds: BTreeMap::new(),
            recovery_capture_bytes: 0,
        }
    }
}

impl Deref for State {
    type Target = s3v_commit::IndexState;

    fn deref(&self) -> &Self::Target {
        &self.core
    }
}

impl DerefMut for State {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.core
    }
}

impl Default for MemoryMetadata {
    fn default() -> Self {
        Self::with_clock(Arc::new(SystemClock))
    }
}
impl MemoryMetadata {
    async fn apply_manifest_retirement(
        &self,
        request: RetirementRequest<'_>,
        prioritize_wal: bool,
    ) -> Result<RetirementTicket> {
        s3v_commit::retirement_fingerprint(request, false)?;
        let mut states = self.state.lock().await;
        let mut candidate = states.get(request.id).ok_or(Error::NotFound)?.clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = if prioritize_wal {
            state.retire_manifests_with_wal_priority(request)?
        } else {
            state.retire_manifests(request)?
        };
        state.initialize_retirement_grace(self.clock.now_ms()?)?;
        self.publish_candidate(request.id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert((request.id).clone(), candidate);
        Ok(result)
    }

    async fn enqueue_job_inner(
        &self,
        id: &IndexId,
        job_id: &str,
        expected_generation: Option<u64>,
    ) -> Result<JobRecord> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = match expected_generation {
            Some(generation) => state.enqueue_scheduled_job(id, job_id, generation)?,
            None => state.enqueue_job(id, job_id)?,
        };
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(result)
    }

    async fn retire_closed_adapted(
        &self,
        request: RetirementRequest<'_>,
        inspector: Option<&dyn s3v_commit::ClosedRetirementInspector>,
    ) -> Result<RetirementTicket> {
        s3v_commit::index(request.id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states.get(request.id).ok_or(Error::NotFound)?.clone();
        candidate.check_encryption(self.encryption_required)?;
        candidate.ensure_closed()?;
        let result = match inspector {
            Some(inspector) => {
                candidate
                    .retire_verified_closed(request, inspector, self.clock.now_ms()?)
                    .await?
            }
            None => candidate.retire_closed_manifests(request)?,
        };
        candidate.initialize_retirement_grace(self.clock.now_ms()?)?;
        self.publish_candidate(request.id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert(request.id.clone(), candidate);
        Ok(result)
    }

    pub fn clock_now_ms(&self) -> Result<u64> {
        self.clock.now_ms()
    }

    /// Read the persisted deadline; zero denotes a ticket that predates grace
    /// initialization and still needs `await_retirement_grace` to stamp it.
    pub async fn retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        s3v_commit::index(id)?;
        s3v_commit::ticket_id(ticket_id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        state.retirement_grace(id, ticket_id).map_err(Into::into)
    }

    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        Self {
            state: Mutex::new(BTreeMap::new()),
            clock,
            encryption_required: false,
            quota_policy: None,
            quota: Mutex::new(crate::quota::memory::Ledger::default()),
        }
    }
    pub fn with_encryption_required(mut self, required: bool) -> Self {
        self.encryption_required = required;
        self
    }
    pub fn with_quota_policy(mut self, policy: Arc<crate::policy::memory::MemoryPolicy>) -> Self {
        self.quota_policy = Some(policy);
        self
    }
    pub fn new() -> Self {
        Self::default()
    }
}
// Enumerate bounded synthetic proof rows for quota tests.
fn candidate_row<K: serde::Serialize, V: serde::Serialize>(
    rows: &mut BTreeMap<Vec<u8>, usize>,
    id: &IndexId,
    kind: &str,
    key: &K,
    value: &V,
) -> Result<()> {
    let key = serde_json::to_vec(&(id, kind, key))?;
    rows.insert(key, serde_json::to_vec(value)?.len());
    Ok(())
}

fn charge_candidate(
    id: &IndexId,
    next: &mut State,
    quota: Option<&crate::quota::memory::Ledger>,
    guard: &mut crate::policy::memory::PolicyGuard<'_>,
    class: HistoryClass,
) -> Result<()> {
    let mut rows = BTreeMap::new();
    candidate_row(&mut rows, id, "state", &"", &next.core)?;
    candidate_row(&mut rows, id, "revision", &"", &next.revision)?;
    for (key, value) in &next.requests {
        candidate_row(&mut rows, id, "request", key, value)?;
    }
    for value in &next.wal {
        candidate_row(&mut rows, id, "wal", &value.token.first_sequence, value)?;
    }
    for (key, value) in &next.manifests {
        candidate_row(&mut rows, id, "manifest", key, value)?;
    }
    for (key, value) in &next.retired {
        candidate_row(&mut rows, id, "retired", key, value)?;
    }
    for (key, value) in &next.retired_objects {
        candidate_row(&mut rows, id, "object_tombstone", key, value)?;
    }
    for (key, value) in &next.tickets {
        candidate_row(&mut rows, id, "ticket", key, value)?;
    }
    for (key, value) in &next.lifecycle.jobs {
        candidate_row(&mut rows, id, "job", key, value)?;
    }
    for (key, value) in &next.lifecycle.archived {
        candidate_row(&mut rows, id, "job_receipt", key, value)?;
    }
    for (key, value) in &next.recovery_holds {
        candidate_row(&mut rows, id, "recovery_capture", key, value)?;
    }
    for (key, value) in &next.lifecycle.pins {
        candidate_row(&mut rows, id, "pin", key, value)?;
    }
    if let Some(quota) = quota {
        if let Some(usage) = quota.tenants.get(&id.tenant) {
            candidate_row(&mut rows, id, "quota_tenant", &"", usage)?;
        }
        if let Some(account) = quota.indexes.get(id) {
            candidate_row(
                &mut rows,
                id,
                "quota_index",
                &"",
                &(&account.usage, account.closed),
            )?;
            for (key, value) in &account.records {
                candidate_row(&mut rows, id, "quota_record", key, value)?;
            }
        }
        for (key, value) in &quota.uploads {
            if value.index == *id {
                candidate_row(&mut rows, id, "quota_upload", key, value)?;
            }
        }
    } else {
        for (key, bytes) in &next.history_rows {
            // Preserve quota row lengths when an operation only changes coordinator state.
            let parts: serde_json::Value = serde_json::from_slice(key)?;
            if parts[1]
                .as_str()
                .is_some_and(|kind| kind.starts_with("quota_"))
            {
                rows.insert(key.clone(), *bytes);
            }
        }
    }
    let mut growth = 0u64;
    for (key, bytes) in &rows {
        let delta = match next.history_rows.get(key) {
            Some(old) => bytes.saturating_sub(*old),
            None => key
                .len()
                .checked_add(*bytes)
                .ok_or(Error::QuotaExceeded("retained metadata bytes"))?,
        };
        growth = growth
            .checked_add(delta as u64)
            .ok_or(Error::QuotaExceeded("retained metadata bytes"))?;
    }
    guard.reserve_history(class, growth)?;
    next.history_rows = rows;
    Ok(())
}
impl MemoryMetadata {
    async fn publish_candidate(
        &self,
        id: &IndexId,
        next: &mut State,
        class: HistoryClass,
    ) -> Result<()> {
        if let Some(policy) = &self.quota_policy {
            let mut guard = policy
                .policy_guard(&id.tenant)
                .await
                .map_err(crate::quota::policy_error)?;
            charge_candidate(id, next, None, &mut guard, class)?;
        }
        Ok(())
    }

    async fn apply_manifest_update(
        &self,
        id: &IndexId,
        manifest: &ManifestRef,
        apply: impl FnOnce(&mut State) -> s3v_commit::Result<ManifestRef>,
    ) -> Result<ManifestRef> {
        let mut states = self.state.lock().await;
        let mut candidate = states.get(id).ok_or(Error::NotFound)?.clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        if let Some(prior) = state.manifests.get(&manifest.generation) {
            return s3v_commit::replay_manifest(prior, manifest).map_err(Into::into);
        }
        let mut policy_guard = if let Some(policy) = &self.quota_policy {
            let guard = policy
                .policy_guard(&id.tenant)
                .await
                .map_err(crate::quota::policy_error)?;
            crate::quota::require_policy(guard.policy(), crate::quota::UploadClass::Maintenance)?;
            let quota = self.quota.lock().await;
            quota.verify_reserved(id, &manifest.object)?;
            Some(guard)
        } else {
            None
        };
        let result = apply(state)?;
        if let Some(guard) = &mut policy_guard {
            charge_candidate(id, &mut candidate, None, guard, HistoryClass::Privileged)?;
        }
        states.insert(id.clone(), candidate);
        Ok(result)
    }
}
#[async_trait]
impl Metadata for MemoryMetadata {
    async fn read_recovery_capture(
        &self,
        id: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        s3v_commit::index(id)?;
        crate::recovery::point_id(point)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        let capture = state.recovery_holds.get(point).ok_or(Error::NotFound)?;
        capture.validate(id, point)?;
        if capture.hold.released {
            return Err(Error::LeaseExpired);
        }
        Ok(capture.clone())
    }
    fn supports_recovery(&self) -> bool {
        true
    }
    async fn capture_recovery_hold(
        &self,
        id: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        s3v_commit::index(id)?;
        crate::recovery::point_id(point)?;
        let mut states = self.state.lock().await;
        let original = states.get(id).ok_or(Error::NotFound)?;
        original.check_encryption(self.encryption_required)?;
        if let Some(prior) = original.recovery_holds.get(point) {
            prior.validate(id, point)?;
            return if prior.hold.released {
                Err(Error::LeaseExpired)
            } else {
                Ok(prior.clone())
            };
        }
        if original
            .tickets
            .values()
            .any(|ticket| !ticket.ticket.completed)
        {
            // Native Roots forbid simultaneous new holds and pending tickets.
            // Preserve that authority invariant in the reference adapter too;
            // this locked check precedes every revision/byte/history mutation.
            return Err(Error::RecoveryProtected);
        }
        if original
            .recovery_holds
            .values()
            .filter(|c| !c.hold.released)
            .count()
            >= crate::recovery::MAX_RECOVERY_HOLDS
            || original.recovery_holds.len() >= crate::recovery::MAX_CAPTURE_HISTORY_COUNT as usize
        {
            return Err(Error::Capacity("recovery holds".into()));
        }
        let mut next = original.clone();
        next.quota_enrolled = next.quota_enrolled();
        next.metadata_format = Some(next.metadata_format.unwrap_or(0).max(5));
        next.bump()?;
        let snapshot = next.lifecycle.view(&next, id, self.clock.now_ms()?)?;
        let capture = crate::recovery::RecoveryCapture {
            hold: crate::recovery::RecoveryHold {
                point_id: point.into(),
                index: id.clone(),
                captured_cursor: next.cursor,
                captured_revision: next.revision,
                released: false,
                resource_retired: next.resource_retirement.is_some(),
            },
            snapshot,
        };
        capture.validate(id, point)?;
        let bytes = serde_json::to_vec(&capture)?.len();
        if bytes > crate::recovery::MAX_CAPTURE_BYTES {
            return Err(Error::Capacity("recovery capture".into()));
        }
        next.recovery_capture_bytes = next
            .recovery_capture_bytes
            .checked_add(bytes as u64)
            .ok_or(Error::Capacity("recovery capture history".into()))?;
        if next.recovery_capture_bytes > crate::recovery::MAX_CAPTURE_HISTORY_BYTES {
            return Err(Error::Capacity("recovery capture history".into()));
        }
        next.recovery_holds.insert(point.into(), capture.clone());
        self.publish_candidate(id, &mut next, HistoryClass::Privileged)
            .await?;
        states.insert(id.clone(), next);
        Ok(capture)
    }
    async fn validate_recovery_hold(
        &self,
        id: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryHold> {
        s3v_commit::index(id)?;
        crate::recovery::point_id(point)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        let capture = state.recovery_holds.get(point).ok_or(Error::NotFound)?;
        capture.validate(id, point)?;
        if capture.hold.released {
            return Err(Error::LeaseExpired);
        }
        Ok(capture.hold.clone())
    }
    async fn release_recovery_hold(&self, id: &IndexId, point: &str) -> Result<()> {
        s3v_commit::index(id)?;
        crate::recovery::point_id(point)?;
        let mut states = self.state.lock().await;
        let mut next = states.get(id).ok_or(Error::NotFound)?.clone();
        next.check_encryption(self.encryption_required)?;
        let capture = next.recovery_holds.get_mut(point).ok_or(Error::NotFound)?;
        if capture.hold.released {
            return Ok(());
        }
        capture.hold.released = true;
        next.bump()?;
        self.publish_candidate(id, &mut next, HistoryClass::Privileged)
            .await?;
        states.insert(id.clone(), next);
        Ok(())
    }
    async fn ensure_deletion_allowed(&self, id: &IndexId) -> Result<()> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        if state.recovery_holds.values().any(|c| !c.hold.released) {
            return Err(Error::RecoveryProtected);
        }
        Ok(())
    }

    async fn retire_resource(&self, id: &IndexId) -> Result<ResourceRetirement> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        let mut next = state.clone();
        let result = next.close(id, self.clock.now_ms()?)?;
        let mut policy_guard = if let Some(policy) = &self.quota_policy {
            Some(
                policy
                    .policy_guard(&id.tenant)
                    .await
                    .map_err(crate::quota::policy_error)?,
            )
        } else {
            None
        };
        let mut quota = self.quota.lock().await;
        let mut next_quota = quota.clone();
        if self.quota_policy.is_some() {
            next_quota.close(id)?;
        }
        if let Some(guard) = &mut policy_guard {
            charge_candidate(
                id,
                &mut next,
                Some(&next_quota),
                guard,
                HistoryClass::Privileged,
            )?;
        }
        *state = next;
        *quota = next_quota;
        Ok(result)
    }
    async fn resource_retirement(&self, id: &IndexId) -> Result<Option<ResourceRetirement>> {
        s3v_commit::index(id)?;
        Ok(self
            .state
            .lock()
            .await
            .get(id)
            .ok_or(Error::NotFound)?
            .resource_retirement
            .clone())
    }
    async fn retired_lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state
            .retired_lifecycle_view(id, self.clock.now_ms()?)
            .map_err(Into::into)
    }
    async fn retire_closed_wal(
        &self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_closed()?;
        let result = state.retire_closed_wal(id, ticket_id, expected_revision)?;
        state.initialize_retirement_grace(self.clock.now_ms()?)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(result)
    }
    async fn retire_closed_manifests(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.retire_closed_adapted(request, None).await
    }

    async fn retire_verified_closed_manifest(
        &self,
        closure: &crate::resource_lifecycle::VerifiedClosedRetirement<'_>,
        ticket_id: &str,
    ) -> Result<RetirementTicket> {
        let request = closure.request(ticket_id);
        let inspector = super::RootClosedRetirementPlan::new(closure, ticket_id);
        self.retire_closed_adapted(request, Some(&inspector)).await
    }

    async fn reap_expired_readers(&self, id: &IndexId) -> Result<usize> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let count = candidate.reap_expired_readers(id, self.clock.now_ms()?)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(count)
    }
    async fn advance_retirement_ticket(
        &self,
        id: &IndexId,
        ticket: &str,
        expected: usize,
    ) -> Result<()> {
        let next = expected.checked_add(1).ok_or(Error::GenerationConflict)?;
        self.advance_retirement_ticket_to(id, ticket, expected, next)
            .await
    }
    async fn advance_retirement_ticket_to(
        &self,
        id: &IndexId,
        ticket: &str,
        expected: usize,
        next_object: usize,
    ) -> Result<()> {
        s3v_commit::index(id)?;
        s3v_commit::ticket_id(ticket)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let t = candidate.tickets.get(ticket).ok_or(Error::NotFound)?;
        if next_object <= expected || next_object > t.ticket.objects.len() {
            return Err(Error::GenerationConflict);
        }
        if t.ticket.next_object >= next_object {
            return Ok(());
        }
        if t.ticket.next_object < expected {
            return Err(Error::GenerationConflict);
        }
        let objects: Vec<_> = t.ticket.objects[t.ticket.next_object..next_object].to_vec();
        let mut policy_guard = if let Some(policy) = &self.quota_policy {
            Some(
                policy
                    .policy_guard(&id.tenant)
                    .await
                    .map_err(crate::quota::policy_error)?,
            )
        } else {
            None
        };
        let mut quota = self.quota.lock().await;
        let mut next = quota.clone();
        if self.quota_policy.is_some() {
            for object in &objects {
                next.release(id, object)?;
            }
        }
        candidate.advance_retirement_ticket_to(id, ticket, expected, next_object)?;
        if let Some(guard) = &mut policy_guard {
            charge_candidate(
                id,
                &mut candidate,
                Some(&next),
                guard,
                HistoryClass::Privileged,
            )?;
        }
        states.insert(id.clone(), candidate);
        *quota = next;
        Ok(())
    }
    async fn job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(job_id)?;
        let states = self.state.lock().await;
        let s = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        s.ensure_open()?;
        if self.quota_policy.is_some() && !s.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        s.job(id, job_id).map_err(Into::into)
    }
    async fn compact_index(
        &self,
        id: &IndexId,
        ticket: &str,
        revision: u64,
    ) -> Result<RetirementTicket> {
        let request = RetirementRequest {
            id,
            ticket_id: ticket,
            expected_revision: revision,
            generations: &[],
            objects: &[],
        };
        s3v_commit::retirement_fingerprint(request, true)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = state.compact_index(id, ticket, revision)?;
        state.initialize_retirement_grace(self.clock.now_ms()?)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(result)
    }
    async fn retire_manifests(&self, request: RetirementRequest<'_>) -> Result<RetirementTicket> {
        self.apply_manifest_retirement(request, false).await
    }

    async fn retire_manifests_with_wal_priority(
        &self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        self.apply_manifest_retirement(request, true).await
    }
    async fn retirement_ticket(&self, id: &IndexId, ticket: &str) -> Result<RetirementTicket> {
        s3v_commit::index(id)?;
        s3v_commit::ticket_id(ticket)?;
        self.state
            .lock()
            .await
            .get(id)
            .ok_or(Error::NotFound)?
            .retirement_ticket(id, ticket)
            .map_err(Into::into)
    }
    async fn await_retirement_grace(&self, id: &IndexId, ticket: &str) -> Result<u64> {
        s3v_commit::index(id)?;
        s3v_commit::ticket_id(ticket)?;
        let deadline = {
            let mut states = self.state.lock().await;
            let mut candidate = states
                .get(id)
                .ok_or(Error::NotFound)
                .and_then(|state| {
                    state.check_encryption(self.encryption_required)?;
                    Ok(state)
                })?
                .clone();
            if candidate
                .recovery_holds
                .values()
                .any(|capture| !capture.hold.released)
            {
                return Err(Error::RecoveryProtected);
            }
            if candidate.retirement_ticket(id, ticket)?.completed {
                return Ok(0);
            }
            candidate.initialize_retirement_grace(self.clock.now_ms()?)?;
            let deadline = candidate.retirement_grace(id, ticket)?;
            self.publish_candidate(id, &mut candidate, HistoryClass::Privileged)
                .await?;
            states.insert(id.clone(), candidate);
            Ok::<u64, Error>(deadline)
        }?;
        super::await_reclaim_deadline(self.clock.as_ref(), deadline).await
    }

    async fn complete_retirement_ticket(&self, id: &IndexId, ticket: &str) -> Result<()> {
        s3v_commit::index(id)?;
        s3v_commit::ticket_id(ticket)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let s = &mut candidate;
        s.complete_retirement_ticket(id, ticket)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(())
    }
    fn supports_lifecycle(&self) -> bool {
        true
    }
    async fn enqueue_job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        self.enqueue_job_inner(id, job_id, None).await
    }
    async fn enqueue_scheduled_job(
        &self,
        id: &IndexId,
        job_id: &str,
        expected_generation: u64,
    ) -> Result<JobRecord> {
        self.enqueue_job_inner(id, job_id, Some(expected_generation))
            .await
    }
    async fn claim_job(
        &self,
        id: &IndexId,
        job_id: &str,
        owner: &str,
        ttl: Duration,
    ) -> Result<ClaimedJob> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = state.claim_job(s3v_commit::JobClaimArgs {
            id,
            job_id,
            owner,
            ttl,
            now: self.clock.now_ms()?,
            nonce: &uuid::Uuid::new_v4().to_string(),
            ambiguous: false,
        })?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(result)
    }
    async fn publish_job_manifest(
        &self,
        token: &JobToken,
        manifest: &ManifestRef,
    ) -> Result<ManifestRef> {
        s3v_commit::index(&token.index)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(&token.index)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let mut policy_guard = if let Some(policy) = &self.quota_policy {
            let guard = policy
                .policy_guard(&token.index.tenant)
                .await
                .map_err(crate::quota::policy_error)?;
            if state
                .lifecycle
                .jobs
                .get(&token.job_id)
                .or_else(|| state.lifecycle.archived.get(&token.job_id))
                .is_none_or(|job| job.record.completed.is_none())
            {
                crate::quota::require_policy(
                    guard.policy(),
                    crate::quota::UploadClass::Maintenance,
                )?;
                self.quota
                    .lock()
                    .await
                    .verify_reserved(&token.index, &manifest.object)?;
            }
            Some(guard)
        } else {
            None
        };
        let result = state.publish_job_manifest(token, manifest, self.clock.now_ms()?)?;
        if let Some(guard) = &mut policy_guard {
            charge_candidate(
                &token.index,
                &mut candidate,
                None,
                guard,
                HistoryClass::Privileged,
            )?;
        }
        states.insert(token.index.clone(), candidate);
        Ok(result)
    }
    async fn fail_job(&self, token: &JobToken, failure: JobFailure) -> Result<JobRecord> {
        s3v_commit::index(&token.index)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(&token.index)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = state.fail_job(token, failure, self.clock.now_ms()?)?;
        self.publish_candidate(&token.index, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert(token.index.clone(), candidate);
        Ok(result)
    }
    async fn acquire_pin(
        &self,
        id: &IndexId,
        pin_id: &str,
        kind: PinKind,
        ttl: Duration,
    ) -> Result<SnapshotPin> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = state.acquire_pin(s3v_commit::PinAcquireArgs {
            id,
            pin_id,
            kind,
            ttl,
            now: self.clock.now_ms()?,
            nonce: &uuid::Uuid::new_v4().to_string(),
            ambiguous: false,
        })?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(result)
    }
    async fn renew_pin(&self, token: &PinToken, ttl: Duration) -> Result<PinToken> {
        s3v_commit::index(&token.index)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(&token.index)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let result = state.renew_pin(token, ttl, self.clock.now_ms()?)?;
        self.publish_candidate(&token.index, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert(token.index.clone(), candidate);
        Ok(result)
    }
    async fn validate_pin(&self, token: &PinToken) -> Result<()> {
        s3v_commit::index(&token.index)?;
        let states = self.state.lock().await;
        let state = states
            .get(&token.index)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        state
            .validate_pin(token, self.clock.now_ms()?)
            .map_err(Into::into)
    }
    async fn release_pin(&self, token: &PinToken) -> Result<()> {
        s3v_commit::index(&token.index)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(&token.index)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.release_pin(token)?;
        self.publish_candidate(&token.index, &mut candidate, HistoryClass::Privileged)
            .await?;
        states.insert(token.index.clone(), candidate);
        Ok(())
    }
    async fn lifecycle_view(&self, id: &IndexId) -> Result<LifecycleView> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        state
            .lifecycle_view(id, self.clock.now_ms()?)
            .map_err(Into::into)
    }
    async fn create_index(&self, id: &IndexId, schema: &IndexSchema) -> Result<()> {
        s3v_commit::index(id)?;
        s3v_commit::validate_schema(schema)?;
        let mut states = self.state.lock().await;
        if states.iter().any(|(key, state)| {
            key.tenant == id.tenant && state.encryption_required != self.encryption_required
        }) {
            return Err(Error::Invalid(
                "existing tenant requires complete offline encryption migration".into(),
            ));
        }
        if let Some(state) = states.get(id) {
            state.check_encryption(self.encryption_required)?;
            state.ensure_open()?;
            if self.quota_policy.is_some() && !state.quota_enrolled() {
                return Err(Error::Invalid(
                    "existing tenant requires complete offline quota migration".into(),
                ));
            }
            return if &state.schema == schema {
                Ok(())
            } else {
                Err(Error::AlreadyExists)
            };
        }
        let mut state = State::new(schema.clone());
        if self.encryption_required {
            state.encryption_required = true;
            state.metadata_format = Some(6);
        }
        if let Some(policy) = &self.quota_policy {
            let mut guard = policy
                .policy_guard(&id.tenant)
                .await
                .map_err(crate::quota::policy_error)?;
            let mut quota = self.quota.lock().await;
            let mut next = quota.clone();
            next.initialize(
                id,
                guard.policy(),
                !states.keys().any(|key| key.tenant == id.tenant),
            )?;
            state.quota_enrolled = true;
            state.metadata_format = Some(state.metadata_format.unwrap_or(0).max(4));
            charge_candidate(id, &mut state, Some(&next), &mut guard, HistoryClass::Main)?;
            *quota = next;
        }
        states.insert(id.clone(), state);
        Ok(())
    }
    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        Ok(state.schema.clone())
    }
    async fn assigned_api_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
        successor: &str,
    ) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(&expected.owner)?;
        s3v_commit::identifier(successor)?;
        if expected.epoch == 0 || expected.owner == successor {
            return Err(Error::Invalid("invalid assigned writer transition".into()));
        }
        expected.epoch.checked_add(1).ok_or(Error::Fenced)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        if state.writer.as_ref() != Some(expected) {
            return Err(Error::Fenced);
        }
        let durable = s3v_commit::parse_writer_fence_epochs(&expected.owner);
        if s3v_commit::parse_writer_fence_epochs(successor).regresses_below(durable) {
            return Err(Error::Fenced);
        }
        let token = state.claim(successor)?;
        state.bump()?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert(id.clone(), candidate);
        Ok(token)
    }
    async fn fence_same_owner_writer(
        &self,
        id: &IndexId,
        expected: &WriterToken,
    ) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(&expected.owner)?;
        if expected.epoch == 0 {
            return Err(Error::Invalid("invalid writer fence transition".into()));
        }
        expected.epoch.checked_add(1).ok_or(Error::Fenced)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        if state.writer.as_ref() != Some(expected) {
            return Err(Error::Fenced);
        }
        let token = state.claim(&expected.owner)?;
        state.bump()?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert(id.clone(), candidate);
        Ok(token)
    }
    async fn ensure_api_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(owner)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let token = state.ensure_api_writer(id, owner)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(token)
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(owner)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let writer = state.claim_writer(id, owner)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(writer)
    }
    async fn claim_writer_for_fence_epochs(
        &self,
        id: &IndexId,
        owner: &str,
        required: s3v_commit::WriterFenceEpochs,
    ) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(owner)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let writer = state.claim_writer_for_fence_epochs(id, owner, required)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(writer)
    }
    async fn claim_writer_for_fence_epoch(
        &self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        s3v_commit::identifier(owner)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let writer = state.claim_writer_for_fence_epoch(id, owner, fence_epoch)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(writer)
    }
    async fn fence_rebalance_epoch(
        &self,
        id: &IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<WriterToken> {
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let mut candidate = states
            .get(id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?
            .clone();
        let state = &mut candidate;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let writer = state.fence_rebalance_epoch(id, base_owner, rebalance_epoch)?;
        self.publish_candidate(id, &mut candidate, HistoryClass::Main)
            .await?;
        states.insert((id).clone(), candidate);
        Ok(writer)
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        s3v_commit::index(id)?;
        s3v_format::layout::validate_write_id(request)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        state
            .lookup_request(id, request, digest)
            .map_err(Into::into)
    }
    async fn commit(&self, args: CommitRequest<'_>) -> Result<CommitToken> {
        if self.quota_policy.is_some() {
            return Err(Error::Invalid("accounted commit required".into()));
        }
        s3v_commit::index(args.id)?;
        s3v_commit::validate_commit(
            args.request_id,
            args.digest,
            args.object,
            args.mutation_count,
        )?;
        let mut states = self.state.lock().await;
        let state = states
            .get_mut(args.id)
            .ok_or(Error::NotFound)
            .and_then(|s| {
                s.check_encryption(self.encryption_required)?;
                Ok(s)
            })?;
        state.commit(args).map_err(Into::into)
    }

    async fn commit_accounted(
        &self,
        args: CommitRequest<'_>,
        changes: &[crate::quota::RecordChange],
    ) -> Result<CommitToken> {
        let Some(policy) = &self.quota_policy else {
            return self.commit(args).await;
        };
        s3v_commit::index(args.id)?;
        s3v_commit::validate_commit(
            args.request_id,
            args.digest,
            args.object,
            args.mutation_count,
        )?;
        if changes.len() != args.mutation_count {
            return Err(Error::Invalid(
                "quota changes disagree with batch count".into(),
            ));
        }
        let core_changes: Vec<_> = changes
            .iter()
            .map(|change| s3v_commit::RecordChange {
                key: change.key.clone(),
                bytes: change.bytes,
            })
            .collect();
        let proof = s3v_commit::AccountedCommitProof::new(&args, &core_changes)?;
        let mut states = self.state.lock().await;
        let original = states.get(args.id).ok_or(Error::NotFound)?;
        original.check_encryption(self.encryption_required)?;
        original.ensure_open()?;
        if !original.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        // Exact request replay precedes reservation verification and writer fencing.
        if let Some(prior) = original.requests.get(args.request_id) {
            return s3v_commit::replay(prior, args.digest, original.cursor).map_err(Into::into);
        }
        if original.retired_objects.contains_key(&args.object.key) {
            return Err(Error::GenerationConflict);
        }
        let token = original.next_token(
            args.writer,
            args.schema_version,
            args.object.bytes,
            args.mutation_count,
        )?;
        let mut guard = policy
            .policy_guard(&args.id.tenant)
            .await
            .map_err(crate::quota::policy_error)?;
        let mut quota = self.quota.lock().await;
        let mut next_quota = quota.clone();
        // The exact reserved object and ordered changes are candidate state, never
        // independently published. Replay above cannot charge them a second time.
        next_quota.verify_reserved(args.id, args.object)?;
        next_quota.changes(args.id, original.cursor, changes, guard.policy())?;
        next_quota
            .indexes
            .get_mut(args.id)
            .unwrap()
            .usage
            .initialized_cursor = token.last_sequence;
        let mut next = original.clone();
        let committed = next.commit_accounted(args, &proof)?;
        if committed != token {
            return Err(Error::Corrupt(
                "quota cursor disagrees with core commit".into(),
            ));
        }
        charge_candidate(
            args.id,
            &mut next,
            Some(&next_quota),
            &mut guard,
            if crate::quota::class(changes) == crate::quota::UploadClass::Maintenance {
                HistoryClass::Privileged
            } else {
                HistoryClass::Main
            },
        )?;
        states.insert(args.id.clone(), next);
        *quota = next_quota;
        Ok(committed)
    }
    async fn preflight_write_quota(
        &self,
        id: &IndexId,
        changes: &[crate::quota::RecordChange],
    ) -> Result<()> {
        let Some(policy) = &self.quota_policy else {
            return Ok(());
        };
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let guard = policy
            .policy_guard(&id.tenant)
            .await
            .map_err(crate::quota::policy_error)?;
        self.quota
            .lock()
            .await
            .clone()
            .changes(id, state.cursor, changes, guard.policy())
    }
    async fn validate_upload_reservation(
        &self,
        id: &IndexId,
        object: &ObjectRef,
        class: crate::quota::UploadClass,
    ) -> Result<()> {
        s3v_commit::index(id)?;
        crate::storage::deletion_path(id, object)?;
        if self.quota_policy.is_none() {
            return Err(Error::Invalid(
                "upload reservation inspection requires quota enforcement".into(),
            ));
        }
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        state.ensure_open()?;
        if !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        let quota = self.quota.lock().await;
        let prior = quota
            .uploads
            .get(&object.key)
            .ok_or_else(|| Error::Corrupt("upload reservation missing".into()))?;
        crate::quota::validate_existing_upload(prior, id, object, class)
    }
    async fn reserve_upload(
        &self,
        id: &IndexId,
        object: &ObjectRef,
        class: crate::quota::UploadClass,
    ) -> Result<()> {
        let Some(policy) = &self.quota_policy else {
            return Ok(());
        };
        s3v_commit::index(id)?;
        let mut states = self.state.lock().await;
        let state = states.get_mut(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        state.ensure_open()?;
        if self.quota_policy.is_some() && !state.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        if state.retired_objects.contains_key(&object.key) {
            return Err(Error::GenerationConflict);
        }
        let mut guard = policy
            .policy_guard(&id.tenant)
            .await
            .map_err(crate::quota::policy_error)?;
        let mut quota = self.quota.lock().await;
        let mut next = quota.clone();
        next.reserve(id, object, class, guard.policy())?;
        let mut candidate = state.clone();
        charge_candidate(
            id,
            &mut candidate,
            Some(&next),
            &mut guard,
            if class == crate::quota::UploadClass::Maintenance {
                HistoryClass::Privileged
            } else {
                HistoryClass::Main
            },
        )?;
        *state = candidate;
        *quota = next;
        Ok(())
    }
    async fn quota_usage(&self, tenant: &str) -> Result<crate::quota::QuotaUsage> {
        s3v_commit::identifier(tenant)?;
        self.quota
            .lock()
            .await
            .tenants
            .get(tenant)
            .cloned()
            .ok_or(Error::NotFound)
    }
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let s = states.get(id).ok_or(Error::NotFound).and_then(|s| {
            s.check_encryption(self.encryption_required)?;
            Ok(s)
        })?;
        s.ensure_open()?;
        if self.quota_policy.is_some() && !s.quota_enrolled() {
            return Err(Error::Invalid(
                "existing tenant requires complete offline quota migration".into(),
            ));
        }
        s.snapshot(id).map_err(Into::into)
    }
    async fn commit_grouped_manifest_slot(
        &self,
        _id: &IndexId,
        _writer: &WriterToken,
        _batch: &WalBatch,
        _digest: &str,
        _changes: &[crate::quota::RecordChange],
        _members: &[(&str, usize)],
    ) -> Result<Option<CommitToken>> {
        Err(Error::Invalid(
            "grouped manifest slot commits require object metadata".into(),
        ))
    }
    async fn publish_manifest(&self, request: PublishManifestRequest<'_>) -> Result<ManifestRef> {
        s3v_commit::validate_publish(request)?;
        self.apply_manifest_update(request.id, request.manifest, |state| {
            state.publish_manifest(request)
        })
        .await
    }
    async fn seed_bulk_manifest(
        &self,
        request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        s3v_commit::validate_bulk_seed(request)?;
        self.apply_manifest_update(request.id, request.manifest, |state| {
            state.seed_bulk_manifest(request)
        })
        .await
    }
}

#[async_trait]
impl crate::recovery::inventory::RecoveryMetadataInventory for MemoryMetadata {
    async fn inventory_capture(
        &self,
        id: &IndexId,
        point: &str,
    ) -> Result<crate::recovery::RecoveryCapture> {
        self.read_recovery_capture(id, point).await
    }

    async fn inventory_requests(
        &self,
        id: &IndexId,
    ) -> Result<Vec<crate::recovery::inventory::RequestInventory>> {
        s3v_commit::index(id)?;
        let states = self.state.lock().await;
        let state = states.get(id).ok_or(Error::NotFound)?;
        state.check_encryption(self.encryption_required)?;
        state.lifecycle.integrity(state)?;
        let mut budget = crate::recovery::inventory::InventoryBudget::default();
        let mut out = Vec::new();
        for (request_id, prior) in &state.requests {
            s3v_format::layout::validate_write_id(request_id)
                .map_err(|_| Error::Corrupt("request inventory identity".into()))?;
            budget.charge_serialized(&(request_id, prior))?;
            let token = s3v_commit::replay(prior, &prior.0, state.cursor)?;
            if token.last_sequence > state.wal_floor {
                let wal = state
                    .wal
                    .iter()
                    .find(|w| w.token.first_sequence == token.first_sequence)
                    .ok_or_else(|| Error::Corrupt("request inventory WAL missing".into()))?;
                if wal.token != token || wal.request_id != *request_id || wal.digest != prior.0 {
                    return Err(Error::Corrupt("request inventory WAL mismatch".into()));
                }
            }
            out.push(crate::recovery::inventory::RequestInventory {
                request_id: request_id.clone(),
                digest: prior.0.clone(),
                token,
            });
        }
        Ok(out)
    }

    async fn inventory_metadata(
        &self,
        tenant: &str,
    ) -> Result<crate::recovery::inventory::MetadataInventory> {
        use crate::recovery::inventory::{
            InventoryBudget, MAX_INVENTORY_RESOURCES, MetadataInventory, ResourceInventory,
        };
        s3v_commit::identifier(tenant)?;
        // Mutations acquire state before quota; keep both held through the complete view.
        let states = self.state.lock().await;
        let quota = self.quota.lock().await;
        let mut budget = InventoryBudget::default();
        let mut resources = Vec::new();
        for (id, state) in states.iter().filter(|(id, _)| id.tenant == tenant) {
            if resources.len() >= MAX_INVENTORY_RESOURCES {
                return Err(Error::Capacity("recovery inventory resources".into()));
            }
            s3v_commit::index(id).map_err(|_| Error::Corrupt("inventory index identity".into()))?;
            s3v_commit::validate_schema(&state.schema)
                .map_err(|_| Error::Corrupt("inventory schema".into()))?;
            state.check_encryption(self.encryption_required)?;
            state.lifecycle.integrity(state)?;
            if state.cursor > i64::MAX as u64
                || state.wal_floor > state.cursor
                || state
                    .resource_retirement
                    .as_ref()
                    .is_some_and(|r| r.index != *id)
            {
                return Err(Error::Corrupt("inventory coordination state".into()));
            }
            budget.charge_serialized(&(id, &state.core))?;
            macro_rules! rows {
                ($collection:expr) => {
                    for row in $collection {
                        budget.charge_serialized(&(id, row))?;
                    }
                };
            }
            rows!(&state.wal);
            rows!(&state.requests);
            rows!(&state.manifests);
            rows!(&state.retired);
            rows!(&state.retired_objects);
            rows!(&state.tickets);
            rows!(&state.lifecycle.jobs);
            rows!(&state.lifecycle.archived);
            rows!(&state.lifecycle.pins);
            rows!(&state.recovery_holds);
            resources.push(ResourceInventory {
                index: id.clone(),
                schema: state.schema.clone(),
                cursor: state.cursor,
                revision: state.revision,
                retirement: state.resource_retirement.clone(),
                quota_enrolled: state.quota_enrolled(),
                encryption_required: state.encryption_required,
            });
        }
        let quota = quota.inventory_with_budget(tenant, &mut budget)?;
        let inventory = MetadataInventory {
            tenant: tenant.into(),
            resources,
            quota,
        };
        super::validate_inventory_quota(&inventory)?;
        Ok(inventory)
    }
}
