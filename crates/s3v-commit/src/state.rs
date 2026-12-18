//! Shared serializable index membership and lifecycle transitions.
//!
//! Every method mutates one caller-owned candidate. Durable backends publish that
//! candidate in one transaction/CAS; in-memory consumers add their sidecars under
//! their existing locks. All durable record shapes and fixed bounds stay unchanged.
use crate::{
    CommitError, MAX_RETIREMENT_OBJECTS, MAX_TREE_RETIREMENT_OBJECTS, Result, WAL_BATCH_CAPACITY,
    WAL_BYTE_CAPACITY,
};
use s3v_format::layout::{ENVELOPE_HEADER_BYTES, MAX_OBJECT_BYTES, checked_path};
use s3v_proto::{SlotCutIdentity, model::*};
use std::{collections::BTreeMap, time::Duration};

#[derive(Clone, Copy)]
pub struct CommitRequest<'a> {
    pub id: &'a IndexId,
    pub writer: &'a WriterToken,
    pub schema_version: u32,
    pub request_id: &'a str,
    pub digest: &'a str,
    pub object: &'a ObjectRef,
    pub mutation_count: usize,
}

#[derive(Clone, Copy)]
pub struct PublishManifestRequest<'a> {
    pub id: &'a IndexId,
    pub writer: &'a WriterToken,
    pub expected_generation: u64,
    pub manifest: &'a ManifestRef,
}

#[derive(Clone, Copy)]
pub struct SeedBulkManifestRequest<'a> {
    pub id: &'a IndexId,
    pub writer: &'a WriterToken,
    pub manifest: &'a ManifestRef,
}

#[derive(Clone, Copy)]
pub struct RetirementRequest<'a> {
    pub id: &'a IndexId,
    pub ticket_id: &'a str,
    pub expected_revision: u64,
    pub generations: &'a [u64],
    pub objects: &'a [ObjectRef],
}

/// Ordered quota effects and the exact reserved physical object supplied by the
/// composing quota ledger. The core never interprets quota policy or usage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountedCommitProof<'a> {
    pub reserved_object: &'a ObjectRef,
    pub changes: &'a [RecordChange],
}

/// Consumer-specific ordered change; this mirrors, without defining, root quota policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordChange {
    pub key: String,
    pub bytes: Option<u64>,
}

impl<'a> AccountedCommitProof<'a> {
    pub fn new(request: &CommitRequest<'a>, changes: &'a [RecordChange]) -> Result<Self> {
        let proof = Self {
            reserved_object: request.object,
            changes,
        };
        proof.validate(request)?;
        Ok(proof)
    }

    pub fn validate(&self, request: &CommitRequest<'_>) -> Result<()> {
        if self.reserved_object != request.object || self.changes.len() != request.mutation_count {
            return Err(CommitError::Invalid(
                "quota changes or reserved object disagree with commit".into(),
            ));
        }
        Ok(())
    }
}

/// Selected by the per-index Root CAS. Each acquisition gets a fresh fencing token.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompactionClaim {
    pub ticket_id: String,
    pub attempt: String,
    pub generation: Option<u64>,
    pub expires_at_ms: u64,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) compaction_claim: Option<CompactionClaim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_retirement: Option<ResourceRetirement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata_format: Option<u32>,
    #[serde(default, skip_serializing_if = "state_is_false")]
    pub quota_enrolled: bool,
    #[serde(default, skip_serializing_if = "state_is_false")]
    pub encryption_required: bool,
    #[serde(default, skip_serializing_if = "state_is_zero")]
    pub wal_floor: u64,
    #[serde(skip)]
    pub revision: u64,
    #[serde(skip)]
    pub tickets: BTreeMap<String, StoredTicket>,
    #[serde(skip)]
    pub retired: BTreeMap<u64, ManifestRef>,
    #[serde(skip)]
    pub retired_objects: BTreeMap<String, ObjectRef>,
    pub schema: IndexSchema,
    /// Set only by the authenticated slot adapter; legacy heads omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_cut: Option<SlotCutIdentity>,
    pub writer: Option<WriterToken>,
    pub cursor: u64,
    pub bytes: u64,
    pub batches: usize,
    pub claims: usize,
    #[serde(skip)]
    pub manifest: Option<ManifestRef>,
    #[serde(skip)]
    pub manifests: BTreeMap<u64, ManifestRef>,
    #[serde(skip)]
    pub wal: Vec<WalRef>,
    #[serde(skip)]
    pub requests: BTreeMap<String, (String, CommitToken)>,
    #[serde(skip)]
    pub lifecycle: LifecycleState,
}
pub const MAX_CLAIMS: usize = 1024;
/// Maximum byte length of an un-scoped base writer owner (`128 - "cf<u64::MAX>__rf<u64::MAX>__".len()`).
pub const MAX_BASE_WRITER_OWNER_LEN: usize = 80;
const _: () = assert!(MAX_BASE_WRITER_OWNER_LEN + 24 + 24 == 128);

pub fn identifier(value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(CommitError::Invalid(
            "identifier must contain 1..128 ASCII letters, digits, '-' or '_'".into(),
        ));
    }
    Ok(())
}

fn parse_positive_fence_digits(digits: &str) -> Option<u64> {
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u64>().ok().filter(|&epoch| epoch > 0)
}

/// Independent monotonic fence generations encoded in canonical writer owners.
///
/// Cell-placement (`cf<cell>__`) and virtual-partition rebalance (`rf<rebalance>__`)
/// generations are stored and compared component-wise so advancing one dimension can
/// never override a newer generation in the other dimension.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct WriterFenceEpochs {
    pub cell: u64,
    pub rebalance: u64,
}

impl WriterFenceEpochs {
    /// Returns `true` when at least one fence dimension is active.
    pub const fn is_fenced(self) -> bool {
        self.cell > 0 || self.rebalance > 0
    }

    /// Returns `true` when either dimension is strictly below `durable`.
    pub const fn regresses_below(self, durable: Self) -> bool {
        self.cell < durable.cell || self.rebalance < durable.rebalance
    }
}

/// Parse independent `(cell, rebalance)` fence epochs from a scoped writer owner.
pub fn parse_writer_fence_epochs(owner: &str) -> WriterFenceEpochs {
    let mut cell = 0;
    let mut rest = owner;
    if let Some(after_cf) = rest.strip_prefix("cf")
        && let Some((digits, tail)) = after_cf.split_once("__")
        && !tail.is_empty()
        && let Some(parsed) = parse_positive_fence_digits(digits)
    {
        cell = parsed;
        rest = tail;
    }
    let mut rebalance = 0;
    if let Some(after_rf) = rest.strip_prefix("rf")
        && let Some((digits, tail)) = after_rf.split_once("__")
        && !tail.is_empty()
        && let Some(parsed) = parse_positive_fence_digits(digits)
    {
        rebalance = parsed;
    }
    WriterFenceEpochs { cell, rebalance }
}

/// Extract a canonical placement fence epoch (`cf<E>__...`) from a writer owner name.
pub fn parse_cell_fence_epoch(owner: &str) -> Option<u64> {
    let epoch = parse_writer_fence_epochs(owner).cell;
    (epoch > 0).then_some(epoch)
}

/// Extract a canonical rebalance fence epoch (`rf<R>__...`) from a writer owner name.
pub fn parse_rebalance_fence_epoch(owner: &str) -> Option<u64> {
    let epoch = parse_writer_fence_epochs(owner).rebalance;
    (epoch > 0).then_some(epoch)
}

/// Validate a configured base writer owner so scoped owners fit within 128 bytes and cannot
/// collide with reserved canonical fence prefixes (`cf<E>__` or `rf<R>__`).
pub fn validate_base_writer_owner(owner: &str) -> Result<()> {
    identifier(owner)?;
    if owner.len() > MAX_BASE_WRITER_OWNER_LEN {
        return Err(CommitError::Invalid(format!(
            "writer owner must be at most {MAX_BASE_WRITER_OWNER_LEN} bytes"
        )));
    }
    let has_cf = owner
        .strip_prefix("cf")
        .and_then(|rest| rest.split_once("__"))
        .is_some_and(|(digits, tail)| {
            !tail.is_empty() && parse_positive_fence_digits(digits).is_some()
        });
    let has_rf = owner
        .strip_prefix("rf")
        .and_then(|rest| rest.split_once("__"))
        .is_some_and(|(digits, tail)| {
            !tail.is_empty() && parse_positive_fence_digits(digits).is_some()
        });
    if has_cf || has_rf {
        return Err(CommitError::Invalid(
            "writer owner must not use reserved 'cf<epoch>__' or 'rf<epoch>__' fence prefix".into(),
        ));
    }
    Ok(())
}

/// Format a writer owner scoped with independent cell-placement (`cf<C>__`) and
/// virtual-partition rebalance (`rf<R>__`) fence epochs.
pub fn format_scoped_writer_owner(
    owner: &str,
    cell_epoch: Option<u64>,
    rebalance_epoch: Option<u64>,
) -> Result<String> {
    let cell = cell_epoch.filter(|&e| e > 0);
    let rebal = rebalance_epoch.filter(|&e| e > 0);
    let existing = parse_writer_fence_epochs(owner);
    if existing.is_fenced() {
        identifier(owner)?;
        let expected = WriterFenceEpochs {
            cell: cell.unwrap_or(0),
            rebalance: rebal.unwrap_or(0),
        };
        return if existing == expected {
            Ok(owner.to_owned())
        } else {
            Err(CommitError::Fenced)
        };
    }
    validate_base_writer_owner(owner)?;
    let scoped = match (cell, rebal) {
        (Some(c), Some(r)) => format!("cf{c}__rf{r}__{owner}"),
        (Some(c), None) => format!("cf{c}__{owner}"),
        (None, Some(r)) => format!("rf{r}__{owner}"),
        (None, None) => owner.to_owned(),
    };
    identifier(&scoped)?;
    Ok(scoped)
}

/// Scope a writer owner name with its authoritative placement fence epoch (`cf<E>__<base_owner>`).
pub fn format_cell_fence_owner(owner: &str, fence_epoch: u64) -> Result<String> {
    if fence_epoch == 0 {
        return Err(CommitError::Invalid(
            "cell placement fence epoch must be positive".into(),
        ));
    }
    format_scoped_writer_owner(owner, Some(fence_epoch), None)
}
pub fn index(id: &IndexId) -> Result<()> {
    identifier(&id.tenant)?;
    identifier(&id.index)
}
pub fn validate_schema(schema: &IndexSchema) -> Result<()> {
    if schema.version != FORMAT_VERSION || schema.dimension == 0 || schema.dimension > 4096 {
        return Err(CommitError::Invalid(
            "unsupported schema version or dimension".into(),
        ));
    }
    Ok(())
}
pub fn validate_object(object: &ObjectRef) -> Result<()> {
    checked_path(&object.key)?;
    if object.sha256.len() != 64
        || !object
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || object.key.len() > 1024
        || object.bytes < ENVELOPE_HEADER_BYTES as u64
        || object.bytes > MAX_OBJECT_BYTES as u64
    {
        return Err(CommitError::Invalid(
            "invalid immutable object reference".into(),
        ));
    }
    Ok(())
}
pub fn validate_manifest(manifest: &ManifestRef) -> Result<()> {
    validate_object(&manifest.object)?;
    if manifest.format_version != FORMAT_VERSION
        || manifest.generation == 0
        || manifest.generation > i64::MAX as u64
        || manifest.indexed_through > i64::MAX as u64
    {
        return Err(CommitError::Invalid(
            "invalid manifest format, generation or watermark".into(),
        ));
    }
    Ok(())
}
fn validate_manifest_actor(id: &IndexId, writer: &WriterToken) -> Result<()> {
    index(id)?;
    identifier(&writer.owner)
}

pub fn validate_publish(request: PublishManifestRequest<'_>) -> Result<()> {
    validate_manifest_actor(request.id, request.writer)?;
    if request.expected_generation.checked_add(1) != Some(request.manifest.generation) {
        return Err(CommitError::Invalid(
            "proposed manifest generation must follow expected generation".into(),
        ));
    }
    validate_manifest(request.manifest)
}

pub fn validate_bulk_seed(request: SeedBulkManifestRequest<'_>) -> Result<()> {
    validate_manifest_actor(request.id, request.writer)?;
    validate_manifest(request.manifest)?;
    if request.manifest.generation != 1 || request.manifest.indexed_through == 0 {
        return Err(CommitError::Invalid(
            "bulk seed requires generation 1 and positive watermark".into(),
        ));
    }
    Ok(())
}

fn check_writer_and_manifest_admission(
    state: &IndexState,
    writer: &WriterToken,
    manifest: &ManifestRef,
) -> Result<()> {
    if state.writer.as_ref() != Some(writer) {
        return Err(CommitError::Fenced);
    }
    if state.manifests.len() >= MAX_MANIFEST_GENERATIONS as usize {
        return Err(CommitError::Capacity(
            "retained manifest generations".into(),
        ));
    }
    if state.retired.contains_key(&manifest.generation)
        || state.retired_objects.contains_key(&manifest.object.key)
    {
        return Err(CommitError::GenerationConflict);
    }
    Ok(())
}

pub fn validate_new_manifest(
    state: &IndexState,
    writer: &WriterToken,
    expected: u64,
    manifest: &ManifestRef,
) -> Result<()> {
    check_writer_and_manifest_admission(state, writer, manifest)?;
    let (generation, watermark) = state
        .manifest
        .as_ref()
        .map_or((0, 0), |m| (m.generation, m.indexed_through));
    if generation != expected {
        return Err(CommitError::GenerationConflict);
    }
    if manifest.indexed_through < watermark || manifest.indexed_through > state.cursor {
        return Err(CommitError::Invalid(
            "manifest watermark must advance within committed cursor".into(),
        ));
    }
    Ok(())
}
pub fn replay_manifest(prior: &ManifestRef, proposed: &ManifestRef) -> Result<ManifestRef> {
    if prior != proposed {
        Err(CommitError::GenerationConflict)
    } else {
        Ok(prior.clone())
    }
}
pub fn validate_commit(
    request: &str,
    digest: &str,
    object: &ObjectRef,
    count: usize,
) -> Result<()> {
    s3v_format::layout::validate_write_id(request)?;
    validate_object(object)?;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        || count == 0
        || count > MAX_MUTATIONS
    {
        return Err(CommitError::Invalid(
            "invalid WAL reference, digest, or mutation count".into(),
        ));
    }
    Ok(())
}
fn state_is_false(value: &bool) -> bool {
    !*value
}
impl IndexState {
    pub fn quota_enrolled(&self) -> bool {
        self.quota_enrolled || self.metadata_format == Some(4)
    }
    pub fn check_encryption(&self, required: bool) -> Result<()> {
        if self.encryption_required != required {
            return Err(CommitError::Invalid(
                "encryption profile mismatch; explicit migration required".into(),
            ));
        }
        Ok(())
    }
    pub fn new(schema: IndexSchema, encryption_required: bool) -> Self {
        Self {
            compaction_claim: None,
            metadata_format: if encryption_required { Some(6) } else { None },
            quota_enrolled: false,
            encryption_required,
            resource_retirement: None,
            wal_floor: 0,
            revision: 0,
            tickets: BTreeMap::new(),
            retired: BTreeMap::new(),
            retired_objects: BTreeMap::new(),
            schema,
            slot_cut: None,
            writer: None,
            cursor: 0,
            bytes: 0,
            batches: 0,
            claims: 0,
            manifest: None,
            manifests: BTreeMap::new(),
            wal: Vec::new(),
            requests: BTreeMap::new(),
            lifecycle: LifecycleState::default(),
        }
    }
    pub fn claim(&mut self, owner: &str) -> Result<WriterToken> {
        if self.claims >= MAX_CLAIMS {
            return Err(CommitError::Capacity("writer claims".into()));
        }
        let durable = self
            .writer
            .as_ref()
            .map(|w| parse_writer_fence_epochs(&w.owner))
            .unwrap_or_default();
        if parse_writer_fence_epochs(owner).regresses_below(durable) {
            return Err(CommitError::Fenced);
        }
        let epoch = self.writer.as_ref().map_or(Ok(1), |w| {
            w.epoch
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("epoch overflow".into()))
        })?;
        let writer = WriterToken {
            owner: owner.into(),
            epoch,
        };
        self.writer = Some(writer.clone());
        self.claims += 1;
        Ok(writer)
    }
    pub fn next_token(
        &self,
        writer: &WriterToken,
        version: u32,
        bytes: u64,
        count: usize,
    ) -> Result<CommitToken> {
        if self.writer.as_ref() != Some(writer) {
            return Err(CommitError::Fenced);
        }
        if self.schema.version != version {
            return Err(CommitError::Invalid("schema version mismatch".into()));
        }
        if self.batches >= MAX_WAL_BATCHES {
            return Err(CommitError::Capacity(WAL_BATCH_CAPACITY.into()));
        }
        if bytes > MAX_TAIL_BYTES.saturating_sub(self.bytes) {
            return Err(CommitError::Capacity(WAL_BYTE_CAPACITY.into()));
        }
        if self.cursor > i64::MAX as u64 - count as u64 {
            return Err(CommitError::Capacity("sequence overflow".into()));
        }
        Ok(CommitToken {
            first_sequence: self
                .cursor
                .checked_add(1)
                .ok_or_else(|| CommitError::Capacity("sequence overflow".into()))?,
            last_sequence: self
                .cursor
                .checked_add(count as u64)
                .ok_or_else(|| CommitError::Capacity("sequence overflow".into()))?,
        })
    }
}
pub fn replay(prior: &(String, CommitToken), digest: &str, cursor: u64) -> Result<CommitToken> {
    let token = &prior.1;
    if token.first_sequence == 0
        || token.last_sequence < token.first_sequence
        || token.last_sequence > cursor
        || token.last_sequence - token.first_sequence + 1 > MAX_MUTATIONS as u64
        || prior.0.len() != 64
        || !prior
            .0
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(CommitError::Corrupt("invalid durable request token".into()));
    }
    if prior.0 != digest {
        Err(CommitError::IdempotencyConflict)
    } else {
        Ok(prior.1.clone())
    }
}
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleState {
    pub jobs: BTreeMap<String, StoredJob>,
    pub archived: BTreeMap<String, StoredJob>,
    pub pins: BTreeMap<u16, PinSlot>,
}
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredJob {
    pub record: JobRecord,
    pub claims: BTreeMap<String, JobClaim>,
}
#[derive(Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinSlot {
    pub epoch: u64,
    pub live: Option<PinLease>,
    pub acquisition: Option<(String, PinLease)>,
}
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinLease {
    pub pin_id: String,
    pub kind: PinKind,
    pub epoch: u64,
    pub expires_at_ms: u64,
    pub base: JobBase,
}
fn base(state: &IndexState) -> JobBase {
    JobBase {
        schema: state.schema.clone(),
        cursor: state.cursor,
        manifest: state.manifest.clone(),
        expected_generation: state.manifest.as_ref().map_or(0, |m| m.generation),
        slot_cut: state.slot_cut.clone(),
    }
}
pub fn captured(state: &IndexState, base: &JobBase) -> Result<Snapshot> {
    if base.schema != state.schema
        || base.cursor > state.cursor
        || base.expected_generation != base.manifest.as_ref().map_or(0, |m| m.generation)
        || base
            .manifest
            .as_ref()
            .is_some_and(|m| m.indexed_through > base.cursor)
        || (base.cursor != state.wal_floor
            && !state
                .wal
                .iter()
                .any(|w| w.token.last_sequence == base.cursor))
    {
        return Err(CommitError::Corrupt(
            "invalid lifecycle snapshot base".into(),
        ));
    }
    if let Some(m) = &base.manifest {
        validate_manifest(m)
            .map_err(|_| CommitError::Corrupt("invalid lifecycle manifest".into()))?;
    }
    if base.manifest.as_ref().map_or(0, |m| m.indexed_through) < state.wal_floor {
        return Err(CommitError::Corrupt("snapshot requires pruned WAL".into()));
    }
    Ok(Snapshot {
        wal_floor: state.wal_floor,
        schema: base.schema.clone(),
        cursor: base.cursor,
        manifest: base.manifest.clone(),
        slot_cut: base.slot_cut.clone(),
        wal: state
            .wal
            .iter()
            .filter(|w| w.token.last_sequence <= base.cursor)
            .cloned()
            .collect(),
    })
}
pub fn expiry(now: u64, ttl: std::time::Duration) -> Result<u64> {
    if ttl < std::time::Duration::from_secs(30) || ttl > std::time::Duration::from_secs(300) {
        return Err(CommitError::Invalid(
            "lease TTL must be 30..300 seconds".into(),
        ));
    }
    now.checked_add(
        u64::try_from(ttl.as_millis())
            .map_err(|_| CommitError::Invalid("lease duration overflow".into()))?,
    )
    .ok_or_else(|| CommitError::Invalid("lease expiration overflow".into()))
}
fn job_token(id: &IndexId, record: &JobRecord, claim: &JobClaim) -> JobToken {
    JobToken {
        index: id.clone(),
        job_id: record.job_id.clone(),
        owner: claim.owner.clone(),
        epoch: claim.epoch,
    }
}
pub fn check_job(record: &JobRecord, token: &JobToken, now: u64, live: bool) -> Result<()> {
    let claim = record.claim.as_ref().ok_or(CommitError::Fenced)?;
    if record.job_id != token.job_id || claim.epoch != token.epoch || claim.owner != token.owner {
        return Err(CommitError::Fenced);
    }
    if live && now >= claim.expires_at_ms {
        return Err(CommitError::LeaseExpired);
    }
    Ok(())
}
fn pin_token(id: &IndexId, slot: u16, p: &PinLease) -> PinToken {
    PinToken {
        index: id.clone(),
        pin_id: p.pin_id.clone(),
        slot,
        epoch: p.epoch,
        kind: p.kind,
        expires_at_ms: p.expires_at_ms,
    }
}
pub struct JobClaimArgs<'a> {
    pub ambiguous: bool,
    pub id: &'a IndexId,
    pub job_id: &'a str,
    pub owner: &'a str,
    pub ttl: Duration,
    pub now: u64,
    pub nonce: &'a str,
}
pub struct PinAcquireArgs<'a> {
    pub id: &'a IndexId,
    pub pin_id: &'a str,
    pub kind: PinKind,
    pub ttl: Duration,
    pub now: u64,
    pub nonce: &'a str,
    pub ambiguous: bool,
}
pub fn validate_pin_slot(state: &IndexState, slot: u16, p: &PinSlot) -> Result<()> {
    let invalid = || CommitError::Corrupt("invalid lifecycle pin record".into());
    if slot >= MAX_PIN_SLOTS as u16 || p.epoch == 0 {
        return Err(invalid());
    }
    let (nonce, proof) = p.acquisition.as_ref().ok_or_else(invalid)?;
    if uuid::Uuid::parse_str(nonce).is_err() {
        return Err(invalid());
    }
    for l in std::iter::once(proof).chain(p.live.iter()) {
        if l.epoch != p.epoch
            || l.expires_at_ms == 0
            || uuid::Uuid::parse_str(&l.pin_id)
                .ok()
                .is_none_or(|u| u.to_string() != l.pin_id)
        {
            return Err(invalid());
        }
        if p.live.is_some() {
            captured(state, &l.base)?;
        }
    }
    if let Some(l) = &p.live
        && (l.pin_id != proof.pin_id
            || l.kind != proof.kind
            || l.base != proof.base
            || l.expires_at_ms < proof.expires_at_ms)
    {
        return Err(invalid());
    }
    Ok(())
}

impl LifecycleState {
    pub fn integrity(&self, state: &IndexState) -> Result<()> {
        let invalid = || CommitError::Corrupt("invalid lifecycle record".into());
        if self.jobs.len() > MAX_JOBS || self.pins.len() > MAX_PIN_SLOTS {
            return Err(invalid());
        }
        for (id, j) in &self.jobs {
            let r = &j.record;
            identifier(id).map_err(|_| invalid())?;
            if matches!(r.phase, JobPhase::Queued | JobPhase::Running) {
                captured(state, &r.base)?;
            }
            if &r.job_id != id || j.claims.len() > 256 {
                return Err(invalid());
            }
            match r.phase {
                JobPhase::Queued
                    if r.claim.is_none()
                        && r.completed.is_none()
                        && r.failure.is_none()
                        && j.claims.is_empty() => {}
                JobPhase::Running
                    if r.claim.is_some() && r.completed.is_none() && r.failure.is_none() => {}
                JobPhase::Completed
                    if r.claim.is_some() && r.completed.is_some() && r.failure.is_none() => {}
                JobPhase::Failed
                    if r.claim.is_some() && r.completed.is_none() && r.failure.is_some() => {}
                _ => return Err(invalid()),
            }
            if let Some(c) = &r.claim {
                identifier(&c.owner).map_err(|_| invalid())?;
                if c.epoch == 0 || c.expires_at_ms == 0 || !j.claims.values().any(|old| old == c) {
                    return Err(invalid());
                }
                let mut epochs = std::collections::BTreeSet::new();
                for (nonce, old) in &j.claims {
                    if uuid::Uuid::parse_str(nonce).is_err()
                        || identifier(&old.owner).is_err()
                        || old.epoch == 0
                        || old.epoch > c.epoch
                        || old.expires_at_ms == 0
                        || !epochs.insert(old.epoch)
                    {
                        return Err(invalid());
                    }
                }
            }
            if let Some(m) = &r.completed
                && (m.indexed_through != r.base.cursor
                    || r.base.expected_generation.checked_add(1) != Some(m.generation)
                    || state.manifests.get(&m.generation) != Some(m))
            {
                return Err(invalid());
            }
        }
        for (&slot, pin) in &self.pins {
            validate_pin_slot(state, slot, pin)?;
        }
        Ok(())
    }
    pub fn enqueue(&mut self, state: &IndexState, job_id: &str) -> Result<JobRecord> {
        identifier(job_id)?;
        if let Some(j) = self.jobs.get(job_id).or_else(|| self.archived.get(job_id)) {
            return Ok(j.record.clone());
        }
        if self.jobs.len() >= MAX_JOBS {
            return Err(CommitError::Capacity("retained lifecycle jobs".into()));
        }
        let record = JobRecord {
            job_id: job_id.into(),
            phase: JobPhase::Queued,
            base: base(state),
            claim: None,
            completed: None,
            failure: None,
        };
        self.jobs.insert(
            job_id.into(),
            StoredJob {
                record: record.clone(),
                claims: BTreeMap::new(),
            },
        );
        Ok(record)
    }
    pub fn claim(&mut self, state: &IndexState, args: JobClaimArgs<'_>) -> Result<ClaimedJob> {
        let JobClaimArgs {
            id,
            job_id,
            owner,
            ttl,
            now,
            nonce,
            ambiguous,
        } = args;
        identifier(job_id)?;
        identifier(owner)?;
        let expires_at_ms = expiry(now, ttl)?;
        let stored = self
            .jobs
            .get_mut(job_id)
            .or_else(|| self.archived.get_mut(job_id))
            .ok_or(CommitError::NotFound)?;
        if ambiguous && !stored.claims.contains_key(nonce) {
            return Err(CommitError::UnknownOutcome);
        }
        if !matches!(stored.record.phase, JobPhase::Queued | JobPhase::Running) {
            return Err(if ambiguous {
                CommitError::UnknownOutcome
            } else {
                CommitError::Invalid("job is terminal".into())
            });
        }
        let snapshot = captured(state, &stored.record.base)?;
        if let Some(prior) = stored.claims.get(nonce) {
            return Ok(ClaimedJob {
                record: stored.record.clone(),
                token: job_token(id, &stored.record, prior),
                snapshot,
            });
        }
        if !matches!(stored.record.phase, JobPhase::Queued | JobPhase::Running) {
            return Err(if ambiguous {
                CommitError::UnknownOutcome
            } else {
                CommitError::Invalid("job is terminal".into())
            });
        }
        if stored
            .record
            .claim
            .as_ref()
            .is_some_and(|c| now < c.expires_at_ms)
        {
            return Err(CommitError::Fenced);
        }
        if ambiguous {
            return Err(CommitError::UnknownOutcome);
        }
        let epoch = stored
            .record
            .claim
            .as_ref()
            .map_or(Some(1), |c| c.epoch.checked_add(1))
            .ok_or_else(|| CommitError::Capacity("job epoch overflow".into()))?;
        let claim = JobClaim {
            owner: owner.into(),
            epoch,
            expires_at_ms,
        };
        stored.claims.insert(nonce.into(), claim.clone());
        while stored.claims.len() > 256 {
            let oldest = stored
                .claims
                .iter()
                .min_by_key(|(_, c)| c.epoch)
                .map(|(n, _)| n.clone())
                .ok_or_else(|| CommitError::Corrupt("empty claim history".into()))?;
            stored.claims.remove(&oldest);
        }
        stored.record.claim = Some(claim.clone());
        stored.record.phase = JobPhase::Running;
        Ok(ClaimedJob {
            record: stored.record.clone(),
            token: job_token(id, &stored.record, &claim),
            snapshot,
        })
    }
    pub fn publish(
        &mut self,
        state: &mut IndexState,
        token: &JobToken,
        manifest: &ManifestRef,
        now: u64,
    ) -> Result<ManifestRef> {
        validate_manifest(manifest)?;
        if state.retired.contains_key(&manifest.generation)
            || state.retired_objects.contains_key(&manifest.object.key)
        {
            return Err(CommitError::GenerationConflict);
        }
        let record = &mut self
            .jobs
            .get_mut(&token.job_id)
            .or_else(|| self.archived.get_mut(&token.job_id))
            .ok_or(CommitError::NotFound)?
            .record;
        check_job(record, token, now, false)?;
        if record.phase == JobPhase::Completed {
            return replay_manifest(
                record.completed.as_ref().ok_or_else(|| {
                    CommitError::Corrupt("completed job has no publication".into())
                })?,
                manifest,
            );
        }
        check_job(record, token, now, true)?;
        if record.phase != JobPhase::Running {
            return Err(CommitError::Fenced);
        }
        if manifest.indexed_through != record.base.cursor
            || record.base.expected_generation.checked_add(1) != Some(manifest.generation)
        {
            return Err(CommitError::Invalid(
                "job publication must match captured cursor and next generation".into(),
            ));
        }
        if state.manifest.as_ref().map_or(0, |m| m.generation) != record.base.expected_generation {
            return Err(CommitError::GenerationConflict);
        }
        if state
            .manifest
            .as_ref()
            .is_some_and(|m| m.indexed_through > manifest.indexed_through)
        {
            return Err(CommitError::GenerationConflict);
        }
        captured(state, &record.base)?;
        if state.manifests.len() >= MAX_MANIFEST_GENERATIONS as usize {
            return Err(CommitError::Capacity(
                "retained manifest generations".into(),
            ));
        }
        state
            .manifests
            .insert(manifest.generation, manifest.clone());
        state.manifest = Some(manifest.clone());
        record.phase = JobPhase::Completed;
        record.completed = Some(manifest.clone());
        Ok(manifest.clone())
    }
    pub fn fail(&mut self, token: &JobToken, failure: JobFailure, now: u64) -> Result<JobRecord> {
        let record = &mut self
            .jobs
            .get_mut(&token.job_id)
            .or_else(|| self.archived.get_mut(&token.job_id))
            .ok_or(CommitError::NotFound)?
            .record;
        check_job(record, token, now, false)?;
        if record.phase == JobPhase::Failed && record.failure == Some(failure) {
            return Ok(record.clone());
        }
        check_job(record, token, now, true)?;
        if record.phase != JobPhase::Running {
            return Err(CommitError::Fenced);
        }
        record.phase = JobPhase::Failed;
        record.failure = Some(failure);
        Ok(record.clone())
    }
    pub fn acquire(&mut self, state: &IndexState, args: PinAcquireArgs<'_>) -> Result<SnapshotPin> {
        let PinAcquireArgs {
            id,
            pin_id,
            kind,
            ttl,
            now,
            nonce,
            ambiguous,
        } = args;
        if uuid::Uuid::parse_str(pin_id)
            .ok()
            .is_none_or(|u| u.to_string() != pin_id)
        {
            return Err(CommitError::Invalid(
                "pin identity must be a canonical UUID".into(),
            ));
        }
        let expires_at_ms = expiry(now, ttl)?;
        for (&slot, p) in &self.pins {
            if let Some((_, prior)) = p.acquisition.as_ref().filter(|(n, _)| n == nonce) {
                if prior
                    .base
                    .manifest
                    .as_ref()
                    .map_or(0, |m| m.indexed_through)
                    < state.wal_floor
                {
                    return Err(CommitError::UnknownOutcome);
                }
                return Ok(SnapshotPin {
                    token: pin_token(id, slot, prior),
                    snapshot: captured(state, &prior.base)?,
                });
            }
        }
        if ambiguous {
            return Err(CommitError::UnknownOutcome);
        }
        for (&slot, p) in &self.pins {
            if let Some(live) = &p.live
                && live.pin_id == pin_id
                && now < live.expires_at_ms
            {
                if live.kind != kind {
                    return Err(CommitError::IdempotencyConflict);
                }
                return Ok(SnapshotPin {
                    token: pin_token(id, slot, live),
                    snapshot: captured(state, &live.base)?,
                });
            }
        }
        let slot = (0..MAX_PIN_SLOTS as u16)
            .find(|s| {
                self.pins
                    .get(s)
                    .is_none_or(|p| p.live.as_ref().is_none_or(|l| now >= l.expires_at_ms))
            })
            .ok_or_else(|| CommitError::Capacity("snapshot pin slots".into()))?;
        let p = self.pins.entry(slot).or_default();
        let epoch = p
            .epoch
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("pin epoch overflow".into()))?;
        let lease = PinLease {
            pin_id: pin_id.into(),
            kind,
            epoch,
            expires_at_ms,
            base: base(state),
        };
        let result = SnapshotPin {
            token: pin_token(id, slot, &lease),
            snapshot: captured(state, &lease.base)?,
        };
        p.epoch = epoch;
        p.live = Some(lease.clone());
        p.acquisition = Some((nonce.into(), lease));
        Ok(result)
    }
    pub fn pin(&self, token: &PinToken, now: u64) -> Result<&PinLease> {
        let p = self.pins.get(&token.slot).ok_or(CommitError::Fenced)?;
        let live = p.live.as_ref().ok_or(CommitError::Fenced)?;
        if live.pin_id != token.pin_id || live.epoch != token.epoch || live.kind != token.kind {
            return Err(CommitError::Fenced);
        }
        if now >= live.expires_at_ms {
            return Err(CommitError::LeaseExpired);
        }
        Ok(live)
    }
    pub fn validate(&self, token: &PinToken, now: u64) -> Result<()> {
        self.pin(token, now).map(|_| ())
    }
    pub fn renew(
        &mut self,
        token: &PinToken,
        ttl: std::time::Duration,
        now: u64,
    ) -> Result<PinToken> {
        let expires = expiry(now, ttl)?;
        self.pin(token, now)?;
        let live = self
            .pins
            .get_mut(&token.slot)
            .and_then(|p| p.live.as_mut())
            .ok_or(CommitError::Fenced)?;
        live.expires_at_ms = live.expires_at_ms.max(expires);
        Ok(pin_token(&token.index, token.slot, live))
    }
    pub fn release(&mut self, token: &PinToken) -> Result<()> {
        let p = self.pins.get_mut(&token.slot).ok_or(CommitError::Fenced)?;
        if p.epoch != token.epoch {
            return Err(CommitError::Fenced);
        }
        if let Some(live) = &p.live
            && (live.pin_id != token.pin_id || live.kind != token.kind)
        {
            return Err(CommitError::Fenced);
        }
        p.live = None;
        Ok(())
    }
    pub fn view(&self, state: &IndexState, id: &IndexId, now: u64) -> Result<LifecycleView> {
        self.integrity(state)?;
        let mut active_ids = std::collections::BTreeSet::new();
        for p in self.pins.values() {
            if let Some(l) = &p.live
                && now < l.expires_at_ms
                && !active_ids.insert(&l.pin_id)
            {
                return Err(CommitError::Corrupt("duplicate live pin identity".into()));
            }
        }
        let current = if state.resource_retirement.is_some() {
            Snapshot {
                schema: state.schema.clone(),
                cursor: state.cursor,
                wal_floor: state.wal_floor,
                manifest: state.manifest.clone(),
                wal: state.wal.clone(),
                slot_cut: state.slot_cut.clone(),
            }
        } else {
            captured(state, &base(state))?
        };
        let jobs = self
            .jobs
            .values()
            .map(|j| {
                Ok(JobView {
                    record: j.record.clone(),
                    snapshot: if matches!(j.record.phase, JobPhase::Queued | JobPhase::Running) {
                        Some(captured(state, &j.record.base)?)
                    } else {
                        None
                    },
                })
            })
            .collect::<Result<_>>()?;
        let pins = self
            .pins
            .iter()
            .filter_map(|(&slot, p)| p.live.as_ref().map(|l| (slot, l)))
            .map(|(slot, l)| {
                Ok(SnapshotPin {
                    token: pin_token(id, slot, l),
                    snapshot: captured(state, &l.base)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(LifecycleView {
            revision: state.revision,
            pending_tickets: state
                .tickets
                .values()
                .filter(|t| !t.ticket.completed)
                .map(|t| t.ticket.clone())
                .collect(),
            current,
            retained_manifests: state.manifests.values().cloned().collect(),
            jobs,
            pins,
        })
    }
}

fn state_is_zero(value: &u64) -> bool {
    *value == 0
}
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredTicket {
    pub fingerprint: String,
    pub ticket: RetirementTicket,
    /// Absolute UTC milliseconds before which no object may be deleted.
    /// Zero (legacy) and `u64::MAX` (construction size reservation) are
    /// uninitialized markers, never far-future deletion permission.
    #[serde(default)]
    pub not_before_ms: u64,
}
/// Bounded counters over the pending tickets in one authenticated lifecycle Root.
#[derive(Default, serde::Serialize)]
pub struct RetirementInventory {
    pub wal_compaction: TicketInventory,
    pub manifests: TicketInventory,
}

#[derive(Default, serde::Serialize)]
pub struct TicketInventory {
    pub pending: usize,
    pub grace: usize,
    pub eligible: usize,
    pub uninitialized: usize,
    pub in_progress: usize,
    pub objects_remaining: usize,
}

impl RetirementInventory {
    pub fn from_state(state: &IndexState, now_ms: u64) -> Self {
        let mut inventory = Self::default();
        for stored in state.tickets.values().filter(|s| !s.ticket.completed) {
            let ticket = &stored.ticket;
            let count = match ticket.kind {
                RetirementKind::WalCompaction => &mut inventory.wal_compaction,
                RetirementKind::Manifests => &mut inventory.manifests,
            };
            count.pending += 1;
            count.in_progress += usize::from(ticket.next_object > 0);
            let remaining = ticket.objects.len().saturating_sub(ticket.next_object);
            count.objects_remaining += remaining;
            if remaining == 0 {
                count.eligible += 1;
            } else if matches!(stored.not_before_ms, 0 | u64::MAX) {
                count.uninitialized += 1;
            } else if now_ms >= stored.not_before_ms {
                count.eligible += 1;
            } else {
                count.grace += 1;
            }
        }
        inventory
    }
}

impl IndexState {
    /// Initialize all uninitialized pending tickets against one durable deadline.
    /// This is called inside the metadata mutation, before its conditional write
    /// or in-memory commit; it must not be replaced with a fresh delay on retry.
    pub fn initialize_retirement_grace(&mut self, now_ms: u64) -> Result<()> {
        let latest_pin = self
            .lifecycle
            .pins
            .values()
            .flat_map(|pin| {
                pin.live
                    .iter()
                    .chain(pin.acquisition.iter().map(|(_, lease)| lease))
            })
            .map(|lease| lease.expires_at_ms)
            .max()
            .unwrap_or(0);
        let latest = now_ms.max(latest_pin).max(
            self.resource_retirement
                .as_ref()
                .map_or(0, |retirement| retirement.retired_at_ms),
        );
        let deadline = latest
            .checked_add(s3v_proto::RECLAIM_GRACE_MS)
            .ok_or_else(|| CommitError::Capacity("reclaim grace deadline".into()))?;
        for ticket in self.tickets.values_mut() {
            if !ticket.ticket.completed && matches!(ticket.not_before_ms, 0 | u64::MAX) {
                ticket.not_before_ms = deadline;
            }
        }
        Ok(())
    }

    pub fn retirement_grace(&self, id: &IndexId, ticket_id: &str) -> Result<u64> {
        let ticket = self.tickets.get(ticket_id).ok_or(CommitError::NotFound)?;
        if ticket.ticket.ticket_id != ticket_id || ticket.ticket.index != *id {
            return Err(CommitError::Corrupt(
                "retirement grace identity mismatch".into(),
            ));
        }
        Ok(ticket.not_before_ms)
    }
}

pub fn ticket_id(value: &str) -> Result<()> {
    if uuid::Uuid::parse_str(value)
        .ok()
        .is_none_or(|u| u.to_string() != value)
    {
        return Err(CommitError::Invalid(
            "ticket identity must be a canonical UUID".into(),
        ));
    }
    Ok(())
}
pub const MAX_PENDING_RETIREMENT_TICKETS: usize = 256;
pub const WAL_TICKET_RESERVED: &str =
    "pending retirement slot reserved for eligible WAL compaction";
pub const PENDING_RETIREMENT_CAPACITY: &str = "pending retirement tickets";

pub fn retirement_fingerprint(request: RetirementRequest<'_>, compact: bool) -> Result<String> {
    use sha2::{Digest, Sha256};
    ticket_id(request.ticket_id)?;
    index(request.id)?;
    let object_limit = if compact {
        256
    } else {
        MAX_TREE_RETIREMENT_OBJECTS
    };
    if request.generations.len() > 256 || request.objects.len() > object_limit {
        return Err(CommitError::Capacity("retirement ticket references".into()));
    }
    if !compact && request.generations.is_empty() {
        return Err(CommitError::Invalid(
            "manifest retirement must select generations".into(),
        ));
    }
    let mut keys = std::collections::BTreeSet::new();
    let prefix = format!(
        "v1/tenants/{}/indexes/{}/",
        request.id.tenant, request.id.index
    );
    for object in request.objects {
        validate_object(object)?;
        if !object.key.starts_with(&prefix)
            || object
                .key
                .strip_prefix(&prefix)
                .is_some_and(|path| path.starts_with("slot-retirements/"))
            || !keys.insert(&object.key)
        {
            return Err(CommitError::Invalid(
                "retirement references must be unique and index scoped".into(),
            ));
        }
    }
    let mut gens = std::collections::BTreeSet::new();
    for g in request.generations {
        if *g == 0 || *g > i64::MAX as u64 || !gens.insert(g) {
            return Err(CommitError::Invalid(
                "invalid retirement generations".into(),
            ));
        }
    }
    Ok(s3v_format::encode_hex_lower(&Sha256::digest(
        serde_json::to_vec(&(compact, request.generations, request.objects))?,
    )))
}
impl IndexState {
    pub fn ensure_open(&self) -> Result<()> {
        if self.resource_retirement.is_some() {
            Err(CommitError::NotFound)
        } else {
            Ok(())
        }
    }
    pub fn ensure_closed(&self) -> Result<()> {
        if self.resource_retirement.is_some() {
            Ok(())
        } else {
            Err(CommitError::Invalid("resource is not retired".into()))
        }
    }
    pub fn close(&mut self, id: &IndexId, now: u64) -> Result<ResourceRetirement> {
        if let Some(prior) = &self.resource_retirement {
            return Ok(prior.clone());
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("revision overflow".into()))?;
        let receipt = ResourceRetirement {
            index: id.clone(),
            retired_at_ms: now,
        };
        for j in self.lifecycle.jobs.values_mut() {
            if matches!(j.record.phase, JobPhase::Queued | JobPhase::Running) {
                j.record.phase = JobPhase::Failed;
                j.record.failure = Some(JobFailure::ResourceRetired);
            }
        }
        self.resource_retirement = Some(receipt.clone());
        self.metadata_format = Some(self.metadata_format.unwrap_or(0).max(3));
        self.revision = revision;
        self.archive_jobs();
        Ok(receipt)
    }
    pub fn bump(&mut self) -> Result<()> {
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("revision overflow".into()))?;
        Ok(())
    }
    pub fn archive_jobs(&mut self) {
        let terminal: Vec<_> = self
            .lifecycle
            .jobs
            .iter()
            .filter(|(_, j)| matches!(j.record.phase, JobPhase::Completed | JobPhase::Failed))
            .map(|(id, _)| id.clone())
            .collect();
        for id in terminal {
            if let Some(j) = self.lifecycle.jobs.remove(&id) {
                self.lifecycle.archived.insert(id, j);
            }
        }
    }
    pub fn retire(
        &mut self,
        request: RetirementRequest<'_>,
        compact: bool,
    ) -> Result<RetirementTicket> {
        self.retire_bounded(request, compact, 90_000, false, false)
    }
    pub(crate) fn retire_bounded(
        &mut self,
        request: RetirementRequest<'_>,
        compact: bool,
        max_plaintext_bytes: usize,
        verified_closed: bool,
        prioritize_wal: bool,
    ) -> Result<RetirementTicket> {
        if self.resource_retirement.is_some() && !verified_closed && request.objects.len() > 256 {
            return Err(CommitError::Capacity(
                "closed retirement ticket references".into(),
            ));
        }
        let fingerprint = retirement_fingerprint(request, compact)?;
        if let Some(prior) = self.tickets.get(request.ticket_id) {
            if prior.fingerprint != fingerprint {
                return Err(CommitError::IdempotencyConflict);
            }
            return Ok(prior.ticket.clone());
        }
        if self.revision != request.expected_revision {
            return Err(CommitError::GenerationConflict);
        }
        if self
            .tickets
            .values()
            .filter(|t| !t.ticket.completed)
            .count()
            >= MAX_PENDING_RETIREMENT_TICKETS
        {
            return Err(CommitError::Capacity(PENDING_RETIREMENT_CAPACITY.into()));
        }
        let mut protected = std::collections::BTreeSet::new();
        if self.resource_retirement.is_none()
            && let Some(m) = &self.manifest
        {
            protected.insert(m.generation);
        }
        let mut floor = if self.resource_retirement.is_some() {
            self.cursor
        } else {
            self.manifest.as_ref().map_or(0, |m| m.indexed_through)
        };
        for p in self.lifecycle.pins.values().filter_map(|p| p.live.as_ref()) {
            floor = floor.min(p.base.manifest.as_ref().map_or(0, |m| {
                protected.insert(m.generation);
                m.indexed_through
            }));
        }
        for j in self
            .lifecycle
            .jobs
            .values()
            .filter(|j| matches!(j.record.phase, JobPhase::Queued | JobPhase::Running))
        {
            floor = floor.min(j.record.base.manifest.as_ref().map_or(0, |m| {
                protected.insert(m.generation);
                m.indexed_through
            }));
        }
        let manifests = request
            .generations
            .iter()
            .map(|g| {
                if protected.contains(g) {
                    return Err(CommitError::GenerationConflict);
                }
                self.manifests.get(g).cloned().ok_or(CommitError::NotFound)
            })
            .collect::<Result<Vec<_>>>()?;
        if self.resource_retirement.is_some() && !compact && !verified_closed {
            // A caller-supplied closure is authorized only within selected immutable
            // checkpoint namespaces. Shared namespaces remain protected as a whole.
            let checkpoint_prefix = format!(
                "v1/tenants/{}/indexes/{}/checkpoints/",
                request.id.tenant, request.id.index
            );
            let selected: Vec<_> = manifests
                .iter()
                .map(|m| {
                    let uuid = m
                        .object
                        .key
                        .strip_prefix(&checkpoint_prefix)?
                        .strip_suffix("/manifest")?;
                    let parsed = uuid::Uuid::parse_str(uuid).ok()?;
                    if parsed.to_string() != uuid {
                        return None;
                    }
                    Some(format!("{checkpoint_prefix}{uuid}/"))
                })
                .collect();
            if selected.iter().any(Option::is_none) {
                return Err(CommitError::Invalid(
                    "invalid checkpoint root namespace".into(),
                ));
            }
            for object in request.objects {
                let prefix = selected
                    .iter()
                    .flatten()
                    .find(|p| object.key.starts_with(p.as_str()))
                    .ok_or_else(|| {
                        CommitError::Invalid("closure object outside selected checkpoint".into())
                    })?;
                if self.manifests.values().any(|m| {
                    !request.generations.contains(&m.generation)
                        && m.object.key.starts_with(prefix.as_str())
                }) {
                    return Err(CommitError::GenerationConflict);
                }
            }
        }
        let mut objects = request.objects.to_vec();
        for m in &manifests {
            if !objects.contains(&m.object)
                && !self.manifests.values().any(|other| {
                    !request.generations.contains(&other.generation) && other.object == m.object
                })
            {
                return Err(CommitError::Invalid(
                    "retirement closure omits manifest root".into(),
                ));
            }
        }
        let retained_roots = self
            .manifests
            .values()
            .filter(|m| !request.generations.contains(&m.generation))
            .map(|m| &m.object)
            .chain(
                self.wal
                    .iter()
                    .filter(|w| !compact || w.token.last_sequence > floor)
                    .map(|w| &w.object),
            );
        if retained_roots
            .into_iter()
            .any(|r| objects.iter().any(|o| o.key == r.key))
        {
            return Err(CommitError::GenerationConflict);
        }
        if compact {
            for w in self.wal.iter().filter(|w| w.token.last_sequence <= floor) {
                if self.requests.get(&w.request_id) != Some(&(w.digest.clone(), w.token.clone())) {
                    return Err(CommitError::Corrupt(
                        "pruned WAL request receipt mismatch".into(),
                    ));
                }
            }
        }
        if compact {
            objects.extend(
                self.wal
                    .iter()
                    .filter(|w| w.token.last_sequence <= floor)
                    .map(|w| w.object.clone()),
            );
        }
        if compact && objects.len() > 256 {
            return Err(CommitError::Capacity("retirement ticket references".into()));
        }
        retirement_fingerprint(
            RetirementRequest {
                id: request.id,
                ticket_id: request.ticket_id,
                expected_revision: request.expected_revision,
                generations: request.generations,
                objects: &objects,
            },
            compact,
        )?;
        let revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| CommitError::Capacity("revision overflow".into()))?;
        let empty = objects.is_empty();
        let mut ticket = RetirementTicket {
            next_object: 0,
            kind: if compact {
                RetirementKind::WalCompaction
            } else {
                RetirementKind::Manifests
            },
            ticket_id: request.ticket_id.into(),
            index: request.id.clone(),
            revision,
            wal_floor: if compact { floor } else { self.wal_floor },
            generations: request.generations.to_vec(),
            objects,
            completed: empty,
        };
        let mut stored = StoredTicket {
            fingerprint,
            ticket: ticket.clone(),
            // Reserve room for an absolute timestamp when compacting a large
            // ticket. Native cleanup stamps selected tickets in a later Root.
            not_before_ms: u64::MAX,
        };
        while compact
            && serde_json::to_vec(&stored)?.len() > max_plaintext_bytes
            && !ticket.objects.is_empty()
        {
            ticket.objects.pop();
            floor = ticket
                .objects
                .last()
                .and_then(|o| self.wal.iter().find(|w| w.object == *o))
                .map_or(self.wal_floor, |w| w.token.last_sequence);
            ticket.wal_floor = floor;
            ticket.completed = ticket.objects.is_empty();
            stored.ticket = ticket.clone();
        }
        let tickets = if compact {
            if serde_json::to_vec(&stored)?.len() > max_plaintext_bytes {
                return Err(CommitError::Capacity(
                    "retirement ticket encoded bytes".into(),
                ));
            }
            vec![stored]
        } else if stored.ticket.objects.len() > MAX_RETIREMENT_OBJECTS {
            // Format 16 checkpoints (> 2,048 objects) chunk into <= 64 StoredTickets of up to
            // MAX_RETIREMENT_OBJECTS each, fitting each ticket inside a <= 1 MiB page/archive.
            split_manifest_ticket(
                stored,
                MAX_RETIREMENT_OBJECTS,
                MAX_BATCH_BYTES.saturating_sub(128),
            )?
        } else {
            // Preserve <= 256-object ticket chunks for ordinary (<= 2,048-object) retirements.
            split_manifest_ticket(stored, 256, max_plaintext_bytes)?
        };
        let after = self
            .tickets
            .values()
            .filter(|t| !t.ticket.completed)
            .count()
            + tickets.iter().filter(|t| !t.ticket.completed).count();
        if after > MAX_PENDING_RETIREMENT_TICKETS {
            return Err(CommitError::Capacity(PENDING_RETIREMENT_CAPACITY.into()));
        }
        // The same revision supplies the protected floor, split-ticket count and
        // final CAS. A concurrent checkpoint, pin or compaction forces replanning.
        if prioritize_wal
            && after == MAX_PENDING_RETIREMENT_TICKETS
            && self.wal.iter().any(|w| w.token.last_sequence <= floor)
        {
            return Err(CommitError::Capacity(WAL_TICKET_RESERVED.into()));
        }
        if tickets
            .iter()
            .any(|t| self.tickets.contains_key(&t.ticket.ticket_id))
        {
            return Err(CommitError::IdempotencyConflict);
        }
        if compact {
            self.wal.retain(|w| w.token.last_sequence > floor);
            self.wal_floor = floor;
            self.batches = self.wal.len();
            self.bytes = self.wal.iter().map(|w| w.object.bytes).sum();
        }
        for m in manifests {
            if self
                .manifest
                .as_ref()
                .is_some_and(|current| current.generation == m.generation)
            {
                self.manifest = None;
            }
            self.manifests.remove(&m.generation);
            self.retired.insert(m.generation, m);
        }
        for object in tickets.iter().flat_map(|t| &t.ticket.objects) {
            self.retired_objects
                .insert(object.key.clone(), object.clone());
        }
        self.metadata_format = Some(self.metadata_format.unwrap_or(0).max(
            if self.resource_retirement.is_some() {
                3
            } else {
                2
            },
        ));
        self.revision = revision;
        self.archive_jobs();
        let primary = tickets[0].ticket.clone();
        for stored in tickets {
            self.tickets.insert(stored.ticket.ticket_id.clone(), stored);
        }
        Ok(primary)
    }
}

fn split_manifest_ticket(
    mut template: StoredTicket,
    max_objects: usize,
    max_bytes: usize,
) -> Result<Vec<StoredTicket>> {
    use sha2::{Digest, Sha256};
    let objects = std::mem::take(&mut template.ticket.objects);
    let primary = template.ticket.ticket_id.clone();
    // Reserve space for a four-digit progress cursor (`<= 2048`) before deletion
    // advances the stored receipt.
    let overhead =
        serde_json::to_vec(&template)?.len() + if template.ticket.completed { 0 } else { 3 };
    if overhead > max_bytes {
        return Err(CommitError::Capacity(
            "retirement ticket encoded bytes".into(),
        ));
    }
    let mut tickets = Vec::new();
    let mut bytes = overhead;
    for object in objects {
        let charge = serde_json::to_vec(&object)?.len() + 1;
        if overhead + charge > max_bytes {
            return Err(CommitError::Capacity(
                "retirement object exceeds ticket byte limit".into(),
            ));
        }
        if template.ticket.objects.len() == max_objects || bytes + charge > max_bytes {
            let next_objects = std::mem::take(&mut template.ticket.objects);
            let mut page = template.clone();
            page.ticket.objects = next_objects;
            tickets.push(page);
            let digest = Sha256::digest(format!(
                "s3search-retirement-page:{primary}:{}",
                tickets.len()
            ));
            let mut id = [0; 16];
            id.copy_from_slice(&digest[..16]);
            id[6] = (id[6] & 0x0f) | 0x50;
            id[8] = (id[8] & 0x3f) | 0x80;
            template.ticket.ticket_id = uuid::Uuid::from_bytes(id).to_string();
            bytes = overhead;
        }
        bytes += charge;
        template.ticket.objects.push(object);
    }
    tickets.push(template);
    Ok(tickets)
}

impl IndexState {
    /// One logical commit candidate: replay is checked before writer fencing, and
    /// the request receipt, WAL membership, cursor, byte count and revision advance together.
    pub fn commit(&mut self, request: CommitRequest<'_>) -> Result<CommitToken> {
        self.commit_inner(request, None)
    }

    /// The quota ledger checks this exact ordered proof under its own locks. Applying
    /// its next ledger and this state candidate remains one consumer-side transaction.
    pub fn commit_accounted(
        &mut self,
        request: CommitRequest<'_>,
        proof: &AccountedCommitProof<'_>,
    ) -> Result<CommitToken> {
        proof.validate(&request)?;
        self.commit_inner(request, Some(proof))
    }

    fn commit_inner(
        &mut self,
        request: CommitRequest<'_>,
        accounted: Option<&AccountedCommitProof<'_>>,
    ) -> Result<CommitToken> {
        index(request.id)?;
        validate_commit(
            request.request_id,
            request.digest,
            request.object,
            request.mutation_count,
        )?;
        self.ensure_open()?;
        if let Some(prior) = self.requests.get(request.request_id) {
            return replay(prior, request.digest, self.cursor);
        }
        if self.retired_objects.contains_key(&request.object.key) {
            return Err(CommitError::GenerationConflict);
        }
        if let Some(proof) = accounted {
            proof.validate(&request)?;
        }
        let token = self.next_token(
            request.writer,
            request.schema_version,
            request.object.bytes,
            request.mutation_count,
        )?;
        self.bump()?;
        self.cursor = token.last_sequence;
        self.bytes += request.object.bytes;
        self.batches += 1;
        self.requests.insert(
            request.request_id.into(),
            (request.digest.into(), token.clone()),
        );
        self.wal.push(WalRef {
            object: request.object.clone(),
            token: token.clone(),
            request_id: request.request_id.into(),
            digest: request.digest.into(),
            slot: None,
        });
        Ok(token)
    }

    pub fn lookup_request(
        &self,
        id: &IndexId,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        index(id)?;
        s3v_format::layout::validate_write_id(request_id)?;
        self.ensure_open()?;
        self.requests
            .get(request_id)
            .map(|prior| replay(prior, digest, self.cursor))
            .transpose()
    }

    pub fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        index(id)?;
        self.ensure_open()?;
        Ok(Snapshot {
            wal_floor: self.wal_floor,
            schema: self.schema.clone(),
            cursor: self.cursor,
            wal: self.wal.clone(),
            manifest: self.manifest.clone(),
            slot_cut: self.slot_cut.clone(),
        })
    }

    pub fn ensure_api_writer(&mut self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        index(id)?;
        identifier(owner)?;
        self.ensure_open()?;
        if let Some(current) = &self.writer {
            return if current.owner == owner {
                Ok(current.clone())
            } else {
                Err(CommitError::Fenced)
            };
        }
        let token = self.claim(owner)?;
        self.bump()?;
        Ok(token)
    }

    pub fn claim_writer(&mut self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        index(id)?;
        identifier(owner)?;
        self.ensure_open()?;
        let token = self.claim(owner)?;
        self.bump()?;
        Ok(token)
    }

    pub fn claim_writer_for_fence_epochs(
        &mut self,
        id: &IndexId,
        owner: &str,
        required: WriterFenceEpochs,
    ) -> Result<WriterToken> {
        index(id)?;
        identifier(owner)?;
        if !required.is_fenced() || parse_writer_fence_epochs(owner) != required {
            return Err(CommitError::Invalid(
                "fenced writer owner must match positive fence epochs".into(),
            ));
        }
        self.ensure_open()?;
        let durable = self
            .writer
            .as_ref()
            .map(|w| parse_writer_fence_epochs(&w.owner))
            .unwrap_or_default();
        if required.regresses_below(durable) {
            return Err(CommitError::Fenced);
        }
        if required == durable
            && let Some(current) = &self.writer
        {
            return if current.owner == owner {
                Ok(current.clone())
            } else {
                Err(CommitError::Fenced)
            };
        }
        let token = self.claim(owner)?;
        self.bump()?;
        Ok(token)
    }

    pub fn claim_writer_for_fence_epoch(
        &mut self,
        id: &IndexId,
        owner: &str,
        fence_epoch: u64,
    ) -> Result<WriterToken> {
        if fence_epoch == 0 {
            return Err(CommitError::Invalid(
                "fenced writer owner must encode positive fence_epoch".into(),
            ));
        }
        self.claim_writer_for_fence_epochs(
            id,
            owner,
            WriterFenceEpochs {
                cell: fence_epoch,
                rebalance: 0,
            },
        )
    }

    pub fn fence_rebalance_epoch(
        &mut self,
        id: &IndexId,
        base_owner: &str,
        rebalance_epoch: u64,
    ) -> Result<WriterToken> {
        index(id)?;
        validate_base_writer_owner(base_owner)?;
        if rebalance_epoch == 0 {
            return Err(CommitError::Invalid(
                "rebalance fence epoch must be positive".into(),
            ));
        }
        self.ensure_open()?;
        let durable = self
            .writer
            .as_ref()
            .map(|w| parse_writer_fence_epochs(&w.owner))
            .unwrap_or_default();
        if rebalance_epoch < durable.rebalance {
            return Err(CommitError::Fenced);
        }
        let cell_epoch = (durable.cell > 0).then_some(durable.cell);
        let required = WriterFenceEpochs {
            cell: durable.cell,
            rebalance: rebalance_epoch,
        };
        let scoped_owner =
            format_scoped_writer_owner(base_owner, cell_epoch, Some(rebalance_epoch))?;
        self.claim_writer_for_fence_epochs(id, &scoped_owner, required)
    }

    pub fn publish_manifest(&mut self, request: PublishManifestRequest<'_>) -> Result<ManifestRef> {
        validate_publish(request)?;
        self.ensure_open()?;
        if let Some(prior) = self.manifests.get(&request.manifest.generation) {
            return replay_manifest(prior, request.manifest);
        }
        validate_new_manifest(
            self,
            request.writer,
            request.expected_generation,
            request.manifest,
        )?;
        if request.manifest.indexed_through != self.wal_floor
            && !self
                .wal
                .iter()
                .any(|w| w.token.last_sequence == request.manifest.indexed_through)
        {
            return Err(CommitError::Invalid(
                "manifest watermark must be a committed batch boundary".into(),
            ));
        }
        self.manifests
            .insert(request.manifest.generation, request.manifest.clone());
        self.manifest = Some(request.manifest.clone());
        self.bump()?;
        Ok(request.manifest.clone())
    }

    pub fn seed_bulk_manifest(
        &mut self,
        request: SeedBulkManifestRequest<'_>,
    ) -> Result<ManifestRef> {
        validate_bulk_seed(request)?;
        self.ensure_open()?;
        if let Some(prior) = self.manifests.get(&request.manifest.generation) {
            return replay_manifest(prior, request.manifest);
        }
        check_writer_and_manifest_admission(self, request.writer, request.manifest)?;
        if self.cursor != 0
            || self.wal_floor != 0
            || !self.wal.is_empty()
            || self.batches != 0
            || self.bytes != 0
            || self.manifest.is_some()
            || !self.manifests.is_empty()
            || !self.retired.is_empty()
            || self
                .slot_cut
                .as_ref()
                .is_some_and(|cut| cut.compaction_generation != 0)
            || self.lifecycle.pins.values().any(|pin| pin.live.is_some())
            || self
                .lifecycle
                .jobs
                .values()
                .any(|job| matches!(job.record.phase, JobPhase::Queued | JobPhase::Running))
        {
            return Err(CommitError::GenerationConflict);
        }
        self.cursor = request.manifest.indexed_through;
        self.wal_floor = request.manifest.indexed_through;
        self.manifest = Some(request.manifest.clone());
        self.manifests.insert(1, request.manifest.clone());
        self.bump()?;
        Ok(request.manifest.clone())
    }

    pub fn job(&self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        index(id)?;
        identifier(job_id)?;
        self.ensure_open()?;
        Ok(self
            .lifecycle
            .jobs
            .get(job_id)
            .or_else(|| self.lifecycle.archived.get(job_id))
            .ok_or(CommitError::NotFound)?
            .record
            .clone())
    }

    pub fn enqueue_job(&mut self, id: &IndexId, job_id: &str) -> Result<JobRecord> {
        index(id)?;
        self.ensure_open()?;
        let mut lifecycle = self.lifecycle.clone();
        let result = lifecycle.enqueue(self, job_id)?;
        self.lifecycle = lifecycle;
        self.bump()?;
        Ok(result)
    }

    /// Concurrent schedulers may have observed different WAL frontiers in the
    /// same generation. Pick one active build while holding the candidate Root.
    pub fn enqueue_scheduled_job(
        &mut self,
        id: &IndexId,
        job_id: &str,
        expected_generation: u64,
    ) -> Result<JobRecord> {
        index(id)?;
        identifier(job_id)?;
        self.ensure_open()?;
        if let Some(active) = self
            .lifecycle
            .jobs
            .values()
            .find(|job| matches!(job.record.phase, JobPhase::Queued | JobPhase::Running))
        {
            return Ok(active.record.clone());
        }
        if self.manifest.as_ref().map_or(0, |m| m.generation) != expected_generation
            || self.manifest.as_ref().map_or(0, |m| m.indexed_through) >= self.cursor
        {
            return Err(CommitError::GenerationConflict);
        }
        self.enqueue_job(id, job_id)
    }

    pub fn claim_job(&mut self, args: JobClaimArgs<'_>) -> Result<ClaimedJob> {
        index(args.id)?;
        self.ensure_open()?;
        let mut lifecycle = self.lifecycle.clone();
        let result = lifecycle.claim(self, args)?;
        self.lifecycle = lifecycle;
        self.bump()?;
        Ok(result)
    }

    pub fn publish_job_manifest(
        &mut self,
        token: &JobToken,
        manifest: &ManifestRef,
        now: u64,
    ) -> Result<ManifestRef> {
        index(&token.index)?;
        self.ensure_open()?;
        let mut lifecycle = self.lifecycle.clone();
        let result = lifecycle.publish(self, token, manifest, now)?;
        self.lifecycle = lifecycle;
        self.bump()?;
        Ok(result)
    }

    pub fn fail_job(
        &mut self,
        token: &JobToken,
        failure: JobFailure,
        now: u64,
    ) -> Result<JobRecord> {
        index(&token.index)?;
        self.ensure_open()?;
        let result = self.lifecycle.fail(token, failure, now)?;
        self.bump()?;
        Ok(result)
    }

    pub fn acquire_pin(&mut self, args: PinAcquireArgs<'_>) -> Result<SnapshotPin> {
        index(args.id)?;
        self.ensure_open()?;
        let mut lifecycle = self.lifecycle.clone();
        let result = lifecycle.acquire(self, args)?;
        self.lifecycle = lifecycle;
        self.bump()?;
        Ok(result)
    }

    pub fn renew_pin(&mut self, token: &PinToken, ttl: Duration, now: u64) -> Result<PinToken> {
        index(&token.index)?;
        self.ensure_open()?;
        let result = self.lifecycle.renew(token, ttl, now)?;
        self.bump()?;
        Ok(result)
    }

    pub fn validate_pin(&self, token: &PinToken, now: u64) -> Result<()> {
        index(&token.index)?;
        self.ensure_open()?;
        self.lifecycle.validate(token, now)
    }

    pub fn release_pin(&mut self, token: &PinToken) -> Result<()> {
        index(&token.index)?;
        self.lifecycle.release(token)?;
        self.bump()
    }

    pub fn lifecycle_view(&self, id: &IndexId, now: u64) -> Result<LifecycleView> {
        index(id)?;
        self.ensure_open()?;
        self.lifecycle.view(self, id, now)
    }

    pub fn retired_lifecycle_view(&self, id: &IndexId, now: u64) -> Result<LifecycleView> {
        index(id)?;
        self.ensure_closed()?;
        self.lifecycle.view(self, id, now)
    }

    pub fn reap_expired_readers(&mut self, id: &IndexId, now: u64) -> Result<usize> {
        index(id)?;
        let mut count = 0;
        for pin in self.lifecycle.pins.values_mut() {
            if pin
                .live
                .as_ref()
                .is_some_and(|pin| pin.kind == PinKind::Reader && now >= pin.expires_at_ms)
            {
                pin.live = None;
                count += 1;
            }
        }
        if count > 0 {
            self.bump()?;
        }
        Ok(count)
    }

    pub fn retirement_ticket(&self, id: &IndexId, ticket_id: &str) -> Result<RetirementTicket> {
        index(id)?;
        self::ticket_id(ticket_id)?;
        Ok(self
            .tickets
            .get(ticket_id)
            .ok_or(CommitError::NotFound)?
            .ticket
            .clone())
    }

    pub fn advance_retirement_ticket(
        &mut self,
        id: &IndexId,
        ticket_id: &str,
        expected: usize,
    ) -> Result<()> {
        let next = expected
            .checked_add(1)
            .ok_or(CommitError::GenerationConflict)?;
        self.advance_retirement_ticket_to(id, ticket_id, expected, next)
    }

    pub fn advance_retirement_ticket_to(
        &mut self,
        id: &IndexId,
        ticket_id: &str,
        expected: usize,
        next: usize,
    ) -> Result<()> {
        index(id)?;
        self::ticket_id(ticket_id)?;
        let ticket = self
            .tickets
            .get_mut(ticket_id)
            .ok_or(CommitError::NotFound)?;
        if next <= expected || next > ticket.ticket.objects.len() {
            return Err(CommitError::GenerationConflict);
        }
        if ticket.ticket.next_object >= next {
            return Ok(());
        }
        if ticket.ticket.next_object < expected {
            return Err(CommitError::GenerationConflict);
        }
        ticket.ticket.next_object = next;
        self.bump()
    }

    pub fn complete_retirement_ticket(&mut self, id: &IndexId, ticket_id: &str) -> Result<()> {
        index(id)?;
        self::ticket_id(ticket_id)?;
        let ticket = self
            .tickets
            .get_mut(ticket_id)
            .ok_or(CommitError::NotFound)?;
        if ticket.ticket.next_object != ticket.ticket.objects.len() {
            return Err(CommitError::Invalid(
                "retirement ticket has unconfirmed deletions".into(),
            ));
        }
        if !ticket.ticket.completed {
            ticket.ticket.completed = true;
            self.bump()?;
        }
        Ok(())
    }

    pub fn compact_index(
        &mut self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        let request = RetirementRequest {
            id,
            ticket_id,
            expected_revision,
            generations: &[],
            objects: &[],
        };
        retirement_fingerprint(request, true)?;
        self.ensure_open()?;
        self.retire(request, true)
    }

    pub fn retire_manifests(&mut self, request: RetirementRequest<'_>) -> Result<RetirementTicket> {
        retirement_fingerprint(request, false)?;
        self.ensure_open()?;
        self.retire(request, false)
    }

    /// Background checkpoint retirement leaves the next ticket available to covered WAL.
    pub fn retire_manifests_with_wal_priority(
        &mut self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        retirement_fingerprint(request, false)?;
        self.ensure_open()?;
        self.retire_bounded(request, false, 90_000, false, true)
    }

    pub fn retire_closed_wal(
        &mut self,
        id: &IndexId,
        ticket_id: &str,
        expected_revision: u64,
    ) -> Result<RetirementTicket> {
        index(id)?;
        self.ensure_closed()?;
        self.retire(
            RetirementRequest {
                id,
                ticket_id,
                expected_revision,
                generations: &[],
                objects: &[],
            },
            true,
        )
    }

    pub fn retire_closed_manifests(
        &mut self,
        request: RetirementRequest<'_>,
    ) -> Result<RetirementTicket> {
        index(request.id)?;
        self.ensure_closed()?;
        self.retire_bounded(request, false, 90_000, false, false)
    }
}
