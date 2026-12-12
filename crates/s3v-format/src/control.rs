//! Pure structural checks for generation-zero slot control and sealed cuts.
//! Callers must authenticate referenced objects, compare actual slot contents,
//! and publish under the exact conditional control version. Codec success is
//! neither proof of slot occupancy nor permission to acknowledge or delete.
use crate::{
    FormatError, layout,
    slot::{self, SlotError},
};
use bytes::Bytes;
use s3v_proto::*;
use std::collections::BTreeSet;

pub const MAX_SEALED_CUT_BYTES: usize = MAX_BATCH_BYTES;
type Result<T> = std::result::Result<T, SlotError>;

fn corrupt(reason: &'static str) -> SlotError {
    FormatError::Corrupt(reason.into()).into()
}
fn capacity(reason: &'static str) -> SlotError {
    FormatError::Capacity(reason.into()).into()
}

fn validate_writer(writer: &WriterAttempt) -> Result<()> {
    layout::validate_resource_id(&writer.owner)?;
    if writer.epoch == 0 || !layout::canonical_uuid(&writer.attempt_id) {
        return Err(corrupt("invalid allocated writer attempt"));
    }
    Ok(())
}

fn matches_writer(header: &SlotHeader, writer: &WriterAttempt) -> bool {
    header.epoch == writer.epoch
        && header.owner == writer.owner
        && header.attempt_id == writer.attempt_id
}

fn member_header(member: &CutMember) -> &SlotHeader {
    match member {
        CutMember::Fence { fence, .. } => &fence.header,
        CutMember::Data { plan, .. } => &plan.header,
    }
}

pub fn cut_members(cut: &SealedCut) -> &[CutMember] {
    match &cut.body {
        CutBody::Origin {} => &[],
        CutBody::Sealed { members, .. }
        | CutBody::Compacted { members, .. }
        | CutBody::Observed { members, .. }
        | CutBody::BulkSeeded { members, .. } => members,
    }
}

/// Canonical origin or positive-slot descriptor key, rejecting an exclusive
/// endpoint that cannot be represented by the protocol's checked arithmetic.
pub fn identity_key(id: &IndexId, identity: &SlotCutIdentity) -> Result<String> {
    if identity.terminal_slot == u64::MAX {
        return Err(corrupt("invalid exclusive cut endpoint"));
    }
    Ok(if identity.terminal_slot == 0 {
        layout::origin_cut_key(id, &identity.cut_id)?
    } else {
        layout::slot_cut_key(id, identity)?
    })
}

fn validate_identity(id: &IndexId, identity: &SlotCutIdentity) -> Result<()> {
    slot::validate_immutable_reference(id, &identity.object, &identity_key(id, identity)?)
}

/// The returned frontier is derived from the full bounded membership, not a
/// cached cursor. Origin has an explicit object key and exclusive endpoint 1.
pub fn validate_cut(cut: &SealedCut, id: &IndexId, schema: &IndexSchema) -> Result<SlotFrontier> {
    crate::validate_schema(schema)?;
    layout::validate_index_id(id)?;
    if &cut.index != id {
        return Err(SlotError::Unauthorized);
    }
    if cut.cut_version != SEALED_CUT_VERSION
        || cut.schema_version != schema.version
        || !layout::canonical_uuid(&cut.cut_id)
    {
        return Err(corrupt("invalid or unsupported sealed-cut identity"));
    }
    if matches!(&cut.body, CutBody::Compacted { .. }) {
        return validate_compacted(cut, id, schema);
    }
    if matches!(&cut.body, CutBody::Observed { .. }) {
        return validate_observed(cut, id, schema);
    }
    if matches!(&cut.body, CutBody::BulkSeeded { .. }) {
        return validate_bulk_seeded(cut, id, schema);
    }
    if cut.compaction_generation != 0 {
        return validate_sealed_compacted(cut, id, schema);
    }
    let (publisher, base, observations, expected_next) = match &cut.body {
        CutBody::Origin {} => {
            return Ok(SlotFrontier {
                cut_id: cut.cut_id.clone(),
                last_sealed_slot: 0,
                next_sequence: 1,
                nearest_fence_epoch: 0,
                nearest_attempt_id: None,
                compaction_generation: 0,
            });
        }
        CutBody::Sealed {
            publisher,
            base,
            members,
            next_sequence,
        } => (publisher, base, members, *next_sequence),
        CutBody::Compacted { .. } => return Err(corrupt("invalid compacted cut body")),
        CutBody::Observed { .. } => return Err(corrupt("invalid observed cut body")),
        CutBody::BulkSeeded { .. } => return Err(corrupt("invalid bulk-seeded cut body")),
    };
    validate_writer(publisher)?;
    validate_identity(id, &base.identity)?;
    slot::validate_frontier(&base.frontier)?;
    if observations.is_empty() || observations.len() > MAX_CUT_MEMBERS {
        return Err(capacity("sealed cut member limit"));
    }
    let terminal = observations.len() as u64;
    if base.identity.cut_id == cut.cut_id
        || base.identity.cut_id != base.frontier.cut_id
        || base.identity.terminal_slot != base.frontier.last_sealed_slot
        || base.frontier.compaction_generation != 0
        || base.frontier.last_sealed_slot >= terminal
    {
        return Err(corrupt("invalid sealed-cut base"));
    }
    let last_fence = observations
        .iter()
        .rev()
        .find_map(|member| match member {
            CutMember::Fence { fence, .. } => Some(fence),
            _ => None,
        })
        .ok_or_else(|| corrupt("sealed cut requires a qualifying fence"))?;
    if !matches_writer(&last_fence.header, publisher) {
        return Err(corrupt("cut publisher does not own its final fence"));
    }
    if last_fence.header.slot > base.frontier.last_sealed_slot
        && last_fence.predecessor_frontier != base.frontier
    {
        return Err(corrupt("publisher fence does not bind the selected base"));
    }
    let mut next_sequence = 1;
    let mut nearest: Option<&SlotHeader> = None;
    let mut requests = BTreeSet::new();
    let mut fence_epochs = BTreeSet::new();
    let mut fence_attempts = BTreeSet::new();
    for (position, member) in observations.iter().enumerate() {
        let header = member_header(member);
        let ordinal = position as u64 + 1;
        if header.slot != ordinal || header.epoch > publisher.epoch {
            return Err(corrupt("sparse or future-epoch cut observation"));
        }
        let key = layout::slot_key(id, ordinal)?;
        match member {
            CutMember::Fence { object, fence } => {
                slot::validate_slot(&SlotRecord::Fence(fence.clone()), id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if !fence_epochs.insert(header.epoch) || !fence_attempts.insert(&header.attempt_id)
                {
                    return Err(corrupt("a writer attempt or epoch has multiple fences"));
                }
                nearest = Some(header);
            }
            CutMember::Data {
                object,
                plan,
                disposition,
            } => {
                slot::validate_plan(plan, id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if ordinal > base.frontier.last_sealed_slot {
                    let should_include = ordinal > last_fence.header.slot;
                    if (*disposition == DataDisposition::Included) != should_include
                        || (should_include && !matches_writer(header, publisher))
                    {
                        return Err(corrupt("unqualified post-base cut membership"));
                    }
                }
                if *disposition == DataDisposition::Included {
                    let fence =
                        nearest.ok_or_else(|| corrupt("included data precedes its fence"))?;
                    if header.epoch != fence.epoch
                        || header.owner != fence.owner
                        || header.attempt_id != fence.attempt_id
                        || plan.token.first_sequence != next_sequence
                        || !requests.insert(&plan.request_id)
                    {
                        return Err(corrupt(
                            "included data is not a dense unique fenced sequence",
                        ));
                    }
                    next_sequence = plan
                        .token
                        .last_sequence
                        .checked_add(1)
                        .ok_or_else(|| corrupt("sealed-cut sequence overflow"))?;
                }
            }
        }
        if ordinal == base.frontier.last_sealed_slot {
            let fence = nearest.ok_or_else(|| corrupt("sealed base lacks its fence"))?;
            if base.frontier.next_sequence != next_sequence
                || base.frontier.nearest_fence_epoch != fence.epoch
                || base.frontier.nearest_attempt_id.as_deref() != Some(fence.attempt_id.as_str())
            {
                return Err(corrupt("sealed base frontier differs from its prefix"));
            }
        }
    }
    if expected_next != next_sequence {
        return Err(corrupt("sealed-cut logical frontier mismatch"));
    }
    Ok(SlotFrontier {
        cut_id: cut.cut_id.clone(),
        last_sealed_slot: terminal,
        next_sequence,
        nearest_fence_epoch: publisher.epoch,
        nearest_attempt_id: Some(publisher.attempt_id.clone()),
        compaction_generation: 0,
    })
}

fn validate_compacted(cut: &SealedCut, id: &IndexId, schema: &IndexSchema) -> Result<SlotFrontier> {
    let CutBody::Compacted {
        publisher,
        base,
        checkpoint,
        wal_floor,
        frontier,
        members,
    } = &cut.body
    else {
        return Err(corrupt("invalid compacted cut body"));
    };
    let wal_floor = *wal_floor;
    validate_writer(publisher)?;
    validate_identity(id, &base.identity)?;
    slot::validate_frontier(&base.frontier)?;
    if base.identity.cut_id == cut.cut_id
        || base.identity.cut_id != base.frontier.cut_id
        || base.identity.terminal_slot != base.frontier.last_sealed_slot
        || base.identity.compaction_generation != base.frontier.compaction_generation
    {
        return Err(corrupt(
            "compacted cut has an inconsistent predecessor identity",
        ));
    }
    if base.identity.compaction_generation > checkpoint.generation
        || cut.compaction_generation != checkpoint.generation
        || checkpoint.format_version != s3v_proto::FORMAT_VERSION
        || checkpoint.generation == 0
        || checkpoint.indexed_through > i64::MAX as u64
    {
        return Err(FormatError::Corrupt(format!(
            "compacted checkpoint identity mismatch: base generation {}, cut generation {}, checkpoint generation {}, checkpoint format {}, checkpoint watermark {}",
            base.identity.compaction_generation,
            cut.compaction_generation,
            checkpoint.generation,
            checkpoint.format_version,
            checkpoint.indexed_through,
        ))
        .into());
    }
    if wal_floor > checkpoint.indexed_through
        || checkpoint.indexed_through >= base.frontier.next_sequence
    {
        return Err(corrupt(
            "compacted checkpoint watermark exceeds its frontier",
        ));
    }
    if frontier
        != &(SlotFrontier {
            cut_id: cut.cut_id.clone(),
            last_sealed_slot: base.frontier.last_sealed_slot,
            next_sequence: base.frontier.next_sequence,
            nearest_fence_epoch: base.frontier.nearest_fence_epoch,
            nearest_attempt_id: base.frontier.nearest_attempt_id.clone(),
            compaction_generation: checkpoint.generation,
        })
    {
        return Err(corrupt("compacted frontier differs from its predecessor"));
    }
    slot::validate_immutable_reference(id, &checkpoint.object, &checkpoint.object.key)?;
    slot::validate_frontier(frontier)?;
    if members.len() > MAX_CUT_MEMBERS {
        return Err(capacity("compacted cut member limit"));
    }
    let mut next = wal_floor
        .checked_add(1)
        .ok_or_else(|| corrupt("compacted logical frontier overflow"))?;
    let mut previous_slot = 0;
    for member in members {
        let header = member_header(member);
        if header.slot <= previous_slot
            || header.slot > frontier.last_sealed_slot
            || header.epoch > frontier.nearest_fence_epoch
        {
            return Err(corrupt("noncanonical or future compacted slot observation"));
        }
        previous_slot = header.slot;
        let key = layout::slot_key(id, header.slot)?;
        match member {
            CutMember::Fence { object, fence } => {
                slot::validate_slot(&SlotRecord::Fence(fence.clone()), id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
            }
            CutMember::Data {
                object,
                plan,
                disposition,
            } => {
                slot::validate_plan(plan, id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if *disposition != DataDisposition::Included {
                    return Err(corrupt("tentative data retained in a compacted cut"));
                }
                if plan.token.first_sequence != next {
                    return Err(corrupt("incomplete or covered compacted WAL tail"));
                }
                next = plan
                    .token
                    .last_sequence
                    .checked_add(1)
                    .ok_or_else(|| corrupt("compacted logical sequence overflow"))?;
            }
        }
    }
    if next != frontier.next_sequence
        || !members.iter().any(|member| {
            matches!(
                member,
                CutMember::Fence { fence, .. }
                if fence.header.epoch == frontier.nearest_fence_epoch
                    && Some(&fence.header.attempt_id) == frontier.nearest_attempt_id.as_ref()
            )
        })
    {
        return Err(corrupt(
            "compacted tail or nearest-fence anchor is incomplete",
        ));
    }
    Ok(frontier.clone())
}

fn validate_bulk_seeded(
    cut: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<SlotFrontier> {
    let CutBody::BulkSeeded {
        publisher,
        base,
        checkpoint,
        wal_floor,
        frontier,
        members,
    } = &cut.body
    else {
        return Err(corrupt("invalid bulk-seeded cut body"));
    };
    let wal_floor = *wal_floor;
    validate_writer(publisher)?;
    validate_identity(id, &base.identity)?;
    slot::validate_frontier(&base.frontier)?;
    if base.identity.cut_id == cut.cut_id
        || base.identity.cut_id != base.frontier.cut_id
        || base.identity.terminal_slot != base.frontier.last_sealed_slot
        || base.identity.compaction_generation != 0
        || base.frontier.compaction_generation != 0
        || base.frontier.next_sequence != 1
    {
        return Err(corrupt(
            "bulk-seeded cut requires an empty uncompacted predecessor",
        ));
    }
    if cut.compaction_generation != 1
        || checkpoint.format_version != s3v_proto::FORMAT_VERSION
        || checkpoint.generation != 1
        || checkpoint.indexed_through == 0
        || checkpoint.indexed_through > i64::MAX as u64
        || wal_floor != checkpoint.indexed_through
    {
        return Err(corrupt(
            "bulk-seeded cut requires generation-1 checkpoint with positive watermark",
        ));
    }
    let next_sequence = wal_floor
        .checked_add(1)
        .ok_or_else(|| corrupt("bulk-seeded logical frontier overflow"))?;
    if frontier
        != &(SlotFrontier {
            cut_id: cut.cut_id.clone(),
            last_sealed_slot: base.frontier.last_sealed_slot,
            next_sequence,
            nearest_fence_epoch: base.frontier.nearest_fence_epoch,
            nearest_attempt_id: base.frontier.nearest_attempt_id.clone(),
            compaction_generation: 1,
        })
    {
        return Err(corrupt("bulk-seeded frontier differs from its predecessor"));
    }
    slot::validate_immutable_reference(id, &checkpoint.object, &checkpoint.object.key)?;
    slot::validate_frontier(frontier)?;
    if frontier.nearest_fence_epoch == 0 {
        if !members.is_empty() {
            return Err(corrupt(
                "bulk-seeded cut without fence anchor must have no members",
            ));
        }
    } else {
        if members.len() != 1 {
            return Err(corrupt(
                "bulk-seeded cut must retain only its nearest fence anchor",
            ));
        }
        match &members[0] {
            CutMember::Fence { object, fence } => {
                if fence.header.slot == 0
                    || fence.header.slot > frontier.last_sealed_slot
                    || fence.header.epoch != frontier.nearest_fence_epoch
                    || Some(&fence.header.attempt_id) != frontier.nearest_attempt_id.as_ref()
                {
                    return Err(corrupt("bulk-seeded nearest-fence anchor mismatch"));
                }
                let key = layout::slot_key(id, fence.header.slot)?;
                slot::validate_slot(&SlotRecord::Fence(fence.clone()), id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
            }
            CutMember::Data { .. } => {
                return Err(corrupt("bulk-seeded cut cannot retain WAL data"));
            }
        }
    }
    Ok(frontier.clone())
}

fn nearest_is_writer(frontier: &SlotFrontier, writer: &WriterAttempt) -> bool {
    frontier.nearest_fence_epoch == writer.epoch
        && frontier.nearest_attempt_id.as_deref() == Some(writer.attempt_id.as_str())
}

fn validate_observed(cut: &SealedCut, id: &IndexId, schema: &IndexSchema) -> Result<SlotFrontier> {
    let CutBody::Observed {
        publisher,
        base,
        admission,
        frontier,
        members,
    } = &cut.body
    else {
        return Err(corrupt("invalid observed cut body"));
    };
    validate_writer(publisher)?;
    for predecessor in [base, admission] {
        validate_identity(id, &predecessor.identity)?;
        slot::validate_frontier(&predecessor.frontier)?;
        if predecessor.identity.cut_id == cut.cut_id
            || predecessor.identity.cut_id != predecessor.frontier.cut_id
            || predecessor.identity.terminal_slot != predecessor.frontier.last_sealed_slot
            || predecessor.identity.compaction_generation != cut.compaction_generation
            || predecessor.frontier.compaction_generation != cut.compaction_generation
            || admission.frontier.last_sealed_slot > base.frontier.last_sealed_slot
        {
            return Err(corrupt("observed cut has an invalid admission lineage"));
        }
    }
    if admission.frontier.next_sequence > base.frontier.next_sequence
        || frontier.last_sealed_slot < base.frontier.last_sealed_slot
        || frontier.compaction_generation != cut.compaction_generation
        || members.len() > MAX_CUT_MEMBERS
    {
        return Err(corrupt("observed cut regresses its selected prefix"));
    }
    slot::validate_frontier(frontier)?;

    let already_admitted = nearest_is_writer(&base.frontier, publisher);
    let mut incoming_fence = None;
    let mut previous_slot = 0;
    let mut next = base.frontier.next_sequence;
    let mut requests = BTreeSet::new();
    for member in members {
        let header = member_header(member);
        if header.slot <= previous_slot
            || header.slot > frontier.last_sealed_slot
            || header.epoch > publisher.epoch
            || (header.epoch == publisher.epoch && !matches_writer(header, publisher))
        {
            return Err(corrupt("unexpected writer in observed cut membership"));
        }
        let key = layout::slot_key(id, header.slot)?;
        let new_observation = header.slot > base.frontier.last_sealed_slot;
        match member {
            CutMember::Fence { object, fence } => {
                slot::validate_slot(&SlotRecord::Fence(fence.clone()), id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if matches_writer(&fence.header, publisher) {
                    if incoming_fence.is_some() {
                        return Err(corrupt("observed cut repeats an attempt fence"));
                    }
                    if !already_admitted && fence.predecessor_frontier != admission.frontier {
                        return Err(corrupt("incoming fence does not bind its admission"));
                    }
                    incoming_fence = Some(fence);
                }
            }
            CutMember::Data {
                object,
                plan,
                disposition,
            } => {
                slot::validate_plan(plan, id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if matches_writer(header, publisher) && incoming_fence.is_none() {
                    return Err(corrupt("observed publisher data precedes its fence"));
                }
                if *disposition == DataDisposition::Included && new_observation {
                    if !matches_writer(header, publisher)
                        || plan.token.first_sequence != next
                        || !requests.insert(&plan.request_id)
                    {
                        return Err(corrupt("observed append is not a dense fenced sequence"));
                    }
                    next = plan
                        .token
                        .last_sequence
                        .checked_add(1)
                        .ok_or_else(|| corrupt("observed cut sequence overflow"))?;
                }
            }
        }
        previous_slot = header.slot;
    }
    if incoming_fence.is_some() {
        if !nearest_is_writer(frontier, publisher) {
            return Err(corrupt("observed cut does not select its qualified fence"));
        }
    } else {
        let first_provisional_anchor = base.frontier.nearest_fence_epoch == 0
            && base.frontier.nearest_attempt_id.is_none()
            && base.frontier.next_sequence == 1;
        let new_anchor = members.iter().rev().find_map(|member| match member {
            CutMember::Fence { fence, .. } => Some(fence),
            _ => None,
        });
        if already_admitted
            || next != admission.frontier.next_sequence
            || base.frontier.next_sequence != admission.frontier.next_sequence
            || frontier.next_sequence != next
            || !(frontier.nearest_fence_epoch == base.frontier.nearest_fence_epoch
                && frontier.nearest_attempt_id == base.frontier.nearest_attempt_id
                || first_provisional_anchor
                    && new_anchor.is_some_and(|fence| {
                        fence.header.epoch < publisher.epoch
                            && fence.predecessor_frontier == admission.frontier
                            && fence.header.epoch == frontier.nearest_fence_epoch
                            && Some(&fence.header.attempt_id)
                                == frontier.nearest_attempt_id.as_ref()
                    }))
        {
            return Err(corrupt(
                "neutral observation page changes logical history or authority",
            ));
        }
        if new_anchor.is_none() {
            return Err(corrupt("observed cut lost its nearest-fence anchor"));
        }
    }
    if next != frontier.next_sequence || frontier.cut_id != cut.cut_id {
        return Err(corrupt("observed cut has an invalid logical frontier"));
    }
    Ok(frontier.clone())
}

/// Extending a compacted cut authenticates only the retained prefix and new
/// dense suffix. Its absolute logical frontier is carried by the checkpoint
/// base, so retired objects need not be fetched to prove a restart.
fn validate_sealed_compacted(
    cut: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<SlotFrontier> {
    let CutBody::Sealed {
        publisher,
        base,
        members,
        next_sequence,
    } = &cut.body
    else {
        return Err(corrupt("invalid compacted sealed body"));
    };
    validate_writer(publisher)?;
    validate_identity(id, &base.identity)?;
    slot::validate_frontier(&base.frontier)?;
    if members.is_empty()
        || base.identity.cut_id == cut.cut_id
        || base.identity.cut_id != base.frontier.cut_id
        || base.identity.terminal_slot != base.frontier.last_sealed_slot
        || base.frontier.compaction_generation != cut.compaction_generation
        || base.frontier.compaction_generation == 0
    {
        return Err(corrupt("invalid append to a compacted cut"));
    }
    let mut previous_slot = 0;
    let mut next_sequence_at_base = None;
    let mut new_members = 0;
    let mut own_fence = false;
    for member in members {
        let header = member_header(member);
        if header.slot <= previous_slot || header.epoch > publisher.epoch {
            return Err(corrupt("sparse compacted-cut physical observations"));
        }
        previous_slot = header.slot;
        let key = layout::slot_key(id, header.slot)?;
        let new_observation = header.slot > base.frontier.last_sealed_slot;
        if new_observation {
            new_members += 1;
        }
        match member {
            CutMember::Fence { object, fence } => {
                slot::validate_slot(&SlotRecord::Fence(fence.clone()), id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if matches_writer(&fence.header, publisher) {
                    if own_fence {
                        return Err(corrupt("duplicate publisher fence in compacted append"));
                    }
                    own_fence = true;
                }
            }
            CutMember::Data {
                object,
                plan,
                disposition,
            } => {
                slot::validate_plan(plan, id, schema)?;
                slot::validate_immutable_reference(id, object, &key)?;
                if new_observation && matches_writer(header, publisher) && !own_fence {
                    return Err(corrupt("publisher data precedes its qualifying fence"));
                }
                if new_observation && matches!(disposition, DataDisposition::Included) {
                    if !matches_writer(header, publisher) {
                        return Err(corrupt("foreign data included in compacted append"));
                    }
                    let next = next_sequence_at_base.get_or_insert(base.frontier.next_sequence);
                    if plan.token.first_sequence != *next {
                        return Err(corrupt("non-dense compacted append sequence"));
                    }
                    *next = plan
                        .token
                        .last_sequence
                        .checked_add(1)
                        .ok_or_else(|| corrupt("compacted append sequence overflow"))?;
                }
            }
        }
    }
    if new_members == 0 || previous_slot <= base.frontier.last_sealed_slot || !own_fence {
        return Err(corrupt("compacted append has no new observations"));
    }
    if *next_sequence != next_sequence_at_base.unwrap_or(base.frontier.next_sequence) {
        return Err(corrupt("compacted append logical frontier mismatch"));
    }
    Ok(SlotFrontier {
        cut_id: cut.cut_id.clone(),
        last_sealed_slot: previous_slot,
        next_sequence: *next_sequence,
        nearest_fence_epoch: publisher.epoch,
        nearest_attempt_id: Some(publisher.attempt_id.clone()),
        compaction_generation: cut.compaction_generation,
    })
}

fn validate_checkpoint_compaction(
    previous: &SealedCut,
    next: &SealedCut,
    previous_frontier: &SlotFrontier,
) -> Result<()> {
    let CutBody::Compacted {
        publisher: _,
        base,
        checkpoint: _,
        wal_floor,
        frontier: _,
        members,
    } = &next.body
    else {
        return Err(corrupt("extension is not compacted"));
    };
    if base.frontier != *previous_frontier {
        return Err(corrupt("compaction does not bind its selected predecessor"));
    }
    if let CutBody::Compacted {
        wal_floor: prior_floor,
        ..
    }
    | CutBody::BulkSeeded {
        wal_floor: prior_floor,
        ..
    } = previous.body
        && *wal_floor < prior_floor
    {
        return Err(corrupt("compaction retreats the WAL floor"));
    }
    let anchor = cut_members(previous)
        .iter()
        .rev()
        .find_map(|member| match member {
            CutMember::Fence { fence, .. } => Some((fence.header.epoch, &fence.header.attempt_id)),
            _ => None,
        });
    if anchor.as_ref().map(|(epoch, attempt)| {
        *epoch == previous_frontier.nearest_fence_epoch
            && Some(*attempt) == previous_frontier.nearest_attempt_id.as_ref()
    }) != Some(true)
    {
        return Err(corrupt("compaction loses its predecessor's nearest fence"));
    }
    let expected = cut_members(previous)
        .iter()
        .filter(|member| match member {
            CutMember::Data {
                disposition: DataDisposition::Included,
                plan,
                ..
            } => plan.token.last_sequence > *wal_floor,
            CutMember::Data {
                disposition: DataDisposition::Excluded,
                ..
            } => false,
            CutMember::Fence { fence, .. } => {
                Some((fence.header.epoch, &fence.header.attempt_id)) == anchor
            }
        })
        .cloned()
        .collect::<Vec<_>>();
    if *members != expected {
        return Err(corrupt("compaction changes retained physical membership"));
    }
    Ok(())
}

fn validate_observed_extension(
    previous: &SealedCut,
    next: &SealedCut,
    previous_frontier: &SlotFrontier,
    selected: &SlotCutIdentity,
    next_frontier: &SlotFrontier,
) -> Result<()> {
    let CutBody::Observed {
        publisher,
        base,
        admission,
        members,
        ..
    } = &next.body
    else {
        return Err(corrupt("extension is not an observation rollup"));
    };
    if base.identity != *selected
        || base.frontier != *previous_frontier
        || next.compaction_generation != previous.compaction_generation
    {
        return Err(corrupt(
            "observation rollup changes its selected predecessor",
        ));
    }
    if let CutBody::Observed {
        publisher: prior_publisher,
        admission: prior_admission,
        ..
    } = &previous.body
    {
        if prior_publisher == publisher && admission != prior_admission {
            return Err(corrupt("observation rollup changes its admission"));
        }
    } else if admission.identity != *selected || admission.frontier != *previous_frontier {
        return Err(corrupt(
            "new observation admission is not its selected base",
        ));
    }
    if let CutBody::Observed {
        publisher: prior_publisher,
        ..
    } = &previous.body
        && prior_publisher != publisher
        && (admission.identity != *selected || admission.frontier != *previous_frontier)
    {
        return Err(corrupt(
            "new observation admission is not its selected base",
        ));
    }
    let retained = cut_members(previous)
        .iter()
        .filter(|member| {
            matches!(
                member,
                CutMember::Data {
                    disposition: DataDisposition::Included,
                    ..
                }
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    let next_retained = members
        .iter()
        .filter(|member| {
            matches!(
                member,
                CutMember::Data {
                    disposition: DataDisposition::Included,
                    ..
                }
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    if !next_retained.starts_with(&retained) {
        return Err(corrupt("observation rollup drops required Included WAL"));
    }
    let empty_nearest = previous_frontier.nearest_fence_epoch == 0
        && previous_frontier.nearest_attempt_id.is_none()
        && previous_frontier.next_sequence == 1;
    let anchor = if empty_nearest {
        None
    } else {
        Some(
            cut_members(previous)
                .iter()
                .rev()
                .find_map(|member| match member {
                    CutMember::Fence { object, fence }
                        if fence.header.epoch == previous_frontier.nearest_fence_epoch
                            && Some(&fence.header.attempt_id)
                                == previous_frontier.nearest_attempt_id.as_ref() =>
                    {
                        Some((object, fence))
                    }
                    _ => None,
                })
                .ok_or_else(|| corrupt("observation predecessor lacks its nearest fence"))?,
        )
    };
    let admitted = nearest_is_writer(previous_frontier, publisher);
    let own_fence = members.iter().find_map(|member| match member {
        CutMember::Fence { fence, .. } if matches_writer(&fence.header, publisher) => Some(fence),
        _ => None,
    });
    let anchor_preserved = anchor.as_ref().is_some_and(|(object, expected)| {
        members.iter().any(|member| {
            matches!(
                member,
                CutMember::Fence { object: actual, fence }
                    if actual == *object && fence == *expected
            )
        })
    });
    if admitted {
        if !anchor_preserved {
            return Err(corrupt("observation rollup changes its qualified fence"));
        }
    } else if let Some(fence) = own_fence {
        if fence.header.slot <= previous_frontier.last_sealed_slot {
            return Err(corrupt(
                "observation admits a fence behind its selected prefix",
            ));
        }
    } else if !empty_nearest && !anchor_preserved {
        return Err(corrupt("observation rollup loses its nearest-fence anchor"));
    }
    if next_frontier.last_sealed_slot == previous_frontier.last_sealed_slot
        && members.len() >= cut_members(previous).len()
        && next_frontier.next_sequence == previous_frontier.next_sequence
    {
        return Err(corrupt("observation rollup makes no durable progress"));
    }
    Ok(())
}

pub fn cut_object_key(cut: &SealedCut, id: &IndexId, schema: &IndexSchema) -> Result<String> {
    key_for_frontier(cut, id, &validate_cut(cut, id, schema)?)
}

fn key_for_frontier(cut: &SealedCut, id: &IndexId, frontier: &SlotFrontier) -> Result<String> {
    Ok(if frontier.last_sealed_slot == 0 {
        layout::origin_cut_key(id, &cut.cut_id)?
    } else {
        layout::slot_cut_object_key(id, frontier.last_sealed_slot, &cut.cut_id)?
    })
}

pub fn validate_control(control: &SlotControl, id: &IndexId, schema: &IndexSchema) -> Result<()> {
    crate::validate_schema(schema)?;
    if &control.index != id {
        return Err(SlotError::Unauthorized);
    }
    if control.control_version != SLOT_CONTROL_VERSION {
        return Err(corrupt(
            "unsupported slot-control version; required version 2",
        ));
    }
    if control.schema_version != schema.version {
        return Err(corrupt("invalid slot-control schema version"));
    }
    validate_identity(id, &control.sealed_cut)?;
    match &control.root {
        Some(root) if control.allocation != (SlotAllocation::Vacant {}) => {
            if !layout::canonical_uuid(&root.root_id) || root.revision == u64::MAX {
                return Err(corrupt("invalid slot-root identity"));
            }
            let key = layout::slot_root_key(id, root)?;
            slot::validate_immutable_reference(id, &root.object, &key)?;
        }
        Some(_) => return Err(corrupt("origin roots require an allocated writer")),
        None => {}
    }
    match &control.allocation {
        SlotAllocation::Vacant {}
            if control.sealed_cut.terminal_slot == 0 && control.revision == 0 =>
        {
            Ok(())
        }
        SlotAllocation::Allocated { writer } if control.revision > 0 => validate_writer(writer),
        _ => Err(corrupt("invalid slot-control allocation")),
    }
}

/// A higher allocated epoch may coexist with the previous immutable sealed
/// result. Allocation does not retroactively discard committed membership.
pub fn validate_control_cut(
    control: &SlotControl,
    cut: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<SlotFrontier> {
    validate_control(control, id, schema)?;
    let frontier = validate_cut(cut, id, schema)?;
    check_selected_frontier(control, cut, &frontier)?;
    Ok(frontier)
}

/// Authenticate the immutable object selected by control and check its writer tenure.
pub fn decode_control_cut(
    payload: &[u8],
    control: &SlotControl,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<(SealedCut, SlotFrontier)> {
    let (cut, frontier) =
        decode_cut_with_frontier(payload, id, schema, &control.sealed_cut.object.key)?;
    validate_control(control, id, schema)?;
    check_selected_frontier(control, &cut, &frontier)?;
    Ok((cut, frontier))
}

fn check_selected_frontier(
    control: &SlotControl,
    cut: &SealedCut,
    frontier: &SlotFrontier,
) -> Result<()> {
    if control.sealed_cut.cut_id != cut.cut_id
        || control.sealed_cut.terminal_slot != frontier.last_sealed_slot
        || control.sealed_cut.compaction_generation != cut.compaction_generation
    {
        return Err(corrupt("control does not select this sealed cut"));
    }
    if let CutBody::Sealed { publisher, .. }
    | CutBody::Observed { publisher, .. }
    | CutBody::BulkSeeded { publisher, .. } = &cut.body
    {
        match &control.allocation {
            SlotAllocation::Allocated { writer }
                if writer.epoch > publisher.epoch || writer == publisher => {}
            _ => {
                return Err(corrupt(
                    "allocated tenure precedes or conflicts with sealed history",
                ));
            }
        }
    }
    Ok(())
}

/// Checks one immediate extension without traversing historical cut chains.
/// A coordinator must still authenticate every observation and CAS against the
/// exact control used here; a stale successful check is not a publication proof.
pub fn validate_cut_extension(
    control: &SlotControl,
    previous: &SealedCut,
    next: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<()> {
    validate_extension_frontier(control, previous, next, id, schema).map(|_| ())
}

/// Validate the exact predecessor and return the successor frontier from that same check.
pub fn validate_extension_frontier(
    control: &SlotControl,
    previous: &SealedCut,
    next: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<SlotFrontier> {
    let frontier = validate_control_cut(control, previous, id, schema)?;
    let next_frontier = validate_cut(next, id, schema)?;
    match &next.body {
        CutBody::Origin {} => Err(corrupt("publication cannot replace history with origin")),
        CutBody::Sealed {
            publisher,
            base,
            members: next_members,
            ..
        } => {
            if control.allocation
                != (SlotAllocation::Allocated {
                    writer: publisher.clone(),
                })
                || base.identity != control.sealed_cut
                || base.frontier != frontier
                || !next_members.starts_with(cut_members(previous))
                || previous.compaction_generation != next.compaction_generation
            {
                return Err(corrupt(
                    "cut extension changes its sealed base or allocated tenure",
                ));
            }
            Ok(())
        }
        CutBody::Compacted {
            publisher, base, ..
        } => {
            if control.allocation
                != (SlotAllocation::Allocated {
                    writer: publisher.clone(),
                })
                || base.identity != control.sealed_cut
                || base.frontier != frontier
            {
                return Err(corrupt("compaction changes the selected cut or tenure"));
            }
            validate_checkpoint_compaction(previous, next, &frontier)
        }
        CutBody::Observed {
            publisher, base, ..
        } => {
            if control.allocation
                != (SlotAllocation::Allocated {
                    writer: publisher.clone(),
                })
                || base.identity != control.sealed_cut
                || base.frontier != frontier
            {
                return Err(corrupt(
                    "observation rollup changes the selected cut or tenure",
                ));
            }
            validate_observed_extension(
                previous,
                next,
                &frontier,
                &control.sealed_cut,
                &next_frontier,
            )
        }
        CutBody::BulkSeeded {
            publisher,
            base,
            members,
            ..
        } => {
            if control.allocation
                != (SlotAllocation::Allocated {
                    writer: publisher.clone(),
                })
                || base.identity != control.sealed_cut
                || base.frontier != frontier
                || previous.compaction_generation != 0
                || frontier.compaction_generation != 0
                || frontier.next_sequence != 1
            {
                return Err(corrupt("bulk seed changes the selected cut or tenure"));
            }
            validate_bulk_seed_extension(previous, &frontier, members)
        }
    }?;
    Ok(next_frontier)
}

fn validate_bulk_seed_extension(
    previous: &SealedCut,
    previous_frontier: &SlotFrontier,
    members: &[CutMember],
) -> Result<()> {
    if cut_members(previous).iter().any(|member| {
        matches!(
            member,
            CutMember::Data {
                disposition: DataDisposition::Included,
                ..
            }
        )
    }) {
        return Err(corrupt("bulk seed requires an empty logical WAL"));
    }
    let expected: Vec<CutMember> = if previous_frontier.nearest_fence_epoch == 0 {
        Vec::new()
    } else {
        let anchor = cut_members(previous)
            .iter()
            .rev()
            .find(|member| {
                matches!(
                    member,
                    CutMember::Fence { fence, .. }
                        if fence.header.epoch == previous_frontier.nearest_fence_epoch
                            && Some(&fence.header.attempt_id)
                                == previous_frontier.nearest_attempt_id.as_ref()
                )
            })
            .ok_or_else(|| corrupt("bulk seed loses its predecessor's nearest fence"))?;
        vec![anchor.clone()]
    };
    if members != expected.as_slice() {
        return Err(corrupt("bulk seed changes retained fence anchor"));
    }
    Ok(())
}

pub struct EncodedCutExtension {
    pub key: String,
    pub body: Bytes,
    pub frontier: SlotFrontier,
}

/// Derive the canonical key and bounded wire bytes from one validated extension.
pub fn encode_cut_extension(
    control: &SlotControl,
    previous: &SealedCut,
    next: &SealedCut,
    id: &IndexId,
    schema: &IndexSchema,
) -> Result<EncodedCutExtension> {
    let frontier = validate_extension_frontier(control, previous, next, id, schema)?;
    Ok(EncodedCutExtension {
        key: key_for_frontier(next, id, &frontier)?,
        body: bounded_encode(next, MAX_SEALED_CUT_BYTES)?,
        frontier,
    })
}

pub fn encode_cut(cut: &SealedCut, id: &IndexId, schema: &IndexSchema) -> Result<Bytes> {
    validate_cut(cut, id, schema)?;
    bounded_encode(cut, MAX_SEALED_CUT_BYTES)
}

pub fn decode_cut(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    object_key: &str,
) -> Result<SealedCut> {
    decode_cut_with_frontier(payload, id, schema, object_key).map(|(cut, _)| cut)
}

/// Decode and authenticate the cut, returning the frontier established during validation.
pub fn decode_cut_with_frontier(
    payload: &[u8],
    id: &IndexId,
    schema: &IndexSchema,
    object_key: &str,
) -> Result<(SealedCut, SlotFrontier)> {
    let cut: SealedCut = bounded_decode(payload, MAX_SEALED_CUT_BYTES)?;
    let frontier = validate_cut(&cut, id, schema).map_err(decoded_error)?;
    if key_for_frontier(&cut, id, &frontier).map_err(decoded_error)? != object_key {
        return Err(SlotError::Unauthorized);
    }
    Ok((cut, frontier))
}

pub fn encode_control(control: &SlotControl, id: &IndexId, schema: &IndexSchema) -> Result<Bytes> {
    validate_control(control, id, schema)?;
    bounded_encode(control, MAX_CONTROL_BYTES)
}

pub fn decode_control(
    payload: &[u8],
    namespace: &str,
    id: &IndexId,
    schema: &IndexSchema,
    object_key: &str,
) -> Result<SlotControl> {
    let expected =
        layout::coordination_context(namespace, id, layout::CoordinationKind::SlotControl)?;
    if object_key != expected.object_key {
        return Err(SlotError::Unauthorized);
    }
    let control = bounded_decode(payload, MAX_CONTROL_BYTES)?;
    validate_control(&control, id, schema).map_err(decoded_error)?;
    Ok(control)
}

fn bounded_encode<T: serde::Serialize>(record: &T, limit: usize) -> Result<Bytes> {
    let bytes = serde_json::to_vec(record)?;
    if bytes.len() > limit {
        return Err(capacity("slot control/cut byte limit"));
    }
    Ok(bytes.into())
}

fn decoded_error(error: SlotError) -> SlotError {
    match error {
        SlotError::Codec(FormatError::Invalid(message)) => FormatError::Corrupt(message).into(),
        other => other,
    }
}

fn bounded_decode<T: serde::de::DeserializeOwned>(payload: &[u8], limit: usize) -> Result<T> {
    if payload.len() > limit {
        return Err(capacity("slot control/cut byte limit"));
    }
    serde_json::from_slice(payload).map_err(|_| corrupt("invalid slot control/cut encoding"))
}
