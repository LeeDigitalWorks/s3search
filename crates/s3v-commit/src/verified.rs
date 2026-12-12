//! Fresh, consumer-authenticated closed-checkpoint inspection.
//!
//! The provider observes immutable checkpoint graphs for the candidate selected by
//! this crate. It returns observations, never an authorization verdict. The core
//! compares them with the independently supplied proposal immediately before the
//! private privileged transition. No persisted checkpoint bytes cross this boundary.
use crate::{CommitError, IndexState, Result, RetirementRequest, retirement_fingerprint};
use s3v_proto::model::*;
use std::sync::Arc;

/// Immutable graph observations derived by the consumer's actual checkpoint inspector.
/// This is proof input, not a minted or independently publishable authorization token.
pub type ClosedRetirementObservation = (IndexId, u64, Vec<u64>, Vec<ObjectRef>);

/// The consumer supplies complete, authenticated root-to-descendant observations for
/// the exact candidate supplied by the native coordinator, not for a caller-selected view.
/// No eligible closure must be an error (Root uses GenerationConflict), never an
/// assertion that an empty descriptor set is authorized for retirement.
#[async_trait::async_trait]
pub trait ClosedRetirementInspector: Send + Sync {
    async fn inspect_closed_candidate(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        ticket_id: &str,
    ) -> Result<ClosedRetirementObservation>;
}

/// Explicit capability selection belongs to the composing object-store runtime.
/// Plain construction leaves this empty, so no implicit data or network fallback exists.
pub type SharedClosedRetirementInspector = Arc<dyn ClosedRetirementInspector>;

/// Authenticated checkpoint graphs for the serving runtime's publication and
/// open retirement checks. The coordinator owns selection and the Root CAS.
#[async_trait::async_trait]
pub trait CheckpointRetentionInspector: Send + Sync {
    async fn checkpoint_references(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<Vec<ObjectRef>>;

    async fn open_retirement_objects(
        &self,
        id: &IndexId,
        candidate: &LifecycleView,
        generations: &[u64],
    ) -> Result<Vec<ObjectRef>>;
}

#[derive(Debug)]
struct VerifiedCandidate {
    index: IndexId,
    revision: u64,
    generations: Vec<u64>,
    objects: Vec<ObjectRef>,
    ticket_id: String,
}

impl IndexState {
    pub fn replay_verified_closed(
        &self,
        proposal: RetirementRequest<'_>,
    ) -> Result<Option<RetirementTicket>> {
        crate::index(proposal.id)?;
        self.ensure_closed()?;
        let Some(prior) = self.tickets.get(proposal.ticket_id) else {
            return Ok(None);
        };
        let fingerprint = retirement_fingerprint(proposal, false)?;
        if prior.fingerprint != fingerprint {
            return Err(CommitError::IdempotencyConflict);
        }
        Ok(Some(prior.ticket.clone()))
    }

    /// Replay does not re-inspect immutable graphs. A genuinely new request invokes
    /// the supplied inspector afresh, and stale candidates can never reuse its plan.
    pub async fn retire_verified_closed(
        &mut self,
        proposal: RetirementRequest<'_>,
        inspector: &dyn ClosedRetirementInspector,
        now_ms: u64,
    ) -> Result<RetirementTicket> {
        crate::index(proposal.id)?;
        self.ensure_closed()?;
        // Verified replay must not run the ordinary 256-object closed-ticket cap:
        // replay is receipt reconciliation, not a new retirement authorization.
        if let Some(receipt) = self.replay_verified_closed(proposal)? {
            return Ok(receipt);
        }
        let candidate = self.retired_lifecycle_view(proposal.id, now_ms)?;
        let (index, revision, generations, objects) = inspector
            .inspect_closed_candidate(proposal.id, &candidate, proposal.ticket_id)
            .await?;
        // Inspection must resolve this exact observed candidate, not a previous plan.
        // In particular, proposal cannot override this freshly computed descriptor list.
        if index != *proposal.id
            || revision != self.revision
            || candidate.revision != self.revision
            || proposal.expected_revision != self.revision
            || generations.as_slice() != proposal.generations
            || objects.as_slice() != proposal.objects
            || generations
                .iter()
                .any(|generation| !self.manifests.contains_key(generation))
        {
            return Err(CommitError::GenerationConflict);
        }
        self.apply_verified_closed(VerifiedCandidate {
            index,
            revision,
            generations,
            objects,
            ticket_id: proposal.ticket_id.into(),
        })
    }

    /// Privileged admission is confined to the validated observation above. Callers
    /// outside this crate cannot bypass complete graph inspection with a bool or token.
    fn apply_verified_closed(&mut self, candidate: VerifiedCandidate) -> Result<RetirementTicket> {
        if candidate.revision != self.revision {
            return Err(CommitError::GenerationConflict);
        }
        self.retire_bounded(
            RetirementRequest {
                id: &candidate.index,
                ticket_id: &candidate.ticket_id,
                expected_revision: candidate.revision,
                generations: &candidate.generations,
                objects: &candidate.objects,
            },
            false,
            90_000,
            true,
            false,
        )
    }
}
