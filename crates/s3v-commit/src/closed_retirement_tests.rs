//! Closed-retirement authority and ordinary-capacity rejection cases.
use crate::*;
use s3v_proto::model::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn fixture() -> (IndexId, IndexState, ManifestRef, ManifestRef) {
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let key =
        "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-0000-0000-000000000001/manifest";
    let first = ManifestRef {
        format_version: 1,
        generation: 1,
        indexed_through: 0,
        object: ObjectRef {
            key: key.into(),
            sha256: "a".repeat(64),
            bytes: 32,
        },
    };
    let second = ManifestRef {
        generation: 2,
        object: ObjectRef {
            key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-0000-0000-000000000002/manifest".into(),
            sha256: "b".repeat(64),
            bytes: 32,
        },
        ..first.clone()
    };
    let mut state = IndexState::new(
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        },
        false,
    );
    state.manifest = Some(second.clone());
    state.manifests.insert(1, first.clone());
    state.manifests.insert(2, second.clone());
    state.close(&id, 1).unwrap();
    (id, state, first, second)
}

fn request<'a>(
    id: &'a IndexId,
    state: &IndexState,
    objects: &'a [ObjectRef],
) -> RetirementRequest<'a> {
    RetirementRequest {
        id,
        ticket_id: "00000000-0000-0000-0000-000000000009",
        expected_revision: state.revision,
        generations: &[1],
        objects,
    }
}

fn assert_unchanged(state: &IndexState, revision: u64, ticket_count: usize) {
    assert_eq!(state.revision, revision);
    assert_eq!(state.tickets.len(), ticket_count);
    assert_eq!(state.manifests.len(), 2);
    assert!(state.retired.is_empty());
    assert!(state.retired_objects.is_empty());
}

#[test]
fn ordinary_closed_closure_cannot_exceed_256_objects() {
    let (id, mut state, first, _) = fixture();
    let objects = vec![first.object; 257];
    let revision = state.revision;
    assert!(matches!(
        state.retire_closed_manifests(request(&id, &state, &objects)),
        Err(CommitError::Capacity(message)) if message == "closed retirement ticket references"
    ));
    assert_unchanged(&state, revision, 0);
}

#[test]
fn outside_selected_checkpoint_root_is_rejected_without_a_ticket() {
    let (id, mut state, first, _) = fixture();
    let outside = ObjectRef {
        key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-0000-0000-000000000002/manifest".into(),
        sha256: "b".repeat(64),
        bytes: 32,
    };
    let objects = [first.object, outside];
    let revision = state.revision;
    let result = state.retire_closed_manifests(request(&id, &state, &objects));
    assert!(
        matches!(
            &result,
            Err(CommitError::Invalid(message)) if message == "closure object outside selected checkpoint"
        ),
        "unexpected outside-root outcome: {result:?}"
    );
    assert_unchanged(&state, revision, 0);
}

#[test]
fn shared_generation_root_cannot_be_authorized_by_an_ordinary_request() {
    let (id, mut state, first, _) = fixture();
    let shared = ManifestRef {
        generation: 2,
        ..first.clone()
    };
    state.manifest = Some(shared.clone());
    state.manifests.insert(2, shared);
    assert_eq!(state.manifests[&2].generation, 2);
    assert_eq!(state.manifests[&1].object, state.manifests[&2].object);
    let descendant = ObjectRef {
        key: "v1/tenants/tenant/indexes/index/checkpoints/00000000-0000-0000-0000-000000000001/segment.store".into(),
        sha256: "c".repeat(64),
        bytes: 32,
    };
    let objects = [first.object, descendant];
    let revision = state.revision;
    let result = state.retire_closed_manifests(request(&id, &state, &objects));
    assert!(
        matches!(&result, Err(CommitError::GenerationConflict)),
        "unexpected shared-root outcome: {result:?}"
    );
    assert_unchanged(&state, revision, 0);
}

struct RejectInspection {
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl ClosedRetirementInspector for RejectInspection {
    async fn inspect_closed_candidate(
        &self,
        _id: &IndexId,
        _candidate: &LifecycleView,
        _ticket_id: &str,
    ) -> Result<ClosedRetirementObservation> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(CommitError::GenerationConflict)
    }
}

#[tokio::test]
async fn rejected_inspection_cannot_mutate_closed_state() {
    let (id, mut state, first, second) = fixture();
    let calls = Arc::new(AtomicUsize::new(0));
    let inspector = RejectInspection {
        calls: calls.clone(),
    };
    let revision = state.revision;
    let objects = [first.object, second.object];
    let generations = [1];
    let proposal = RetirementRequest {
        id: &id,
        ticket_id: "00000000-0000-0000-0000-000000000009",
        expected_revision: revision,
        generations: &generations,
        objects: &objects,
    };
    assert!(matches!(
        state.retire_verified_closed(proposal, &inspector, 0).await,
        Err(CommitError::GenerationConflict)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_unchanged(&state, revision, 0);
}
