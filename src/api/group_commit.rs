//! Group validated same-index puts before sending them through the fenced writer.
mod queue;
pub(crate) use queue::{DEFAULT_QUEUE_GROUP_BYTES, MAX_QUEUE_GROUP_BYTES};
pub(super) use queue::{GroupQueue, IndexQueue};

use super::{ApiResult, Principal};
use crate::{
    engine::Engine,
    model::{IndexId, Mutation, WriterToken},
};
use s3v_objstore::provider_timing::{PublicationStage, publication_phase};
use std::{sync::Arc, time::Instant};

pub(super) struct Write {
    pub(super) _route_permit: Option<super::writer_routes::RoutePermit>,
    pub(super) predecessor: Option<WriterToken>,
    pub(super) id: String,
    pub(super) mutations: Vec<Mutation>,
    pub(super) arrived: Instant,
    pub(super) put_bytes: Option<usize>,
    pub(super) fresh_server_id: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn commit_mutations_fresh(
    engine: &Engine,
    owner: &str,
    predecessor: Option<&WriterToken>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    fresh_request: bool,
) -> (ApiResult<()>, Option<u64>) {
    commit_mutations_inner(
        engine,
        owner,
        predecessor,
        principal,
        id,
        request_id,
        mutations,
        fresh_request,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn commit_mutations_grouped_fresh(
    engine: &Engine,
    owner: &str,
    predecessor: Option<&WriterToken>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    members: &[(&str, usize)],
    fresh_members: bool,
) -> (ApiResult<()>, Option<u64>) {
    commit_mutations_inner(
        engine,
        owner,
        predecessor,
        principal,
        id,
        request_id,
        mutations,
        fresh_members,
        Some((members, fresh_members)),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn commit_mutations_inner(
    engine: &Engine,
    owner: &str,
    predecessor: Option<&WriterToken>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    fresh_solo: bool,
    members: Option<(&[(&str, usize)], bool)>,
) -> (ApiResult<()>, Option<u64>) {
    let publishing =
        s3v_commit::trace_publication(s3v_commit::publication_trace_enabled(), request_id, async {
            let result: super::ApiResult<()> = async {
                let writer = publication_phase(
                    PublicationStage::WriterResolution,
                    engine.resolve_publication_writer(principal, id, owner, predecessor),
                )
                .await
                .map_err(|error| super::write_failure(engine, "claim_writer", error))?;
                match members {
                    Some((members, true)) => {
                        writer
                            .apply_grouped_fresh(principal, request_id, mutations, members, true)
                            .await
                    }
                    Some((members, false)) => {
                        writer
                            .apply_grouped(principal, request_id, mutations, members)
                            .await
                    }
                    None if fresh_solo => {
                        writer
                            .apply_fresh(principal, request_id, mutations, true)
                            .await
                    }
                    None => writer.apply(principal, request_id, mutations).await,
                }
                .map_err(|error| super::write_failure(engine, "apply", error))?;
                Ok(())
            }
            .await;
            let status = result.as_ref().err().map_or(200, |failure| failure.status);
            let scope_id =
                s3v_objstore::provider_timing::current_transport_context().publication_scope_id;
            s3v_objstore::provider_timing::complete_publication(status);
            (result, scope_id)
        });
    if engine.reuse_publication_base {
        s3v_commit::with_publication_base_reuse(Box::pin(publishing)).await
    } else {
        publishing.await
    }
}

#[cfg(test)]
tokio::task_local! {
    pub(crate) static ENQUEUED_PAIR: Arc<tokio::sync::Barrier>;
}

tokio::task_local! {
    pub(crate) static FOREGROUND_WRITE: Arc<crate::metrics::Metrics>;
}

pub(crate) fn observe_conditional_put() {
    let _ = FOREGROUND_WRITE.try_with(|metrics| metrics.observe_write_conditional_put());
}
