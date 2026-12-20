//! Group validated same-index puts before sending them through the fenced writer.
mod queue;
pub(crate) use queue::{DEFAULT_QUEUE_GROUP_BYTES, MAX_QUEUE_GROUP_BYTES};
pub(super) use queue::{GroupQueue, IndexQueue};

use super::{Failure, Principal};
use crate::{
    Error,
    engine::Engine,
    model::{IndexId, Mutation, WriterToken},
};
use s3v_objstore::provider_timing::{PublicationStage, publication_phase};
use std::{sync::Arc, time::Instant};

#[derive(Clone, Debug)]
pub(super) struct WriteError {
    pub(super) failure: Failure,
    pub(super) error: Arc<Error>,
}

impl WriteError {
    pub(super) fn from_error(error: Error) -> Self {
        let failure = super::failure_from_error_ref(&error);
        Self {
            failure,
            error: Arc::new(error),
        }
    }

    pub(super) fn from_engine(engine: &Engine, stage: &'static str, error: Error) -> Self {
        let failure = super::write_failure_ref(engine, stage, &error);
        Self {
            failure,
            error: Arc::new(error),
        }
    }

    pub(super) fn from_rejection(engine: &Engine, reason: &'static str) -> Self {
        Self {
            failure: super::write_rejection(engine, reason),
            error: Arc::new(Error::Capacity(reason.into())),
        }
    }

    pub(super) fn into_engine_error(self) -> Error {
        match Arc::try_unwrap(self.error) {
            Ok(err) => err,
            Err(shared) => clone_engine_error(shared.as_ref()),
        }
    }
}

fn clone_engine_error(error: &Error) -> Error {
    match error {
        Error::Invalid(msg) => Error::Invalid(msg.clone()),
        Error::NotFound => Error::NotFound,
        Error::AlreadyExists => Error::AlreadyExists,
        Error::Unauthorized => Error::Unauthorized,
        Error::Unsupported(msg) => Error::Unsupported(msg),
        Error::Fenced => Error::Fenced,
        Error::IdempotencyConflict => Error::IdempotencyConflict,
        Error::GenerationConflict => Error::GenerationConflict,
        Error::LeaseExpired => Error::LeaseExpired,
        Error::QuotaExceeded(kind) => Error::QuotaExceeded(kind),
        Error::PolicyDenied => Error::PolicyDenied,
        Error::RecoveryProtected => Error::RecoveryProtected,
        Error::Capacity(msg) => Error::Capacity(msg.clone()),
        Error::Corrupt(msg) => Error::Corrupt(msg.clone()),
        Error::Dependency(msg) => Error::Dependency(msg.clone()),
        #[cfg(feature = "lexical-search")]
        Error::TextIndex { .. } => Error::Dependency(error.to_string()),
        Error::ObjectStorage { .. } => Error::Dependency(error.to_string()),
        Error::UnknownOutcome => Error::UnknownOutcome,
        Error::Json(_) => Error::Invalid(error.to_string()),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FreshnessWriteFence {
    pub(super) binding: crate::checkpoint::snapshot_freshness::FreshnessBinding,
    pub(super) incarnation: String,
    pub(super) shard_ordinal: usize,
    pub(super) pre_marked_epoch: Option<u64>,
    pub(super) freshness_authority_enabled: bool,
}

pub(super) struct Write {
    pub(super) _rebalance_guard: Option<Arc<super::HeldRebalanceFenceGuard>>,
    pub(super) _freshness_guard: Option<Arc<tokio::sync::OwnedRwLockReadGuard<()>>>,
    pub(super) freshness_fence: Option<FreshnessWriteFence>,
    pub(super) min_fence_epoch: Option<u64>,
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
    min_fence_epoch: Option<u64>,
    freshness_fence: Option<&FreshnessWriteFence>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    fresh_request: bool,
) -> (Result<(), WriteError>, Option<u64>) {
    commit_mutations_inner(
        engine,
        owner,
        predecessor,
        min_fence_epoch,
        freshness_fence,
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
    min_fence_epoch: Option<u64>,
    freshness_fence: Option<&FreshnessWriteFence>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    members: &[(&str, usize)],
    fresh_members: bool,
) -> (Result<(), WriteError>, Option<u64>) {
    commit_mutations_inner(
        engine,
        owner,
        predecessor,
        min_fence_epoch,
        freshness_fence,
        principal,
        id,
        request_id,
        mutations,
        fresh_members,
        Some((members, fresh_members)),
    )
    .await
}

async fn ensure_freshness_active_after_writer_resolve(
    engine: &Engine,
    fence: &FreshnessWriteFence,
) -> crate::Result<()> {
    let blobs = engine.blob_store();
    let Some((head, _)) = crate::checkpoint::snapshot_freshness::load_freshness_head(
        blobs,
        &fence.binding.tenant,
        &fence.binding.logical_index,
    )
    .await?
    else {
        return Ok(());
    };
    if !head.publish_fencing
        && fence.pre_marked_epoch == Some(head.epoch)
        && (!fence.freshness_authority_enabled
            || (head.binding == fence.binding && head.index_incarnation == fence.incarnation))
    {
        return Ok(());
    }
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    if fence.freshness_authority_enabled {
        if let Err(err) = crate::checkpoint::snapshot_freshness::cas_mark_shards_active(
            blobs,
            &fence.binding,
            &fence.incarnation,
            &[fence.shard_ordinal],
            now_ms,
        )
        .await
        {
            if matches!(err, Error::Fenced) {
                let outcome = super::sharded::recover_lagging_freshness_authority_for_binding(
                    blobs,
                    &fence.binding,
                    &fence.incarnation,
                    now_ms,
                )
                .await?;
                if outcome.should_retry_active_mark() {
                    crate::checkpoint::snapshot_freshness::cas_mark_shards_active(
                        blobs,
                        &fence.binding,
                        &fence.incarnation,
                        &[fence.shard_ordinal],
                        now_ms,
                    )
                    .await?;
                } else {
                    return Err(err);
                }
            } else {
                return Err(err);
            }
        }
    } else {
        crate::checkpoint::snapshot_freshness::cas_mark_all_shards_active(
            blobs,
            &fence.binding.tenant,
            &fence.binding.logical_index,
            now_ms,
        )
        .await?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn commit_mutations_inner(
    engine: &Engine,
    owner: &str,
    predecessor: Option<&WriterToken>,
    min_fence_epoch: Option<u64>,
    freshness_fence: Option<&FreshnessWriteFence>,
    principal: &Principal,
    id: &IndexId,
    request_id: &str,
    mutations: Vec<Mutation>,
    fresh_solo: bool,
    members: Option<(&[(&str, usize)], bool)>,
) -> (Result<(), WriteError>, Option<u64>) {
    let publishing =
        s3v_commit::trace_publication(s3v_commit::publication_trace_enabled(), request_id, async {
            let result: Result<(), WriteError> = async {
                let writer = publication_phase(
                    PublicationStage::WriterResolution,
                    engine.resolve_publication_writer_with_fence(
                        principal,
                        id,
                        owner,
                        predecessor,
                        min_fence_epoch,
                    ),
                )
                .await
                .map_err(|error| WriteError::from_engine(engine, "claim_writer", error))?;
                if let Some(fence) = freshness_fence {
                    ensure_freshness_active_after_writer_resolve(engine, fence)
                        .await
                        .map_err(WriteError::from_error)?;
                }
                #[cfg(test)]
                super::sharded::maybe_pause_before_freshness_apply_for_test().await;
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
                .map_err(|error| WriteError::from_engine(engine, "apply", error))?;
                Ok(())
            }
            .await;
            let status = result.as_ref().err().map_or(200, |err| err.failure.status);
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
