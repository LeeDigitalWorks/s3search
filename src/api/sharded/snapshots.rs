use super::{shard_snapshot_fanout, shard_target_indices};
use crate::{
    Error, Result,
    catalog::IndexRecord,
    engine::{Engine, Principal, ReadConsistency},
    model::{IndexId, Snapshot},
};
use futures::{StreamExt, TryStreamExt};
use std::collections::BTreeMap;

pub(in crate::api) async fn select_sharded_query_snapshots_for(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
    allowed_shards: Option<&[usize]>,
) -> Result<(BTreeMap<usize, Snapshot>, u64)> {
    select_sharded_query_snapshots_for_with_freshness_proof(
        engine,
        principal,
        record,
        consistency,
        allowed_shards,
        None,
    )
    .await
}

pub(in crate::api) async fn select_sharded_query_snapshots_for_with_freshness_proof(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
    allowed_shards: Option<&[usize]>,
    freshness_proof: Option<&crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
) -> Result<(BTreeMap<usize, Snapshot>, u64)> {
    let (selected, max_age_ms, _) = select_sharded_query_snapshots_for_with_freshness_proof_stats(
        engine,
        principal,
        record,
        consistency,
        allowed_shards,
        freshness_proof,
    )
    .await?;
    Ok((selected, max_age_ms))
}

pub(in crate::api) async fn select_sharded_query_snapshots_for_with_freshness_proof_stats(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
    allowed_shards: Option<&[usize]>,
    freshness_proof: Option<&crate::checkpoint::snapshot_freshness::VerifiedIndexFreshnessProof>,
) -> Result<(BTreeMap<usize, Snapshot>, u64, usize)> {
    let shards = record.effective_shards();
    let verified_proof = freshness_proof.filter(|p| {
        p.binding == crate::api::Api::freshness_binding_for_record(record)
            && p.incarnation == crate::api::Api::freshness_incarnation_for_record(record)
    });
    let targets: Vec<(usize, IndexId)> = shard_target_indices(shards.len(), allowed_shards)
        .into_iter()
        .map(|idx| (idx, shards[idx].clone()))
        .collect();
    if targets.is_empty() {
        return Ok((BTreeMap::new(), 0, 0));
    }
    let admit_started = std::time::Instant::now();
    let _engine_permit = engine.admit_operation()?;
    engine
        .metrics()
        .observe_sharded_admission_wait(admit_started.elapsed());
    let mut stream = futures::stream::iter(targets.into_iter().map(|(idx, shard_id)| async move {
        let (snapshot, age_ms, verified_expired) = engine
            .select_query_snapshot_admitted_with_freshness_proof_detailed(
                principal,
                &shard_id,
                idx,
                consistency,
                verified_proof,
            )
            .await?;
        Ok::<_, Error>((idx, snapshot, age_ms, verified_expired))
    }))
    .buffer_unordered(shard_snapshot_fanout(engine));

    let mut selected = BTreeMap::new();
    let mut max_age_ms = 0u64;
    let mut proof_verified_expired_count = 0usize;
    while let Some((idx, snapshot, age_ms, verified_expired)) = stream.try_next().await? {
        selected.insert(idx, snapshot);
        max_age_ms = max_age_ms.max(age_ms);
        if verified_expired {
            proof_verified_expired_count = proof_verified_expired_count.saturating_add(1);
        }
    }
    Ok((selected, max_age_ms, proof_verified_expired_count))
}

pub(in crate::api) async fn select_sharded_query_snapshots(
    engine: &Engine,
    principal: &Principal,
    record: &IndexRecord,
    consistency: ReadConsistency,
) -> Result<(Vec<Snapshot>, u64)> {
    let shard_len = record.effective_shards().len();
    let (selected, max_age_ms) =
        select_sharded_query_snapshots_for(engine, principal, record, consistency, None).await?;
    let snapshots = (0..shard_len)
        .map(|idx| {
            selected
                .get(&idx)
                .cloned()
                .expect("every shard snapshot selected")
        })
        .collect();
    Ok((snapshots, max_age_ms))
}
