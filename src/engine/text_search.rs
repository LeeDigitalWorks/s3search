//! Lexical and hybrid searches over one immutable snapshot.
use super::{
    BaseTextIndexCacheKey, Engine, HybridSearchResult, Principal, TextIndexCache,
    TextIndexCacheKey, TextSearchResult,
    read::{SnapshotSearchContext, SnapshotVectorSearch, vector_read_deadline},
};
use crate::{
    Error, Result,
    metrics::Operation,
    model::{IndexId, IndexSchema, ManifestRef, Snapshot, VersionedDocument},
    query::{self, Filter},
    text::{self, TextArchive, TextHit, TextIndex},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

const BRANCH_CANDIDATES: usize = query::MAX_TOP_K;

fn select_documents(
    records: &BTreeMap<String, VersionedDocument>,
    keys: impl IntoIterator<Item = String>,
) -> BTreeMap<String, VersionedDocument> {
    let mut selected = BTreeMap::new();
    for key in keys {
        if let Some(doc) = records.get(&key) {
            selected.insert(key, doc.clone());
        }
    }
    selected
}

#[allow(clippy::too_many_arguments)]
fn score_incremental_lexical(
    base_index: &TextIndex,
    superseded: &BTreeSet<String>,
    live_tail: &BTreeMap<String, VersionedDocument>,
    query: &str,
    top_k: usize,
    filter: Option<&Filter>,
    text_fields: Option<&BTreeMap<String, f64>>,
) -> Result<Vec<TextHit>> {
    let (base_hits, tail_hits) = match text_fields {
        Some(fields) => (
            base_index.search_weighted_fields_multi(query, fields, top_k, filter, superseded)?,
            base_index.score_tail_weighted_fields_multi(
                query, fields, top_k, filter, superseded, live_tail,
            )?,
        ),
        None => (
            base_index.search_excluding_multi(query, top_k, filter, superseded)?,
            base_index
                .score_tail_with_base_stats_multi(query, top_k, filter, superseded, live_tail)?,
        ),
    };
    Ok(text::merge_lexical_hits(base_hits, tail_hits, top_k))
}

struct BudgetedTailOverlay {
    docs: BTreeMap<String, VersionedDocument>,
    _reservation: Option<crate::query::snapshot::WalBatchReservation>,
}

impl std::ops::Deref for BudgetedTailOverlay {
    type Target = BTreeMap<String, VersionedDocument>;

    fn deref(&self) -> &Self::Target {
        &self.docs
    }
}

type LexicalBranchOutput = (
    Vec<TextHit>,
    crate::text::ShardLexicalStats,
    Option<BTreeMap<String, VersionedDocument>>,
    Option<Arc<BudgetedTailOverlay>>,
);

async fn open_lexical_pack_shards(
    cpu: s3v_query::snapshot::FairCpuPermit,
    schema: &IndexSchema,
    packs: Vec<(Vec<crate::text::LexicalMember>, u64, TextArchive)>,
    cache_dir: Option<std::path::PathBuf>,
    tenant: String,
    should_stage: Arc<dyn Fn() -> bool + Send + Sync>,
    should_commit: Arc<dyn Fn() -> bool + Send + Sync>,
) -> Result<Option<Arc<TextIndex>>> {
    let schema = schema.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = cpu;
        if !should_commit() {
            return Ok(None);
        }
        let mut opened = Vec::with_capacity(packs.len());
        for (members, total_tokens, archive) in packs {
            let Some(shard) = TextIndex::open_from_members_for_tenant_if(
                &schema,
                members,
                total_tokens,
                &archive,
                cache_dir.as_deref(),
                &tenant,
                crate::text::DEFAULT_LEXICAL_CACHE_MAX_BYTES,
                should_stage.as_ref(),
                should_commit.as_ref(),
            )?
            else {
                return Ok(None);
            };
            opened.push(shard);
        }
        if !should_commit() {
            return Ok(None);
        }
        Ok::<_, Error>(Some(Arc::new(TextIndex::from_packs(opened)?)))
    })
    .await
    .map_err(|_| Error::Dependency("lexical worker failed".into()))?
}

pub(super) struct BaseTextPackPrewarmTarget<'a> {
    pub index: &'a IndexId,
    pub schema: &'a IndexSchema,
    pub manifest: &'a ManifestRef,
}

pub(super) enum BaseTextPackPrewarm {
    Warmed,
    NotPresent,
    SkippedTransient,
}

fn pack_cache_key(
    id: &IndexId,
    schema: &IndexSchema,
    manifest: &ManifestRef,
    pack_identity: crate::model::ObjectRef,
) -> BaseTextIndexCacheKey {
    BaseTextIndexCacheKey {
        index: id.clone(),
        schema: schema.clone(),
        manifest: ManifestRef {
            format_version: manifest.format_version,
            generation: 0,
            indexed_through: 0,
            object: pack_identity,
        },
    }
}

pub(super) async fn prewarm_base_text_index_pack(
    blobs: &dyn crate::storage::BlobStore,
    cpu: &Arc<tokio::sync::Semaphore>,
    cache: &TextIndexCache<BaseTextIndexCacheKey>,
    cache_dir: Option<&std::path::Path>,
    target: BaseTextPackPrewarmTarget<'_>,
    should_commit: Arc<dyn Fn() -> bool + Send + Sync>,
) -> Result<BaseTextPackPrewarm> {
    if !should_commit() {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    }
    let (_epoch_pin, fill_epoch) = cache.pin_index_epoch(target.index);
    let base_key = BaseTextIndexCacheKey {
        index: target.index.clone(),
        schema: target.schema.clone(),
        manifest: target.manifest.clone(),
    };
    if let Some(cached) = cache.get(&base_key) {
        let _ = cached;
        return Ok(if should_commit() {
            BaseTextPackPrewarm::Warmed
        } else {
            BaseTextPackPrewarm::SkippedTransient
        });
    }
    let descriptor = crate::checkpoint::load_lexical_checkpoint_descriptor(
        blobs,
        target.index,
        target.schema,
        target.manifest.indexed_through,
        &target.manifest.object,
    )
    .await?;
    let Some(pack_identity) = descriptor.pack_identity.clone() else {
        return Ok(BaseTextPackPrewarm::NotPresent);
    };
    let has_deltas = descriptor.has_deltas();
    let p_key = pack_cache_key(target.index, target.schema, target.manifest, pack_identity);
    if let Some(cached) = cache.get(&p_key) {
        if !has_deltas && should_commit() {
            cache.insert_if_epoch_and(base_key, cached, fill_epoch, || should_commit());
        }
        return Ok(if should_commit() {
            BaseTextPackPrewarm::Warmed
        } else {
            BaseTextPackPrewarm::SkippedTransient
        });
    }
    if cache.has_inflight(&p_key) {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    }
    let Some(packs) = crate::checkpoint::load_lexical_packs_from_descriptor(blobs, descriptor)
        .await?
        .filter(|packs| !packs.is_empty())
    else {
        return Ok(BaseTextPackPrewarm::NotPresent);
    };
    if !cache.is_epoch_current(target.index, fill_epoch) || !should_commit() {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    }
    let Ok(permit) = cpu.clone().try_acquire_owned() else {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    };
    let permit = s3v_query::snapshot::FairCpuPermit::from_parts(permit, None);
    let prewarm_fence: Arc<dyn Fn() -> bool + Send + Sync> = {
        let cache = cache.clone();
        let index_id = target.index.clone();
        let should_commit = Arc::clone(&should_commit);
        Arc::new(move || cache.is_epoch_current(&index_id, fill_epoch) && should_commit())
    };
    let Some(base_index) = open_lexical_pack_shards(
        permit,
        target.schema,
        packs,
        cache_dir.map(std::path::Path::to_path_buf),
        target.index.tenant.clone(),
        Arc::clone(&prewarm_fence),
        prewarm_fence,
    )
    .await?
    else {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    };
    if !cache.insert_if_epoch_and(p_key, base_index.clone(), fill_epoch, || should_commit()) {
        return Ok(BaseTextPackPrewarm::SkippedTransient);
    }
    if !has_deltas {
        cache.insert_if_epoch_and(base_key, base_index, fill_epoch, || should_commit());
    }
    Ok(BaseTextPackPrewarm::Warmed)
}

type ResolvedBaseLexical = (
    Arc<TextIndex>,
    Option<BTreeMap<String, VersionedDocument>>,
    Option<(
        BTreeSet<String>,
        BTreeMap<String, VersionedDocument>,
        crate::query::snapshot::WalBatchReservation,
        crate::query::snapshot::WalBatchReservation,
    )>,
);

impl Engine {
    async fn resolve_base_text_index_with_deltas(
        &self,
        id: &IndexId,
        schema: &IndexSchema,
        manifest: &ManifestRef,
    ) -> Result<ResolvedBaseLexical> {
        let (_epoch_pin, fill_epoch) = self.base_text_index_cache.pin_index_epoch(id);
        let base_key = BaseTextIndexCacheKey {
            index: id.clone(),
            schema: schema.clone(),
            manifest: manifest.clone(),
        };
        if let Some(cached) = self.base_text_index_cache.get(&base_key) {
            return Ok((cached, None, None));
        }
        let descriptor = crate::checkpoint::load_lexical_checkpoint_descriptor(
            self.blobs.as_ref(),
            id,
            schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await?;
        if let Some(pack_identity) = descriptor.pack_identity.clone() {
            let p_key = pack_cache_key(id, schema, manifest, pack_identity);
            let deltas = descriptor.delta_segments.clone();
            let base_index = if let Some(cached) = self.base_text_index_cache.get(&p_key) {
                cached
            } else {
                let gate = self.base_text_index_cache.inflight_gate(&p_key);
                let _inflight = gate.lock().await;
                if let Some(cached) = self.base_text_index_cache.get(&p_key) {
                    cached
                } else {
                    let packs = crate::checkpoint::load_lexical_packs_from_descriptor(
                        self.blobs.as_ref(),
                        descriptor,
                    )
                    .await?
                    .filter(|packs| !packs.is_empty())
                    .ok_or_else(|| Error::Dependency("lexical pack missing".into()))?;
                    let cpu = self.acquire_cpu_permit().await?;
                    let cache_dir = self
                        .base_text_index_cache
                        .is_epoch_current(id, fill_epoch)
                        .then(|| self.active_lexical_cache_dir())
                        .flatten()
                        .map(std::path::Path::to_path_buf);
                    let should_stage: Arc<dyn Fn() -> bool + Send + Sync> = {
                        let epochs = self.eviction_epochs.clone();
                        let index_id = id.clone();
                        Arc::new(move || epochs.epoch_of_index(&index_id) == fill_epoch)
                    };
                    let opened = open_lexical_pack_shards(
                        cpu,
                        schema,
                        packs,
                        cache_dir,
                        id.tenant.clone(),
                        should_stage,
                        Arc::new(|| true),
                    )
                    .await?
                    .ok_or_else(|| {
                        Error::Dependency("lexical worker unexpectedly aborted".into())
                    })?;
                    self.base_text_index_cache
                        .insert_if_epoch(p_key, opened.clone(), fill_epoch);
                    opened
                }
            };
            if let Some(deltas) = deltas {
                let (delta_superseded, delta_upserts, delta_res, superseded_res) =
                    crate::checkpoint::load_lexical_delta_overlay(
                        self.blobs.as_ref(),
                        id,
                        schema,
                        &deltas,
                        &self.decoded_wal_batch_budget,
                    )
                    .await?;
                // Do not insert raw base_index under manifest base_key when deltas are present.
                return Ok((
                    base_index,
                    None,
                    Some((delta_superseded, delta_upserts, delta_res, superseded_res)),
                ));
            }
            self.base_text_index_cache
                .insert_if_epoch(base_key, base_index.clone(), fill_epoch);
            return Ok((base_index, None, None));
        }

        let gate = self.base_text_index_cache.inflight_gate(&base_key);
        let _inflight = gate.lock().await;
        if let Some(cached) = self.base_text_index_cache.get(&base_key) {
            return Ok((cached, None, None));
        }
        let (base_result, archive) = self
            .load_checkpoint_base_with_text(id, schema.clone(), manifest.clone())
            .await?;
        let schema = schema.clone();
        let cpu = self.acquire_cpu_permit().await?;
        let (base_index, base_records) = tokio::task::spawn_blocking(move || {
            let _permit = cpu;
            let index = Arc::new(match archive {
                Some(archive) => TextIndex::open(&schema, &base_result.records, &archive)?,
                None => TextIndex::build(&schema, &base_result.records)?,
            });
            Ok::<_, Error>((index, base_result.records))
        })
        .await
        .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
        self.base_text_index_cache
            .insert_if_epoch(base_key, base_index.clone(), fill_epoch);
        Ok((base_index, Some(base_records), None))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_cached_or_incremental_lexical(
        &self,
        id: &IndexId,
        snapshot: &Snapshot,
        manifest: &ManifestRef,
        cached: Option<Arc<TextIndex>>,
        cache_key: Option<TextIndexCacheKey>,
        fill_epoch: (u64, u64),
        query: String,
        top_k: usize,
        filter_owned: Option<Filter>,
        text_fields_owned: Option<BTreeMap<String, f64>>,
    ) -> Result<LexicalBranchOutput> {
        static EMPTY_EXCLUDED: BTreeSet<String> = BTreeSet::new();
        let schema = snapshot.schema.clone();
        let has_wal_tail = snapshot
            .wal
            .iter()
            .any(|wal| wal.token.last_sequence > manifest.indexed_through);

        if let Some(index) = cached {
            let lexical_stats = index.corpus_stats();
            let cpu = self.acquire_cpu_permit().await?;
            let ownership = crate::query::snapshot::current_shard_key_ownership();
            let hits = tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                    match text_fields_owned.as_ref() {
                        Some(fields) => index.search_weighted_fields_multi(
                            &query,
                            fields,
                            top_k,
                            filter_owned.as_ref(),
                            &EMPTY_EXCLUDED,
                        ),
                        None => index.search_multi(&query, top_k, filter_owned.as_ref()),
                    }
                })
            })
            .await
            .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
            return Ok((hits, lexical_stats, None, None));
        }

        if !has_wal_tail {
            let (base_index, base_records, delta_overlay) = self
                .resolve_base_text_index_with_deltas(id, &schema, manifest)
                .await?;
            if let Some((superseded, live_tail, delta_res, superseded_res)) = delta_overlay {
                let tail_for_score = Arc::new(BudgetedTailOverlay {
                    docs: live_tail,
                    _reservation: Some(delta_res),
                });
                let tail_for_docs = tail_for_score.clone();
                let cpu = self.acquire_cpu_permit().await?;
                let ownership = crate::query::snapshot::current_shard_key_ownership();
                let (hits, lexical_stats) = tokio::task::spawn_blocking(move || {
                    let _permit = cpu;
                    let _superseded_res = superseded_res;
                    crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                        let hits = score_incremental_lexical(
                            &base_index,
                            &superseded,
                            &tail_for_score,
                            &query,
                            top_k,
                            filter_owned.as_ref(),
                            text_fields_owned.as_ref(),
                        )?;
                        let lexical_stats =
                            base_index.live_corpus_stats(&superseded, &tail_for_score);
                        Ok::<_, Error>((hits, lexical_stats))
                    })
                })
                .await
                .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
                return Ok((hits, lexical_stats, None, Some(tail_for_docs)));
            }
            if let Some(cache_key) = cache_key {
                self.text_index_cache
                    .insert_if_epoch(cache_key, base_index.clone(), fill_epoch);
            }
            let lexical_stats = base_index.corpus_stats();
            let cpu = self.acquire_cpu_permit().await?;
            let ownership = crate::query::snapshot::current_shard_key_ownership();
            let hits = tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                    match text_fields_owned.as_ref() {
                        Some(fields) => base_index.search_weighted_fields_multi(
                            &query,
                            fields,
                            top_k,
                            filter_owned.as_ref(),
                            &EMPTY_EXCLUDED,
                        ),
                        None => base_index.search_multi(&query, top_k, filter_owned.as_ref()),
                    }
                })
            })
            .await
            .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
            return Ok((hits, lexical_stats, base_records, None));
        }

        let ((base_index, _, delta_overlay), (wal_superseded, wal_live_tail)) = tokio::try_join!(
            self.resolve_base_text_index_with_deltas(id, &schema, manifest),
            self.load_wal_tail_overlay(id, snapshot.clone()),
        )?;
        let (mut superseded, mut live_tail, delta_res, superseded_res) = match delta_overlay {
            Some((sup, tail, res, sup_res)) => (sup, tail, Some(res), Some(sup_res)),
            None => (BTreeSet::new(), BTreeMap::new(), None, None),
        };
        for key in &wal_superseded {
            superseded.insert(key.clone());
            live_tail.remove(key);
        }
        for (key, doc) in wal_live_tail {
            superseded.insert(key.clone());
            live_tail.insert(key, doc);
        }
        let tail_for_score = Arc::new(BudgetedTailOverlay {
            docs: live_tail,
            _reservation: delta_res,
        });
        let tail_for_docs = tail_for_score.clone();
        let cpu = self.acquire_cpu_permit().await?;
        let ownership = crate::query::snapshot::current_shard_key_ownership();
        let (hits, lexical_stats) = tokio::task::spawn_blocking(move || {
            let _permit = cpu;
            let _superseded_res = superseded_res;
            crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                let hits = score_incremental_lexical(
                    &base_index,
                    &superseded,
                    &tail_for_score,
                    &query,
                    top_k,
                    filter_owned.as_ref(),
                    text_fields_owned.as_ref(),
                )?;
                let lexical_stats = base_index.live_corpus_stats(&superseded, &tail_for_score);
                Ok::<_, Error>((hits, lexical_stats))
            })
        })
        .await
        .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
        Ok((hits, lexical_stats, None, Some(tail_for_docs)))
    }
    async fn lexical_search_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
        want_docs: bool,
    ) -> Result<(TextSearchResult, BTreeMap<String, VersionedDocument>)> {
        principal.authorize(id)?;
        let _permit = self.admit()?;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.with_snapshot(id, |snapshot| async move {
                let result = self
                    .lexical_snapshot_with_docs(
                        id, snapshot, text_query, top_k, filter, None, want_docs,
                    )
                    .await?;
                self.check_index_open(id).await?;
                Ok(result)
            }),
        )
        .await
        .map_err(|_| Error::Dependency("lexical deadline exceeded".into()))?
    }

    pub(super) async fn lexical_snapshot(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<TextSearchResult> {
        self.lexical_snapshot_with_docs(id, snapshot, text_query, top_k, filter, None, false)
            .await
            .map(|(result, _)| result)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn lexical_snapshot_with_docs(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
        text_fields: Option<&BTreeMap<String, f64>>,
        want_docs: bool,
    ) -> Result<(TextSearchResult, BTreeMap<String, VersionedDocument>)> {
        text::validate_query(text_query, top_k, filter)?;
        if let Some(fields) = text_fields {
            text::validate_text_fields(fields)?;
        }
        let (_epoch_pin, fill_epoch) = self.text_index_cache.pin_index_epoch(id);
        let cache_key = self
            .ram_cache_enabled
            .then(|| TextIndexCacheKey::for_snapshot(id, &snapshot));
        let cached = cache_key
            .as_ref()
            .and_then(|key| self.text_index_cache.get(key));
        let query = text_query.to_owned();
        let filter_owned = filter.cloned();
        let text_fields_owned = text_fields.cloned();

        if self.ram_cache_enabled
            && let Some(manifest) = snapshot.manifest.clone()
        {
            let cursor = snapshot.cursor;
            let (hits, lexical_stats, base_records, tail_docs) = self
                .run_cached_or_incremental_lexical(
                    id,
                    &snapshot,
                    &manifest,
                    cached,
                    cache_key,
                    fill_epoch,
                    query,
                    top_k,
                    filter_owned,
                    text_fields_owned,
                )
                .await?;
            let mut docs = BTreeMap::new();
            if want_docs && !hits.is_empty() {
                let mut missing = Vec::new();
                for hit in &hits {
                    if let Some(doc) = tail_docs
                        .as_ref()
                        .and_then(|tail| tail.get(&hit.key))
                        .or_else(|| base_records.as_ref().and_then(|base| base.get(&hit.key)))
                    {
                        docs.insert(hit.key.clone(), doc.clone());
                    } else {
                        missing.push(hit.key.clone());
                    }
                }
                if !missing.is_empty() {
                    let extra = self
                        .materialize_keys_on_snapshot(id, snapshot, &missing)
                        .await?;
                    docs.extend(extra);
                }
            }
            return Ok((
                TextSearchResult {
                    cursor,
                    hits,
                    lexical_stats,
                },
                docs,
            ));
        }

        if let Some(index) = cached {
            let cursor = snapshot.cursor;
            let lexical_stats = index.corpus_stats();
            let cpu = self.acquire_cpu_permit().await?;
            let ownership = crate::query::snapshot::current_shard_key_ownership();
            let hits = tokio::task::spawn_blocking(move || {
                let _permit = cpu;
                static EMPTY: BTreeSet<String> = BTreeSet::new();
                crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                    match text_fields_owned.as_ref() {
                        Some(fields) => index.search_weighted_fields_multi(
                            &query,
                            fields,
                            top_k,
                            filter_owned.as_ref(),
                            &EMPTY,
                        ),
                        None => index.search_multi(&query, top_k, filter_owned.as_ref()),
                    }
                })
            })
            .await
            .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
            let docs = if want_docs && !hits.is_empty() {
                let keys: Vec<String> = hits.iter().map(|hit| hit.key.clone()).collect();
                self.materialize_keys_on_snapshot(id, snapshot, &keys)
                    .await?
            } else {
                BTreeMap::new()
            };
            return Ok((
                TextSearchResult {
                    cursor,
                    hits,
                    lexical_stats,
                },
                docs,
            ));
        }

        let schema = snapshot.schema.clone();
        let (result, archive) = self.load_snapshot_with_text(id, snapshot).await?;
        let cursor = result.cursor;
        let cpu = self.acquire_cpu_permit().await?;
        let ownership = crate::query::snapshot::current_shard_key_ownership();
        let (index, hits, lexical_stats, docs) = tokio::task::spawn_blocking(move || {
            let _permit = cpu;
            static EMPTY: BTreeSet<String> = BTreeSet::new();
            crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                let index = Arc::new(match archive {
                    Some(archive) => TextIndex::open(&schema, &result.records, &archive)?,
                    None => TextIndex::build(&schema, &result.records)?,
                });
                let lexical_stats = text::records_corpus_stats(&result.records);
                let hits = match text_fields_owned.as_ref() {
                    Some(fields) => index.search_weighted_fields(
                        &query,
                        fields,
                        top_k,
                        filter_owned.as_ref(),
                        &EMPTY,
                    )?,
                    None => index.search(&query, top_k, filter_owned.as_ref())?,
                };
                let docs = if want_docs {
                    select_documents(&result.records, hits.iter().map(|hit| hit.key.clone()))
                } else {
                    BTreeMap::new()
                };
                Ok::<_, Error>((index, hits, lexical_stats, docs))
            })
        })
        .await
        .map_err(|_| Error::Dependency("lexical worker failed".into()))??;
        if let Some(cache_key) = cache_key {
            self.text_index_cache
                .insert_if_epoch(cache_key, index, fill_epoch);
        }
        Ok((
            TextSearchResult {
                cursor,
                hits,
                lexical_stats,
            },
            docs,
        ))
    }

    async fn hybrid_search_observed_inner(
        &self,
        principal: &Principal,
        id: &IndexId,
        options: crate::text::HybridSearchOptions<'_>,
        want_docs: bool,
    ) -> Result<(HybridSearchResult, BTreeMap<String, VersionedDocument>)> {
        principal.authorize(id)?;
        text::validate_fusion_strategy(options.fusion)?;
        let _permit = self.admit()?;
        tokio::time::timeout(
            Duration::from_secs(30),
            self.with_snapshot(id, |snapshot| async move {
                let result = self
                    .hybrid_snapshot_with_docs(id, snapshot, options, want_docs)
                    .await?;
                self.check_index_open(id).await?;
                Ok(result)
            }),
        )
        .await
        .map_err(|_| Error::Dependency("hybrid deadline exceeded".into()))?
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn lexical_snapshot_observed(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
        text_fields: Option<&BTreeMap<String, f64>>,
        want_docs: bool,
    ) -> Result<(TextSearchResult, BTreeMap<String, VersionedDocument>)> {
        let observation = self.metrics.start(Operation::Lexical);
        let result = self
            .lexical_snapshot_with_docs(
                id,
                snapshot,
                text_query,
                top_k,
                filter,
                text_fields,
                want_docs,
            )
            .await;
        observation.finish(&result);
        result
    }

    pub(crate) async fn hybrid_snapshot_observed(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        options: crate::text::HybridSearchOptions<'_>,
        want_docs: bool,
    ) -> Result<(HybridSearchResult, BTreeMap<String, VersionedDocument>)> {
        let observation = self.metrics.start(Operation::Hybrid);
        let result = self
            .hybrid_snapshot_with_docs(id, snapshot, options, want_docs)
            .await;
        observation.finish(&result);
        result
    }

    pub(crate) async fn hybrid_snapshot_with_docs(
        &self,
        id: &IndexId,
        snapshot: Snapshot,
        options: crate::text::HybridSearchOptions<'_>,
        want_docs: bool,
    ) -> Result<(HybridSearchResult, BTreeMap<String, VersionedDocument>)> {
        let schema = snapshot.schema.clone();
        text::validate_query(options.text_query, options.top_k, options.filter)?;
        if let Some(fields) = options.text_fields {
            text::validate_text_fields(fields)?;
        }
        query::exact_search(
            &schema,
            &BTreeMap::new(),
            options.query_vector,
            options.top_k,
            options.filter,
        )?;
        let cursor = snapshot.cursor;
        let query = options.text_query.to_owned();
        let vector = options.query_vector.to_vec();
        let top_k = options.top_k;
        let filter_owned = options.filter.cloned();
        let text_fields_owned = options.text_fields.cloned();
        let fusion = options.fusion;

        let (_epoch_pin, fill_epoch) = self.text_index_cache.pin_index_epoch(id);
        let cache_key = self
            .ram_cache_enabled
            .then(|| TextIndexCacheKey::for_snapshot(id, &snapshot));
        let cached = cache_key
            .as_ref()
            .and_then(|key| self.text_index_cache.get(key));
        let probes = self.centroid_probes.min(self.scaled_centroid_probe_cap);

        if self.ram_cache_enabled
            && self.checkpoint_cache.is_some()
            && let Some(manifest) = snapshot.manifest.clone()
            && probes > 0
        {
            let vector_fut = async {
                let deadline = vector_read_deadline();
                let blobs = self.deadline_query_store(deadline);
                let mut timing = query::snapshot::MaterializationTiming::default();
                let mut scoring = Duration::ZERO;
                let mut search_finished = None;
                let mut ctx = SnapshotSearchContext {
                    timing: &mut timing,
                    scoring: &mut scoring,
                    search_finished: &mut search_finished,
                    observe_metrics: false,
                };
                self.search_documents_on_snapshot(
                    SnapshotVectorSearch {
                        id,
                        snapshot: snapshot.clone(),
                        vector: &vector,
                        top_k: BRANCH_CANDIDATES,
                        filter: options.filter,
                        api_probes: Some(probes),
                        deadline,
                        allow_exact_fallback: true,
                    },
                    &blobs,
                    &mut ctx,
                )
                .await
            };
            let lexical_fut = self.run_cached_or_incremental_lexical(
                id,
                &snapshot,
                &manifest,
                cached.clone(),
                cache_key.clone(),
                fill_epoch,
                query.clone(),
                BRANCH_CANDIDATES,
                filter_owned.clone(),
                text_fields_owned.clone(),
            );
            let (vector_opt, (lexical_hits, _lexical_stats, base_records, tail_docs)) =
                tokio::try_join!(vector_fut, lexical_fut)?;

            if let Some((vector_result, vector_docs)) = vector_opt {
                let hits =
                    text::fuse_with_strategy(&lexical_hits, &vector_result.hits, top_k, fusion)?;
                let mut docs = BTreeMap::new();
                if want_docs && !hits.is_empty() {
                    let mut missing = BTreeSet::new();
                    for hit in &hits {
                        if let Some(doc) = vector_docs
                            .get(&hit.key)
                            .or_else(|| tail_docs.as_ref().and_then(|t| t.get(&hit.key)))
                            .or_else(|| base_records.as_ref().and_then(|b| b.get(&hit.key)))
                        {
                            docs.insert(hit.key.clone(), doc.clone());
                        } else {
                            missing.insert(hit.key.clone());
                        }
                    }
                    if !missing.is_empty() {
                        let missing_keys: Vec<String> = missing.into_iter().collect();
                        let extra = self
                            .materialize_keys_on_snapshot(id, snapshot, &missing_keys)
                            .await?;
                        docs.extend(extra);
                    }
                }
                return Ok((HybridSearchResult { cursor, hits }, docs));
            }
        }

        let cached_fallback = cache_key
            .as_ref()
            .and_then(|key| self.text_index_cache.get(key));
        let (result, archive) = self.load_snapshot_with_text(id, snapshot).await?;
        let cursor = result.cursor;
        let cpu = self.acquire_cpu_permit().await?;
        let ownership = crate::query::snapshot::current_shard_key_ownership();
        let (built_index, hits, docs) = tokio::task::spawn_blocking(move || {
            let _permit = cpu;
            static EMPTY: BTreeSet<String> = BTreeSet::new();
            crate::query::snapshot::with_shard_key_ownership_sync(ownership, || {
                let (built_index, index) = match cached_fallback {
                    Some(index) => (None, index),
                    None => {
                        let index = Arc::new(match archive {
                            Some(archive) => TextIndex::open(&schema, &result.records, &archive)?,
                            None => TextIndex::build(&schema, &result.records)?,
                        });
                        (Some(index.clone()), index)
                    }
                };
                let lexical = match text_fields_owned.as_ref() {
                    Some(fields) => index.search_weighted_fields_multi(
                        &query,
                        fields,
                        BRANCH_CANDIDATES,
                        filter_owned.as_ref(),
                        &EMPTY,
                    )?,
                    None => index.search_multi(&query, BRANCH_CANDIDATES, filter_owned.as_ref())?,
                };
                let vectors = query::exact_search(
                    &schema,
                    &result.records,
                    &vector,
                    BRANCH_CANDIDATES,
                    filter_owned.as_ref(),
                )?;
                let hits = text::fuse_with_strategy(&lexical, &vectors, top_k, fusion)?;
                let docs = if want_docs {
                    select_documents(&result.records, hits.iter().map(|hit| hit.key.clone()))
                } else {
                    BTreeMap::new()
                };
                Ok::<_, Error>((built_index, hits, docs))
            })
        })
        .await
        .map_err(|_| Error::Dependency("hybrid worker failed".into()))??;
        if let (Some(cache_key), Some(index)) = (cache_key, built_index) {
            self.text_index_cache
                .insert_if_epoch(cache_key, index, fill_epoch);
        }
        Ok((HybridSearchResult { cursor, hits }, docs))
    }

    pub async fn lexical_search(
        &self,
        principal: &Principal,
        id: &IndexId,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<TextSearchResult> {
        let observation = self.metrics.start(Operation::Lexical);
        let result = self
            .lexical_search_observed_inner(principal, id, text_query, top_k, filter, false)
            .await
            .map(|(res, _)| res);
        observation.finish(&result);
        result
    }

    #[cfg(test)]
    pub(crate) async fn lexical_search_documents(
        &self,
        principal: &Principal,
        id: &IndexId,
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<(TextSearchResult, BTreeMap<String, VersionedDocument>)> {
        let observation = self.metrics.start(Operation::Lexical);
        let result = self
            .lexical_search_observed_inner(principal, id, text_query, top_k, filter, true)
            .await;
        observation.finish(&result);
        result
    }

    pub async fn hybrid_search(
        &self,
        principal: &Principal,
        id: &IndexId,
        vector: &[f32],
        text_query: &str,
        top_k: usize,
        filter: Option<&Filter>,
    ) -> Result<HybridSearchResult> {
        self.hybrid_search_with_fusion(
            principal,
            id,
            crate::text::HybridSearchOptions {
                query_vector: vector,
                text_query,
                top_k,
                filter,
                fusion: crate::text::FusionStrategy::default(),
                text_fields: None,
            },
        )
        .await
    }

    pub async fn hybrid_search_with_fusion(
        &self,
        principal: &Principal,
        id: &IndexId,
        options: crate::text::HybridSearchOptions<'_>,
    ) -> Result<HybridSearchResult> {
        let observation = self.metrics.start(Operation::Hybrid);
        let result = self
            .hybrid_search_observed_inner(principal, id, options, false)
            .await
            .map(|(res, _)| res);
        observation.finish(&result);
        result
    }

    #[cfg(test)]
    pub(crate) async fn hybrid_search_documents_with_fusion(
        &self,
        principal: &Principal,
        id: &IndexId,
        options: crate::text::HybridSearchOptions<'_>,
    ) -> Result<(HybridSearchResult, BTreeMap<String, VersionedDocument>)> {
        let observation = self.metrics.start(Operation::Hybrid);
        let result = self
            .hybrid_search_observed_inner(principal, id, options, true)
            .await;
        observation.finish(&result);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        metadata::{Metadata, memory::MemoryMetadata},
        model::{Document, IndexSchema, Metric, Mutation},
        storage::{BlobStore, ObjectStoreBlob},
    };
    use bytes::Bytes;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingBlobStore {
        inner: Arc<dyn BlobStore>,
        gets: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl BlobStore for CountingBlobStore {
        async fn put(&self, key: &str, bytes: Bytes) -> Result<crate::model::ObjectRef> {
            self.inner.put(key, bytes).await
        }

        async fn get(&self, reference: &crate::model::ObjectRef) -> Result<Bytes> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            self.inner.get(reference).await
        }

        async fn delete(&self, id: &IndexId, reference: &crate::model::ObjectRef) -> Result<()> {
            self.inner.delete(id, reference).await
        }
    }

    #[tokio::test]
    async fn text_index_cache_reuses_snapshot_index_and_evicts_by_tenant() {
        let metadata = Arc::new(MemoryMetadata::new());
        let inner_blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let counting = Arc::new(CountingBlobStore {
            inner: inner_blobs,
            gets: AtomicUsize::new(0),
        });
        let engine = Engine::new(metadata, counting.clone()).with_checkpoint_cache(4 * 1024 * 1024);

        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p_a = Principal::local("tenant-a".into()).unwrap();
        let id_a = IndexId {
            tenant: "tenant-a".into(),
            index: "idx".into(),
        };
        let p_b = Principal::local("tenant-b".into()).unwrap();
        let id_b = IndexId {
            tenant: "tenant-b".into(),
            index: "idx".into(),
        };

        for (principal, id, text) in [(&p_a, &id_a, "alpha fox"), (&p_b, &id_b, "alpha wolf")] {
            engine.create_index(principal, id, &schema).await.unwrap();
            let writer = engine.claim_writer(principal, id, "writer").await.unwrap();
            engine
                .apply(
                    principal,
                    id,
                    &writer,
                    "req-1",
                    vec![Mutation::Upsert {
                        document: Document {
                            key: "doc-1".into(),
                            vector: vec![1.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: Some(text.into()),
                        },
                    }],
                )
                .await
                .unwrap();
        }

        counting.gets.store(0, Ordering::SeqCst);
        let (cold_res, cold_docs) = engine
            .lexical_search_documents(&p_a, &id_a, "fox", 5, None)
            .await
            .unwrap();
        assert_eq!(cold_res.hits.len(), 1);
        assert_eq!(
            cold_docs["doc-1"].document.text.as_deref(),
            Some("alpha fox")
        );
        assert!(counting.gets.load(Ordering::SeqCst) > 0);
        assert_eq!(engine.text_index_cache.len(), 1);

        // Warm lexical_search hits TextIndexCache with zero blob reads.
        counting.gets.store(0, Ordering::SeqCst);
        let warm_res = engine
            .lexical_search(&p_a, &id_a, "fox", 5, None)
            .await
            .unwrap();
        assert_eq!(warm_res.hits.len(), 1);
        assert_eq!(counting.gets.load(Ordering::SeqCst), 0);

        // Cache tenant-b as well, then verify tenant-a eviction leaves tenant-b intact.
        engine
            .lexical_search(&p_b, &id_b, "wolf", 5, None)
            .await
            .unwrap();
        assert_eq!(engine.text_index_cache.len(), 2);
        assert!(engine.evict_tenant_cache("tenant-a") >= 1);
        assert_eq!(engine.text_index_cache.len(), 1);

        counting.gets.store(0, Ordering::SeqCst);
        let still_cached = engine
            .lexical_search(&p_b, &id_b, "wolf", 5, None)
            .await
            .unwrap();
        assert_eq!(still_cached.hits.len(), 1);
        assert_eq!(counting.gets.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn base_text_index_cache_reused_across_wal_churn_overwrites_deletes_and_evicts() {
        struct KeyPrefixCountingStore {
            inner: Arc<dyn BlobStore>,
            checkpoint_gets: AtomicUsize,
            wal_gets: AtomicUsize,
        }

        #[async_trait::async_trait]
        impl BlobStore for KeyPrefixCountingStore {
            async fn put(&self, key: &str, bytes: Bytes) -> Result<crate::model::ObjectRef> {
                self.inner.put(key, bytes).await
            }

            async fn get(&self, reference: &crate::model::ObjectRef) -> Result<Bytes> {
                if reference.key.contains("/wal/") || reference.key.contains("/slots/") {
                    self.wal_gets.fetch_add(1, Ordering::SeqCst);
                } else {
                    self.checkpoint_gets.fetch_add(1, Ordering::SeqCst);
                }
                self.inner.get(reference).await
            }

            async fn delete(
                &self,
                id: &IndexId,
                reference: &crate::model::ObjectRef,
            ) -> Result<()> {
                self.inner.delete(id, reference).await
            }
        }

        let metadata = Arc::new(MemoryMetadata::new());
        let inner_blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let store = Arc::new(KeyPrefixCountingStore {
            inner: inner_blobs,
            checkpoint_gets: AtomicUsize::new(0),
            wal_gets: AtomicUsize::new(0),
        });
        let engine = Engine::new(metadata, store.clone()).with_checkpoint_cache(8 * 1024 * 1024);
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p = Principal::local("tenant-inc".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-inc".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();
        engine
            .apply(
                &p,
                &id,
                &writer,
                "seed",
                vec![
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-1".into(),
                            vector: vec![1.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: Some("alpha old".into()),
                        },
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-2".into(),
                            vector: vec![0.0, 1.0],
                            metadata: BTreeMap::new(),
                            text: Some("deleted_term beta".into()),
                        },
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-keep".into(),
                            vector: vec![0.5, 0.5],
                            metadata: BTreeMap::new(),
                            text: Some("alpha stable".into()),
                        },
                    },
                ],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
        engine.wait_for_prewarm_for_test(&id).await;

        // Warm base_text_index_cache cleanly.
        store.checkpoint_gets.store(0, Ordering::SeqCst);
        let (warm_base, _) = engine
            .lexical_search_documents(&p, &id, "alpha", 5, None)
            .await
            .unwrap();
        assert_eq!(warm_base.hits.len(), 2);
        assert!(store.checkpoint_gets.load(Ordering::SeqCst) > 0);
        assert_eq!(engine.base_text_index_cache.len(), 1);

        // Append WAL overwrite + delete + insert; checkpoint base must NOT be re-downloaded.
        engine
            .apply(
                &p,
                &id,
                &writer,
                "churn-1",
                vec![
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-1".into(),
                            vector: vec![1.0, 0.0],
                            metadata: BTreeMap::new(),
                            text: Some("gamma fresh".into()),
                        },
                    },
                    Mutation::Delete {
                        key: "doc-2".into(),
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-3".into(),
                            vector: vec![0.9, 0.1],
                            metadata: BTreeMap::new(),
                            text: Some("gamma novel".into()),
                        },
                    },
                ],
            )
            .await
            .unwrap();

        store.checkpoint_gets.store(0, Ordering::SeqCst);
        store.wal_gets.store(0, Ordering::SeqCst);
        let (churn_lex, churn_docs) = engine
            .lexical_search_documents(&p, &id, "gamma", 5, None)
            .await
            .unwrap();
        assert_eq!(store.checkpoint_gets.load(Ordering::SeqCst), 0);
        assert!(store.wal_gets.load(Ordering::SeqCst) > 0);
        assert_eq!(churn_lex.hits.len(), 2);
        assert_eq!(
            churn_docs["doc-1"].document.text.as_deref(),
            Some("gamma fresh")
        );
        assert_eq!(churn_docs["doc-1"].sequence, 4);
        assert_eq!(
            churn_docs["doc-3"].document.text.as_deref(),
            Some("gamma novel")
        );

        // Overwritten old text and deleted document are excluded cleanly.
        let old_hits = engine
            .lexical_search(&p, &id, "old", 5, None)
            .await
            .unwrap();
        assert!(old_hits.hits.is_empty());
        let deleted_hits = engine
            .lexical_search(&p, &id, "deleted_term", 5, None)
            .await
            .unwrap();
        assert!(deleted_hits.hits.is_empty());

        // Hybrid query across active WAL overwrite/delete maintains consistent sequence and text.
        let (hybrid_res, hybrid_docs) = engine
            .hybrid_search_documents_with_fusion(
                &p,
                &id,
                crate::text::HybridSearchOptions {
                    query_vector: &[1.0, 0.0],
                    text_query: "gamma",
                    top_k: 5,
                    filter: None,
                    fusion: crate::text::FusionStrategy::default(),
                    text_fields: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(hybrid_res.hits[0].key, "doc-1");
        assert_eq!(hybrid_res.hits[0].sequence, 4);
        assert_eq!(
            hybrid_docs["doc-1"].document.text.as_deref(),
            Some("gamma fresh")
        );

        assert!(engine.evict_tenant_cache("tenant-inc") >= 1);
        assert_eq!(engine.base_text_index_cache.len(), 0);
        assert_eq!(engine.text_index_cache.len(), 0);
    }

    #[tokio::test]
    async fn incremental_lexical_wal_churn_ranks_multi_term_wal_doc_above_shard_base_docs() {
        let metadata = Arc::new(MemoryMetadata::new());
        let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Engine::new(metadata, blobs).with_checkpoint_cache(16 * 1024 * 1024);
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p = Principal::local("tenant-churn".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-churn".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();

        // Seed 2,000 base docs where ~91 docs contain "shard 10" (reproducing #765 Failure A).
        for chunk_start in (0..2_000usize).step_by(200) {
            let mutations: Vec<_> = (chunk_start..chunk_start + 200)
                .map(|i| Mutation::Upsert {
                    document: Document {
                        key: format!("base-{i:04}"),
                        vector: vec![0.1, 0.9],
                        metadata: BTreeMap::new(),
                        text: Some(format!("corpus document {i} shard {:02}", i % 22)),
                    },
                })
                .collect();
            engine
                .apply(&p, &id, &writer, &format!("seed-{chunk_start}"), mutations)
                .await
                .unwrap();
        }
        engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
        engine.wait_for_prewarm_for_test(&id).await;

        // Warm base_text_index_cache before WAL churn.
        let warm = engine
            .lexical_search(&p, &id, "shard 10", 5, None)
            .await
            .unwrap();
        assert_eq!(warm.hits.len(), 5);
        assert_eq!(engine.base_text_index_cache.len(), 1);

        // Append 11 WAL rounds; round 10 appends only 1 doc ("walchurn_10") to verify single-doc WAL tail parity.
        for r in 0..=10usize {
            let batch_size = if r == 10 { 1 } else { 5 };
            let round_vec = vec![1.0, (r as f32 + 1.0) * 0.05];
            let mutations: Vec<_> = (0..batch_size)
                .map(|j| Mutation::Upsert {
                    document: Document {
                        key: format!("wal-r{r:02}-{j}"),
                        vector: round_vec.clone(),
                        metadata: BTreeMap::new(),
                        text: Some(format!("fresh payload walchurn_{r:02} item {j}")),
                    },
                })
                .collect();
            engine
                .apply(&p, &id, &writer, &format!("wal-round-{r}"), mutations)
                .await
                .unwrap();
            let q = format!("walchurn_{r:02}");
            let (lex, lex_docs) = engine
                .lexical_search_documents(&p, &id, &q, 5, None)
                .await
                .unwrap();
            assert_eq!(
                lex.hits[0].key,
                format!("wal-r{r:02}-0"),
                "round {r} lexical read failed to rank WAL doc #1: {:?}",
                lex.hits
            );
            assert!(lex_docs.contains_key(&format!("wal-r{r:02}-0")));

            let (hyb, hyb_docs) = engine
                .hybrid_search_documents_with_fusion(
                    &p,
                    &id,
                    crate::text::HybridSearchOptions {
                        query_vector: &round_vec,
                        text_query: &q,
                        top_k: 5,
                        filter: None,
                        fusion: crate::text::FusionStrategy::default(),
                        text_fields: None,
                    },
                )
                .await
                .unwrap();
            assert_eq!(hyb.hits[0].key, format!("wal-r{r:02}-0"));
            assert!(hyb_docs.contains_key(&format!("wal-r{r:02}-0")));
        }
    }

    #[tokio::test]
    async fn lexical_cache_dir_opens_base_pack_disk_backed_and_searches() {
        let tmp = tempfile::TempDir::new().unwrap();
        let metadata = Arc::new(MemoryMetadata::new());
        let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache(16 * 1024 * 1024)
            .with_lexical_cache_dir(tmp.path());
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p = Principal::local("tenant-disk".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-disk".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();
        engine
            .apply(
                &p,
                &id,
                &writer,
                "seed-disk",
                vec![
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-1".into(),
                            vector: vec![1.0, 0.0],
                            metadata: BTreeMap::from([(
                                "title".into(),
                                serde_json::Value::String("rust mmap".into()),
                            )]),
                            text: Some("disk backed tantivy pack".into()),
                        },
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-2".into(),
                            vector: vec![0.0, 1.0],
                            metadata: BTreeMap::from([(
                                "title".into(),
                                serde_json::Value::String("other".into()),
                            )]),
                            text: Some("secondary document".into()),
                        },
                    },
                ],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
        engine.wait_for_prewarm_for_test(&id).await;

        let snap = crate::metadata::Metadata::snapshot(metadata.as_ref(), &id)
            .await
            .unwrap();
        let manifest = snap.manifest.unwrap();
        let base_key = BaseTextIndexCacheKey {
            index: id.clone(),
            schema: schema.clone(),
            manifest,
        };
        // Read clears cache-miss and opens via DiskDirectory into base_text_index_cache.
        engine.evict_tenant_cache("tenant-disk");
        let res = engine
            .lexical_search(&p, &id, "tantivy", 5, None)
            .await
            .unwrap();
        assert_eq!(res.hits[0].key, "doc-1");
        let cached = engine.base_text_index_cache.get(&base_key).unwrap();
        assert!(cached.is_disk_backed());
        assert!(cached.has_persistent_field_postings());

        // Weighted field query exercises BaseFieldPostings end-to-end on disk-backed pack.
        let fields = BTreeMap::from([("title".into(), 2.0), ("text".into(), 1.0)]);
        let hyb = engine
            .hybrid_search_documents_with_fusion(
                &p,
                &id,
                crate::text::HybridSearchOptions {
                    query_vector: &[1.0, 0.0],
                    text_query: "mmap",
                    top_k: 5,
                    filter: None,
                    fusion: crate::text::FusionStrategy::default(),
                    text_fields: Some(&fields),
                },
            )
            .await
            .unwrap();
        assert_eq!(hyb.0.hits[0].key, "doc-1");
        // Disabling protected RAM cache disables disk-backed lexical staging -> falls back to RamDirectory.
        engine.wait_for_prewarm_for_test(&id).await;
        engine.evict_tenant_cache("tenant-disk");
        assert!(!tmp.path().read_dir().unwrap().any(|e| {
            e.ok().is_some_and(|e| {
                !e.file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(".purging-"))
                    && e.path().is_dir()
                    && e.path()
                        .read_dir()
                        .map(|mut d| d.next().is_some())
                        .unwrap_or(false)
            })
        }));
        let purge_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while tmp.path().read_dir().unwrap().any(|e| {
            e.ok().is_some_and(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(".purging-"))
            })
        }) {
            assert!(
                tokio::time::Instant::now() < purge_deadline,
                "timed out waiting for off-thread `.purging-*` removal"
            );
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        let no_ram_engine = Engine::new(metadata, blobs)
            .with_vector_only_checkpoints(true)
            .with_checkpoint_cache(0)
            .with_lexical_cache_dir(tmp.path());
        assert!(no_ram_engine.active_lexical_cache_dir().is_none());
        let res_no_ram = no_ram_engine
            .lexical_search(&p, &id, "tantivy", 5, None)
            .await
            .unwrap();
        assert_eq!(res_no_ram.hits[0].key, "doc-1");
        assert_eq!(no_ram_engine.base_text_index_cache.len(), 0);
        assert_eq!(tmp.path().read_dir().unwrap().count(), 0);
    }

    #[tokio::test]
    async fn format16_multi_pack_lexical_and_hybrid_support_wal_overlay_and_tombstones() {
        let tmp = tempfile::TempDir::new().unwrap();
        let metadata = Arc::new(MemoryMetadata::new());
        let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_vector_only_checkpoints(true)
            .with_tree_manifest(true)
            .with_centroid_blocks(true)
            .with_centroid_probes(4)
            .with_checkpoint_cache(32 * 1024 * 1024)
            .with_lexical_cache_dir(tmp.path());
        let schema = IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        let p = Principal::local("tenant-f16".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-f16".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();

        // ~16.6 MiB across 280 docs (> LEXICAL_SHARD_TARGET_BYTES = 16 MiB) forces Format 16 to
        // emit >= 2 lexical_packs shards.
        let filler = "background ".repeat(5_500);
        for batch in 0..28 {
            let mut mutations = Vec::with_capacity(10);
            for offset in 0..10 {
                let idx = batch * 10 + offset;
                let key = format!("doc-{idx:03}");
                let (tier, text, vector) = match idx {
                    5 => ("pro", format!("earlyshardneedle {filler}"), vec![1.0, 0.0]),
                    275 => ("pro", format!("lateshardneedle {filler}"), vec![0.9, 0.1]),
                    276 => ("pro", format!("stalelexical {filler}"), vec![0.95, 0.05]),
                    _ => ("free", filler.clone(), vec![0.0, 1.0]),
                };
                mutations.push(Mutation::Upsert {
                    document: Document {
                        key,
                        vector,
                        metadata: BTreeMap::from([
                            ("tier".into(), serde_json::Value::String(tier.into())),
                            ("title".into(), serde_json::Value::String(tier.into())),
                        ]),
                        text: Some(text),
                    },
                });
            }
            engine
                .apply(&p, &id, &writer, &format!("seed-{batch:02}"), mutations)
                .await
                .unwrap();
            if batch == 13 {
                engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
                engine
                    .compact(&p, &id, &uuid::Uuid::new_v4().to_string())
                    .await
                    .unwrap();
            }
        }
        engine.checkpoint(&p, &id, &writer, 1).await.unwrap();
        engine.wait_for_prewarm_for_test(&id).await;

        let snap = crate::metadata::Metadata::snapshot(metadata.as_ref(), &id)
            .await
            .unwrap();
        let manifest = snap.manifest.clone().unwrap();
        let refs = crate::checkpoint::checkpoint_references(
            blobs.as_ref(),
            &id,
            &schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap();
        assert!(refs.iter().any(|r| r.key.contains("/record-dir/")));
        assert!(
            refs.iter()
                .any(|r| r.key.contains("/lexical/packs/0/members"))
        );
        assert!(
            refs.iter()
                .any(|r| r.key.contains("/lexical/packs/1/members"))
        );
        let loaded_packs = crate::checkpoint::load_lexical_checkpoint_packs(
            blobs.as_ref(),
            &id,
            &schema,
            manifest.indexed_through,
            &manifest.object,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(
            loaded_packs.len() >= 2,
            "expected multi-pack Format 16 lexical shards, got {}",
            loaded_packs.len()
        );

        let base_key = BaseTextIndexCacheKey {
            index: id.clone(),
            schema: schema.clone(),
            manifest: manifest.clone(),
        };
        engine.evict_tenant_cache("tenant-f16");
        let early = engine
            .lexical_search(&p, &id, "earlyshardneedle", 5, None)
            .await
            .unwrap();
        assert_eq!(early.hits[0].key, "doc-005");
        let cached = engine.base_text_index_cache.get(&base_key).unwrap();
        assert!(cached.shard_count() >= 2);
        assert!(cached.is_disk_backed());
        assert_eq!(
            engine.base_text_index_cache.len(),
            2,
            "no-delta Format 16 manifest caches both p_key and base_key aliases"
        );
        assert_eq!(
            engine.base_text_index_cache.used_bytes(),
            cached.estimated_bytes(),
            "aliased p_key and base_key sharing one Arc<TextIndex> must be charged once"
        );

        // WAL overlay: delete doc-276 (tombstone) and supersede doc-005, plus add doc-wal.
        engine
            .apply(
                &p,
                &id,
                &writer,
                "wal-overlay",
                vec![
                    Mutation::Delete {
                        key: "doc-276".into(),
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-005".into(),
                            vector: vec![1.0, 0.0],
                            metadata: BTreeMap::from([
                                ("tier".into(), serde_json::Value::String("pro".into())),
                                (
                                    "title".into(),
                                    serde_json::Value::String("supersededneedle".into()),
                                ),
                            ]),
                            text: Some("supersededneedle updated body".into()),
                        },
                    },
                    Mutation::Upsert {
                        document: Document {
                            key: "doc-wal".into(),
                            vector: vec![0.99, 0.01],
                            metadata: BTreeMap::from([
                                ("tier".into(), serde_json::Value::String("pro".into())),
                                (
                                    "title".into(),
                                    serde_json::Value::String("lateshardneedle".into()),
                                ),
                            ]),
                            text: Some("lateshardneedle wal overlay".into()),
                        },
                    },
                ],
            )
            .await
            .unwrap();

        // Tombstoned base key must not surface; old text on superseded doc-005 must not match.
        let deleted = engine
            .lexical_search(&p, &id, "stalelexical", 5, None)
            .await
            .unwrap();
        assert!(deleted.hits.is_empty());
        let old_text = engine
            .lexical_search(&p, &id, "earlyshardneedle", 5, None)
            .await
            .unwrap();
        assert!(old_text.hits.is_empty());

        let fields = BTreeMap::from([("title".into(), 3.0), ("text".into(), 1.0)]);
        for fusion in [
            crate::text::FusionStrategy::Rrf { k: 60 },
            crate::text::FusionStrategy::Linear { alpha: 0.4 },
        ] {
            let (hyb, docs) = engine
                .hybrid_search_documents_with_fusion(
                    &p,
                    &id,
                    crate::text::HybridSearchOptions {
                        query_vector: &[0.95, 0.05],
                        text_query: "lateshardneedle",
                        top_k: 5,
                        filter: Some(&crate::query::Filter::Eq {
                            field: "tier".into(),
                            value: serde_json::Value::String("pro".into()),
                        }),
                        fusion,
                        text_fields: Some(&fields),
                    },
                )
                .await
                .unwrap();
            let hit_keys: BTreeSet<&str> = hyb.hits.iter().map(|h| h.key.as_str()).collect();
            assert!(hit_keys.contains("doc-275"));
            assert!(hit_keys.contains("doc-wal"));
            assert!(!hit_keys.contains("doc-276"));
            assert!(docs.contains_key("doc-275"));
            assert!(docs.contains_key("doc-wal"));
        }
    }

    #[tokio::test]
    async fn lexical_and_hybrid_delta_segments_overlay_with_wal_precedence_and_pack_cache_reuse() {
        let metadata = Arc::new(MemoryMetadata::new());
        let blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 16 * 1024,
            l0_clusters: 4,
            l1_per_l0: 4,
            samples_per_centroid: 8,
            max_distance_coordinates: 1_000_000,
            seed: 19,
            colocated_max_bytes: None,
        };
        let make_engine = |cache_bytes: usize| {
            Engine::new(metadata.clone(), blobs.clone())
                .with_vector_only_checkpoints(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_hierarchical_l0_probes(2)
                .unwrap()
                .with_exrabitq4_compact_candidates(Some(64), true)
                .with_centroid_probes(8)
                .with_max_l1_delta_segments(2)
                .unwrap()
                .with_text_delta_segments(true)
                .with_checkpoint_cache(cache_bytes)
        };
        let engine = make_engine(32 * 1024 * 1024);
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let p = Principal::local("tenant-lex-delta".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-lex-delta".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();

        let doc = |key: &str, v: Vec<f32>, text: &str| Mutation::Upsert {
            document: Document {
                key: key.into(),
                vector: v,
                metadata: BTreeMap::from([("kind".into(), serde_json::json!("lex"))]),
                text: Some(text.into()),
            },
        };

        // Base checkpoint (gen 0): seed 24 docs including base_keep, delta_ow, delta_del, wal_ow_delta, wal_del_delta.
        let mut seed = vec![
            doc(
                "base_keep",
                vec![1.0, 0.0, 0.0, 0.0],
                "basekeepalpha commonword",
            ),
            doc(
                "delta_ow",
                vec![0.99, 0.05, 0.0, 0.0],
                "deltaowold commonword",
            ),
            doc(
                "delta_del",
                vec![0.98, 0.06, 0.0, 0.0],
                "deltadelgone commonword",
            ),
            doc(
                "wal_ow_delta",
                vec![0.97, 0.07, 0.0, 0.0],
                "walowoldbase commonword",
            ),
            doc(
                "wal_del_delta",
                vec![0.96, 0.08, 0.0, 0.0],
                "waldeloldbase commonword",
            ),
        ];
        for i in 0..19usize {
            let axis = i % 4;
            let mut v = vec![0.05; 4];
            v[axis] = 1.0;
            seed.push(doc(
                &format!("bg-{i:02}"),
                v,
                &format!("background item {i} commonword"),
            ));
        }
        engine
            .apply(&p, &id, &writer, "seed-0", seed)
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
        let base_manifest = metadata.snapshot(&id).await.unwrap().manifest.unwrap();
        let base_desc = crate::checkpoint::load_lexical_checkpoint_descriptor(
            blobs.as_ref(),
            &id,
            &schema,
            base_manifest.indexed_through,
            &base_manifest.object,
        )
        .await
        .unwrap();
        assert!(!base_desc.has_deltas());
        let base_pack_id = base_desc.pack_identity.clone().expect("base pack identity");

        // Delta checkpoint 1 (gen 1): overwrite delta_ow, delete delta_del, add delta_only + wal_ow_delta + wal_del_delta updates.
        engine
            .apply(
                &p,
                &id,
                &writer,
                "delta-1",
                vec![
                    doc(
                        "delta_ow",
                        vec![0.99, 0.05, 0.0, 0.0],
                        "deltaownew commonword",
                    ),
                    Mutation::Delete {
                        key: "delta_del".into(),
                    },
                    doc(
                        "delta_only",
                        vec![0.95, 0.09, 0.0, 0.0],
                        "deltaonlyterm commonword",
                    ),
                    doc(
                        "wal_ow_delta",
                        vec![0.97, 0.07, 0.0, 0.0],
                        "walowolddelta commonword",
                    ),
                    doc(
                        "wal_del_delta",
                        vec![0.96, 0.08, 0.0, 0.0],
                        "waldelolddelta commonword",
                    ),
                ],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 1).await.unwrap();
        let delta_manifest_1 = metadata.snapshot(&id).await.unwrap().manifest.unwrap();
        let delta_desc_1 = crate::checkpoint::load_lexical_checkpoint_descriptor(
            blobs.as_ref(),
            &id,
            &schema,
            delta_manifest_1.indexed_through,
            &delta_manifest_1.object,
        )
        .await
        .unwrap();
        assert!(
            delta_desc_1.has_deltas(),
            "gen 1 must be a text delta checkpoint"
        );
        assert_eq!(delta_desc_1.pack_identity.as_ref(), Some(&base_pack_id));

        // Verify delta-1 queries cache under pack_key ONLY (never raw base_index under delta_manifest_1).
        let d1_res = engine
            .lexical_search(&p, &id, "deltaownew", 5, None)
            .await
            .unwrap();
        assert_eq!(d1_res.hits.len(), 1);
        assert_eq!(d1_res.hits[0].key, "delta_ow");
        let p_key = pack_cache_key(&id, &schema, &delta_manifest_1, base_pack_id.clone());
        let d1_base_key = BaseTextIndexCacheKey {
            index: id.clone(),
            schema: schema.clone(),
            manifest: delta_manifest_1.clone(),
        };
        assert!(engine.base_text_index_cache.get(&p_key).is_some());
        assert!(
            engine.base_text_index_cache.get(&d1_base_key).is_none(),
            "delta manifest base_key must never cache raw un-overlaid lexical_packs"
        );
        // Delta checkpoint without WAL tail must NOT poison text_index_cache with raw base_index.
        let d1_snap = metadata.snapshot(&id).await.unwrap();
        let d1_tx_key = TextIndexCacheKey::for_snapshot(&id, &d1_snap);
        assert!(
            engine.text_index_cache.get(&d1_tx_key).is_none(),
            "delta manifest must not cache raw base_index in text_index_cache"
        );

        // Delta checkpoint 2 (gen 2): second consecutive delta reuses same pack_key entry.
        engine
            .apply(
                &p,
                &id,
                &writer,
                "delta-2",
                vec![doc(
                    "delta_two",
                    vec![0.94, 0.1, 0.0, 0.0],
                    "deltatwoterm commonword",
                )],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 2).await.unwrap();
        let delta_manifest_2 = metadata.snapshot(&id).await.unwrap().manifest.unwrap();
        let delta_desc_2 = crate::checkpoint::load_lexical_checkpoint_descriptor(
            blobs.as_ref(),
            &id,
            &schema,
            delta_manifest_2.indexed_through,
            &delta_manifest_2.object,
        )
        .await
        .unwrap();
        assert!(delta_desc_2.has_deltas());
        assert_eq!(delta_desc_2.pack_identity.as_ref(), Some(&base_pack_id));

        // WAL tail on top of delta checkpoint 2 covering all 6 (Base, Delta, WAL) transitions.
        engine
            .apply(
                &p,
                &id,
                &writer,
                "wal-over-delta",
                vec![
                    doc(
                        "wal_ow_delta",
                        vec![0.97, 0.07, 0.0, 0.0],
                        "walowfinal commonword",
                    ),
                    Mutation::Delete {
                        key: "wal_del_delta".into(),
                    },
                    doc(
                        "wal_new",
                        vec![0.93, 0.11, 0.0, 0.0],
                        "walnewterm commonword",
                    ),
                ],
            )
            .await
            .unwrap();

        let cold_engine = make_engine(0);
        for (mode_label, eng) in [("warm", &engine), ("cold", &cold_engine)] {
            for term in [
                "deltaowold",
                "deltadelgone",
                "walowoldbase",
                "walowolddelta",
                "waldeloldbase",
                "waldelolddelta",
            ] {
                let res = eng.lexical_search(&p, &id, term, 5, None).await.unwrap();
                assert!(
                    res.hits.is_empty(),
                    "{mode_label}: stale/deleted term {term} leaked: {:?}",
                    res.hits
                );
            }
            for (term, expected_key) in [
                ("basekeepalpha", "base_keep"),
                ("deltaownew", "delta_ow"),
                ("deltaonlyterm", "delta_only"),
                ("deltatwoterm", "delta_two"),
                ("walowfinal", "wal_ow_delta"),
                ("walnewterm", "wal_new"),
            ] {
                let res = eng.lexical_search(&p, &id, term, 5, None).await.unwrap();
                assert_eq!(
                    res.hits.first().map(|h| h.key.as_str()),
                    Some(expected_key),
                    "{mode_label}: term {term} mismatch: {:?}",
                    res.hits
                );
            }
            // Hybrid search + want_docs parity.
            let (hyb, hyb_docs) = eng
                .hybrid_search_documents_with_fusion(
                    &p,
                    &id,
                    crate::text::HybridSearchOptions {
                        query_vector: &[0.97, 0.07, 0.0, 0.0],
                        text_query: "walowfinal",
                        top_k: 5,
                        filter: None,
                        fusion: crate::text::FusionStrategy::Rrf { k: 60 },
                        text_fields: None,
                    },
                )
                .await
                .unwrap();
            assert!(hyb.hits.iter().any(|h| h.key == "wal_ow_delta"));
            assert_eq!(
                hyb_docs["wal_ow_delta"].document.text.as_deref(),
                Some("walowfinal commonword")
            );
            let hyb_del = eng
                .hybrid_search_documents_with_fusion(
                    &p,
                    &id,
                    crate::text::HybridSearchOptions {
                        query_vector: &[0.98, 0.06, 0.0, 0.0],
                        text_query: "deltadelgone",
                        top_k: 5,
                        filter: None,
                        fusion: crate::text::FusionStrategy::Rrf { k: 60 },
                        text_fields: None,
                    },
                )
                .await
                .unwrap();
            assert!(hyb_del.0.hits.iter().all(|h| h.key != "delta_del"));
            assert!(hyb_del.0.hits.iter().all(|h| h.key != "wal_del_delta"));
        }

        // Exact doc_count parity: 24 base + delta_only + delta_two + wal_new - delta_del - wal_del_delta = 25.
        let warm_stats = engine
            .lexical_search(&p, &id, "commonword", 10, None)
            .await
            .unwrap()
            .lexical_stats;
        let cold_stats = cold_engine
            .lexical_search(&p, &id, "commonword", 10, None)
            .await
            .unwrap()
            .lexical_stats;
        assert_eq!(warm_stats.doc_count, 25, "warm stats={warm_stats:?}");
        assert_eq!(cold_stats.doc_count, 25, "cold stats={cold_stats:?}");

        // Consolidation checkpoint (gen 3, hits max_l1_delta_segments=2 -> DeltaLimitReached).
        engine
            .apply(
                &p,
                &id,
                &writer,
                "consolidate-3",
                vec![doc(
                    "cons_doc",
                    vec![0.92, 0.12, 0.0, 0.0],
                    "consolidatedterm commonword",
                )],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 3).await.unwrap();
        let cons_manifest = metadata.snapshot(&id).await.unwrap().manifest.unwrap();
        let cons_desc = crate::checkpoint::load_lexical_checkpoint_descriptor(
            blobs.as_ref(),
            &id,
            &schema,
            cons_manifest.indexed_through,
            &cons_manifest.object,
        )
        .await
        .unwrap();
        assert!(!cons_desc.has_deltas(), "gen 3 must consolidate deltas");
        let cons_res = engine
            .lexical_search(&p, &id, "commonword", 10, None)
            .await
            .unwrap();
        assert_eq!(cons_res.lexical_stats.doc_count, 26);
        assert!(
            engine
                .lexical_search(&p, &id, "consolidatedterm", 5, None)
                .await
                .unwrap()
                .hits
                .iter()
                .any(|h| h.key == "cons_doc")
        );
        assert!(
            engine
                .lexical_search(&p, &id, "deltaownew", 5, None)
                .await
                .unwrap()
                .hits
                .iter()
                .any(|h| h.key == "delta_ow")
        );
        assert!(
            engine
                .lexical_search(&p, &id, "deltadelgone", 5, None)
                .await
                .unwrap()
                .hits
                .is_empty()
        );
        assert!(
            engine
                .lexical_search(&p, &id, "waldelolddelta", 5, None)
                .await
                .unwrap()
                .hits
                .is_empty()
        );
    }

    #[tokio::test]
    async fn delta_overlay_budget_stays_reserved_until_tail_overlay_drops_and_under_stalled_vector()
    {
        use std::sync::atomic::AtomicBool;
        use tokio::sync::Notify;

        struct GateStore {
            inner: Arc<dyn BlobStore>,
            arm: AtomicBool,
            vector_entered: Arc<Notify>,
            vector_release: Arc<Notify>,
        }

        #[async_trait::async_trait]
        impl BlobStore for GateStore {
            async fn put(&self, key: &str, body: Bytes) -> Result<crate::model::ObjectRef> {
                self.inner.put(key, body).await
            }

            async fn get(&self, reference: &crate::model::ObjectRef) -> Result<Bytes> {
                if (reference.key.contains("/l1-postings/")
                    || reference.key.contains("/l1-centers/")
                    || reference.key.contains("/l0-centers"))
                    && self.arm.swap(false, Ordering::SeqCst)
                {
                    self.vector_entered.notify_one();
                    self.vector_release.notified().await;
                }
                self.inner.get(reference).await
            }

            async fn delete(
                &self,
                id: &IndexId,
                reference: &crate::model::ObjectRef,
            ) -> Result<()> {
                self.inner.delete(id, reference).await
            }
        }

        let vector_entered = Arc::new(Notify::new());
        let vector_release = Arc::new(Notify::new());
        let metadata = Arc::new(MemoryMetadata::new());
        let inner_blobs: Arc<dyn BlobStore> = Arc::new(ObjectStoreBlob::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let blobs = Arc::new(GateStore {
            inner: inner_blobs,
            arm: AtomicBool::new(false),
            vector_entered: vector_entered.clone(),
            vector_release: vector_release.clone(),
        });
        let hier_opts = s3v_index::HierarchicalTrainingOptions {
            target_posting_bytes: 16 * 1024,
            l0_clusters: 4,
            l1_per_l0: 4,
            samples_per_centroid: 8,
            max_distance_coordinates: 1_000_000,
            seed: 23,
            colocated_max_bytes: None,
        };
        let engine = Arc::new(
            Engine::new(metadata.clone(), blobs.clone())
                .with_vector_only_checkpoints(true)
                .with_hierarchical_ivf(hier_opts)
                .unwrap()
                .with_hierarchical_l0_probes(2)
                .unwrap()
                .with_exrabitq4_compact_candidates(Some(64), true)
                .with_centroid_probes(8)
                .with_max_l1_delta_segments(2)
                .unwrap()
                .with_text_delta_segments(true)
                .with_checkpoint_cache(32 * 1024 * 1024),
        );
        let schema = IndexSchema {
            version: 1,
            dimension: 4,
            metric: Metric::Cosine,
        };
        let p = Principal::local("tenant-m3-life".into()).unwrap();
        let id = IndexId {
            tenant: "tenant-m3-life".into(),
            index: "idx".into(),
        };
        engine.create_index(&p, &id, &schema).await.unwrap();
        let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();
        let make_doc = |key: &str, v: Vec<f32>, text: &str| Mutation::Upsert {
            document: Document {
                key: key.into(),
                vector: v,
                metadata: BTreeMap::new(),
                text: Some(text.into()),
            },
        };
        let mut seed = Vec::new();
        for i in 0..24 {
            seed.push(make_doc(
                &format!("base-{i}"),
                vec![(i % 4 + 1) as f32, ((i / 4) % 4) as f32, 0.1, 0.0],
                "sharedterm base",
            ));
        }
        engine.apply(&p, &id, &writer, "seed", seed).await.unwrap();
        engine.checkpoint(&p, &id, &writer, 0).await.unwrap();

        engine
            .apply(
                &p,
                &id,
                &writer,
                "delta-1",
                vec![make_doc(
                    "delta-doc",
                    vec![1.0, 0.0, 0.1, 0.0],
                    "sharedterm stalleddelta",
                )],
            )
            .await
            .unwrap();
        engine.checkpoint(&p, &id, &writer, 1).await.unwrap();

        // Warm lexical base pack without touching vector postings.
        let warm = engine
            .lexical_search(&p, &id, "stalleddelta", 5, None)
            .await
            .unwrap();
        assert_eq!(warm.hits[0].key, "delta-doc");
        assert_eq!(engine.decoded_wal_batch_budget().reserved_bytes(), 0);

        // Direct lifecycle check: after lexical scoring finishes, reservation stays charged
        // until the returned tail_docs Arc drops.
        let snap = metadata.snapshot(&id).await.unwrap();
        let manifest = snap.manifest.clone().unwrap();
        let (_epoch_pin, fill_epoch) = engine.text_index_cache.pin_index_epoch(&id);
        let (_hits, _stats, _base, tail_docs) = engine
            .run_cached_or_incremental_lexical(
                &id,
                &snap,
                &manifest,
                None,
                None,
                fill_epoch,
                "stalleddelta".into(),
                5,
                None,
                None,
            )
            .await
            .unwrap();
        let held_bytes = engine.decoded_wal_batch_budget().reserved_bytes();
        assert!(
            tail_docs.is_some() && held_bytes > 0,
            "delta overlay budget must remain reserved after scoring while tail_docs is alive"
        );
        drop(tail_docs);
        assert_eq!(engine.decoded_wal_batch_budget().reserved_bytes(), 0);

        // Hybrid stalled-vector check: stall vector posting GET after lexical completes.
        blobs.arm.store(true, Ordering::SeqCst);
        let eng_task = engine.clone();
        let p_task = p.clone();
        let id_task = id.clone();
        let hybrid = tokio::spawn(async move {
            eng_task
                .hybrid_search_documents_with_fusion(
                    &p_task,
                    &id_task,
                    crate::text::HybridSearchOptions {
                        query_vector: &[1.0, 0.0, 0.1, 0.0],
                        text_query: "stalleddelta",
                        top_k: 5,
                        filter: None,
                        fusion: crate::text::FusionStrategy::Rrf { k: 60 },
                        text_fields: None,
                    },
                )
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), vector_entered.notified())
            .await
            .expect("vector branch must hit gate");
        // Wait up to 5s for the lexical branch to complete and hold its delta reservation.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while engine.decoded_wal_batch_budget().reserved_bytes() == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for lexical delta reservation during stalled vector branch"
            );
            tokio::task::yield_now().await;
        }
        assert!(engine.decoded_wal_batch_budget().reserved_bytes() > 0);
        vector_release.notify_one();
        let (res, docs) = hybrid.await.unwrap().unwrap();
        assert!(res.hits.iter().any(|h| h.key == "delta-doc"));
        assert!(docs.contains_key("delta-doc"));
        assert_eq!(engine.decoded_wal_batch_budget().reserved_bytes(), 0);
    }
}
