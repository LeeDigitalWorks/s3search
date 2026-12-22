use super::{
    BlobStore, ENVELOPE_HEADER_BYTES, Error, IoOwner, MAX_OBJECT_BYTES, ORPHAN_GRACE_MS,
    ObjectStoreBlob, OrphanKind, PlaintextRangeTarget, PreparedBlob, Result, UploadedObject,
    VerifiedOrphanProof,
    admission_trace::Tracked,
    budget::{PendingLane, PendingPermit, current_pending_lane, try_lane_pending},
    checked_path, checksum, ciphertext_cache, current_io_owner, current_snapshot_pending_wait,
    decode_envelope, deletion_path, dependency, encode_envelope, encryption_context,
    hedge::{HedgeOutcome, SLOWDOWN_COOLDOWN, is_slowdown_error},
    physical_io, validate_orphan_key, with_active_io_context,
};
use crate::provider_timing::{ProviderCall, ProviderTimer, immutable_write_lock};
use async_trait::async_trait;
use bytes::Bytes;
use ciphertext_cache::{LocalDiskFailure, OpenRangeReadOutcome, VerifiedCacheRead};
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, path::Path,
};
use s3v_proto::{IndexId, MAX_BATCH_BYTES, ObjectRef, RequestDecision};
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

#[derive(Debug)]
struct CountingReadStore {
    inner: Arc<dyn ObjectStore>,
    bytes_read: Arc<AtomicU64>,
}

impl CountingReadStore {
    fn new(inner: Arc<dyn ObjectStore>) -> Self {
        Self {
            inner,
            bytes_read: Arc::new(AtomicU64::new(0)),
        }
    }

    fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl std::fmt::Display for CountingReadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingReadStore({})", self.inner)
    }
}

struct TrackedByteStream {
    inner: BoxStream<'static, object_store::Result<Bytes>>,
    bytes_read: Arc<AtomicU64>,
    io_guard: physical_io::BackendGetGuard,
}

impl futures::Stream for TrackedByteStream {
    type Item = object_store::Result<Bytes>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        match self.inner.poll_next_unpin(cx) {
            std::task::Poll::Ready(Some(Ok(bytes))) => {
                let len = bytes.len() as u64;
                self.bytes_read.fetch_add(len, Ordering::Relaxed);
                self.io_guard.add_bytes(len);
                std::task::Poll::Ready(Some(Ok(bytes)))
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                self.io_guard.finish(false);
                std::task::Poll::Ready(Some(Err(err)))
            }
            std::task::Poll::Ready(None) => {
                self.io_guard.finish(true);
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

#[async_trait]
impl ObjectStore for CountingReadStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let is_head = options.head;
        let mut io_guard = if is_head {
            physical_io::BackendGetGuard::inactive()
        } else {
            physical_io::begin_get(location.as_ref())
        };
        let mut res = match self.inner.get_opts(location, options).await {
            Ok(res) => res,
            Err(err) => {
                io_guard.finish(false);
                return Err(err);
            }
        };
        if !is_head {
            match res.payload {
                GetResultPayload::Stream(body) => {
                    res.payload = GetResultPayload::Stream(
                        TrackedByteStream {
                            inner: body,
                            bytes_read: Arc::clone(&self.bytes_read),
                            io_guard,
                        }
                        .boxed(),
                    );
                }
                GetResultPayload::File(_, _) => {
                    let len = res.range.end.saturating_sub(res.range.start);
                    self.bytes_read.fetch_add(len, Ordering::Relaxed);
                    io_guard.add_bytes(len);
                    io_guard.finish(true);
                }
            }
        }
        Ok(res)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        if physical_io::is_physical_io_observer_active() {
            return object_store::coalesce_ranges(
                ranges,
                |range| self.get_range(location, range),
                object_store::OBJECT_STORE_COALESCE_DEFAULT,
            )
            .await;
        }
        let chunks = self.inner.get_ranges(location, ranges).await?;
        let total: u64 = chunks.iter().map(|chunk| chunk.len() as u64).sum();
        self.bytes_read.fetch_add(total, Ordering::Relaxed);
        Ok(chunks)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

/// One bounded page of objects under a prefix, with lookahead indicator.
#[derive(Clone, Debug)]
pub struct PrefixListingPage {
    pub entries: Vec<ObjectMeta>,
    pub has_more: bool,
}

async fn read_verified_disk_with_busy_wait(
    disk: &Arc<ciphertext_cache::CiphertextCache>,
    reference: &ObjectRef,
    busy_deadline: tokio::time::Instant,
) -> VerifiedCacheRead {
    let outcome = disk.get_verified(reference).await;
    if matches!(outcome, VerifiedCacheRead::Busy)
        && disk.contains_digest(reference)
        && let Some(permit) = disk.acquire_busy_slot(busy_deadline).await
    {
        return disk.get_verified_with_permit(reference, permit).await;
    }
    outcome
}

impl ObjectStoreBlob {
    /// Read exact original encrypted bytes without minting mutation or copy
    /// authority. Envelope framing and original index/path are checked; callers
    /// must still authenticate/decrypt with their original key context.
    pub async fn read_encrypted_ciphertext(
        &self,
        id: &IndexId,
        reference: &ObjectRef,
    ) -> Result<Bytes> {
        self.read_optional_encrypted_ciphertext(id, reference)
            .await?
            .ok_or_else(|| Error::Corrupt("committed object is missing".into()))
    }

    /// List up to `max_entries` objects under `prefix`, optionally strictly after `after`.
    /// Peeks one extra entry to set `has_more`; any stream error fails closed.
    pub async fn list_prefix_page(
        &self,
        prefix: &Path,
        after: Option<&Path>,
        max_entries: usize,
    ) -> Result<PrefixListingPage> {
        let mut stream = match after {
            Some(offset) => self.backend.list_with_offset(Some(prefix), offset),
            None => self.backend.list(Some(prefix)),
        };
        let mut entries = Vec::with_capacity(max_entries.min(1024));
        let mut has_more = false;
        while let Some(meta) = stream.try_next().await.map_err(dependency)? {
            if entries.len() >= max_entries {
                has_more = true;
                break;
            }
            entries.push(meta);
        }
        Ok(PrefixListingPage { entries, has_more })
    }

    /// List up to `max_entries` objects under `prefix`. Returns `Ok(None)` if the
    /// listing would exceed `max_entries` (truncated), never a partial candidate list.
    pub async fn list_prefix_complete(
        &self,
        prefix: &Path,
        max_entries: usize,
    ) -> Result<Option<Vec<ObjectMeta>>> {
        let mut stream = self.backend.list(Some(prefix));
        let mut items = Vec::new();
        while let Some(meta) = stream.try_next().await.map_err(dependency)? {
            items.push(meta);
            if items.len() > max_entries {
                return Ok(None);
            }
        }
        Ok(Some(items))
    }

    fn conditional_state(&self, namespace: &str) -> Result<crate::conditional::ConditionalState> {
        let mut conditional = crate::conditional::ConditionalState::new(
            self.conditional_backend.clone(),
            namespace,
            self.codec
                .clone()
                .map(crate::SharedObjectCipher)
                .map(Arc::new),
        )?;
        if self.spaces_etags {
            conditional = conditional.with_spaces_etags(true);
        }
        Ok(conditional)
    }

    /// Decrypt/decode one coordination request or member-locator payload for orphan inspection.
    pub async fn read_coordination_bytes(
        &self,
        id: &IndexId,
        namespace: &str,
        key: &str,
    ) -> Result<Option<Bytes>> {
        if !s3v_format::layout::valid_coordination_context(id, key) {
            return Err(Error::Invalid(
                "coordination read key outside index scope".into(),
            ));
        }
        let conditional = self.conditional_state(namespace)?;
        let context = s3v_format::layout::ScopedContext {
            index: id.clone(),
            object_key: key.into(),
        };
        Ok(conditional.read_context(&context).await?.map(|v| v.bytes))
    }

    /// Reclaim one unreferenced object after verifying prefix scope, `ORPHAN_GRACE`,
    /// live `slot-control` revision, and un-committed request state.
    pub async fn delete_orphan(&self, id: &IndexId, proof: &VerifiedOrphanProof) -> Result<()> {
        if proof.index != *id {
            return Err(Error::Invalid("orphan deletion index mismatch".into()));
        }
        let (path, kind) = validate_orphan_key(id, &proof.namespace, &proof.key)?;
        if proof.now_ms < proof.last_modified_ms
            || proof.now_ms - proof.last_modified_ms < ORPHAN_GRACE_MS
        {
            return Err(Error::Invalid(
                "orphan object age is below ORPHAN_GRACE".into(),
            ));
        }

        let conditional = self.conditional_state(&proof.namespace)?;
        let control_ctx = s3v_format::layout::coordination_context(
            &proof.namespace,
            id,
            s3v_format::layout::CoordinationKind::SlotControl,
        )?;
        let Some(raw_control) = conditional.read(id, "slot-control").await? else {
            return Err(Error::Invalid(
                "missing authoritative slot-control for orphan deletion".into(),
            ));
        };
        let control = s3v_format::control::decode_control(
            &raw_control.bytes,
            &proof.namespace,
            id,
            &proof.schema,
            &control_ctx.object_key,
        )
        .map_err(|_| Error::Corrupt("invalid slot-control for orphan deletion".into()))?;
        if control.revision != proof.slot_control_revision {
            return Err(Error::Invalid(
                "stale slot-control revision for orphan deletion".into(),
            ));
        }

        match kind {
            OrphanKind::Immutable => {
                if s3v_format::layout::slot_ordinal(id, &proof.key)
                    .is_ok_and(|slot| slot <= control.sealed_cut.terminal_slot)
                {
                    return Err(Error::Invalid(
                        "sealed slot object cannot be deleted as orphan".into(),
                    ));
                }
            }
            OrphanKind::RequestRecord => {
                let ctx = s3v_format::layout::ScopedContext {
                    index: id.clone(),
                    object_key: proof.key.clone(),
                };
                let Some(raw_req) = conditional.read_context(&ctx).await? else {
                    return Ok(());
                };
                let record = s3v_format::slot::decode_request(
                    &raw_req.bytes,
                    &proof.namespace,
                    id,
                    &proof.schema,
                    &proof.key,
                )
                .map_err(|_| Error::Corrupt("invalid request record for orphan deletion".into()))?;
                if !matches!(record.decision, RequestDecision::Planned { .. }) {
                    return Err(Error::Invalid(
                        "committed or committing request record cannot be deleted as orphan".into(),
                    ));
                }
            }
            OrphanKind::RequestMember => {
                let group_key = proof.group_request_key.as_deref().ok_or_else(|| {
                    Error::Invalid("member locator orphan proof requires group request key".into())
                })?;
                let (_, group_kind) = validate_orphan_key(id, &proof.namespace, group_key)?;
                if group_kind != OrphanKind::RequestRecord {
                    return Err(Error::Invalid("invalid orphan group request scope".into()));
                }
                let group_ctx = s3v_format::layout::ScopedContext {
                    index: id.clone(),
                    object_key: group_key.into(),
                };
                if let Some(group_raw) = conditional.read_context(&group_ctx).await? {
                    let record = s3v_format::slot::decode_request(
                        &group_raw.bytes,
                        &proof.namespace,
                        id,
                        &proof.schema,
                        group_key,
                    )
                    .map_err(|_| {
                        Error::Corrupt("invalid group request record for orphan deletion".into())
                    })?;
                    if !matches!(record.decision, RequestDecision::Planned { .. }) {
                        return Err(Error::Invalid(
                            "committed or committing group locator cannot be deleted as orphan"
                                .into(),
                        ));
                    }
                }
            }
        }

        self.delete_aged_path(&path, proof.now_ms).await
    }

    /// Reclaim one unreferenced global read tree artifact after verifying canonical layout,
    /// strict logical-index prefix scope, non-`/head` target, and `ORPHAN_GRACE`.
    pub async fn delete_global_tree_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        s3v_format::layout::validate_resource_id(tenant)?;
        s3v_format::layout::validate_resource_id(logical_index)?;
        s3v_format::layout::validate_global_read_tree_key(key)?;
        let scope_prefix = format!("v1/tenants/{tenant}/global-trees/{logical_index}/");
        if !key.starts_with(&scope_prefix) {
            return Err(Error::Invalid(
                "global read tree orphan key outside scope".into(),
            ));
        }
        if key == format!("{scope_prefix}head") || key.ends_with("/head") {
            return Err(Error::Invalid(
                "global read tree head cannot be deleted as orphan".into(),
            ));
        }
        if now_ms < last_modified_ms || now_ms - last_modified_ms < ORPHAN_GRACE_MS {
            return Err(Error::Invalid(
                "global read tree orphan age is below ORPHAN_GRACE".into(),
            ));
        }
        let path = checked_path(key)?;
        self.delete_aged_path(&path, now_ms).await
    }

    /// Reclaim one unreferenced snapshot freshness bitmap after verifying canonical layout,
    /// strict logical-index prefix scope, non-`/head` target, and `ORPHAN_GRACE`.
    pub async fn delete_freshness_bitmap_orphan(
        &self,
        tenant: &str,
        logical_index: &str,
        key: &str,
        now_ms: u64,
        last_modified_ms: u64,
    ) -> Result<()> {
        s3v_format::layout::validate_resource_id(tenant)?;
        s3v_format::layout::validate_resource_id(logical_index)?;
        let head_key =
            format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/head");
        if key == head_key || key.ends_with("/head") {
            return Err(Error::Invalid(
                "freshness head cannot be deleted as orphan".into(),
            ));
        }
        let scope_prefix =
            format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/");
        let Some(rest) = key.strip_prefix(&scope_prefix) else {
            return Err(Error::Invalid(
                "freshness bitmap orphan key outside scope".into(),
            ));
        };
        let Some((epoch_str, uuid_str)) = rest.split_once('/') else {
            return Err(Error::Invalid(
                "freshness bitmap orphan key missing epoch or uuid".into(),
            ));
        };
        if uuid_str.contains('/')
            || epoch_str.len() != 20
            || !epoch_str.bytes().all(|b| b.is_ascii_digit())
            || epoch_str
                .parse::<u64>()
                .ok()
                .is_none_or(|epoch| epoch == 0 || format!("{epoch:020}") != epoch_str)
        {
            return Err(Error::Invalid(
                "freshness bitmap orphan key epoch segment invalid".into(),
            ));
        }
        uuid::Uuid::parse_str(uuid_str)
            .ok()
            .filter(|parsed| parsed.to_string() == uuid_str)
            .ok_or_else(|| Error::Invalid("freshness bitmap orphan key uuid invalid".into()))?;
        if now_ms < last_modified_ms || now_ms - last_modified_ms < ORPHAN_GRACE_MS {
            return Err(Error::Invalid(
                "freshness bitmap orphan age is below ORPHAN_GRACE".into(),
            ));
        }
        let path = checked_path(key)?;
        self.delete_aged_path(&path, now_ms).await
    }

    async fn delete_aged_path(&self, path: &Path, now_ms: u64) -> Result<()> {
        let deadline = tokio::time::Instant::now() + self.timeout;
        let _admission = self.delete_admission(deadline).await?;
        let _permit = self
            .acquire_active_at(deadline)
            .await
            .map_err(|error| error.into_error(|| Error::UnknownOutcome))?;
        tokio::time::timeout_at(deadline, async {
            let key_lock = self.writes.acquire(path.as_ref());
            let _write = immutable_write_lock(key_lock.mutex()).await;
            let meta = match self.backend.head(path).await {
                Ok(meta) => meta,
                Err(object_store::Error::NotFound { .. }) => return Ok(()),
                Err(error) => return Err(dependency(error)),
            };
            let head_modified_ms = u64::try_from(meta.last_modified.timestamp_millis())
                .map_err(|_| Error::Corrupt("invalid object timestamp".into()))?;
            if now_ms < head_modified_ms || now_ms - head_modified_ms < ORPHAN_GRACE_MS {
                return Err(Error::Invalid(
                    "live object age is below ORPHAN_GRACE".into(),
                ));
            }
            match self.backend.delete(path).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(dependency(error)),
            }
        })
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }

    async fn read_optional_encrypted_ciphertext(
        &self,
        id: &IndexId,
        reference: &ObjectRef,
    ) -> Result<Option<Bytes>> {
        let path = deletion_path(id, reference)?;
        let _admission = self.try_pending_admission()?;
        let deadline = tokio::time::Instant::now() + self.timeout;
        let _permit = self.acquire_active_at(deadline).await.map_err(|error| {
            error.into_error(|| Error::Capacity("object read admission exhausted".into()))
        })?;
        tokio::time::timeout_at(deadline, async {
            let encoded = self.read_encoded_once(&path).await?;
            if let Some(bytes) = &encoded {
                self.validate_recovered_ciphertext(id, reference, bytes)?;
            }
            Ok(encoded)
        })
        .await
        .map_err(|_| Error::Dependency("encrypted ciphertext read deadline exceeded".into()))?
    }

    fn observe_hedge(&self, outcome: HedgeOutcome) {
        if let Some(metrics) = &self.metrics {
            metrics.observe_immutable_hedge(outcome);
        }
    }

    pub(super) fn cold_read_backend(&self) -> &Arc<dyn ObjectStore> {
        if current_pending_lane() == PendingLane::Query {
            self.foreground_backend.as_ref().unwrap_or(&self.backend)
        } else {
            &self.backend
        }
    }

    async fn read_encoded(
        &self,
        path: &Path,
        expected_bytes: Option<u64>,
    ) -> Result<Option<Bytes>> {
        let backend = self.cold_read_backend();
        let foreground_query = matches!(
            current_io_owner(),
            Some(IoOwner::HotQuery | IoOwner::QuietQuery | IoOwner::PointRead)
        );
        let Some(delay) = self
            .immutable_get_hedge
            .filter(|_| foreground_query)
            .and_then(|delay| self.hedge_policy.effective_delay(delay, expected_bytes))
        else {
            return self.read_encoded_once_on(backend, path).await;
        };
        self.hedge_policy.record_eligible();
        let primary = self.read_encoded_once_on(backend, path);
        tokio::pin!(primary);
        tokio::select! {
            res = &mut primary => return res,
            () = tokio::time::sleep(delay) => (),
        }
        if let Err(suppressed) = self.hedge_policy.try_consume_hedge() {
            self.observe_hedge(suppressed);
            return primary.await;
        }
        if !self.hedge_policy.has_permit_headroom(
            self.permits.available_permits(),
            self.io_capacity.0,
            expected_bytes,
        ) {
            self.hedge_policy.refund_hedge();
            self.observe_hedge(HedgeOutcome::SuppressedPermit);
            return primary.await;
        }
        let tenant_hedge_guard = match &self.tenant_fairness {
            Some(fairness) => match fairness.try_acquire_active() {
                Ok(guard) => guard,
                Err(()) => {
                    self.hedge_policy.refund_hedge();
                    self.observe_hedge(HedgeOutcome::SuppressedPermit);
                    return primary.await;
                }
            },
            None => None,
        };
        let Ok(hedge_permit) = self.permits.clone().try_acquire_owned() else {
            drop(tenant_hedge_guard);
            self.hedge_policy.refund_hedge();
            self.observe_hedge(HedgeOutcome::SuppressedPermit);
            return primary.await;
        };
        let hedge = async move {
            // Drop global semaphore permit before releasing the per-tenant active guard.
            let _tenant = tenant_hedge_guard;
            let _permit = hedge_permit;
            self.read_encoded_once_on(backend, path).await
        };
        tokio::pin!(hedge);
        enum HedgeWinner {
            Primary(Result<Option<Bytes>>),
            Hedge(Result<Option<Bytes>>),
        }
        let winner = tokio::select! {
            res = &mut primary => HedgeWinner::Primary(res),
            res = &mut hedge => HedgeWinner::Hedge(res),
        };
        match winner {
            HedgeWinner::Primary(Ok(val)) => {
                self.observe_hedge(HedgeOutcome::Lost);
                Ok(val)
            }
            HedgeWinner::Hedge(Ok(val)) => {
                self.observe_hedge(HedgeOutcome::Won);
                Ok(val)
            }
            HedgeWinner::Primary(Err(err)) => match hedge.await {
                Ok(val) => {
                    self.observe_hedge(HedgeOutcome::Won);
                    Ok(val)
                }
                Err(_) => {
                    self.observe_hedge(HedgeOutcome::Lost);
                    Err(err)
                }
            },
            HedgeWinner::Hedge(Err(_)) => {
                self.observe_hedge(HedgeOutcome::Lost);
                primary.await
            }
        }
    }

    async fn read_encoded_once(&self, path: &Path) -> Result<Option<Bytes>> {
        self.read_encoded_once_on(&self.backend, path).await
    }

    async fn read_encoded_once_on(
        &self,
        backend: &Arc<dyn ObjectStore>,
        path: &Path,
    ) -> Result<Option<Bytes>> {
        let mut timer = ProviderTimer::at(ProviderCall::ImmutableRead, path.as_ref());
        let mut io_guard = physical_io::begin_get(path.as_ref());
        let response = match backend.get(path).await {
            Ok(response) => response,
            Err(object_store::Error::NotFound { .. }) => {
                io_guard.finish(true);
                return Ok(None);
            }
            Err(error) => {
                io_guard.finish(false);
                if is_slowdown_error(&error) {
                    self.hedge_policy.trigger_slowdown(SLOWDOWN_COOLDOWN);
                }
                return Err(dependency(error));
            }
        };
        if response.meta.size > MAX_OBJECT_BYTES as u64 {
            io_guard.finish(false);
            return Err(Error::Corrupt("object exceeds format size limit".into()));
        }
        let mut output = Vec::with_capacity(response.meta.size as usize);
        let mut stream = response.into_stream();
        while let Some(chunk) = stream.try_next().await.map_err(|error| {
            io_guard.finish(false);
            if is_slowdown_error(&error) {
                self.hedge_policy.trigger_slowdown(SLOWDOWN_COOLDOWN);
            }
            dependency(error)
        })? {
            let chunk_len = chunk.len();
            ProviderTimer::add_bytes(&mut timer, chunk_len);
            io_guard.add_bytes(chunk_len as u64);
            if chunk_len > MAX_OBJECT_BYTES.saturating_sub(output.len()) {
                io_guard.finish(false);
                return Err(Error::Corrupt(
                    "object stream exceeds format size limit".into(),
                ));
            }
            output.extend_from_slice(&chunk);
        }
        io_guard.finish(true);
        drop(timer);
        let bytes = Bytes::from(output);
        if let Some(observer) = &self.read_observer {
            observer.observe_storage_read(path.as_ref(), bytes.len() as u64)?;
        }
        Ok(Some(bytes))
    }

    /// Read the actual immutable winner at a canonical slot key.
    pub async fn observe_slot(
        &self,
        id: &IndexId,
        ordinal: u64,
    ) -> Result<Option<(ObjectRef, Bytes)>> {
        self.observe_claim_object(s3v_format::layout::slot_key(id, ordinal)?)
            .await
    }

    /// Probe a speculative lookahead slot only when sufficient pending admission
    /// headroom remains so lookahead cannot starve required reads.
    pub async fn try_observe_slot_speculative(
        &self,
        id: &IndexId,
        ordinal: u64,
        min_headroom: usize,
    ) -> Result<Option<Option<(ObjectRef, Bytes)>>> {
        let key = s3v_format::layout::slot_key(id, ordinal)?;
        let path = checked_path(&key)?;
        if self.admission.available_permits() <= min_headroom {
            return Ok(None);
        }
        let Ok(admission) = self.try_pending_no_refusal() else {
            return Ok(None);
        };
        if self.admission.available_permits() < min_headroom {
            drop(admission);
            return Ok(None);
        }
        let deadline = tokio::time::Instant::now() + self.timeout;
        self.observe_claim_object_admitted(key, path, deadline, admission)
            .await
            .map(Some)
    }

    pub async fn observe_origin(
        &self,
        id: &IndexId,
        cut_id: &str,
    ) -> Result<Option<(ObjectRef, Bytes)>> {
        self.observe_claim_object(s3v_format::layout::origin_cut_key(id, cut_id)?)
            .await
    }

    /// Observe one immutable object after its caller has canonicalized scope.
    /// The reference is derived from actual ciphertext, not a listing assertion.
    pub async fn observe_object(&self, key: String) -> Result<Option<(ObjectRef, Bytes)>> {
        self.observe_claim_object(key).await
    }

    async fn observe_claim_object(&self, key: String) -> Result<Option<(ObjectRef, Bytes)>> {
        let path = checked_path(&key)?;
        let deadline = tokio::time::Instant::now() + self.timeout;
        let admission = self.get_admission(deadline, &key).await?;
        self.observe_claim_object_admitted(key, path, deadline, admission)
            .await
    }

    async fn observe_claim_object_admitted(
        &self,
        key: String,
        path: Path,
        deadline: tokio::time::Instant,
        _admission: Tracked<PendingPermit>,
    ) -> Result<Option<(ObjectRef, Bytes)>> {
        let _permit = self.acquire_active_at(deadline).await.map_err(|error| {
            error.into_error(|| Error::Capacity("object read admission exhausted".into()))
        })?;
        tokio::time::timeout_at(deadline, async {
            let Some(encoded) = self.read_encoded_once(&path).await? else {
                return Ok(None);
            };
            let reference = ObjectRef {
                key,
                sha256: checksum(&encoded),
                bytes: encoded.len() as u64,
            };
            let body = if let Some(codec) = &self.codec {
                codec
                    .decrypt_with_deadline(&encryption_context(&reference.key)?, encoded, deadline)
                    .await?
            } else {
                decode_envelope(encoded)?
            };
            Ok(Some((reference, body)))
        })
        .await
        .map_err(|_| Error::Dependency("slot object read deadline exceeded".into()))?
    }

    fn promote_verified_resident(
        &self,
        disk: &ciphertext_cache::CiphertextCache,
        reference: &ObjectRef,
        resident_id: u64,
        encoded: &[u8],
    ) {
        let header_sha256 = self
            .codec
            .as_deref()
            .and_then(|codec| codec.verified_header_sha256(encoded));
        disk.mark_digest_verified(
            &reference.sha256,
            resident_id,
            encoded.len() as u64,
            header_sha256,
        );
    }

    #[cfg(test)]
    pub(super) async fn read_committed(&self, path: &Path, reference: &ObjectRef) -> Result<Bytes> {
        let deadline = tokio::time::Instant::now() + self.timeout;
        self.read_committed_inner(path, reference, true, deadline, None)
            .await
    }

    async fn read_committed_inner(
        &self,
        path: &Path,
        reference: &ObjectRef,
        try_disk: bool,
        deadline: tokio::time::Instant,
        busy_deadline: Option<tokio::time::Instant>,
    ) -> Result<Bytes> {
        let protected_checkpoint =
            self.codec.is_some() && reference.key.split('/').nth(5) == Some("checkpoints");
        let disk = if protected_checkpoint {
            self.checkpoint_disk.as_ref()
        } else {
            None
        };
        if try_disk && let Some(disk) = disk {
            let busy_deadline = busy_deadline
                .unwrap_or_else(|| ciphertext_cache::CiphertextCache::busy_wait_deadline(deadline));
            let read_outcome =
                read_verified_disk_with_busy_wait(disk, reference, busy_deadline).await;
            match read_outcome {
                VerifiedCacheRead::Hit {
                    bytes: encoded,
                    resident_id,
                } => {
                    self.promote_verified_resident(disk, reference, resident_id, &encoded);
                    physical_io::record_disk_cache_hit(&reference.key);
                    if let Some(metrics) = &self.metrics {
                        metrics.observe_checkpoint_storage_read("disk", reference.bytes);
                    }
                    return Ok(encoded);
                }
                VerifiedCacheRead::LengthMismatch {
                    bytes: encoded,
                    resident_id,
                } => {
                    self.promote_verified_resident(disk, reference, resident_id, &encoded);
                    return Err(Error::Corrupt(
                        "object reference length mismatch".to_string(),
                    ));
                }
                VerifiedCacheRead::Miss
                | VerifiedCacheRead::Missing { .. }
                | VerifiedCacheRead::Busy
                | VerifiedCacheRead::Corrupt { .. }
                | VerifiedCacheRead::Timeout
                | VerifiedCacheRead::Error => {}
            }
        }
        let encoded = self
            .read_encoded(path, Some(reference.bytes))
            .await?
            .ok_or_else(|| Error::Corrupt("committed object is missing".into()))?;
        if encoded.len() as u64 != reference.bytes || checksum(&encoded) != reference.sha256 {
            return Err(Error::Corrupt("object length or checksum mismatch".into()));
        }
        if protected_checkpoint && let Some(metrics) = &self.metrics {
            metrics.observe_checkpoint_storage_read("object", reference.bytes);
        }
        if let Some(disk) = disk {
            // The permit is reserved before scheduling, and the handle is
            // intentionally detached. Optional disk writes cannot discard
            // already verified object bytes or consume their read deadline.
            let header_sha256 = self
                .codec
                .as_deref()
                .and_then(|codec| codec.verified_header_sha256(&encoded));
            drop(disk.start_insert(reference, encoded.clone(), header_sha256));
        }
        Ok(encoded)
    }

    pub(super) async fn prepare_encoded_locked(
        &self,
        _: &super::budget::ActivePermit<'_>,
        _: &tokio::sync::MutexGuard<'_, ()>,
        key: &str,
        path: &Path,
        payload: &Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<Bytes> {
        let encoded = if let Some(codec) = &self.codec {
            let context = encryption_context(key)?;
            tokio::time::timeout_at(deadline, async {
                if let Some(existing) = self.read_encoded_once(path).await? {
                    let original = codec
                        .decrypt_with_deadline(&context, existing.clone(), deadline)
                        .await?;
                    if original != *payload {
                        return Err(Error::IdempotencyConflict);
                    }
                    Ok(existing)
                } else {
                    codec.encrypt(&context, payload).await
                }
            })
            .await
            .map_err(|_| Error::Dependency("object preparation deadline exceeded".into()))??
        } else {
            encode_envelope(payload)?
        };
        if tokio::time::Instant::now() >= deadline {
            return Err(Error::Dependency(
                "object preparation deadline exceeded".into(),
            ));
        }
        Ok(encoded)
    }

    async fn prepare_immutable(
        &self,
        key: &str,
        payload: Bytes,
        fresh: bool,
    ) -> Result<PreparedBlob> {
        let path = checked_path(key)?;
        if payload.len() > MAX_BATCH_BYTES {
            return Err(Error::Capacity("object payload exceeds 1 MiB".into()));
        }
        let deadline = tokio::time::Instant::now() + self.timeout;
        let admission = self.put_admission(deadline, key).await?;
        // Preparation borrows active I/O and writer serialization only for its
        // preflight. Neither is retained across the caller's reservation wait.
        let encoded = {
            let _permit = self.acquire_active_at(deadline).await.map_err(|error| {
                error
                    .into_error(|| Error::Dependency("object preparation deadline exceeded".into()))
            })?;
            let key_lock = self.writes.acquire(path.as_ref());
            let _write = tokio::time::timeout_at(deadline, immutable_write_lock(key_lock.mutex()))
                .await
                .map_err(|_| Error::Dependency("object preparation deadline exceeded".into()))?;
            if fresh && let Some(codec) = &self.codec {
                tokio::time::timeout_at(
                    deadline,
                    codec.encrypt(&encryption_context(key)?, &payload),
                )
                .await
                .map_err(|_| Error::Dependency("object preparation deadline exceeded".into()))??
            } else {
                self.prepare_encoded_locked(&_permit, &_write, key, &path, &payload, deadline)
                    .await?
            }
        };
        let mut prepared = PreparedBlob::new(key, payload, encoded);
        prepared.owner = Some(self.owner);
        prepared.deadline = Some(deadline);
        prepared._admission = Some(admission);
        Ok(prepared)
    }

    /// Atomically create a content-derived cut or lifecycle root. An existing
    /// winner may encrypt the same plaintext with a different data key.
    pub async fn create_verified_projection(
        &self,
        key: String,
        payload: Bytes,
    ) -> Result<ObjectRef> {
        if !self.conditional_blobs
            || !matches!(
                key.split('/').nth(5),
                Some("slot-roots" | "slot-cuts" | "slot-retirements")
            )
        {
            return Err(Error::Invalid(
                "verified projection requires conditional projection storage".into(),
            ));
        }
        let prepared = self.prepare_immutable(&key, payload.clone(), true).await?;
        let expected = prepared.reference().clone();
        let uncertain = match self.create_prepared(prepared).await {
            Ok(reference) if reference == expected => return Ok(expected),
            Ok(_) => {
                return Err(Error::Corrupt(
                    "prepared projection identity changed".into(),
                ));
            }
            Err(Error::IdempotencyConflict) => false,
            Err(Error::UnknownOutcome) => true,
            Err(error) => return Err(error),
        };
        let (winner, plaintext) = match self.observe_object(key).await {
            Ok(Some(observation)) => observation,
            Ok(None) => return Err(Error::UnknownOutcome),
            Err(Error::ObjectStorage { .. } | Error::Capacity(_) | Error::Dependency(_))
                if uncertain =>
            {
                return Err(Error::UnknownOutcome);
            }
            Err(error) => return Err(error),
        };
        if plaintext != payload {
            return Err(Error::IdempotencyConflict);
        }
        Ok(winner)
    }

    /// Skip the transfer preflight when the provider can atomically reject collisions.
    pub async fn create_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        if !self.conditional_blobs {
            return Err(Error::Invalid("conditional create is required".into()));
        }
        self.transfer_prepared(prepared, true).await
    }

    fn extract_range_descriptor_for_prepared(
        &self,
        prepared: &PreparedBlob,
        published_ref: &ObjectRef,
    ) -> Result<Option<s3v_format::EnvelopeRangeDescriptor>> {
        if *published_ref != prepared.reference {
            return Err(Error::Corrupt(
                "published object identity disagrees with prepared bytes".into(),
            ));
        }
        let Some(codec) = &self.codec else {
            return Ok(None);
        };
        codec.extract_range_descriptor(
            published_ref,
            prepared.payload.len() as u64,
            &prepared.encoded,
        )
    }

    fn validate_whole_object_descriptor(
        &self,
        reference: &ObjectRef,
        descriptor: &s3v_format::EnvelopeRangeDescriptor,
        encoded: &[u8],
    ) -> Result<()> {
        let codec = self.codec.as_deref().ok_or_else(|| {
            Error::Corrupt("range descriptor supplied for unencrypted blob store".into())
        })?;
        let extracted = codec
            .extract_range_descriptor(reference, descriptor.plaintext_bytes(), encoded)?
            .ok_or_else(|| {
                Error::Corrupt("range descriptor supplied for non-encrypted object".into())
            })?;
        if extracted != *descriptor {
            return Err(Error::Corrupt("envelope range descriptor mismatch".into()));
        }
        Ok(())
    }

    async fn transfer_prepared(
        &self,
        prepared: PreparedBlob,
        create_first: bool,
    ) -> Result<ObjectRef> {
        Ok(self
            .transfer_prepared_inner(prepared, create_first, false)
            .await?
            .reference)
    }

    async fn transfer_prepared_inner(
        &self,
        prepared: PreparedBlob,
        create_first: bool,
        extract_descriptor: bool,
    ) -> Result<UploadedObject> {
        if prepared.owner != Some(self.owner) || prepared._admission.is_none() {
            return Err(Error::Invalid(
                "prepared object belongs to another adapter".into(),
            ));
        }
        let deadline = prepared
            .deadline
            .ok_or_else(|| Error::Invalid("missing prepared deadline".into()))?;
        if tokio::time::Instant::now() >= deadline {
            return Err(Error::Dependency(
                "prepared upload expired before transfer".into(),
            ));
        }
        let path = checked_path(&prepared.reference.key)?;
        let _permit = self
            .acquire_active_at(deadline)
            .await
            .map_err(|error| error.into_error(|| Error::UnknownOutcome))?;
        let reference = tokio::time::timeout_at(deadline, async {
            let key_lock = self.writes.acquire(path.as_ref());
            let _write = immutable_write_lock(key_lock.mutex()).await;
            self.publish_prepared_locked(&_permit, &_write, &prepared, &path, create_first)
                .await
        })
        .await
        .map_err(|_| Error::UnknownOutcome)??;
        let range_descriptor = if extract_descriptor {
            self.extract_range_descriptor_for_prepared(&prepared, &reference)?
        } else {
            None
        };
        Ok(UploadedObject {
            reference,
            range_descriptor,
        })
    }

    async fn put_inner(
        &self,
        key: &str,
        payload: Bytes,
        extract_descriptor: bool,
    ) -> Result<UploadedObject> {
        let path = checked_path(key)?;
        if payload.len() > MAX_BATCH_BYTES {
            return Err(Error::Capacity("object payload exceeds 1 MiB".into()));
        }
        let deadline = tokio::time::Instant::now() + self.timeout;
        let admission = self.put_admission(deadline, key).await?;
        let _permit = self
            .acquire_active_at(deadline)
            .await
            .map_err(|error| error.into_error(|| Error::UnknownOutcome))?;
        // Direct puts retain serialization through publication, coalescing
        // concurrent identical encrypted requests before another data key is made.
        let key_lock = self.writes.acquire(path.as_ref());
        let _write = tokio::time::timeout_at(deadline, immutable_write_lock(key_lock.mutex()))
            .await
            .map_err(|_| Error::Dependency("object preparation deadline exceeded".into()))?;
        let encoded = self
            .prepare_encoded_locked(&_permit, &_write, key, &path, &payload, deadline)
            .await?;
        let mut prepared = PreparedBlob::new(key, payload, encoded);
        prepared.owner = Some(self.owner);
        prepared.deadline = Some(deadline);
        prepared._admission = Some(admission);
        let reference = tokio::time::timeout_at(
            deadline,
            self.publish_prepared_locked(&_permit, &_write, &prepared, &path, false),
        )
        .await
        .map_err(|_| Error::UnknownOutcome)??;
        let range_descriptor = if extract_descriptor {
            self.extract_range_descriptor_for_prepared(&prepared, &reference)?
        } else {
            None
        };
        Ok(UploadedObject {
            reference,
            range_descriptor,
        })
    }

    async fn publish_prepared_locked(
        &self,
        _: &super::budget::ActivePermit<'_>,
        _: &tokio::sync::MutexGuard<'_, ()>,
        prepared: &PreparedBlob,
        path: &Path,
        create_first: bool,
    ) -> Result<ObjectRef> {
        if !create_first && let Some(existing) = self.read_encoded_once(path).await? {
            if existing != prepared.encoded {
                return Err(Error::IdempotencyConflict);
            }
            return Ok(prepared.reference.clone());
        }
        if self.conditional_blobs {
            let options = PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            };
            let result = {
                let mut timer = ProviderTimer::at(ProviderCall::ImmutableWrite, path.as_ref());
                ProviderTimer::add_bytes(&mut timer, prepared.encoded.len());
                self.conditional_backend
                    .put_opts(path, prepared.encoded.clone().into(), options)
                    .await
            };
            match result {
                Ok(_) => {}
                Err(
                    object_store::Error::AlreadyExists { .. }
                    | object_store::Error::Precondition { .. },
                ) => {
                    if self.read_encoded_once(path).await?.as_ref() == Some(&prepared.encoded) {
                        return Ok(prepared.reference.clone());
                    }
                    return Err(Error::IdempotencyConflict);
                }
                Err(_) => return Err(Error::UnknownOutcome),
            }
        } else {
            let mut timer = ProviderTimer::at(ProviderCall::ImmutableWrite, path.as_ref());
            ProviderTimer::add_bytes(&mut timer, prepared.encoded.len());
            self.backend
                .put(path, prepared.encoded.clone().into())
                .await
                .map_err(dependency)?;
        }
        self.observe_upload(&prepared.reference);
        Ok(prepared.reference.clone())
    }
}

#[async_trait]
impl BlobStore for ObjectStoreBlob {
    fn evict_tenant_cipher_cache(&self, tenant: &str) {
        ObjectStoreBlob::evict_tenant_cipher_cache(self, tenant);
    }

    async fn delete(&self, id: &IndexId, reference: &ObjectRef) -> Result<()> {
        let path = deletion_path(id, reference)?;
        let deadline = tokio::time::Instant::now() + self.timeout;
        let _admission = self.delete_admission(deadline).await?;
        let _permit = self
            .acquire_active_at(deadline)
            .await
            .map_err(|error| error.into_error(|| Error::UnknownOutcome))?;
        tokio::time::timeout_at(deadline, async {
            // Unique immutable namespaces are never reused after retirement.
            // Publication waits for the active permit before this mutex, matching deletion.
            let key_lock = self.writes.acquire(path.as_ref());
            let _write = immutable_write_lock(key_lock.mutex()).await;
            let Some(encoded) = self.read_encoded_once(&path).await? else {
                return Ok(());
            };
            if encoded.len() as u64 != reference.bytes || checksum(&encoded) != reference.sha256 {
                return Err(Error::Corrupt("deletion object identity mismatch".into()));
            }
            if self.codec.is_some() {
                let context = encryption_context(&reference.key)?;
                if encoded.starts_with(b"S3SE") {
                    let info = self.inspect_cipher(&encoded)?;
                    if info.index != context.index || info.object_key != context.object_key {
                        return Err(Error::Corrupt("encrypted deletion scope mismatch".into()));
                    }
                } else {
                    // The stored immutable hash authorizes deletion without key access;
                    // legacy format validation cannot authorize an encrypted read/write.
                    decode_envelope(encoded)?;
                }
            } else {
                decode_envelope(encoded)?;
            }
            match self.backend.delete(&path).await {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(dependency(error)),
            }
        })
        .await
        .map_err(|_| Error::UnknownOutcome)?
    }

    async fn put(&self, key: &str, payload: Bytes) -> Result<ObjectRef> {
        Ok(self.put_inner(key, payload, false).await?.reference)
    }

    async fn put_with_range_descriptor(&self, key: &str, payload: Bytes) -> Result<UploadedObject> {
        self.put_inner(key, payload, true).await
    }

    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        self.prepare_immutable(key, payload, false).await
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        self.transfer_prepared(prepared, false).await
    }

    async fn put_prepared_with_range_descriptor(
        &self,
        prepared: PreparedBlob,
    ) -> Result<UploadedObject> {
        self.transfer_prepared_inner(prepared, false, true).await
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        let deadline = tokio::time::Instant::now() + self.timeout;
        let _admission = self.get_admission(deadline, &reference.key).await?;
        let path = validate_object_ref_for_read(reference)?;
        let _permit = self.acquire_active_at(deadline).await.map_err(|error| {
            error.into_error(|| Error::Capacity("object read admission exhausted".into()))
        })?;
        tokio::time::timeout_at(deadline, async {
            let encoded = self
                .read_committed_inner(&path, reference, true, deadline, None)
                .await?;
            self.decrypt_committed_payload(&reference.key, encoded, deadline)
                .await
        })
        .await
        .map_err(|_| Error::Dependency("object read deadline exceeded".into()))?
    }

    fn max_concurrent_range_batches(&self) -> usize {
        let lane_limit = match current_pending_lane() {
            PendingLane::Query => self
                .query_pending
                .as_ref()
                .map_or(usize::MAX, |s| s.available_permits().max(1)),
            PendingLane::Background => self
                .background_pending
                .as_ref()
                .map_or(usize::MAX, |s| s.available_permits().max(1)),
            PendingLane::Priority => usize::MAX,
        };
        let io_limit = self
            .io_capacity
            .0
            .min(self.io_capacity.1)
            .min(self.permits.available_permits().max(1))
            .min(self.admission.available_permits().max(1))
            .min(lane_limit)
            .max(1);
        let codec_limit = self
            .codec
            .as_ref()
            .map_or(usize::MAX, |codec| codec.max_concurrent_operations());
        let disk_limit = self
            .checkpoint_disk
            .as_ref()
            .map_or(usize::MAX, |disk| disk.max_concurrent_operations());
        io_limit.min(codec_limit).min(disk_limit).clamp(1, 4)
    }

    async fn get_plaintext_ranges(
        &self,
        reference: &ObjectRef,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.get_plaintext_ranges_inner(PlaintextRangeTarget::new(reference), ranges)
            .await
    }

    async fn get_plaintext_ranges_with_descriptor(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        self.get_plaintext_ranges_inner(target, ranges).await
    }
}

impl ObjectStoreBlob {
    async fn get_plaintext_ranges_inner(
        &self,
        target: PlaintextRangeTarget<'_>,
        ranges: &[std::ops::Range<u64>],
    ) -> Result<Vec<Bytes>> {
        let reference = target.reference;
        let descriptor = target.descriptor;
        s3v_format::layout::validate_plaintext_ranges(ranges)?;
        let deadline = tokio::time::Instant::now() + self.timeout;
        let _admission = self.get_admission(deadline, &reference.key).await?;
        let path = validate_object_ref_for_read(reference)?;
        let protected_checkpoint =
            self.codec.is_some() && reference.key.split('/').nth(5) == Some("checkpoints");
        let (expected_object_sha256, descriptor_provenance) = if let Some(desc) = descriptor {
            if self.codec.is_none() {
                return Err(Error::Corrupt(
                    "range descriptor supplied for unencrypted blob store".into(),
                ));
            }
            let provenance = match target.descriptor_provenance {
                crate::RangeDescriptorProvenance::AuthenticatedCheckpoint => {
                    if !protected_checkpoint {
                        return Err(Error::Corrupt(
                            "range descriptor requires a protected checkpoint object key".into(),
                        ));
                    }
                    crate::RangeDescriptorProvenance::AuthenticatedCheckpoint
                }
                crate::RangeDescriptorProvenance::UnverifiedCaller => {
                    crate::RangeDescriptorProvenance::UnverifiedCaller
                }
            };
            let object_sha256 = s3v_format::decode_hex_sha256(&reference.sha256)
                .ok_or_else(|| Error::Corrupt("invalid object reference checksum".into()))?;
            desc.validate_structure()
                .map_err(|_| Error::Corrupt("invalid envelope range descriptor".into()))?;
            if desc.encoded_bytes() != reference.bytes {
                return Err(Error::Corrupt(
                    "envelope range descriptor encoded_bytes mismatch".into(),
                ));
            }
            if desc.object_sha256() != object_sha256 {
                return Err(Error::Corrupt(
                    "envelope range descriptor object_sha256 mismatch".into(),
                ));
            }
            (Some(object_sha256), provenance)
        } else {
            (None, crate::RangeDescriptorProvenance::UnverifiedCaller)
        };
        let _permit = self.acquire_active_at(deadline).await.map_err(|error| {
            error.into_error(|| Error::Capacity("object read admission exhausted".into()))
        })?;
        tokio::time::timeout_at(deadline, async {
            let disk = if protected_checkpoint {
                self.checkpoint_disk.as_ref()
            } else {
                None
            };
            let busy_deadline =
                disk.map(|_| ciphertext_cache::CiphertextCache::busy_wait_deadline(deadline));
            let mut try_whole_disk_get = self.codec.is_none();
            let mut allow_remote_sparse = true;
            let mut expected_header_sha256: Option<[u8; 32]> = None;
            let mut legacy_resident_id: Option<u64> = None;
            if let (Some(disk), Some(codec), Some(busy_deadline)) =
                (disk, &self.codec, busy_deadline)
            {
                let require_header = codec.requires_verified_header_for_disk_ranges();
                let mut open_outcome = disk.open_for_range_reads(reference, require_header).await;
                if matches!(open_outcome, OpenRangeReadOutcome::Busy(_))
                    && disk.contains_digest(reference)
                    && let Some(permit) = disk.acquire_busy_slot(busy_deadline).await
                {
                    open_outcome = disk
                        .open_for_range_reads_with_permit(reference, require_header, permit)
                        .await;
                }
                match open_outcome {
                    OpenRangeReadOutcome::Hit(disk_backend) => {
                        expected_header_sha256 = disk_backend.header_sha256();
                        let context = encryption_context(&reference.key)?;
                        match codec
                            .decrypt_ranges_with_descriptor_and_deadline(
                                &context,
                                &disk_backend,
                                &path,
                                reference.bytes,
                                expected_object_sha256,
                                expected_header_sha256,
                                descriptor,
                                descriptor_provenance,
                                ranges,
                                deadline,
                            )
                            .await
                        {
                            Ok(Some(slices)) => {
                                if slices.len() != ranges.len() {
                                    return Err(Error::Corrupt(
                                        "decrypted range count mismatch".into(),
                                    ));
                                }
                                physical_io::record_disk_cache_hit(&reference.key);
                                if let Some(metrics) = &self.metrics {
                                    metrics.observe_checkpoint_storage_read(
                                        "disk",
                                        disk_backend.bytes_read(),
                                    );
                                }
                                disk.observe("read", "hit");
                                return Ok(slices);
                            }
                            Ok(None) => {
                                if descriptor.is_some() {
                                    return Err(Error::Corrupt(
                                        "range descriptor supplied for unsupported cipher".into(),
                                    ));
                                }
                                // Legacy/non-chunked format: fall back to whole-object disk cache.
                                try_whole_disk_get = true;
                                allow_remote_sparse = false;
                            }
                            Err(err) => match disk_backend.failure_kind() {
                                LocalDiskFailure::Busy => {
                                    disk.observe("read", "busy");
                                }
                                LocalDiskFailure::Timeout => {
                                    disk.observe("read", "timeout");
                                }
                                LocalDiskFailure::Missing => {
                                    disk.observe("read", "missing");
                                    disk.invalidate_corrupt_resident(
                                        &reference.sha256,
                                        disk_backend.resident_id(),
                                    )
                                    .await;
                                }
                                LocalDiskFailure::Corrupt => {
                                    disk.observe("read", "corrupt");
                                    disk.invalidate_corrupt_resident(
                                        &reference.sha256,
                                        disk_backend.resident_id(),
                                    )
                                    .await;
                                }
                                LocalDiskFailure::Io => {
                                    disk.observe("read", "error");
                                }
                                LocalDiskFailure::InvalidRequest => {
                                    return Err(err.into_error());
                                }
                                LocalDiskFailure::None => match err {
                                    crate::RangeDecryptError::CiphertextCorrupt(_) => {
                                        disk.observe("read", "corrupt");
                                        disk.invalidate_corrupt_resident(
                                            &reference.sha256,
                                            disk_backend.resident_id(),
                                        )
                                        .await;
                                    }
                                    crate::RangeDecryptError::Other(err) => return Err(err),
                                },
                            },
                        }
                    }
                    OpenRangeReadOutcome::LegacyFallback(resident_id) => {
                        try_whole_disk_get = true;
                        allow_remote_sparse = false;
                        legacy_resident_id = resident_id;
                    }
                    OpenRangeReadOutcome::RequireVerifiedWholeRead => {
                        allow_remote_sparse = false;
                    }
                    OpenRangeReadOutcome::LengthMismatch => {
                        return Err(Error::Corrupt(
                            "object reference length mismatch".to_string(),
                        ));
                    }
                    OpenRangeReadOutcome::Error(None)
                        if codec.requires_verified_header_for_disk_ranges() =>
                    {
                        allow_remote_sparse = false;
                    }
                    OpenRangeReadOutcome::Miss(sha)
                    | OpenRangeReadOutcome::Busy(sha)
                    | OpenRangeReadOutcome::Timeout(sha)
                    | OpenRangeReadOutcome::Missing(sha)
                    | OpenRangeReadOutcome::Corrupt(sha)
                    | OpenRangeReadOutcome::Error(sha) => {
                        expected_header_sha256 = sha;
                    }
                }
            }
            if try_whole_disk_get
                && let Some(disk) = disk
                && let Some(busy_deadline) = busy_deadline
            {
                let read_outcome =
                    read_verified_disk_with_busy_wait(disk, reference, busy_deadline).await;
                match read_outcome {
                    VerifiedCacheRead::Hit {
                        bytes: encoded,
                        resident_id,
                    } => {
                        self.promote_verified_resident(disk, reference, resident_id, &encoded);
                        if let Some(desc) = descriptor {
                            self.validate_whole_object_descriptor(reference, desc, &encoded)?;
                        }
                        physical_io::record_disk_cache_hit(&reference.key);
                        if let Some(metrics) = &self.metrics {
                            metrics.observe_checkpoint_storage_read("disk", reference.bytes);
                        }
                        let plaintext = self
                            .decrypt_committed_payload(&reference.key, encoded, deadline)
                            .await?;
                        return Ok(s3v_format::layout::slice_plaintext_ranges(
                            &plaintext, ranges,
                        )?);
                    }
                    VerifiedCacheRead::LengthMismatch {
                        bytes: encoded,
                        resident_id,
                    } => {
                        self.promote_verified_resident(disk, reference, resident_id, &encoded);
                        return Err(Error::Corrupt(
                            "object reference length mismatch".to_string(),
                        ));
                    }
                    VerifiedCacheRead::Corrupt { resident_id }
                    | VerifiedCacheRead::Missing { resident_id } => {
                        if let Some(id) = resident_id.or(legacy_resident_id) {
                            disk.invalidate_corrupt_resident(&reference.sha256, id)
                                .await;
                        }
                    }
                    VerifiedCacheRead::Busy
                    | VerifiedCacheRead::Timeout
                    | VerifiedCacheRead::Error
                    | VerifiedCacheRead::Miss => {}
                }
            }
            if allow_remote_sparse && let Some(codec) = &self.codec {
                let context = encryption_context(&reference.key)?;
                let encoded_store = CountingReadStore::new(Arc::clone(self.cold_read_backend()));
                if let Some(slices) = codec
                    .decrypt_ranges_with_descriptor_and_deadline(
                        &context,
                        &encoded_store,
                        &path,
                        reference.bytes,
                        expected_object_sha256,
                        expected_header_sha256,
                        descriptor,
                        descriptor_provenance,
                        ranges,
                        deadline,
                    )
                    .await
                    .map_err(crate::RangeDecryptError::into_error)?
                {
                    if slices.len() != ranges.len() {
                        return Err(Error::Corrupt("decrypted range count mismatch".into()));
                    }
                    if protected_checkpoint && let Some(metrics) = &self.metrics {
                        metrics
                            .observe_checkpoint_storage_read("object", encoded_store.bytes_read());
                    }
                    return Ok(slices);
                }
                if descriptor.is_some() {
                    return Err(Error::Corrupt(
                        "range descriptor supplied for unsupported cipher".into(),
                    ));
                }
            }
            let encoded = self
                .read_committed_inner(
                    &path,
                    reference,
                    !try_whole_disk_get,
                    deadline,
                    busy_deadline,
                )
                .await?;
            if let Some(desc) = descriptor {
                self.validate_whole_object_descriptor(reference, desc, &encoded)?;
            }
            let plaintext = self
                .decrypt_committed_payload(&reference.key, encoded, deadline)
                .await?;
            Ok(s3v_format::layout::slice_plaintext_ranges(
                &plaintext, ranges,
            )?)
        })
        .await
        .map_err(|_| Error::Dependency("object read deadline exceeded".into()))?
    }
}

fn validate_object_ref_for_read(reference: &ObjectRef) -> Result<Path> {
    let path = checked_path(&reference.key)
        .map_err(|_| Error::Corrupt("invalid object reference key".into()))?;
    if reference.bytes < ENVELOPE_HEADER_BYTES as u64
        || reference.bytes > MAX_OBJECT_BYTES as u64
        || reference.sha256.len() != 64
        || !reference
            .sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(Error::Corrupt(
            "invalid object reference length or checksum".into(),
        ));
    }
    Ok(path)
}

impl ObjectStoreBlob {
    async fn decrypt_committed_payload(
        &self,
        key: &str,
        encoded: Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<Bytes> {
        if let Some(codec) = &self.codec {
            codec
                .decrypt_with_deadline(&encryption_context(key)?, encoded, deadline)
                .await
        } else {
            decode_envelope(encoded)
        }
    }
    // Only a contended operation in the current builder's canonical index is
    // eligible. Foreign objects, foreground reads and metadata stay ordinary.
    fn checkpoint_pressure_operation(&self, key: &str, write: bool) -> Option<&'static str> {
        if self.checkpoint_waiter.is_none() && !self.admission_trace.is_enabled() {
            return None;
        }
        with_active_io_context(|ctx| {
            if !write
                && let Some((id, _)) = &ctx.wal_retirement
                && let Some(rel) =
                    key.strip_prefix(&format!("v1/tenants/{}/indexes/{}/", id.tenant, id.index))
                && let Some((family, _)) = rel.split_once('/')
            {
                match family {
                    "slot-roots" => return Some("retirement_root_get"),
                    "slot-cuts" => return Some("retirement_cut_get"),
                    _ => {}
                }
            }
            let (id, _) = ctx.checkpoint_build.as_ref()?;
            if !write && s3v_format::layout::slot_ordinal(id, key).is_ok() {
                Some("wal_get")
            } else if key.starts_with(&format!(
                "v1/tenants/{}/indexes/{}/checkpoints/",
                id.tenant, id.index
            )) {
                Some(if write {
                    "checkpoint_put"
                } else {
                    "checkpoint_get"
                })
            } else {
                None
            }
        })
        .flatten()
    }

    async fn wait_checkpoint<T>(
        &self,
        deadline: tokio::time::Instant,
        operation: &'static str,
        acquire: impl Future<Output = std::result::Result<T, tokio::sync::AcquireError>>,
    ) -> Result<T> {
        let observe = |outcome| {
            self.admission_trace
                .checkpoint_pressure(operation, outcome, || self.used_io())
        };
        let bounded =
            with_active_io_context(|ctx| ctx.wal_retirement.as_ref().map(|(_, bounded)| *bounded))
                .flatten()
                .unwrap_or(true);
        let Some(slot) = self.checkpoint_waiter.as_ref().filter(|_| bounded) else {
            observe("refused_immediately");
            return Err(self.pending_capacity_error());
        };
        let Ok(_waiter) = slot.try_acquire() else {
            observe("waiter_busy");
            return Err(self.pending_capacity_error());
        };
        let _owner = self.admission_trace.checkpoint_waiter(operation);
        observe("waiting");
        let until = deadline.min(tokio::time::Instant::now() + Duration::from_millis(50));
        match tokio::time::timeout_at(until, acquire).await {
            Ok(Ok(permit)) => {
                observe("admitted");
                Ok(permit)
            }
            _ => {
                observe("wait_failed");
                Err(self.pending_capacity_error())
            }
        }
    }

    fn try_pending_no_refusal(&self) -> std::result::Result<Tracked<PendingPermit>, ()> {
        let tenant_pending = match &self.tenant_fairness {
            Some(fairness) => fairness.try_acquire_pending()?,
            None => None,
        };
        let lane = try_lane_pending(&self.background_pending, &self.query_pending)?;
        let pending = self.admission.clone().try_acquire_owned().map_err(|_| ())?;
        Ok(self.admission_trace.pending(PendingPermit {
            _pending: pending,
            _lane: lane,
            _tenant_pending: tenant_pending,
        }))
    }

    pub(super) fn try_pending_admission(&self) -> Result<Tracked<PendingPermit>> {
        self.try_pending_no_refusal()
            .map_err(|()| self.pending_capacity_error())
    }

    async fn acquire_lane_at(
        &self,
        deadline: tokio::time::Instant,
        query_wait_until: Option<tokio::time::Instant>,
        on_bg_timeout: impl FnOnce() -> Error,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>> {
        match current_pending_lane() {
            PendingLane::Background => {
                let Some(lane) = &self.background_pending else {
                    return Ok(None);
                };
                tokio::time::timeout_at(deadline, lane.clone().acquire_owned())
                    .await
                    .map_err(|_| on_bg_timeout())?
                    .map(Some)
                    .map_err(|_| self.pending_capacity_error())
            }
            PendingLane::Query => {
                let Some(lane) = &self.query_pending else {
                    return Ok(None);
                };
                match lane.clone().try_acquire_owned() {
                    Ok(permit) => Ok(Some(permit)),
                    Err(tokio::sync::TryAcquireError::NoPermits) => {
                        let Some(until) = query_wait_until else {
                            return Err(self.pending_capacity_error());
                        };
                        tokio::time::timeout_at(until, lane.clone().acquire_owned())
                            .await
                            .map_err(|_| self.pending_capacity_error())?
                            .map(Some)
                            .map_err(|_| self.pending_capacity_error())
                    }
                    Err(_) => Err(self.pending_capacity_error()),
                }
            }
            PendingLane::Priority => Ok(None),
        }
    }

    async fn delete_admission(
        &self,
        deadline: tokio::time::Instant,
    ) -> Result<Tracked<PendingPermit>> {
        if let Ok(permit) = self.try_pending_no_refusal() {
            return Ok(permit);
        }
        Box::pin(self.delete_admission_slow(deadline)).await
    }

    const BACKGROUND_ADMISSION_WAIT: Duration = Duration::from_millis(200);

    async fn acquire_shared_pending_with_wait(
        &self,
        wait_until: tokio::time::Instant,
    ) -> Result<tokio::sync::OwnedSemaphorePermit> {
        tokio::time::timeout_at(wait_until, self.admission.clone().acquire_owned())
            .await
            .map_err(|_| self.pending_capacity_error())?
            .map_err(|_| self.pending_capacity_error())
    }

    async fn delete_admission_slow(
        &self,
        deadline: tokio::time::Instant,
    ) -> Result<Tracked<PendingPermit>> {
        let tenant_pending = match &self.tenant_fairness {
            Some(fairness) => fairness
                .try_acquire_pending()
                .map_err(|()| self.pending_capacity_error())?,
            None => None,
        };
        let lane = self
            .acquire_lane_at(deadline, None, || Error::UnknownOutcome)
            .await?;
        let pending = match self.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(tokio::sync::TryAcquireError::NoPermits)
                if lane.is_some() && current_pending_lane() == PendingLane::Background =>
            {
                let until =
                    deadline.min(tokio::time::Instant::now() + Self::BACKGROUND_ADMISSION_WAIT);
                self.acquire_shared_pending_with_wait(until).await?
            }
            Err(_) => return Err(self.pending_capacity_error()),
        };
        Ok(self.admission_trace.pending(PendingPermit {
            _pending: pending,
            _lane: lane,
            _tenant_pending: tenant_pending,
        }))
    }

    async fn put_admission(
        &self,
        deadline: tokio::time::Instant,
        key: &str,
    ) -> Result<Tracked<PendingPermit>> {
        if let Ok(permit) = self.try_pending_no_refusal() {
            return Ok(permit);
        }
        Box::pin(self.put_admission_slow(deadline, key)).await
    }

    async fn put_admission_slow(
        &self,
        deadline: tokio::time::Instant,
        key: &str,
    ) -> Result<Tracked<PendingPermit>> {
        let tenant_pending = match &self.tenant_fairness {
            Some(fairness) => fairness
                .try_acquire_pending()
                .map_err(|()| self.pending_capacity_error())?,
            None => None,
        };
        let query_wait_until = current_snapshot_pending_wait()
            .filter(|w| !w.is_zero())
            .map(|w| deadline.min(tokio::time::Instant::now() + w));
        let lane = self
            .acquire_lane_at(deadline, query_wait_until, || Error::UnknownOutcome)
            .await?;
        let pending = match self.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(tokio::sync::TryAcquireError::NoPermits) if lane.is_some() => {
                if self.checkpoint_waiter.is_some()
                    && let Some(operation) = self.checkpoint_pressure_operation(key, true)
                {
                    self.wait_checkpoint(
                        deadline,
                        operation,
                        self.admission.clone().acquire_owned(),
                    )
                    .await?
                } else {
                    match current_pending_lane() {
                        PendingLane::Background => {
                            let until = deadline
                                .min(tokio::time::Instant::now() + Self::BACKGROUND_ADMISSION_WAIT);
                            self.acquire_shared_pending_with_wait(until).await?
                        }
                        PendingLane::Query | PendingLane::Priority => {
                            return Err(self.pending_capacity_error());
                        }
                    }
                }
            }
            Err(tokio::sync::TryAcquireError::NoPermits) => {
                let operation = self
                    .checkpoint_pressure_operation(key, true)
                    .ok_or_else(|| self.pending_capacity_error())?;
                self.wait_checkpoint(deadline, operation, self.admission.clone().acquire_owned())
                    .await?
            }
            Err(_) => return Err(self.pending_capacity_error()),
        };
        Ok(self.admission_trace.pending(PendingPermit {
            _pending: pending,
            _lane: lane,
            _tenant_pending: tenant_pending,
        }))
    }

    async fn get_admission(
        &self,
        deadline: tokio::time::Instant,
        key: &str,
    ) -> Result<Tracked<PendingPermit>> {
        if let Ok(permit) = self.try_pending_no_refusal() {
            return Ok(permit);
        }
        Box::pin(self.get_admission_slow(deadline, key)).await
    }

    async fn get_admission_slow(
        &self,
        deadline: tokio::time::Instant,
        key: &str,
    ) -> Result<Tracked<PendingPermit>> {
        let capacity = || self.pending_capacity_error();
        let query_wait = current_snapshot_pending_wait();
        let query_wait_until = query_wait
            .filter(|w| !w.is_zero())
            .map(|w| deadline.min(tokio::time::Instant::now() + w));
        let tenant_wait_until = query_wait_until.unwrap_or_else(|| {
            deadline.min(tokio::time::Instant::now() + Duration::from_millis(250))
        });
        let tenant_pending = match &self.tenant_fairness {
            // Only Query operations park in `pending_waiters`; Priority GETs never queue behind Query fan-out.
            Some(fairness) if current_pending_lane() == PendingLane::Query => fairness
                .acquire_pending_at(tenant_wait_until)
                .await
                .map_err(|()| capacity())?,
            Some(fairness) => fairness.try_acquire_pending().map_err(|()| capacity())?,
            None => None,
        };
        let lane = self
            .acquire_lane_at(deadline, query_wait_until, capacity)
            .await?;
        if let Some(reserved) = &self.checkpoint_pending
            && with_active_io_context(|ctx| {
                ctx.checkpoint_build
                    .as_ref()
                    .is_some_and(|(id, _)| s3v_format::layout::slot_ordinal(id, key).is_ok())
            })
            .unwrap_or(false)
            && let Ok(permit) = reserved.permit.clone().try_acquire_owned()
        {
            use std::sync::atomic::Ordering::Relaxed;
            reserved.grants.fetch_add(1, Relaxed);
            if self.admission.available_permits() == 0 {
                reserved.general_full_at_grant.fetch_add(1, Relaxed);
            }
            return Ok(self.admission_trace.pending(PendingPermit {
                _pending: permit,
                _lane: lane,
                _tenant_pending: tenant_pending,
            }));
        }
        match self.admission.clone().try_acquire_owned() {
            Ok(permit) => {
                return Ok(self.admission_trace.pending(PendingPermit {
                    _pending: permit,
                    _lane: lane,
                    _tenant_pending: tenant_pending,
                }));
            }
            Err(tokio::sync::TryAcquireError::Closed) => return Err(capacity()),
            Err(tokio::sync::TryAcquireError::NoPermits) => {}
        }
        if self.checkpoint_waiter.is_some()
            && let Some(operation) = self.checkpoint_pressure_operation(key, false)
        {
            let permit = self
                .wait_checkpoint(deadline, operation, self.admission.clone().acquire_owned())
                .await?;
            return Ok(self.admission_trace.pending(PendingPermit {
                _pending: permit,
                _lane: lane,
                _tenant_pending: tenant_pending,
            }));
        }
        if lane.is_some() {
            let until = match current_pending_lane() {
                PendingLane::Background => {
                    deadline.min(tokio::time::Instant::now() + Self::BACKGROUND_ADMISSION_WAIT)
                }
                // Query only paces on `query_pending`; never contend on `self.admission` / `snapshot_waiters` against Priority.
                PendingLane::Query | PendingLane::Priority => return Err(capacity()),
            };
            let permit = self.acquire_shared_pending_with_wait(until).await?;
            return Ok(self.admission_trace.pending(PendingPermit {
                _pending: permit,
                _lane: lane,
                _tenant_pending: tenant_pending,
            }));
        }
        if let Some(operation) = self.checkpoint_pressure_operation(key, false)
            && query_wait.is_none()
        {
            let permit = self
                .wait_checkpoint(deadline, operation, self.admission.clone().acquire_owned())
                .await?;
            return Ok(self.admission_trace.pending(PendingPermit {
                _pending: permit,
                _lane: lane,
                _tenant_pending: tenant_pending,
            }));
        }
        let wait = query_wait.ok_or_else(capacity)?;
        let _waiter = self
            .snapshot_waiters
            .try_acquire()
            .map_err(|_| capacity())?;
        let until =
            query_wait_until.unwrap_or_else(|| deadline.min(tokio::time::Instant::now() + wait));
        let permit = self.acquire_shared_pending_with_wait(until).await?;
        Ok(self.admission_trace.pending(PendingPermit {
            _pending: permit,
            _lane: lane,
            _tenant_pending: tenant_pending,
        }))
    }

    fn inspect_cipher(&self, encoded: &[u8]) -> Result<crate::CipherIdentity> {
        self.inspect.ok_or_else(|| {
            Error::Invalid("ciphertext header inspection is not configured".into())
        })?(encoded)
    }

    fn validate_recovered_ciphertext(
        &self,
        id: &IndexId,
        reference: &ObjectRef,
        encoded: &[u8],
    ) -> Result<Path> {
        let path = deletion_path(id, reference)?;
        if encoded.len() as u64 != reference.bytes || checksum(encoded) != reference.sha256 {
            return Err(Error::Corrupt("recovered ciphertext identity".into()));
        }
        let info = self.inspect_cipher(encoded)?;
        if info.index != *id || info.object_key != reference.key {
            return Err(Error::Corrupt("recovered ciphertext scope".into()));
        }
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutPayload, PutResult, memory::InMemory,
    };

    #[tokio::test]
    async fn list_prefix_page_paginates_peeks_has_more_and_fails_closed_on_stream_error() {
        let backend = Arc::new(InMemory::new());
        for i in 0..5u8 {
            let path = Path::from(format!("v1/tenants/t/indexes/i/checkpoints/u-{i}/manifest"));
            backend
                .put(&path, Bytes::from_static(b"data").into())
                .await
                .unwrap();
        }
        let store = ObjectStoreBlob::new(backend.clone());
        let prefix = Path::from("v1/tenants/t/indexes/i/checkpoints");

        let p1 = store.list_prefix_page(&prefix, None, 2).await.unwrap();
        assert_eq!(p1.entries.len(), 2);
        assert!(p1.has_more);

        let p2 = store
            .list_prefix_page(&prefix, Some(&p1.entries[1].location), 2)
            .await
            .unwrap();
        assert_eq!(p2.entries.len(), 2);
        assert!(p2.has_more);

        let p3 = store
            .list_prefix_page(&prefix, Some(&p2.entries[1].location), 2)
            .await
            .unwrap();
        assert_eq!(p3.entries.len(), 1);
        assert!(!p3.has_more);

        // Zero max_entries peeks one entry without consuming it.
        let p0 = store.list_prefix_page(&prefix, None, 0).await.unwrap();
        assert!(p0.entries.is_empty());
        assert!(p0.has_more);

        // Stream error on peeked extra entry fails closed.
        #[derive(Debug)]
        struct ErrorOnThirdStore(Arc<InMemory>);
        impl std::fmt::Display for ErrorOnThirdStore {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "ErrorOnThirdStore")
            }
        }
        #[async_trait]
        impl ObjectStore for ErrorOnThirdStore {
            async fn put_opts(
                &self,
                l: &Path,
                p: PutPayload,
                o: PutOptions,
            ) -> object_store::Result<PutResult> {
                self.0.put_opts(l, p, o).await
            }
            async fn put_multipart_opts(
                &self,
                l: &Path,
                o: PutMultipartOptions,
            ) -> object_store::Result<Box<dyn MultipartUpload>> {
                self.0.put_multipart_opts(l, o).await
            }
            async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<GetResult> {
                self.0.get_opts(l, o).await
            }
            fn delete_stream(
                &self,
                locs: futures::stream::BoxStream<'static, object_store::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
                self.0.delete_stream(locs)
            }
            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
                self.0
                    .list(prefix)
                    .enumerate()
                    .map(|(idx, item)| {
                        if idx == 2 {
                            Err(object_store::Error::Generic {
                                store: "ErrorOnThirdStore",
                                source: Box::new(std::io::Error::other("injected stream err")),
                            })
                        } else {
                            item
                        }
                    })
                    .boxed()
            }
            async fn list_with_delimiter(
                &self,
                p: Option<&Path>,
            ) -> object_store::Result<ListResult> {
                self.0.list_with_delimiter(p).await
            }
            async fn copy_opts(
                &self,
                f: &Path,
                t: &Path,
                o: CopyOptions,
            ) -> object_store::Result<()> {
                self.0.copy_opts(f, t, o).await
            }
        }

        let fail_store = ObjectStoreBlob::new(Arc::new(ErrorOnThirdStore(backend)));
        assert!(fail_store.list_prefix_page(&prefix, None, 2).await.is_err());
    }

    #[tokio::test]
    async fn delete_global_tree_orphan_validates_scope_head_key_and_grace() {
        let backend = Arc::new(InMemory::new());
        let store = ObjectStoreBlob::new(backend.clone());
        let tenant = "tenant-a";
        let logical_index = "idx-a";
        let uuid = uuid::Uuid::new_v4();
        let head_key = format!("v1/tenants/{tenant}/global-trees/{logical_index}/head");
        let valid_key =
            format!("v1/tenants/{tenant}/global-trees/{logical_index}/{uuid}/l0-centers/0");
        let other_idx_key = format!("v1/tenants/{tenant}/global-trees/idx-other/{uuid}/manifest");

        for key in [&head_key, &valid_key, &other_idx_key] {
            backend
                .put(&Path::from(key.as_str()), Bytes::from_static(b"obj").into())
                .await
                .unwrap();
        }
        let meta = backend.head(&Path::from(valid_key.clone())).await.unwrap();
        let last_ms = u64::try_from(meta.last_modified.timestamp_millis()).unwrap();
        let aged_now_ms = last_ms + ORPHAN_GRACE_MS + 1_000;

        // Reject /head, cross-index scope, non-canonical key, and young object.
        assert!(
            store
                .delete_global_tree_orphan(tenant, logical_index, &head_key, aged_now_ms, last_ms)
                .await
                .is_err()
        );
        assert!(
            store
                .delete_global_tree_orphan(
                    tenant,
                    logical_index,
                    &other_idx_key,
                    aged_now_ms,
                    last_ms
                )
                .await
                .is_err()
        );
        assert!(
            store
                .delete_global_tree_orphan(
                    tenant,
                    logical_index,
                    &format!(
                        "v1/tenants/{tenant}/global-trees/{logical_index}/not-a-uuid/manifest"
                    ),
                    aged_now_ms,
                    last_ms
                )
                .await
                .is_err()
        );
        assert!(
            store
                .delete_global_tree_orphan(
                    tenant,
                    logical_index,
                    &valid_key,
                    last_ms + ORPHAN_GRACE_MS - 1,
                    last_ms
                )
                .await
                .is_err()
        );

        // Aged valid artifact deletes cleanly and is idempotent if already absent.
        store
            .delete_global_tree_orphan(tenant, logical_index, &valid_key, aged_now_ms, last_ms)
            .await
            .unwrap();
        assert!(backend.head(&Path::from(valid_key.clone())).await.is_err());
        store
            .delete_global_tree_orphan(tenant, logical_index, &valid_key, aged_now_ms, last_ms)
            .await
            .unwrap();
        assert!(backend.head(&Path::from(head_key)).await.is_ok());
        assert!(backend.head(&Path::from(other_idx_key)).await.is_ok());
    }

    #[tokio::test]
    async fn delete_freshness_bitmap_orphan_validates_scope_head_key_and_grace() {
        let backend = Arc::new(InMemory::new());
        let store = ObjectStoreBlob::new(backend.clone());
        let tenant = "tenant-a";
        let logical_index = "idx-a";
        let uuid = uuid::Uuid::new_v4();
        let head_key =
            format!("v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/head");
        let valid_key = format!(
            "v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/{:020}/{uuid}",
            7u64
        );
        let other_idx_key = format!(
            "v1/tenants/{tenant}/indexes/idx-other/snapshot-freshness/bitmaps/{:020}/{uuid}",
            7u64
        );
        let short_epoch_key = format!(
            "v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/7/{uuid}"
        );
        let bad_uuid_key = format!(
            "v1/tenants/{tenant}/indexes/{logical_index}/snapshot-freshness/bitmaps/{:020}/not-a-uuid",
            7u64
        );
        let nested_key = format!("{valid_key}/extra");

        for key in [
            &head_key,
            &valid_key,
            &other_idx_key,
            &short_epoch_key,
            &bad_uuid_key,
            &nested_key,
        ] {
            backend
                .put(&Path::from(key.as_str()), Bytes::from_static(b"obj").into())
                .await
                .unwrap();
        }
        let meta = backend.head(&Path::from(valid_key.clone())).await.unwrap();
        let last_ms = u64::try_from(meta.last_modified.timestamp_millis()).unwrap();
        let aged_now_ms = last_ms + ORPHAN_GRACE_MS + 1_000;

        for (label, bad_key) in [
            ("head", head_key.as_str()),
            ("other_idx", other_idx_key.as_str()),
            ("short_epoch", short_epoch_key.as_str()),
            ("bad_uuid", bad_uuid_key.as_str()),
            ("nested", nested_key.as_str()),
        ] {
            assert!(
                store
                    .delete_freshness_bitmap_orphan(
                        tenant,
                        logical_index,
                        bad_key,
                        aged_now_ms,
                        last_ms,
                    )
                    .await
                    .is_err(),
                "expected rejection for {label}"
            );
        }

        // Below grace period must fail closed.
        assert!(
            store
                .delete_freshness_bitmap_orphan(
                    tenant,
                    logical_index,
                    &valid_key,
                    last_ms + ORPHAN_GRACE_MS - 1,
                    last_ms,
                )
                .await
                .is_err()
        );
        assert!(backend.head(&Path::from(valid_key.clone())).await.is_ok());

        // Aged valid bitmap deletes cleanly and is idempotent if already absent.
        store
            .delete_freshness_bitmap_orphan(tenant, logical_index, &valid_key, aged_now_ms, last_ms)
            .await
            .unwrap();
        assert!(backend.head(&Path::from(valid_key.clone())).await.is_err());
        store
            .delete_freshness_bitmap_orphan(tenant, logical_index, &valid_key, aged_now_ms, last_ms)
            .await
            .unwrap();
        assert!(backend.head(&Path::from(head_key)).await.is_ok());
        assert!(backend.head(&Path::from(other_idx_key)).await.is_ok());
    }
}
