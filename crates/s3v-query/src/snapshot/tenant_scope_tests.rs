use super::*;

struct DummyFactory;

#[async_trait::async_trait]
impl ProtectedCheckpointFactory for DummyFactory {
    async fn original(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, Option<TextArchiveData>)> {
        unreachable!()
    }
    async fn records(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<(Records, u64)> {
        unreachable!()
    }
    async fn keys(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
        _: &str,
        _: usize,
        _: &BTreeSet<&str>,
    ) -> Result<Records> {
        unreachable!()
    }
    async fn open_view(
        &self,
        _: SnapshotReadRef<'_>,
        _: &IndexId,
        _: &IndexSchema,
        _: &ManifestRef,
    ) -> Result<ProtectedView> {
        unreachable!()
    }
}

struct DummyBatch(Vec<u8>);

impl ProtectedCandidateBatch for DummyBatch {
    fn frames(&self, _: usize) -> Result<Vec<(usize, CandidateFrame<'_>)>> {
        Ok(vec![(
            0,
            CandidateFrame::from_plaintext(&self.0, s3v_index::Encoding::Int8),
        )])
    }
}

struct DummyView;

#[async_trait::async_trait]
impl ProtectedCheckpointView for DummyView {
    fn packed(&self) -> bool {
        true
    }
    fn page_count(&self) -> usize {
        0
    }
    fn page_may_match(&self, _: usize, _: &s3v_filter::Filter) -> bool {
        false
    }
    fn page_identity(&self, _: usize) -> CanonicalPageIdentity<'_> {
        unreachable!()
    }
    fn clusters(&self) -> Option<&[s3v_index::centroid_blocks::Cluster]> {
        None
    }
    fn compact_encoding(&self) -> Option<s3v_index::Encoding> {
        None
    }
    async fn read_page(&self, _: SnapshotReadRef<'_>, _: usize) -> Result<Records> {
        unreachable!()
    }
    async fn read_centroid_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_centroid_page_with_budget(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedDecodedCentroidPageBudget,
    ) -> Result<CentroidPageData> {
        unreachable!()
    }
    async fn read_rerank_page(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
    ) -> Result<Vec<VersionedDocument>> {
        unreachable!()
    }
    async fn read_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: usize,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_rerank_page_with_workspace(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: &SharedCompactWorkspaceBudget,
    ) -> Result<CompactPageRecords> {
        unreachable!()
    }
    async fn read_candidate_batch(
        &self,
        _: SnapshotReadRef<'_>,
        _: &ObjectRef,
        _: s3v_index::Encoding,
    ) -> Result<Arc<dyn ProtectedCandidateBatch>> {
        unreachable!()
    }
}

fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}

fn idx(tenant: &str, index: &str) -> IndexId {
    IndexId {
        tenant: tenant.into(),
        index: index.into(),
    }
}

fn checkpoint_key(id: &IndexId, generation: u64) -> CheckpointKey {
    CheckpointKey::new(
        id.clone(),
        schema(),
        ManifestRef {
            format_version: 1,
            generation,
            indexed_through: generation,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/checkpoints/{generation}/manifest",
                    id.tenant, id.index
                ),
                sha256: "a".repeat(64),
                bytes: 64,
            },
        },
    )
}

fn wal_key(id: &IndexId, seq: u64) -> WalKey {
    WalKey {
        index: id.clone(),
        schema: schema(),
        reference: WalRef {
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/wal/slots/{seq}",
                    id.tenant, id.index
                ),
                sha256: "b".repeat(64),
                bytes: 64,
            },
            token: CommitToken {
                first_sequence: seq,
                last_sequence: seq,
            },
            request_id: format!("req-{seq}"),
            digest: "c".repeat(64),
            slot: Some(seq),
        },
    }
}

fn page_key(cp: CheckpointKey, page: usize) -> CheckpointPageKey {
    CheckpointPageKey {
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/packed-records/{page}",
                cp.index.tenant, cp.index.index
            ),
            sha256: "d".repeat(64),
            bytes: 64,
        },
        checkpoint: Arc::new(cp),
    }
}

fn filtered_key(id: &IndexId, page: usize) -> FilteredPageKey {
    FilteredPageKey {
        index: id.clone(),
        object: ObjectRef {
            key: format!(
                "v1/tenants/{}/indexes/{}/packed-records/{page}",
                id.tenant, id.index
            ),
            sha256: "e".repeat(64),
            bytes: 64,
        },
        schema: schema(),
        watermark: 1,
        first: "a".into(),
        last: "z".into(),
        bytes: 64,
        summary: None,
        filter: Arc::from("f=1"),
    }
}

fn populate_all_caches(
    cache: &SnapshotCache,
    budget: &SharedWalBatchBudget,
    centroids: &s3v_index::Centroids,
    id: &IndexId,
    generation: u64,
    charge: usize,
) -> (
    CheckpointKey,
    CheckpointPageKey,
    WalKey,
    FilteredPageKey,
    replay_cache::ReplayKey,
) {
    let cp = checkpoint_key(id, generation);
    let pk = page_key(cp.clone(), generation as usize);
    let wk = wal_key(id, generation);
    let fk = filtered_key(id, generation as usize);
    let rk = replay_cache::ReplayKey {
        checkpoint: cp.clone(),
        cut: SlotCutIdentity {
            cut_id: format!("cut-{generation}"),
            terminal_slot: generation,
            compaction_generation: 1,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/{}/indexes/{}/cuts/{generation}",
                    id.tenant, id.index
                ),
                sha256: "f".repeat(64),
                bytes: 32,
            },
        },
        cursor: generation,
        wal: vec![wk.reference.clone()],
    };
    let batch = WalBatch {
        format_version: 1,
        index: id.clone(),
        schema_version: 1,
        request_id: wk.reference.request_id.clone(),
        mutations: vec![],
    };
    cache
        .checkpoints
        .remember(cp.clone(), BTreeMap::new(), charge);
    cache
        .packed_manifests
        .remember(cp.clone(), Some(Arc::new(DummyView)), charge);
    cache
        .packed_pages
        .remember(pk.clone(), BTreeMap::new(), charge);
    cache
        .centroids
        .remember(cp.clone(), centroids.clone(), charge);
    cache
        .centroid_directories
        .remember(cp.clone(), Arc::new(DummyView), charge);
    cache.centroid_pages.remember(
        pk.clone(),
        CentroidPageData::from_records(Vec::new(), charge),
        charge,
    );
    cache.compact_candidates.remember(
        pk.clone(),
        CachedCandidateBatch(Arc::new(DummyBatch(Vec::new()))),
        charge,
    );
    cache.compact_rerank_pages.remember(
        pk.clone(),
        crate::snapshot::CachedRerankPage::from_records(BTreeMap::new()),
        charge,
    );
    cache.filtered_pages.remember(
        fk.clone(),
        FilteredPage {
            records: Arc::new(BTreeMap::new()),
            sequences: Vec::new(),
        },
        charge,
    );
    cache.wal.remember(
        wk.clone(),
        budget.retain(batch.clone(), 64).unwrap(),
        charge,
    );
    if let Some(summaries) = &cache.wal_key_summaries {
        WalKeySummary::remember(summaries, &cache.wal, &wk, &batch);
    }
    if let Some(live_wal) = &cache.live_wal {
        live_wal.remember(wk.clone(), Mutex::default(), charge);
    }
    if let Some(replayed) = &cache.replayed {
        replayed.remember(
            rk.clone(),
            replay_cache::ReplayOverlay {
                changed: BTreeSet::new(),
                records: BTreeMap::new(),
            },
            charge,
        );
    }
    (cp, pk, wk, fk, rk)
}

fn build_centroids() -> s3v_index::Centroids {
    let mut records = BTreeMap::new();
    for i in 0..s3v_index::MIN_RECORDS {
        let key = format!("rec-{i:04}");
        records.insert(
            key.clone(),
            VersionedDocument {
                sequence: (i + 1) as u64,
                document: Document {
                    key,
                    vector: vec![(i % 16) as f32, ((i / 16) % 16) as f32],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            },
        );
    }
    s3v_index::Centroids::build(&schema(), &records).unwrap()
}

#[test]
fn per_tenant_budget_evicts_only_noisy_tenant_oldest_entries_preserving_other_tenants() {
    let mut read_cache = ReadCache::<CheckpointKey, usize>::new(1_000);
    read_cache.set_per_tenant_budget(Some(300));
    let a = idx("tenant-a", "idx-1");
    let b = idx("tenant-b", "idx-1");

    // Tenant B inserts 250 bytes first (oldest globally).
    read_cache.remember(checkpoint_key(&b, 1), 1, 250);
    // Tenant A inserts 100 + 100 + 100 = 300 bytes (at cap).
    read_cache.remember(checkpoint_key(&a, 1), 1, 100);
    read_cache.remember(checkpoint_key(&a, 2), 2, 100);
    read_cache.remember(checkpoint_key(&a, 3), 3, 100);
    // Touch tenant A's oldest entry so key 2 becomes tenant A's LRU.
    assert!(read_cache.get(&checkpoint_key(&a, 1)).is_some());

    // Tenant A inserts 150 more bytes: evicts ONLY tenant A's oldest (keys 2 and 3),
    // leaving tenant A at 100 + 150 = 250 <= 300 and keeping tenant B intact!
    read_cache.remember(checkpoint_key(&a, 4), 4, 150);
    assert!(read_cache.get(&checkpoint_key(&b, 1)).is_some());
    assert!(read_cache.get(&checkpoint_key(&a, 1)).is_some());
    assert!(read_cache.get(&checkpoint_key(&a, 2)).is_none());
    assert!(read_cache.get(&checkpoint_key(&a, 3)).is_none());
    assert!(read_cache.get(&checkpoint_key(&a, 4)).is_some());
    assert_eq!(read_cache.bytes(), 500);
    assert_eq!(read_cache.tenant_bytes("tenant-a"), 250);
    assert_eq!(read_cache.tenant_bytes("tenant-b"), 250);

    // Oversized single entry (> per-tenant cap 300) bypasses without evicting A or B.
    read_cache.remember(checkpoint_key(&a, 5), 5, 350);
    assert!(read_cache.get(&checkpoint_key(&a, 5)).is_none());
    assert!(read_cache.get(&checkpoint_key(&a, 1)).is_some());
    assert!(read_cache.get(&checkpoint_key(&b, 1)).is_some());

    // SnapshotCache distributes per-tenant cap across resident sub-caches.
    let mut sc = SnapshotCache::new(1024 * 1024, Arc::new(DummyFactory), Arc::new(UnitObserver));
    sc.set_per_tenant_budget(256 * 1024);
    sc.checkpoints
        .remember(checkpoint_key(&b, 1), BTreeMap::new(), 64 * 1024);
    sc.checkpoints
        .remember(checkpoint_key(&a, 1), BTreeMap::new(), 64 * 1024);
    sc.checkpoints
        .remember(checkpoint_key(&a, 2), BTreeMap::new(), 64 * 1024);
    // checkpoints budget is 512 KiB -> per-tenant cap is 128 KiB; inserting 64 KiB evicts A's #1.
    sc.checkpoints
        .remember(checkpoint_key(&a, 3), BTreeMap::new(), 64 * 1024);
    assert!(sc.checkpoints.get(&checkpoint_key(&b, 1)).is_some());
    assert!(sc.checkpoints.get(&checkpoint_key(&a, 1)).is_none());
    assert!(sc.checkpoints.get(&checkpoint_key(&a, 2)).is_some());
    assert!(sc.checkpoints.get(&checkpoint_key(&a, 3)).is_some());
    assert!(sc.checkpoints.tenant_bytes("tenant-a") <= 128 * 1024);
}

#[test]
fn evict_tenant_clears_all_tenant_caches_and_preserves_other_tenants() {
    let mut cache = SnapshotCache::new_with_replay_cache(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.enable_wal_key_summaries();
    cache.enable_verified_wal_decode_reuse();
    cache.share_checkpoint_loads(true);
    cache.set_per_tenant_budget(4 * 1024 * 1024);

    let observer = Arc::new(UnitObserver);
    let wal_budget = SharedWalBatchBudget::new(observer);
    let centroids = build_centroids();
    let a = idx("tenant-a", "idx-1");
    let b = idx("tenant-b", "idx-1");

    let (a_cp, a_pk, a_wk, a_fk, a_rk) =
        populate_all_caches(&cache, &wal_budget, &centroids, &a, 1, 1024);
    let (b_cp, b_pk, b_wk, b_fk, b_rk) =
        populate_all_caches(&cache, &wal_budget, &centroids, &b, 2, 1024);

    let evicted = cache.evict_tenant("tenant-a");
    assert_eq!(evicted, 13);

    // Tenant A is removed from every resident cache and its tenant_bytes map.
    assert!(cache.checkpoints.get(&a_cp).is_none());
    assert!(cache.packed_manifests.get(&a_cp).is_none());
    assert!(cache.packed_pages.get(&a_pk).is_none());
    assert!(cache.centroids.get(&a_cp).is_none());
    assert!(cache.centroid_directories.get(&a_cp).is_none());
    assert!(cache.centroid_pages.get(&a_pk).is_none());
    assert!(cache.compact_candidates.get(&a_pk).is_none());
    assert!(cache.compact_rerank_pages.get(&a_pk).is_none());
    assert!(cache.filtered_pages.get(&a_fk).is_none());
    assert!(cache.wal.get(&a_wk).is_none());
    assert!(
        cache
            .wal_key_summaries
            .as_ref()
            .unwrap()
            .get(&a_wk)
            .is_none()
    );
    assert!(cache.live_wal.as_ref().unwrap().get(&a_wk).is_none());
    assert!(cache.replayed.as_ref().unwrap().get(&a_rk).is_none());
    assert_eq!(cache.checkpoints.tenant_bytes("tenant-a"), 0);

    // Tenant B remains resident in every cache.
    assert!(cache.checkpoints.get(&b_cp).is_some());
    assert!(cache.packed_manifests.get(&b_cp).is_some());
    assert!(cache.packed_pages.get(&b_pk).is_some());
    assert!(cache.centroids.get(&b_cp).is_some());
    assert!(cache.centroid_directories.get(&b_cp).is_some());
    assert!(cache.centroid_pages.get(&b_pk).is_some());
    assert!(cache.compact_candidates.get(&b_pk).is_some());
    assert!(cache.compact_rerank_pages.get(&b_pk).is_some());
    assert!(cache.filtered_pages.get(&b_fk).is_some());
    assert!(cache.wal.get(&b_wk).is_some());
    assert!(
        cache
            .wal_key_summaries
            .as_ref()
            .unwrap()
            .get(&b_wk)
            .is_some()
    );
    assert!(cache.live_wal.as_ref().unwrap().get(&b_wk).is_some());
    assert!(cache.replayed.as_ref().unwrap().get(&b_rk).is_some());
}

#[test]
fn evict_index_clears_only_target_index_entries() {
    let mut cache = SnapshotCache::new_with_replay_cache(
        8 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.enable_wal_key_summaries();
    cache.enable_verified_wal_decode_reuse();
    cache.share_checkpoint_loads(true);

    let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let centroids = build_centroids();
    let a1 = idx("tenant-a", "idx-1");
    let a2 = idx("tenant-a", "idx-2");
    let b1 = idx("tenant-b", "idx-1");

    let (a1_cp, a1_pk, a1_wk, a1_fk, a1_rk) =
        populate_all_caches(&cache, &wal_budget, &centroids, &a1, 1, 1024);
    let (a2_cp, a2_pk, a2_wk, a2_fk, a2_rk) =
        populate_all_caches(&cache, &wal_budget, &centroids, &a2, 2, 1024);
    let (b1_cp, _, _, _, _) = populate_all_caches(&cache, &wal_budget, &centroids, &b1, 3, 1024);

    let evicted = cache.evict_index(&a1);
    assert_eq!(evicted, 13);

    // tenant-a/idx-1 is gone everywhere.
    assert!(cache.checkpoints.get(&a1_cp).is_none());
    assert!(cache.packed_pages.get(&a1_pk).is_none());
    assert!(cache.compact_candidates.get(&a1_pk).is_none());
    assert!(cache.compact_rerank_pages.get(&a1_pk).is_none());
    assert!(cache.filtered_pages.get(&a1_fk).is_none());
    assert!(cache.wal.get(&a1_wk).is_none());
    assert!(cache.replayed.as_ref().unwrap().get(&a1_rk).is_none());

    // tenant-a/idx-2 and tenant-b/idx-1 remain intact, with exact tenant_bytes accounting.
    assert!(cache.checkpoints.get(&a2_cp).is_some());
    assert!(cache.packed_pages.get(&a2_pk).is_some());
    assert!(cache.filtered_pages.get(&a2_fk).is_some());
    assert!(cache.wal.get(&a2_wk).is_some());
    assert!(cache.replayed.as_ref().unwrap().get(&a2_rk).is_some());
    assert!(cache.checkpoints.get(&b1_cp).is_some());
    assert_eq!(cache.checkpoints.bytes(), 2048);
    assert_eq!(cache.checkpoints.tenant_bytes("tenant-a"), 1024);
    assert_eq!(cache.checkpoints.tenant_bytes("tenant-b"), 1024);
}

#[test]
fn evict_indexes_removes_large_retired_batch_preserving_survivors() {
    let mut cache = SnapshotCache::new_with_replay_cache(
        64 * 1024 * 1024,
        Arc::new(DummyFactory),
        Arc::new(UnitObserver),
        true,
    );
    cache.enable_wal_key_summaries();
    cache.enable_verified_wal_decode_reuse();
    cache.share_checkpoint_loads(true);

    let wal_budget = SharedWalBatchBudget::new(Arc::new(UnitObserver));
    let centroids = build_centroids();
    let retired_ids: Vec<IndexId> = (0..512usize)
        .map(|i| idx("tenant-batch", &format!("retired-{i}")))
        .collect();
    let survivor_ids: Vec<IndexId> = (0..32usize)
        .map(|i| idx("tenant-batch", &format!("survivor-{i}")))
        .collect();

    let mut retired_keys = Vec::with_capacity(retired_ids.len());
    for (i, id) in retired_ids.iter().enumerate() {
        retired_keys.push(populate_all_caches(
            &cache,
            &wal_budget,
            &centroids,
            id,
            i as u64 + 1,
            256,
        ));
    }
    let mut survivor_keys = Vec::with_capacity(survivor_ids.len());
    for (i, id) in survivor_ids.iter().enumerate() {
        survivor_keys.push(populate_all_caches(
            &cache,
            &wal_budget,
            &centroids,
            id,
            1_000 + i as u64,
            256,
        ));
    }

    let count_present = |keys: &[(
        CheckpointKey,
        CheckpointPageKey,
        WalKey,
        FilteredPageKey,
        replay_cache::ReplayKey,
    )]|
     -> usize {
        keys.iter()
            .map(|(cp, pk, wk, fk, rk)| {
                usize::from(cache.checkpoints.get(cp).is_some())
                    + usize::from(cache.packed_manifests.get(cp).is_some())
                    + usize::from(cache.packed_pages.get(pk).is_some())
                    + usize::from(cache.centroids.get(cp).is_some())
                    + usize::from(cache.centroid_directories.get(cp).is_some())
                    + usize::from(cache.centroid_pages.get(pk).is_some())
                    + usize::from(cache.compact_candidates.get(pk).is_some())
                    + usize::from(cache.compact_rerank_pages.get(pk).is_some())
                    + usize::from(cache.filtered_pages.get(fk).is_some())
                    + usize::from(cache.wal.get(wk).is_some())
                    + usize::from(cache.wal_key_summaries.as_ref().unwrap().get(wk).is_some())
                    + usize::from(cache.live_wal.as_ref().unwrap().get(wk).is_some())
                    + usize::from(cache.replayed.as_ref().unwrap().get(rk).is_some())
            })
            .sum()
    };

    let retired_present_before = count_present(&retired_keys);
    let survivor_present_before = count_present(&survivor_keys);
    assert!(
        retired_present_before >= 4_000,
        "expected thousands of populated retired cache entries before eviction, got {retired_present_before}"
    );
    assert_eq!(survivor_present_before, 32 * 13);

    let retired_set: std::collections::HashSet<&IndexId> = retired_ids.iter().collect();
    let evicted = cache.evict_indexes(&retired_set);
    assert_eq!(evicted, retired_present_before);
    assert_eq!(count_present(&retired_keys), 0);
    assert_eq!(count_present(&survivor_keys), 32 * 13);

    for (cp, pk, wk, fk, rk) in &retired_keys {
        assert!(cache.checkpoints.get(cp).is_none());
        assert!(cache.packed_pages.get(pk).is_none());
        assert!(cache.compact_candidates.get(pk).is_none());
        assert!(cache.compact_rerank_pages.get(pk).is_none());
        assert!(cache.filtered_pages.get(fk).is_none());
        assert!(cache.wal.get(wk).is_none());
        assert!(cache.replayed.as_ref().unwrap().get(rk).is_none());
    }
    for (cp, pk, wk, fk, rk) in &survivor_keys {
        assert!(cache.checkpoints.get(cp).is_some());
        assert!(cache.packed_pages.get(pk).is_some());
        assert!(cache.compact_candidates.get(pk).is_some());
        assert!(cache.compact_rerank_pages.get(pk).is_some());
        assert!(cache.filtered_pages.get(fk).is_some());
        assert!(cache.wal.get(wk).is_some());
        assert!(cache.replayed.as_ref().unwrap().get(rk).is_some());
    }
    assert_eq!(cache.checkpoints.bytes(), 32 * 256);
    assert_eq!(cache.checkpoints.tenant_bytes("tenant-batch"), 32 * 256);
}
