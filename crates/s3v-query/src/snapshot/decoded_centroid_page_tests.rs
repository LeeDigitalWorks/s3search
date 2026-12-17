use super::{
    centroid_page_scratch_tests::{NoopFactory, NoopRead, Pages},
    *,
};
use s3v_format::checkpoint::PackedRecordsStats;

fn cache_fixture(
    page_count: usize,
) -> (
    SnapshotCache,
    Pages,
    CheckpointKey,
    SharedDecodedCentroidPageBudget,
) {
    let mut cache = SnapshotCache::new(0, Arc::new(NoopFactory), Arc::new(UnitObserver));
    let budget =
        SharedDecodedCentroidPageBudget::with_capacity(4096, Arc::new(UnitObserver)).unwrap();
    cache
        .set_decoded_centroid_page_budget(budget.clone())
        .unwrap();
    let key = CheckpointKey::new(
        IndexId {
            tenant: "synthetic".into(),
            index: "decoded-pages".into(),
        },
        IndexSchema {
            version: 1,
            dimension: 2,
            metric: Metric::Euclidean,
        },
        ManifestRef {
            format_version: 1,
            generation: 1,
            indexed_through: 1,
            object: ObjectRef {
                key: "manifest".into(),
                bytes: 1,
                sha256: "manifest".into(),
            },
        },
    );
    (cache, Pages::new(page_count), key, budget)
}

fn page_reference(page: usize) -> ObjectRef {
    ObjectRef {
        key: format!("page-{page}"),
        bytes: 1,
        sha256: format!("page-{page}"),
    }
}

async fn fetch_test_page(
    cache: &SnapshotCache,
    pages: &Pages,
    key: &CheckpointKey,
    ordinal: usize,
) -> Result<TrackedArc<CentroidPageData>> {
    cache
        .centroid_page(&NoopRead, pages, key, page_reference(ordinal))
        .await
}

fn guarded_page(budget: &SharedDecodedCentroidPageBudget, key: &str) -> (CentroidPageData, usize) {
    let stats = PackedRecordsStats {
        record_count: 1,
        header_bytes: 16,
    };
    let charge = std::mem::size_of::<VersionedDocument>() + 32 + std::mem::size_of::<f32>();
    let record = VersionedDocument {
        sequence: 1,
        document: s3v_proto::Document {
            key: key.into(),
            vector: vec![1.0],
            text: None,
            metadata: BTreeMap::new(),
        },
    };
    let reservation = budget.retain_records(stats, 1).unwrap();
    (
        CentroidPageData::from_reserved_records(vec![record], 1, reservation),
        charge,
    )
}

#[test]
fn decoded_page_outlives_cache_eviction_until_last_arc() {
    let budget =
        SharedDecodedCentroidPageBudget::with_capacity(4096, Arc::new(UnitObserver)).unwrap();
    let cache = ReadCache::<usize, CentroidPageData>::new(1);
    let (data, charge) = guarded_page(&budget, "retained");
    let page = cache.remember(1, data, 1);
    let borrowed = page.clone();
    assert_eq!(budget.reserved_bytes(), charge);
    cache.remember(2, CentroidPageData::from_records(Vec::new(), 1), 1);
    assert!(cache.get(&1).is_none());
    assert_eq!(budget.reserved_bytes(), charge);
    drop(cache);
    assert_eq!(borrowed.records[0].document.key, "retained");
    drop(page);
    assert_eq!(budget.reserved_bytes(), charge);
    drop(borrowed);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test]
async fn cancelled_page_initializer_drains_and_retry_shares_one_guard() {
    let budget =
        SharedDecodedCentroidPageBudget::with_capacity(4096, Arc::new(UnitObserver)).unwrap();
    let flight = Arc::new(tokio::sync::OnceCell::<Arc<CentroidPageData>>::new());
    let (data, charge) = guarded_page(&budget, "cancelled");
    assert_eq!(budget.reserved_bytes(), charge);
    {
        let pending = flight.get_or_try_init(|| async {
            let _data = data;
            futures::future::pending::<Result<Arc<CentroidPageData>>>().await
        });
        tokio::pin!(pending);
        assert!(futures::poll!(&mut pending).is_pending());
        assert_eq!(budget.reserved_bytes(), charge);
    }
    assert_eq!(budget.reserved_bytes(), 0);
    assert!(flight.get().is_none());

    let retry_budget = budget.clone();
    let (data, charge) = guarded_page(&retry_budget, "retry");
    let page = flight
        .get_or_try_init(|| async { Ok::<_, Error>(Arc::new(data)) })
        .await
        .unwrap()
        .clone();
    assert_eq!(budget.reserved_bytes(), charge);
    assert_eq!(retry_budget.reserved_bytes(), charge);
    assert!(budget.shares_budget_with(&retry_budget));
    drop(flight);
    assert_eq!(budget.reserved_bytes(), charge);
    assert_eq!(page.records[0].document.key, "retry");
    drop(page);
    assert_eq!(budget.reserved_bytes(), 0);
}

#[tokio::test]
async fn cache_cancellation_after_reservation_drains_before_retry() {
    let (cache, pages, key, budget) = cache_fixture(1);
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    pages.gate_budgeted_read(release_rx);
    {
        let pending = fetch_test_page(&cache, &pages, &key, 0);
        tokio::pin!(pending);
        assert!(futures::poll!(&mut pending).is_pending());
        assert!(pages.budget_read_waiting());
        let charge = budget.reserved_bytes();
        assert!(
            charge > 0,
            "the gate must hold an actual decoded-page reservation"
        );
        assert_eq!(cache.centroid_reads.available_permits(), 3);
    }
    assert_eq!(budget.reserved_bytes(), 0);
    assert_eq!(cache.centroid_reads.available_permits(), 4);

    let page = fetch_test_page(&cache, &pages, &key, 0).await.unwrap();
    assert!(budget.reserved_bytes() > 0);
    assert_eq!(pages.read_count(), 2);
    assert_eq!(page.records[0].document.key, "record-0");
    drop(page);
    assert_eq!(budget.reserved_bytes(), 0);
    drop(cache);
    drop(release_tx);
}

#[tokio::test]
async fn cache_hits_share_one_owner_and_eviction_preserves_outstanding_pages() {
    let (mut cache, pages, key, budget) = cache_fixture(2);
    cache.centroid_pages.budget = pages.cache_charge(0);
    let first = fetch_test_page(&cache, &pages, &key, 0).await.unwrap();
    let charge = budget.reserved_bytes();
    assert!(charge > 0);
    let hit = fetch_test_page(&cache, &pages, &key, 0).await.unwrap();
    assert!(TrackedArc::ptr_eq(&first, &hit));
    assert_eq!(pages.read_count(), 1);
    assert_eq!(budget.reserved_bytes(), charge);
    drop(hit);

    let second = fetch_test_page(&cache, &pages, &key, 1).await.unwrap();
    let first_key = CheckpointPageKey {
        checkpoint: Arc::new(key),
        object: page_reference(0),
    };
    assert!(cache.centroid_pages.get(&first_key).is_none());
    assert_eq!(pages.read_count(), 2);
    assert_eq!(budget.reserved_bytes(), 2 * charge);
    assert_eq!(first.records[0].document.key, "record-0");
    drop(first);
    assert_eq!(budget.reserved_bytes(), charge);
    drop(second);
    assert_eq!(budget.reserved_bytes(), charge);
    drop(cache);
    assert_eq!(budget.reserved_bytes(), 0);
}
