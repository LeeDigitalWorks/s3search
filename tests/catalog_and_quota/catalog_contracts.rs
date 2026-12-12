use s3search::{
    Error, Result,
    catalog::{Catalog, CatalogError, ListRequest, MAX_CATALOG_ITEMS, MemoryCatalog},
    metadata::{Clock, CommitRequest, Metadata, memory::MemoryMetadata},
    model::*,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tokio::sync::{Mutex, Semaphore};
struct FixedClock;
impl Clock for FixedClock {
    fn now_ms(&self) -> Result<u64> {
        Ok(1_700_000_000_123)
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    }
}
async fn contract(c: Arc<dyn Catalog>, metadata: Arc<dyn Metadata>) {
    assert!(
        c.list_buckets("empty", ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );
    let bucket = c.create_bucket("tenant", "alpha").await.unwrap();
    assert_eq!(bucket.created_at_ms, 1_700_000_000_123);
    assert_eq!(c.create_bucket("tenant", "alpha").await.unwrap(), bucket);
    assert_eq!(c.get_bucket("tenant", "alpha").await.unwrap(), bucket);
    assert!(matches!(
        c.get_bucket("other", "alpha").await,
        Err(CatalogError::NotFound)
    ));
    let other = c.create_bucket("other", "alpha").await.unwrap();
    assert_ne!(bucket.id, other.id);
    let index = c
        .create_index("tenant", "alpha", "alpha.index", &schema())
        .await
        .unwrap();
    assert_eq!(index.id.tenant, "tenant");
    assert_ne!(index.id.index, index.name);
    assert_eq!(metadata.schema(&index.id).await.unwrap(), schema());
    assert_eq!(
        c.get_index("tenant", "alpha", "alpha.index").await.unwrap(),
        index
    );
    assert_eq!(
        c.create_index("tenant", "alpha", "alpha.index", &schema())
            .await
            .unwrap(),
        index
    );
    let mut changed = schema();
    changed.dimension = 3;
    assert!(matches!(
        c.create_index("tenant", "alpha", "alpha.index", &changed)
            .await,
        Err(CatalogError::Conflict)
    ));
    assert_eq!(metadata.schema(&index.id).await.unwrap(), schema());
    assert!(matches!(
        c.get_index("other", "alpha", "alpha.index").await,
        Err(CatalogError::NotFound)
    ));
    let barrier = tokio::sync::Barrier::new(2);
    let s = schema();
    let (a, b) = tokio::join!(
        async {
            barrier.wait().await;
            c.create_index("tenant", "alpha", "concurrent", &s).await
        },
        async {
            barrier.wait().await;
            c.create_index("tenant", "alpha", "concurrent", &s).await
        }
    );
    assert_eq!(a.unwrap(), b.unwrap());
    let writers = futures::future::join_all(
        (0..32).map(|_| metadata.ensure_api_writer(&index.id, "api_owner")),
    )
    .await;
    let token = writers[0].as_ref().unwrap().clone();
    assert_eq!(token.epoch, 1);
    for writer in writers {
        assert_eq!(writer.unwrap(), token);
    }
    assert!(matches!(
        metadata.ensure_api_writer(&index.id, "another_api").await,
        Err(Error::Fenced)
    ));
    metadata
        .claim_writer(&index.id, "native_admin")
        .await
        .unwrap();
    assert!(matches!(
        metadata.ensure_api_writer(&index.id, "api_owner").await,
        Err(Error::Fenced)
    ));
    let restored = metadata.claim_writer(&index.id, "api_owner").await.unwrap();
    assert_eq!(
        metadata
            .ensure_api_writer(&index.id, "api_owner")
            .await
            .unwrap(),
        restored
    );
    for name in ["alpha", "bravo", "charlie"] {
        c.create_bucket("pages", name).await.unwrap();
    }
    let p = c
        .list_buckets(
            "pages",
            ListRequest {
                max_results: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(p.items[0].name, "alpha");
    let t = p.next_token.unwrap();
    assert!(t.len() <= 512);
    let p2 = c
        .list_buckets(
            "pages",
            ListRequest {
                max_results: 1,
                next_token: Some(&t),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(p2.items[0].name, "bravo");
    let t2 = p2.next_token.unwrap();
    let p3 = c
        .list_buckets(
            "pages",
            ListRequest {
                max_results: 1,
                next_token: Some(&t2),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(p3.items[0].name, "charlie");
    assert!(p3.next_token.is_none());
    assert!(matches!(
        c.list_buckets(
            "other",
            ListRequest {
                next_token: Some(&t),
                ..Default::default()
            }
        )
        .await,
        Err(CatalogError::Invalid(_))
    ));
    assert!(matches!(
        c.list_buckets(
            "pages",
            ListRequest {
                prefix: "a",
                next_token: Some(&t),
                ..Default::default()
            }
        )
        .await,
        Err(CatalogError::Invalid(_))
    ));
    let mut tampered = t.clone().into_bytes();
    let last = tampered.last_mut().unwrap();
    *last = if *last == b'a' { b'b' } else { b'a' };
    let tampered = String::from_utf8(tampered).unwrap();
    assert!(matches!(
        c.list_buckets(
            "pages",
            ListRequest {
                next_token: Some(&tampered),
                ..Default::default()
            }
        )
        .await,
        Err(CatalogError::Invalid(_))
    ));
    c.create_bucket("pages", "aardvark").await.unwrap();
    assert!(matches!(
        c.list_buckets(
            "pages",
            ListRequest {
                next_token: Some(&t),
                ..Default::default()
            }
        )
        .await,
        Err(CatalogError::StalePage)
    ));
    for name in ["alpha.one", "alpha.two", "other.name"] {
        c.create_index("tenant", "alpha", name, &schema())
            .await
            .unwrap();
    }
    let first = c
        .list_indexes(
            "tenant",
            "alpha",
            ListRequest {
                prefix: "alpha.",
                max_results: 1,
                next_token: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(first.items[0].name, "alpha.index");
    let t = first.next_token.unwrap();
    let second = c
        .list_indexes(
            "tenant",
            "alpha",
            ListRequest {
                prefix: "alpha.",
                max_results: 500,
                next_token: Some(&t),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        second
            .items
            .iter()
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>(),
        vec!["alpha.one", "alpha.two"]
    );
    assert!(second.next_token.is_none());
    c.create_index("tenant", "alpha", "alpha.aaa", &schema())
        .await
        .unwrap();
    assert!(matches!(
        c.list_indexes(
            "tenant",
            "alpha",
            ListRequest {
                prefix: "alpha.",
                max_results: 1,
                next_token: Some(&t)
            }
        )
        .await,
        Err(CatalogError::StalePage)
    ));
}
#[tokio::test]
async fn memory_catalog_scope_schema_pagination_and_writer_reuse() {
    let m = Arc::new(MemoryMetadata::new());
    contract(
        Arc::new(MemoryCatalog::with_clock(m.clone(), Arc::new(FixedClock))),
        m,
    )
    .await;
}
#[tokio::test]
async fn naming_and_page_boundaries_fail_before_mutation() {
    use s3search::catalog::{validate_bucket_name, validate_index_name};
    for (name, index, valid) in [
        ("abc", false, true),
        ("a-b", false, true),
        ("123", false, true),
        ("a.b", false, false),
        ("a.b", true, true),
        ("Abc", true, false),
        ("-ab", false, false),
        ("ab-", true, false),
        ("ab", true, false),
        ("åbc", true, false),
        ("a_b", true, false),
    ] {
        let result = if index {
            validate_index_name(name)
        } else {
            validate_bucket_name(name)
        };
        assert_eq!(result.is_ok(), valid, "case {name} index={index}");
    }
    assert!(validate_bucket_name(&"a".repeat(63)).is_ok());
    assert!(validate_index_name(&"a".repeat(64)).is_err());
    let m = Arc::new(MemoryMetadata::new());
    let c = MemoryCatalog::new(m);
    c.create_bucket("tenant", "alpha").await.unwrap();
    for max in [0, 501] {
        assert!(matches!(
            c.list_buckets(
                "tenant",
                ListRequest {
                    max_results: max,
                    ..Default::default()
                }
            )
            .await,
            Err(CatalogError::Invalid(_))
        ));
    }
    for token in ["", "00", "zz", &"a".repeat(513)] {
        assert!(matches!(
            c.list_buckets(
                "tenant",
                ListRequest {
                    next_token: Some(token),
                    ..Default::default()
                }
            )
            .await,
            Err(CatalogError::Invalid(_))
        ));
    }
    let mut invalid = schema();
    invalid.dimension = 0;
    assert!(matches!(
        c.create_index("tenant", "alpha", "index", &invalid).await,
        Err(CatalogError::Invalid(_))
    ));
    assert!(
        c.list_indexes("tenant", "alpha", ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );
}
#[tokio::test]
async fn catalog_capacity_returns_explicit_backpressure() {
    let c = MemoryCatalog::new(Arc::new(MemoryMetadata::new()));
    for n in 0..MAX_CATALOG_ITEMS {
        c.create_bucket("tenant", &format!("bucket-{n:04}"))
            .await
            .unwrap();
    }
    assert!(matches!(
        c.create_bucket("tenant", "overflow").await,
        Err(CatalogError::Capacity)
    ));
    let mut count = 0;
    let mut next = None;
    loop {
        let page = c
            .list_buckets(
                "tenant",
                ListRequest {
                    max_results: 500,
                    next_token: next.as_deref(),
                    prefix: "",
                },
            )
            .await
            .unwrap();
        count += page.items.len();
        next = page.next_token;
        if next.is_none() {
            break;
        }
    }
    assert_eq!(count, MAX_CATALOG_ITEMS);
}
struct BlockingCreate {
    inner: MemoryMetadata,
    block: AtomicBool,
    entered: Semaphore,
    ids: Mutex<Vec<IndexId>>,
}
#[async_trait::async_trait]
impl Metadata for BlockingCreate {
    async fn create_index(&self, id: &IndexId, s: &IndexSchema) -> Result<()> {
        self.ids.lock().await.push(id.clone());
        self.inner.create_index(id, s).await?;
        if self.block.swap(false, Ordering::SeqCst) {
            self.entered.add_permits(1);
            std::future::pending::<()>().await;
        }
        Ok(())
    }
    async fn schema(&self, id: &IndexId) -> Result<IndexSchema> {
        self.inner.schema(id).await
    }
    async fn claim_writer(&self, id: &IndexId, owner: &str) -> Result<WriterToken> {
        self.inner.claim_writer(id, owner).await
    }
    async fn lookup_request(
        &self,
        id: &IndexId,
        request: &str,
        digest: &str,
    ) -> Result<Option<CommitToken>> {
        self.inner.lookup_request(id, request, digest).await
    }
    async fn commit(&self, r: CommitRequest<'_>) -> Result<CommitToken> {
        self.inner.commit(r).await
    }
    async fn snapshot(&self, id: &IndexId) -> Result<Snapshot> {
        self.inner.snapshot(id).await
    }
}
#[tokio::test]
async fn cancelled_memory_creation_reuses_hidden_uuid_and_never_exposes_partial_index() {
    let m = Arc::new(BlockingCreate {
        inner: MemoryMetadata::new(),
        block: AtomicBool::new(true),
        entered: Semaphore::new(0),
        ids: Mutex::new(Vec::new()),
    });
    let c = Arc::new(MemoryCatalog::new(m.clone()));
    c.create_bucket("tenant", "alpha").await.unwrap();
    let task = tokio::spawn({
        let c = c.clone();
        async move { c.create_index("tenant", "alpha", "index", &schema()).await }
    });
    m.entered.acquire().await.unwrap().forget();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert!(matches!(
        c.get_index("tenant", "alpha", "index").await,
        Err(CatalogError::NotFound)
    ));
    assert!(
        c.list_indexes("tenant", "alpha", ListRequest::default())
            .await
            .unwrap()
            .items
            .is_empty()
    );
    let result = c
        .create_index("tenant", "alpha", "index", &schema())
        .await
        .unwrap();
    let ids = m.ids.lock().await;
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1]);
    assert_eq!(result.id, ids[0]);
    assert_eq!(m.schema(&result.id).await.unwrap(), schema());
}
