//! Exercise real S3 HTTP clients through the production tenant cache, with a loopback origin.
use super::*;
use axum::body::{Body, to_bytes};
use hyper::{
    Request, Response, StatusCode, body::Incoming, server::conn::http1, service::service_fn,
};
use hyper_util::rt::TokioIo;
use std::{collections::BTreeSet, io};
use tokio::{net::TcpListener, sync::Notify, task::JoinHandle, time::timeout};

const DATA: &str = "v1/tenants/hot/indexes/data";

#[derive(Default)]
struct Counts {
    opened: usize,
    closed: BTreeSet<usize>,
    requests: Vec<(String, usize)>,
    committed: Option<bytes::Bytes>,
}

#[derive(Default)]
struct ConditionalOrigin {
    object: Option<(bytes::Bytes, u32)>,
    probe_key: Option<String>,
    puts: Vec<(Option<String>, Option<String>)>,
    accepted_creates: usize,
    rejected_creates: usize,
    accepted_updates: usize,
    rejected_updates: usize,
    reads: usize,
    deletes: usize,
}

struct Origin {
    url: String,
    counts: Arc<Mutex<Counts>>,
    conditional: Arc<Mutex<ConditionalOrigin>>,
    release_body: Arc<Notify>,
    accept: JoinHandle<()>,
}

impl Drop for Origin {
    fn drop(&mut self) {
        self.accept.abort();
    }
}

impl Origin {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let counts = Arc::new(Mutex::new(Counts::default()));
        let release_body = Arc::new(Notify::new());
        let conditional_origin = Arc::new(Mutex::new(ConditionalOrigin::default()));
        let shared = counts.clone();
        let release = release_body.clone();
        let conditional = conditional_origin.clone();
        let accept = tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let id = {
                    let mut counts = shared.lock().unwrap();
                    counts.opened += 1;
                    counts.opened
                };
                let counts = shared.clone();
                let shared = counts.clone();
                let release = release.clone();
                let conditional = conditional.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req| {
                        handle(
                            req,
                            id,
                            shared.clone(),
                            release.clone(),
                            conditional.clone(),
                        )
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await;
                    counts.lock().unwrap().closed.insert(id);
                });
            }
        });
        Self {
            url,
            counts,
            conditional: conditional_origin,
            release_body,
            accept,
        }
    }

    fn build(&self, bucket: String, idle: Option<Duration>) -> Result<ObjectStoreBlob> {
        ObjectStoreBlob::s3_with_pool_options(
            S3Config {
                endpoint: self.url.clone(),
                region: "test".into(),
                bucket,
                access_key_id: "synthetic".into(),
                secret_access_key: "synthetic".into(),
                allow_http: true,
                virtual_hosted_style: false,
            },
            Some(4),
            idle,
        )
    }

    fn connections(&self, method_path: &str) -> Vec<usize> {
        self.counts
            .lock()
            .unwrap()
            .requests
            .iter()
            .filter_map(|(p, id)| (p == method_path).then_some(*id))
            .collect()
    }

    async fn wait_closed(&self, ids: &[usize]) {
        timeout(Duration::from_secs(3), async {
            loop {
                if ids
                    .iter()
                    .all(|id| self.counts.lock().unwrap().closed.contains(id))
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("origin still sees an idle TCP connection");
    }
}

async fn handle(
    req: Request<Incoming>,
    id: usize,
    counts: Arc<Mutex<Counts>>,
    release: Arc<Notify>,
    conditional: Arc<Mutex<ConditionalOrigin>>,
) -> io::Result<Response<Body>> {
    let path = req.uri().path().to_owned();
    let key = format!("{} {path}", req.method());
    let attempt = {
        let mut counts = counts.lock().unwrap();
        counts.requests.push((key.clone(), id));
        counts.requests.iter().filter(|(k, _)| k == &key).count()
    };
    assert!(req.headers().contains_key("authorization"));
    if path.split('/').rev().nth(1) == Some("probe")
        || path.starts_with("/synthetic/s3search-coordination/v1/request-http/hot/requests/index/")
        || (path == "/synthetic"
            && req.method() == hyper::Method::POST
            && req.uri().query() == Some("delete"))
    {
        return handle_conditional_probe(req, conditional, &path).await;
    }
    let response = Response::builder()
        .header("etag", "\"v1\"")
        .header("last-modified", "Wed, 21 Oct 2015 07:28:00 GMT");
    let body = if req.uri().query().is_some_and(|q| q.contains("list-type=2")) {
        Body::from("<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>")
    } else if path.ends_with("/ambiguous") && req.method() == "PUT" {
        assert_eq!(req.headers()["if-none-match"], "*");
        let bytes = to_bytes(Body::new(req.into_body()), 1024).await.unwrap();
        counts.lock().unwrap().committed = Some(bytes);
        // The complete signed conditional write reached the origin. Close before any response.
        return Err(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "drop response after commit",
        ));
    } else if path.ends_with("/ambiguous") {
        Body::from(counts.lock().unwrap().committed.clone().unwrap())
    } else if path.ends_with("/retry") && attempt == 1 {
        return Ok(response
            .status(StatusCode::SERVICE_UNAVAILABLE)
            .body(Body::empty())
            .unwrap());
    } else if path.ends_with("/held") {
        let body = Body::from_stream(stream::once(async move {
            release.notified().await;
            Ok::<_, io::Error>(bytes::Bytes::from_static(b"x"))
        }));
        return Ok(response.header("content-length", "1").body(body).unwrap());
    } else {
        Body::from("x")
    };
    Ok(response.body(body).unwrap())
}

fn router() -> Arc<TenantStorage> {
    let control: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let directory = Arc::new(DirectorySource::new(control.clone(), "directory").unwrap());
    Arc::new(TenantStorage::new(
        directory,
        control,
        "directory".into(),
        "serving".into(),
        "control".into(),
        NonZeroUsize::MIN,
        Default::default(),
    ))
}

fn assignment(tenant: &str) -> TenantAssignment {
    TenantAssignment {
        tenant: tenant.into(),
        bucket: format!("bucket-{tenant}"),
        namespace: "serving".into(),
        revision: 1,
    }
}

async fn read(adapter: &Adapter, key: &str) -> bytes::Bytes {
    adapter
        .get(&ObjectPath::from(key))
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap()
}

#[tokio::test]
async fn spaces_pool_reuse_evict_and_ambiguous_write() {
    let origin = Origin::start().await;
    let router = router();
    let open = |bucket| origin.build(bucket, None);
    drop(router.load_with(&assignment("hot"), open).await.unwrap());
    let reads = Adapter(router.clone(), false);
    let conditional = Adapter(router.clone(), true);
    for _ in 0..3 {
        assert_eq!(&read(&reads, DATA).await[..], b"x");
        assert_eq!(&read(&conditional, DATA).await[..], b"x");
    }
    let sockets = origin.connections(&format!("GET /bucket-hot/{DATA}"));
    let [r, c, r2, c2, r3, c3] = sockets.as_slice() else {
        panic!("six reads expected")
    };
    assert_eq!((r, r), (r2, r3));
    assert_eq!((c, c), (c2, c3));
    assert_ne!(r, c);

    let retry = format!("{DATA}/retry");
    assert_eq!(&read(&reads, &retry).await[..], b"x");
    assert_eq!(
        origin
            .connections(&format!("GET /bucket-hot/{retry}"))
            .len(),
        2
    );

    let held = reads
        .get(&ObjectPath::from(format!("{DATA}/held")))
        .await
        .unwrap();
    assert!(matches!(
        router.load_with(&assignment("quiet"), open).await,
        Err(LookupError::Busy)
    ));
    assert!(router.cached("hot").is_some());
    origin.release_body.notify_one();
    assert_eq!(&held.bytes().await.unwrap()[..], b"x");

    // With no active operation, the next cold tenant evicts hot's two clients.
    drop(router.load_with(&assignment("quiet"), open).await.unwrap());
    origin.wait_closed(&[*r, *c]).await;
    assert!(router.cached("hot").is_none());
    let ambiguous = ObjectPath::from("v1/tenants/quiet/indexes/ambiguous");
    assert!(
        conditional
            .put_opts(
                &ambiguous,
                bytes::Bytes::from_static(b"accepted").into(),
                PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                }
            )
            .await
            .is_err()
    );
    assert_eq!(&read(&reads, ambiguous.as_ref()).await[..], b"accepted");
    assert_eq!(
        origin
            .connections(&format!("PUT /bucket-quiet/{ambiguous}"))
            .len(),
        1
    );
    println!(
        "SPACES_POOL cached_reads=6 ordinary_connections=1 conditional_connections=1 ordinary_503_attempts=2 blocked_evictions=1 evicted_sockets_closed=2 ambiguous_conditional_attempts=1 recovered_value=exact"
    );
}

#[tokio::test]
async fn spaces_pool_reconnect_after_idle_timeout() {
    let origin = Origin::start().await;
    let router = router();
    drop(
        router
            .load_with(&assignment("hot"), |bucket| {
                origin.build(bucket, Some(Duration::from_millis(150)))
            })
            .await
            .unwrap(),
    );
    let reads = Adapter(router.clone(), false);
    let conditional = Adapter(router.clone(), true);
    assert_eq!(&read(&reads, DATA).await[..], b"x");
    assert_eq!(&read(&conditional, DATA).await[..], b"x");
    let key = format!("GET /bucket-hot/{DATA}");
    let first = origin.connections(&key);
    assert_eq!(first.len(), 2);
    assert_ne!(first[0], first[1]);
    origin.wait_closed(&first).await;
    assert!(router.cached("hot").is_some());
    assert_eq!(&read(&reads, DATA).await[..], b"x");
    assert_eq!(&read(&conditional, DATA).await[..], b"x");
    let all = origin.connections(&key);
    assert_eq!(all.into_iter().collect::<BTreeSet<_>>().len(), 4);
    println!(
        "SPACES_POOL idle_timeout_ms=150 cached_tenants=1 idle_sockets_closed=2 reconnected_sockets=2 successful_reads=4"
    );
}

async fn handle_conditional_probe(
    req: Request<Incoming>,
    conditional: Arc<Mutex<ConditionalOrigin>>,
    path: &str,
) -> io::Result<Response<Body>> {
    let (parts, body) = req.into_parts();
    let method = parts.method.clone();
    let prior = parts
        .headers
        .get("if-match")
        .map(|value| value.to_str().unwrap().to_owned());
    let create = parts
        .headers
        .get("if-none-match")
        .map(|value| value.to_str().unwrap().to_owned());
    let payload = if method == hyper::Method::PUT || method == hyper::Method::POST {
        Some(to_bytes(Body::new(body), 8192).await.unwrap())
    } else {
        None
    };
    let (status, body, etag) = {
        let mut state = conditional.lock().unwrap();
        if method == hyper::Method::POST {
            assert_eq!(parts.uri.query(), Some("delete"));
            assert_eq!(parts.headers["content-type"], "application/xml");
            assert!(!parts.headers["content-md5"].is_empty());
            let key = state
                .probe_key
                .clone()
                .expect("a bulk delete must name the probe");
            let expected = format!(
                "<Delete xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><Object><Key>{key}</Key></Object></Delete>"
            );
            assert_eq!(payload.unwrap().as_ref(), expected.as_bytes());
            state.object = None;
            state.deletes += 1;
            return Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/xml")
                .body(Body::from(format!(
                    "<DeleteResult><Deleted><Key>{key}</Key></Deleted></DeleteResult>"
                )))
                .unwrap());
        }
        let key = path
            .strip_prefix("/synthetic/")
            .expect("the conditional fixture requires the synthetic bucket");
        if let Some(existing) = &state.probe_key {
            assert_eq!(existing, key, "the probe must not change object identity");
        } else {
            state.probe_key = Some(key.to_owned());
        }
        if method == hyper::Method::PUT {
            assert_ne!(create.is_some(), prior.is_some());
            state.puts.push((create.clone(), prior.clone()));
            if create.as_deref() == Some("*") {
                if state.object.is_none() {
                    state.object = Some((payload.unwrap(), 1));
                    state.accepted_creates += 1;
                    (StatusCode::OK, Body::empty(), Some(1))
                } else {
                    state.rejected_creates += 1;
                    (
                        StatusCode::PRECONDITION_FAILED,
                        Body::from("<Error><Code>PreconditionFailed</Code></Error>"),
                        state.object.as_ref().map(|(_, version)| *version),
                    )
                }
            } else {
                let prior = prior.expect("a replacement must supply an old ETag");
                let version = state.object.as_ref().map(|(_, version)| *version);
                if version
                    .is_some_and(|version| prior.trim_matches('"') == format!("{version:032x}"))
                {
                    let next_version = version.unwrap() + 1;
                    state.object = Some((payload.unwrap(), next_version));
                    state.accepted_updates += 1;
                    (StatusCode::OK, Body::empty(), Some(next_version))
                } else {
                    state.rejected_updates += 1;
                    (
                        StatusCode::PRECONDITION_FAILED,
                        Body::from("<Error><Code>PreconditionFailed</Code></Error>"),
                        version,
                    )
                }
            }
        } else if method == hyper::Method::GET {
            assert!(prior.is_none() && create.is_none());
            state.reads += 1;
            let (body, version) = state
                .object
                .as_ref()
                .expect("the probe must observe its winning value");
            (StatusCode::OK, Body::from(body.clone()), Some(*version))
        } else if method == hyper::Method::DELETE {
            state.object = None;
            state.deletes += 1;
            (StatusCode::NO_CONTENT, Body::empty(), None)
        } else {
            (StatusCode::METHOD_NOT_ALLOWED, Body::empty(), None)
        }
    };
    let mut response = Response::builder()
        .status(status)
        .header("last-modified", "Wed, 21 Oct 2015 07:28:00 GMT");
    if let Some(version) = etag {
        response = response.header("etag", format!("\"{version:032x}\""));
    }
    Ok(response.body(body).unwrap())
}

#[tokio::test]
async fn production_conditional_probe_over_real_s3_http() {
    let origin = Origin::start().await;
    let store = origin.build("synthetic".into(), None).unwrap();
    let metadata = crate::metadata::object::ObjectMetadata::new(
        store.conditional_backend(),
        "real-s3-probe",
        None,
    )
    .unwrap();
    timeout(Duration::from_secs(30), metadata.verify_provider("hot"))
        .await
        .expect("conditional HTTP probe timed out")
        .unwrap_or_else(|error| {
            let requests = origin.counts.lock().unwrap().requests.clone();
            let state = origin.conditional.lock().unwrap();
            panic!(
                "conditional HTTP probe failed: {error}; requests={requests:?}; create={}/{}; update={}/{}; reads={}; deletes={}; object_remaining={}",
                state.accepted_creates, state.rejected_creates,
                state.accepted_updates, state.rejected_updates,
                state.reads, state.deletes, state.object.is_some()
            )
        });

    let state = origin.conditional.lock().unwrap();
    assert_eq!(state.puts.len(), 5);
    assert_eq!(
        state
            .puts
            .iter()
            .filter(|(create, _)| create.as_deref() == Some("*"))
            .count(),
        2,
        "both creates must arrive with If-None-Match: *"
    );
    assert!(
        state
            .puts
            .iter()
            .filter(|(create, prior)| create.is_none() && prior.is_some())
            .all(|(_, prior)| prior
                .as_deref()
                .is_some_and(|prior| prior.trim_matches('"') == format!("{:032x}", 1))),
        "both racing replacements and the replay must use the first ETag"
    );
    assert_eq!(state.accepted_creates, 1);
    assert_eq!(state.rejected_creates, 1);
    assert_eq!(state.accepted_updates, 1);
    assert_eq!(state.rejected_updates, 2);
    assert_eq!(state.reads, 2, "must read the winner before and after CAS");
    assert_eq!(state.deletes, 1);
    assert!(state.object.is_none(), "the probe must clean up its key");
    println!(
        "REAL_S3_HTTP_CONDITIONAL_PROBE puts=5 create_wins=1 create_conflicts=1 update_wins=1 update_conflicts=2 reads=2 deletes=1 objects_remaining=0"
    );
}

#[tokio::test]
async fn request_reply_versions_chain_over_s3_http() {
    use crate::model::IndexId;
    use bytes::Bytes;
    use s3v_objstore::ConditionalState;

    let origin = Origin::start().await;
    let store = origin.build("synthetic".into(), None).unwrap();
    let state = ConditionalState::new(
        store.conditional_backend(),
        "request-http",
        None::<Arc<crate::crypto::EnvelopeCodec>>,
    )
    .unwrap()
    .with_spaces_etags(true);
    let id = IndexId {
        tenant: "hot".into(),
        index: "index".into(),
    };
    let request = "request";
    let planned = state
        .create_request_version(&id, request, Bytes::from_static(b"planned"))
        .await
        .unwrap()
        .unwrap();
    let committing = state
        .write_request_version(
            &id,
            request,
            Some(&planned),
            Bytes::from_static(b"committing"),
        )
        .await
        .unwrap()
        .unwrap();
    let receipt = Bytes::from_static(b"receipt");
    assert!(
        state
            .write_request(&id, request, Some(&committing), receipt.clone())
            .await
            .unwrap()
    );
    assert!(
        !state
            .write_request(&id, request, Some(&planned), Bytes::from_static(b"stale"))
            .await
            .unwrap()
    );
    {
        let wire = origin.conditional.lock().unwrap();
        assert_eq!(wire.reads, 0);
        assert_eq!(
            wire.puts,
            vec![
                (Some("*".into()), None),
                (None, Some(format!("{:032x}", 1))),
                (None, Some(format!("{:032x}", 2))),
                (None, Some(format!("{:032x}", 1))),
            ]
        );
        assert_eq!(
            (
                wire.accepted_creates,
                wire.accepted_updates,
                wire.rejected_updates
            ),
            (1, 2, 1)
        );
    }
    assert_eq!(
        state
            .read_request(&id, request)
            .await
            .unwrap()
            .unwrap()
            .bytes,
        receipt
    );
}

#[tokio::test]
async fn adapter_rotates_on_s3_403_without_leaking_permits() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let reject_auth = Arc::new(AtomicBool::new(false));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen_auth = Arc::new(Mutex::new(Vec::<String>::new()));

    let accept = tokio::spawn({
        let reject_auth = Arc::clone(&reject_auth);
        let seen_auth = Arc::clone(&seen_auth);
        async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let reject_auth = Arc::clone(&reject_auth);
                let seen_auth = Arc::clone(&seen_auth);
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let reject_auth = Arc::clone(&reject_auth);
                        let seen_auth = Arc::clone(&seen_auth);
                        async move {
                            let auth = req
                                .headers()
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or_default()
                                .to_owned();
                            seen_auth.lock().unwrap().push(auth);
                            let path = req.uri().path().to_owned();
                            if path.contains("probe")
                                || req.uri().query().is_some_and(|q| q.contains("list-type=2"))
                            {
                                return Ok::<_, io::Error>(
                                    Response::builder()
                                        .status(StatusCode::OK)
                                        .body(Body::from("<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"))
                                        .unwrap(),
                                );
                            }
                            if reject_auth.swap(false, Ordering::SeqCst) {
                                return Ok(Response::builder()
                                    .status(StatusCode::FORBIDDEN)
                                    .body(Body::from("<Error><Code>AccessDenied</Code></Error>"))
                                    .unwrap());
                            }
                            Ok(Response::builder()
                                .header("etag", "\"v1\"")
                                .body(Body::from("rotated-ok"))
                                .unwrap())
                        }
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), svc)
                        .await;
                });
            }
        }
    });

    struct HttpOpener {
        url: String,
        opens: AtomicUsize,
    }
    #[async_trait::async_trait]
    impl BucketStoreOpener for HttpOpener {
        async fn open(&self, req: BucketOpenRequest) -> Result<ObjectStoreBlob> {
            let gen_idx = self.opens.fetch_add(1, Ordering::SeqCst);
            ObjectStoreBlob::s3_with_pool_options(
                S3Config {
                    endpoint: self.url.clone(),
                    region: "test".into(),
                    bucket: req.bucket,
                    access_key_id: format!("ak-{gen_idx}"),
                    secret_access_key: format!("sk-{gen_idx}"),
                    allow_http: true,
                    virtual_hosted_style: false,
                },
                Some(2),
                None,
            )
        }
    }

    let control: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let directory = Arc::new(DirectorySource::new(control.clone(), "directory").unwrap());
    let a = assignment("hot");
    control
        .put(
            &ObjectPath::from("directory/tenants/hot.json"),
            serde_json::json!({
                "format_version": 1,
                "revision": 1,
                "enabled": true,
                "namespace": a.namespace,
                "tenant": a.tenant,
                "bucket": a.bucket
            })
            .to_string()
            .into(),
        )
        .await
        .unwrap();

    let opener = Arc::new(HttpOpener {
        url,
        opens: AtomicUsize::new(0),
    });
    let storage = Arc::new(
        TenantStorage::new(
            directory,
            control,
            "directory".into(),
            "serving".into(),
            "control".into(),
            NonZeroUsize::MIN,
            Default::default(),
        )
        .with_bucket_opener(opener.clone()),
    );
    let reads = Adapter(storage.clone(), false);
    assert_eq!(&read(&reads, DATA).await[..], b"rotated-ok");
    assert_eq!(opener.opens.load(Ordering::SeqCst), 1);

    // Next HTTP GET receives 403 AccessDenied -> triggers single rotation retry & succeeds with ak-1.
    reject_auth.store(true, Ordering::SeqCst);
    assert_eq!(&read(&reads, DATA).await[..], b"rotated-ok");
    assert_eq!(opener.opens.load(Ordering::SeqCst), 2);
    assert_eq!(storage.permits.available_permits(), 0);
    storage.invalidate_tenant("hot");
    assert_eq!(storage.permits.available_permits(), 1);
    let auths = seen_auth.lock().unwrap();
    assert!(auths.iter().any(|h| h.contains("Credential=ak-0/")));
    assert!(auths.iter().any(|h| h.contains("Credential=ak-1/")));

    accept.abort();
}
