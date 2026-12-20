//! End-to-end integration tests for the separate Native Namespace + Hybrid / Text Search HTTP API.
//!
//! Covers `/v1/namespaces/...` CRUD, 500-document (> 1 MiB) batches + `Idempotency-Key`,
//! `non_filterable_metadata_keys`, `vector` / `lexical` / `hybrid` (`rrf` & `linear`) query modes,
//! `--no-default-features` `501 NotImplementedException` fail-closed behavior, `read_only` mode,
//! STS `x-amz-security-token`, and negative SigV4/protocol checks.

use hmac::{Hmac, KeyInit, Mac};
use object_store::memory::InMemory;
use s3search::{
    api::{Api, ApiConfig, native_http::NativeApiServer},
    auth::{BearerCredential, LocalCredential, SessionCredential, SigV4Verifier},
    catalog::ObjectCatalog,
    engine::Engine,
    metadata::object::ObjectMetadata,
    storage::ObjectStoreBlob,
};

#[path = "support/object_coordinator.rs"]
#[allow(dead_code)]
mod object_coordinator;
use object_coordinator::TestStore;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};

const REGION: &str = "us-east-1";
const ACCOUNT_ID: &str = "123456789012";
const ACCESS_KEY: &str = "SYNTHETICNATIVEKEY1";
const SECRET_KEY: &str = "synthetic-native-secret-0001";
const STS_ACCESS_KEY: &str = "SYNTHETICNATIVESTS1";
const STS_SECRET_KEY: &str = "synthetic-native-sts-secret-0001";
const STS_TOKEN: &str = "synthetic-native-sts-token-v1==";

#[derive(Clone, Copy)]
struct Creds<'a> {
    access_key: &'a str,
    secret_key: &'a str,
    session_token: Option<&'a str>,
    service: &'a str,
}

fn static_creds(service: &'static str) -> Creds<'static> {
    Creds {
        access_key: ACCESS_KEY,
        secret_key: SECRET_KEY,
        session_token: None,
        service,
    }
}

fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
    m.update(data);
    m.finalize().into_bytes().to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn decode_percent(input: &str) -> String {
    let raw = input.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            let hi = char::from(raw[i + 1]).to_digit(16).unwrap() as u8;
            let lo = char::from(raw[i + 2]).to_digit(16).unwrap() as u8;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

fn uri_encode(input: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

fn canonical_uri_and_query(target: &str) -> (String, String) {
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let canonical_uri = if raw_path == "/" {
        "/".to_owned()
    } else {
        let mut encoded = String::new();
        for seg in raw_path.strip_prefix('/').unwrap_or(raw_path).split('/') {
            encoded.push('/');
            encoded.push_str(&uri_encode(&decode_percent(seg)));
        }
        encoded
    };
    let canonical_query = match raw_query {
        None => String::new(),
        Some(q) => {
            let mut pairs: Vec<(String, String)> = q
                .split('&')
                .filter_map(|p| p.split_once('='))
                .map(|(k, v)| {
                    (
                        uri_encode(&decode_percent(k)),
                        uri_encode(&decode_percent(v)),
                    )
                })
                .collect();
            pairs.sort();
            pairs
                .into_iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("&")
        }
    };
    (canonical_uri, canonical_query)
}

async fn send_signed(
    client: &reqwest::Client,
    addr: SocketAddr,
    creds: Creds<'_>,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
    idempotency_key: Option<&str>,
) -> (u16, Option<String>, Value) {
    let body_bytes = body.unwrap_or(b"");
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (canonical_uri, canonical_query) = canonical_uri_and_query(target);
    let host = addr.to_string();
    let payload_hash = hex(&Sha256::digest(body_bytes));

    let mut header_map = BTreeMap::from([
        ("host".to_owned(), host.clone()),
        ("x-amz-content-sha256".to_owned(), payload_hash.clone()),
        ("x-amz-date".to_owned(), stamp.clone()),
    ]);
    if body.is_some() {
        header_map.insert("content-type".to_owned(), "application/json".to_owned());
    }
    if let Some(key) = idempotency_key {
        header_map.insert("idempotency-key".to_owned(), key.to_owned());
    }
    if let Some(token) = creds.session_token {
        header_map.insert("x-amz-security-token".to_owned(), token.to_owned());
    }
    let signed_headers = header_map.keys().cloned().collect::<Vec<_>>().join(";");
    let mut canonical = format!("{method}\n{canonical_uri}\n{canonical_query}\n");
    for (name, value) in &header_map {
        canonical.push_str(name);
        canonical.push(':');
        canonical.push_str(value);
        canonical.push('\n');
    }
    canonical.push('\n');
    canonical.push_str(&signed_headers);
    canonical.push('\n');
    canonical.push_str(&payload_hash);

    let scope = format!("{date}/{REGION}/{}/aws4_request", creds.service);
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(
        format!("AWS4{}", creds.secret_key).as_bytes(),
        date.as_bytes(),
    );
    let k_region = mac(&k_date, REGION.as_bytes());
    let k_service = mac(&k_region, creds.service.as_bytes());
    let k_signing = mac(&k_service, b"aws4_request");
    let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={sig}",
        creds.access_key
    );

    let url = format!("http://{addr}{target}");
    let mut req = client.request(method.parse().unwrap(), url);
    for (name, value) in &header_map {
        req = req.header(name.as_str(), value.as_str());
    }
    req = req.header("authorization", auth);
    if body.is_some() {
        req = req.body(body_bytes.to_vec());
    }
    let resp = req.send().await.unwrap();
    let status = resp.status().as_u16();
    let err_type = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp.bytes().await.unwrap();
    let json = if bytes.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, err_type, json)
}

async fn setup_api(tenant: &str) -> (Arc<Api>, Arc<SigV4Verifier>) {
    setup_api_with_freshness(tenant, false).await
}

async fn setup_api_with_freshness(
    tenant: &str,
    freshness_authority_enabled: bool,
) -> (Arc<Api>, Arc<SigV4Verifier>) {
    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "native-http-test", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "native-http-test", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "native-http-writer".into(),
            },
        )
        .unwrap()
        .with_freshness_authority_enabled(freshness_authority_enabled),
    );
    let verifier = Arc::new(
        SigV4Verifier::new_with_sessions(
            REGION.into(),
            vec![LocalCredential {
                access_key: ACCESS_KEY.into(),
                secret_key: SECRET_KEY.into(),
                tenant: tenant.into(),
            }],
            vec![SessionCredential {
                access_key: STS_ACCESS_KEY.into(),
                secret_key: STS_SECRET_KEY.into(),
                session_token: STS_TOKEN.into(),
                tenant: tenant.into(),
            }],
        )
        .unwrap(),
    );
    (api, verifier)
}

#[tokio::test]
async fn native_http_crud_filters_chunked_500_batches_and_query_modes() {
    let (api, verifier) = setup_api("native-http-tenant").await;
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();
    let creds = static_creds("s3search");

    // 1. Namespace CRUD + pagination + duplicate 409 + delete 404.
    for (ns, dim) in [("docs-alpha", 4), ("docs-beta", 4), ("other-ns", 4)] {
        let body = serde_json::to_vec(&json!({
            "vector": { "dimension": dim, "metric": "cosine" },
            "non_filterable_metadata_keys": ["internal_note"]
        }))
        .unwrap();
        let (status, err, resp) = send_signed(
            &client,
            addr,
            creds,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&body),
            None,
        )
        .await;
        assert_eq!(status, 201, "create {ns}: {err:?} {resp}");
        assert_eq!(resp["namespace"], ns);
        assert_eq!(resp["dimension"], dim);
        assert_eq!(resp["metric"], "cosine");
        assert_eq!(
            resp["non_filterable_metadata_keys"],
            json!(["internal_note"])
        );
        assert_eq!(
            resp["lexical_search_enabled"],
            json!(cfg!(feature = "lexical-search"))
        );
    }

    // Duplicate create -> 409 ConflictException.
    let dup_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 4, "metric": "cosine" }
    }))
    .unwrap();
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "PUT",
        "/v1/namespaces/docs-alpha",
        Some(&dup_body),
        None,
    )
    .await;
    assert_eq!(status, 409);
    assert_eq!(err.as_deref(), Some("ConflictException"));

    // GET namespace using s3vectors SigV4 service + STS session token.
    let sts_creds = Creds {
        access_key: STS_ACCESS_KEY,
        secret_key: STS_SECRET_KEY,
        session_token: Some(STS_TOKEN),
        service: "s3vectors",
    };
    let (status, err, got) = send_signed(
        &client,
        addr,
        sts_creds,
        "GET",
        "/v1/namespaces/docs-alpha",
        None,
        None,
    )
    .await;
    assert_eq!(status, 200, "sts get: {err:?} {got}");
    assert_eq!(got["namespace"], "docs-alpha");

    // Paginated GET /v1/namespaces?prefix=docs-&max_results=1.
    let mut listed = Vec::new();
    let mut token: Option<String> = None;
    loop {
        let target = match &token {
            Some(tok) => format!("/v1/namespaces?prefix=docs-&max_results=1&next_token={tok}"),
            None => "/v1/namespaces?prefix=docs-&max_results=1".to_owned(),
        };
        let (status, err, page) =
            send_signed(&client, addr, creds, "GET", &target, None, None).await;
        assert_eq!(status, 200, "list page: {err:?} {page}");
        for item in page["namespaces"].as_array().unwrap() {
            listed.push(item["namespace"].as_str().unwrap().to_owned());
        }
        match page["next_token"].as_str() {
            Some(next) => token = Some(next.to_owned()),
            None => break,
        }
    }
    assert_eq!(listed, vec!["docs-alpha", "docs-beta"]);

    // DELETE other-ns -> 200 {}, then GET -> 404.
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "DELETE",
        "/v1/namespaces/other-ns",
        None,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "GET",
        "/v1/namespaces/other-ns",
        None,
        None,
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(err.as_deref(), Some("NotFoundException"));

    // 2. Upsert docs with vector + metadata + text; check :fetch include_* toggles.
    let upsert_body = serde_json::to_vec(&json!({
        "documents": [
            {
                "key": "d1",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "metadata": { "tier": "pro", "rank": 10, "internal_note": "secret-a" },
                "text": "rust distributed object storage vector index"
            },
            {
                "key": "d2",
                "vector": [0.8, 0.6, 0.0, 0.0],
                "metadata": { "tier": "pro", "rank": 20, "internal_note": "secret-b" },
                "text": "hybrid bm25 lexical ranking with cosine similarity"
            },
            {
                "key": "d3",
                "vector": [0.0, 1.0, 0.0, 0.0],
                "metadata": { "tier": "free", "rank": 30, "internal_note": "secret-c" },
                "text": "archival cold snapshot log"
            }
        ]
    }))
    .unwrap();
    let (status, err, upsert_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/documents",
        Some(&upsert_body),
        Some("idem-upsert-3"),
    )
    .await;
    assert_eq!(status, 200, "upsert: {err:?} {upsert_resp}");
    assert_eq!(upsert_resp["upserted"], 3);

    // Fetch with include_vector=false, include_metadata=false, include_text=true.
    let fetch_text_only = serde_json::to_vec(&json!({
        "keys": ["d1", "d2"],
        "include_vector": false,
        "include_metadata": false,
        "include_text": true
    }))
    .unwrap();
    let (status, err, fetched) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/documents:fetch",
        Some(&fetch_text_only),
        None,
    )
    .await;
    assert_eq!(status, 200, "fetch: {err:?} {fetched}");
    let docs = fetched["documents"].as_array().unwrap();
    assert_eq!(docs.len(), 2);
    assert!(docs[0].get("vector").is_none());
    assert!(docs[0].get("metadata").is_none());
    assert_eq!(
        docs[0]["text"],
        "rust distributed object storage vector index"
    );

    // Fetch with default flags (include_vector=true, include_metadata=true, include_text=false).
    let fetch_default = serde_json::to_vec(&json!({ "keys": ["d1"] })).unwrap();
    let (status, _, fetched_default) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/documents:fetch",
        Some(&fetch_default),
        None,
    )
    .await;
    assert_eq!(status, 200);
    let doc0 = &fetched_default["documents"][0];
    assert_eq!(doc0["vector"], json!([1.0, 0.0, 0.0, 0.0]));
    assert_eq!(doc0["metadata"]["internal_note"], "secret-a");
    assert!(doc0.get("text").is_none());

    // 4. Vector query + s3v-filter + non_filterable_metadata_keys rejection.
    let vec_query = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0, 0.0, 0.0],
        "top_k": 5,
        "filter": {
            "$and": [
                { "tier": { "$eq": "pro" } },
                { "rank": { "$gte": 15 } }
            ]
        },
        "include_metadata": true,
        "include_text": true
    }))
    .unwrap();
    let (status, err, vresp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/query",
        Some(&vec_query),
        None,
    )
    .await;
    assert_eq!(status, 200, "vector query: {err:?} {vresp}");
    assert_eq!(vresp["mode"], "vector");
    assert_eq!(vresp["hits"].as_array().unwrap().len(), 1);
    assert_eq!(vresp["hits"][0]["key"], "d2");
    assert_eq!(vresp["hits"][0]["metadata"]["internal_note"], "secret-b");
    assert_eq!(
        vresp["hits"][0]["text"],
        "hybrid bm25 lexical ranking with cosine similarity"
    );

    // Filter on non_filterable key -> 400 ValidationException.
    let bad_filter_query = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0, 0.0, 0.0],
        "top_k": 5,
        "filter": { "internal_note": { "$eq": "secret-a" } }
    }))
    .unwrap();
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/query",
        Some(&bad_filter_query),
        None,
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(err.as_deref(), Some("ValidationException"));

    // 5 / 6. Feature-gated lexical & hybrid query contract + post-ACK strong reads.
    let lexical_req = serde_json::to_vec(&json!({
        "mode": "lexical",
        "text_query": "bm25 lexical",
        "top_k": 5,
        "filter": { "tier": { "$eq": "pro" } },
        "include_metadata": true,
        "include_text": true
    }))
    .unwrap();
    let hybrid_rrf_req = serde_json::to_vec(&json!({
        "mode": "hybrid",
        "vector": [1.0, 0.0, 0.0, 0.0],
        "text_query": "bm25 cosine",
        "top_k": 5,
        "fusion": { "type": "rrf", "k": 60 },
        "include_text": true
    }))
    .unwrap();

    #[cfg(feature = "lexical-search")]
    {
        let (status, err, lex_resp) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/docs-alpha/query",
            Some(&lexical_req),
            None,
        )
        .await;
        assert_eq!(status, 200, "lexical query: {err:?} {lex_resp}");
        assert_eq!(lex_resp["mode"], "lexical");
        assert_eq!(lex_resp["hits"][0]["key"], "d2");
        assert_eq!(lex_resp["hits"][0]["lexical_rank"], 1);
        assert!(lex_resp["hits"][0]["lexical_score"].as_f64().is_some());
        assert_eq!(
            lex_resp["hits"][0]["text"],
            "hybrid bm25 lexical ranking with cosine similarity"
        );

        // Lexical non-filterable key -> 400 ValidationException.
        let bad_lex_filter = serde_json::to_vec(&json!({
            "mode": "lexical",
            "text_query": "bm25",
            "top_k": 5,
            "filter": { "internal_note": { "$eq": "secret-b" } }
        }))
        .unwrap();
        let (status, err, _) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/docs-alpha/query",
            Some(&bad_lex_filter),
            None,
        )
        .await;
        assert_eq!(status, 400);
        assert_eq!(err.as_deref(), Some("ValidationException"));

        let (status, err, rrf_resp) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/docs-alpha/query",
            Some(&hybrid_rrf_req),
            None,
        )
        .await;
        assert_eq!(status, 200, "hybrid rrf: {err:?} {rrf_resp}");
        assert_eq!(rrf_resp["mode"], "hybrid");
        assert!(!rrf_resp["hits"].as_array().unwrap().is_empty());
        assert_eq!(rrf_resp["hits"][0]["key"], "d2");
        assert!(rrf_resp["hits"][0].get("lexical_rank").is_some());
        assert!(rrf_resp["hits"][0].get("vector_rank").is_some());

        let hybrid_linear_req = serde_json::to_vec(&json!({
            "mode": "hybrid",
            "vector": [1.0, 0.0, 0.0, 0.0],
            "text_query": "rust storage",
            "top_k": 5,
            "fusion": { "type": "linear", "alpha": 0.5 },
            "include_vector": true,
            "include_text": true
        }))
        .unwrap();
        let (status, err, lin_resp) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/docs-alpha/query",
            Some(&hybrid_linear_req),
            None,
        )
        .await;
        assert_eq!(status, 200, "hybrid linear: {err:?} {lin_resp}");
        assert_eq!(lin_resp["hits"][0]["key"], "d1");
        assert_eq!(lin_resp["hits"][0]["vector"], json!([1.0, 0.0, 0.0, 0.0]));

        // Post-ACK strong read consistency: upsert and query immediately across all 3 modes.
        let strong_doc = serde_json::to_vec(&json!({
            "documents": [{
                "key": "d4-strong",
                "vector": [0.0, 0.0, 1.0, 0.0],
                "metadata": { "tier": "pro", "rank": 99 },
                "text": "quasarflux99 immediate strong read consistency token"
            }]
        }))
        .unwrap();
        let (status, _, _) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/docs-alpha/documents",
            Some(&strong_doc),
            None,
        )
        .await;
        assert_eq!(status, 200);
        for payload in [
            json!({"mode": "vector", "vector": [0.0, 0.0, 1.0, 0.0], "top_k": 1}),
            json!({"mode": "lexical", "text_query": "quasarflux99", "top_k": 1}),
            json!({"mode": "hybrid", "vector": [0.0, 0.0, 1.0, 0.0], "text_query": "quasarflux99", "top_k": 1}),
        ] {
            let bytes = serde_json::to_vec(&payload).unwrap();
            let (status, err, r) = send_signed(
                &client,
                addr,
                creds,
                "POST",
                "/v1/namespaces/docs-alpha/query",
                Some(&bytes),
                None,
            )
            .await;
            assert_eq!(status, 200, "strong read {payload}: {err:?} {r}");
            assert_eq!(r["hits"][0]["key"], "d4-strong");
        }
    }

    #[cfg(not(feature = "lexical-search"))]
    {
        for payload in [lexical_req.as_slice(), hybrid_rrf_req.as_slice()] {
            let (status, err, _) = send_signed(
                &client,
                addr,
                creds,
                "POST",
                "/v1/namespaces/docs-alpha/query",
                Some(payload),
                None,
            )
            .await;
            assert_eq!(status, 501);
            assert_eq!(err.as_deref(), Some("NotImplementedException"));
        }
    }

    // 3. Upsert 500 docs (> 1 MiB batch) + Idempotency-Key replay (200) & conflict (409) + 500-key delete.
    let create_big_ns = serde_json::to_vec(&json!({
        "vector": { "dimension": 768, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "PUT",
        "/v1/namespaces/big-batch-ns",
        Some(&create_big_ns),
        None,
    )
    .await;
    assert_eq!(status, 201);

    let mut base_vec = vec![0.125f32; 768];
    base_vec[0] = 1.0;
    let docs_500: Vec<Value> = (0..500)
        .map(|i| {
            let mut v = base_vec.clone();
            v[1] = (i as f32) * 0.001;
            json!({
                "key": format!("big-{i:04}"),
                "vector": v,
                "metadata": { "idx": i }
            })
        })
        .collect();
    let big_body = serde_json::to_vec(&json!({ "documents": docs_500 })).unwrap();
    assert!(
        big_body.len() > 1024 * 1024,
        "expected > 1 MiB batch body, got {}",
        big_body.len()
    );
    let (status, err, up500) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents",
        Some(&big_body),
        Some("batch-500-idem-v1"),
    )
    .await;
    assert_eq!(status, 200, "upsert 500: {err:?} {up500}");
    assert_eq!(up500["upserted"], 500);

    // Replay identical 500-doc batch -> 200.
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents",
        Some(&big_body),
        Some("batch-500-idem-v1"),
    )
    .await;
    assert_eq!(status, 200, "replay 500: {err:?}");

    // Conflict with same Idempotency-Key -> 409 IdempotencyConflictException.
    let conflict_body = serde_json::to_vec(&json!({
        "documents": [{
            "key": "big-conflict",
            "vector": base_vec,
        }]
    }))
    .unwrap();
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents",
        Some(&conflict_body),
        Some("batch-500-idem-v1"),
    )
    .await;
    assert_eq!(status, 409);
    assert_eq!(err.as_deref(), Some("IdempotencyConflictException"));

    let fetch_sample = serde_json::to_vec(&json!({
        "keys": ["big-0000", "big-0255", "big-0256", "big-0499"],
        "include_vector": false,
        "include_metadata": true
    }))
    .unwrap();
    let (status, _, sample_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents:fetch",
        Some(&fetch_sample),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(sample_resp["documents"].as_array().unwrap().len(), 4);

    let keys_500: Vec<String> = (0..500).map(|i| format!("big-{i:04}")).collect();
    let del_500 = serde_json::to_vec(&json!({ "keys": keys_500 })).unwrap();
    let (status, err, del_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents:delete",
        Some(&del_500),
        Some("delete-500-idem-v1"),
    )
    .await;
    assert_eq!(status, 200, "delete 500: {err:?} {del_resp}");
    assert_eq!(del_resp["deleted"], 500);

    let (status, _, after_del) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/big-batch-ns/documents:fetch",
        Some(&fetch_sample),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert!(after_del["documents"].as_array().unwrap().is_empty());

    // 8. Negative auth / protocol / oversized non-document checks.
    // Missing Authorization header -> 401 UnauthorizedException + WWW-Authenticate: Bearer.
    let unsigned_resp = client
        .get(format!("http://{addr}/v1/namespaces"))
        .send()
        .await
        .unwrap();
    assert_eq!(unsigned_resp.status().as_u16(), 401);
    assert_eq!(
        unsigned_resp
            .headers()
            .get("www-authenticate")
            .and_then(|v| v.to_str().ok()),
        Some("Bearer")
    );
    assert_eq!(
        unsigned_resp
            .headers()
            .get("x-amzn-errortype")
            .and_then(|v| v.to_str().ok()),
        Some("UnauthorizedException")
    );

    // S3 Vectors /PutVectors path on NativeApiServer -> 403 AccessDeniedException.
    let s3v_creds = static_creds("s3vectors");
    let (status, err, _) = send_signed(
        &client,
        addr,
        s3v_creds,
        "POST",
        "/PutVectors",
        Some(b"{}"),
        None,
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // > 1 MiB body on /query -> 413 PayloadTooLargeException.
    let oversized_query = vec![b' '; 1024 * 1024 + 64];
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/docs-alpha/query",
        Some(&oversized_query),
        None,
    )
    .await;
    assert_eq!(status, 413);
    assert_eq!(err.as_deref(), Some("PayloadTooLargeException"));

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_read_only_mode_allows_reads_and_blocks_mutations() {
    let (api, verifier) = setup_api("native-ro-tenant").await;
    let creds = static_creds("s3search");
    let client = reqwest::Client::new();

    // Pre-seed one namespace & document through a read-write server, then restart read-only.
    let rw_server = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        api.clone(),
        verifier.clone(),
    )
    .await
    .unwrap();
    let rw_addr = rw_server.local_addr();
    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        rw_addr,
        creds,
        "PUT",
        "/v1/namespaces/ro-ns",
        Some(&ns_body),
        None,
    )
    .await;
    assert_eq!(status, 201);
    let doc_body = serde_json::to_vec(&json!({
        "documents": [{ "key": "ro-doc", "vector": [1.0, 0.0], "metadata": { "ok": true } }]
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        rw_addr,
        creds,
        "POST",
        "/v1/namespaces/ro-ns/documents",
        Some(&doc_body),
        None,
    )
    .await;
    assert_eq!(status, 200);
    rw_server.shutdown().await.unwrap();

    let ro_server =
        NativeApiServer::bind_read_only("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .unwrap();
    let ro_addr = ro_server.local_addr();

    // Allowed reads -> 200.
    let (status, _, _) =
        send_signed(&client, ro_addr, creds, "GET", "/v1/namespaces", None, None).await;
    assert_eq!(status, 200);
    let (status, _, _) = send_signed(
        &client,
        ro_addr,
        creds,
        "GET",
        "/v1/namespaces/ro-ns",
        None,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let fetch_body = serde_json::to_vec(&json!({ "keys": ["ro-doc"] })).unwrap();
    let (status, _, _) = send_signed(
        &client,
        ro_addr,
        creds,
        "POST",
        "/v1/namespaces/ro-ns/documents:fetch",
        Some(&fetch_body),
        None,
    )
    .await;
    assert_eq!(status, 200);
    let query_body = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 5
    }))
    .unwrap();
    let (status, _, query_resp) = send_signed(
        &client,
        ro_addr,
        creds,
        "POST",
        "/v1/namespaces/ro-ns/query",
        Some(&query_body),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(query_resp["hits"][0]["key"], "ro-doc");

    // Blocked mutations -> 403 AccessDeniedException.
    for (method, target, body) in [
        ("PUT", "/v1/namespaces/ro-blocked", Some(ns_body.as_slice())),
        ("DELETE", "/v1/namespaces/ro-ns", None),
        (
            "POST",
            "/v1/namespaces/ro-ns/documents",
            Some(doc_body.as_slice()),
        ),
        (
            "POST",
            "/v1/namespaces/ro-ns/documents:delete",
            Some(br#"{"keys":["ro-doc"]}"#.as_slice()),
        ),
    ] {
        let (status, err, _) =
            send_signed(&client, ro_addr, creds, method, target, body, None).await;
        assert_eq!(status, 403, "{method} {target}");
        assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    }

    ro_server.shutdown().await.unwrap();
}

async fn send_bearer(
    client: &reqwest::Client,
    addr: SocketAddr,
    token: &str,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
) -> (u16, Option<String>, Value) {
    let url = format!("http://{addr}{target}");
    let mut req = client
        .request(method.parse().unwrap(), url)
        .header("authorization", format!("Bearer {token}"));
    if let Some(payload) = body {
        req = req
            .header("content-type", "application/json")
            .body(payload.to_vec());
    }
    let resp = req.send().await.unwrap();
    let status = resp.status().as_u16();
    let err_type = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp.bytes().await.unwrap();
    let json = if bytes.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, err_type, json)
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn lexical_pack_cold_open_skips_canonical_pages_protects_gc_and_skips_pure_vector() {
    use s3search::{
        checkpoint::checkpoint_references,
        engine::Principal,
        metadata::Metadata,
        model::{Document, IndexId, IndexSchema, Metric, Mutation},
        storage::BlobStore,
    };

    let shared_store = Arc::new(TestStore::wrapping(Arc::new(InMemory::new())));
    let open_engine = |store: Arc<TestStore>| {
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), "lexical-pack-test", None)
                .unwrap()
                .with_collapsed_direct_wal(true),
        );
        let blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(32 * 1024 * 1024)
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true)
            .with_centroid_probes(4);
        (metadata, blobs, engine)
    };

    // 1. Pure-vector index produces lexical_pack = None (zero /lexical/ uploads).
    let (metadata, blobs, engine) = open_engine(shared_store.clone());
    let p = Principal::local("tenant-pack".into()).unwrap();
    let vec_id = IndexId {
        tenant: "tenant-pack".into(),
        index: "pure-vec".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    };
    engine.create_index(&p, &vec_id, &schema).await.unwrap();
    let writer = engine.claim_writer(&p, &vec_id, "writer").await.unwrap();
    engine
        .apply(
            &p,
            &vec_id,
            &writer,
            "pure-vec-1",
            vec![Mutation::Upsert {
                document: Document {
                    key: "pv-1".into(),
                    vector: vec![1.0, 0.0],
                    metadata: BTreeMap::new(),
                    text: None,
                },
            }],
        )
        .await
        .unwrap();
    let pure_manifest = engine.checkpoint(&p, &vec_id, &writer, 0).await.unwrap();
    let pure_refs = checkpoint_references(
        blobs.as_ref(),
        &vec_id,
        &schema,
        pure_manifest.indexed_through,
        &pure_manifest.object,
    )
    .await
    .unwrap();
    assert!(
        !pure_refs.iter().any(|r| r.key.contains("/lexical/")),
        "pure vector checkpoint unexpectedly emitted lexical references: {pure_refs:?}"
    );

    // 2. Text index persists lexical_pack in checkpoint_references and cold-opens with 0 canonical page GETs.
    let text_id = IndexId {
        tenant: "tenant-pack".into(),
        index: "with-text".into(),
    };
    engine.create_index(&p, &text_id, &schema).await.unwrap();
    let writer = engine.claim_writer(&p, &text_id, "writer").await.unwrap();
    engine
        .apply(
            &p,
            &text_id,
            &writer,
            "text-seed-1",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "doc-1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::from([("title".into(), json!("rust engine"))]),
                        text: Some("direct wal object storage architecture".into()),
                    },
                },
                Mutation::Upsert {
                    document: Document {
                        key: "doc-2".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::from([("title".into(), json!("python cli"))]),
                        text: Some("cold archival snapshot helper".into()),
                    },
                },
            ],
        )
        .await
        .unwrap();
    let text_manifest = engine.checkpoint(&p, &text_id, &writer, 0).await.unwrap();
    let text_refs = checkpoint_references(
        blobs.as_ref(),
        &text_id,
        &schema,
        text_manifest.indexed_through,
        &text_manifest.object,
    )
    .await
    .unwrap();
    assert!(
        text_refs
            .iter()
            .any(|r| r.key.ends_with("/lexical/members"))
    );
    assert!(text_refs.iter().any(|r| r.key.contains("/lexical/files/")));
    assert!(metadata.snapshot(&text_id).await.is_ok());

    // Brand-new cold engine with empty caches: forbid any canonical float32 page reads!
    let (_cold_meta, _cold_blobs, cold_engine) = open_engine(shared_store.clone());
    shared_store.fail_next_get_at("/packed-records/");
    shared_store.fail_next_get_at("/records/");
    shared_store.reset_stats();
    let cold_lex = cold_engine
        .lexical_search(&p, &text_id, "architecture", 2, None)
        .await
        .unwrap();
    assert_eq!(cold_lex.hits.len(), 1);
    assert_eq!(cold_lex.hits[0].key, "doc-1");
    shared_store.clear_read_faults();

    // 3. Clearing all text clears lexical_pack on the next checkpoint.
    engine
        .apply(
            &p,
            &text_id,
            &writer,
            "text-clear-2",
            vec![
                Mutation::Upsert {
                    document: Document {
                        key: "doc-1".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: None,
                    },
                },
                Mutation::Delete {
                    key: "doc-2".into(),
                },
            ],
        )
        .await
        .unwrap();
    let cleared_manifest = engine.checkpoint(&p, &text_id, &writer, 1).await.unwrap();
    let cleared_refs = checkpoint_references(
        blobs.as_ref(),
        &text_id,
        &schema,
        cleared_manifest.indexed_through,
        &cleared_manifest.object,
    )
    .await
    .unwrap();
    assert!(
        !cleared_refs.iter().any(|r| r.key.contains("/lexical/")),
        "cleared text checkpoint retained lexical refs: {cleared_refs:?}"
    );
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn lexical_pack_chunks_members_over_1mib_and_cold_opens_with_zero_canonical_reads() {
    use s3search::{
        checkpoint::checkpoint_references,
        engine::Principal,
        model::{Document, IndexId, IndexSchema, Metric, Mutation},
        query::Filter,
        storage::BlobStore,
    };

    let shared_store = Arc::new(TestStore::wrapping(Arc::new(InMemory::new())));
    let open_engine = |store: Arc<TestStore>| {
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), "lexical-chunk-test", None)
                .unwrap()
                .with_collapsed_direct_wal(true),
        );
        let blobs: Arc<dyn BlobStore> =
            Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Engine::new(metadata.clone(), blobs.clone())
            .with_checkpoint_cache(32 * 1024 * 1024)
            .with_vector_only_checkpoints(true)
            .with_centroid_blocks(true)
            .with_centroid_probes(4);
        (metadata, blobs, engine)
    };

    let (_metadata, blobs, engine) = open_engine(shared_store.clone());
    let p = Principal::local("tenant-chunk".into()).unwrap();
    let id = IndexId {
        tenant: "tenant-chunk".into(),
        index: "rich-metadata".into(),
    };
    let schema = IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Cosine,
    };
    engine.create_index(&p, &id, &schema).await.unwrap();
    let writer = engine.claim_writer(&p, &id, "writer").await.unwrap();

    // 160 docs * ~8.2 KiB metadata (> 1.3 MiB serialized LexicalMember array -> multiple chunks).
    let pad = json!("m".repeat(8192));
    let mutations: Vec<Mutation> = (0..160usize)
        .map(|i| Mutation::Upsert {
            document: Document {
                key: format!("mem-{i:04}"),
                vector: if i == 42 {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                },
                metadata: BTreeMap::from([
                    ("agent_id".into(), json!(format!("agent-{}", i % 8))),
                    ("pad".into(), pad.clone()),
                ]),
                text: Some(if i == 42 {
                    "quasar checkpointed agent memory token".into()
                } else {
                    format!("background session turn {i}")
                }),
            },
        })
        .collect();
    // Apply in two batches (< 1 MiB write limit each).
    for (batch_idx, batch) in mutations.chunks(80).enumerate() {
        engine
            .apply(
                &p,
                &id,
                &writer,
                &format!("chunk-seed-{batch_idx}"),
                batch.to_vec(),
            )
            .await
            .unwrap();
    }

    let manifest = engine.checkpoint(&p, &id, &writer, 0).await.unwrap();
    let refs = checkpoint_references(
        blobs.as_ref(),
        &id,
        &schema,
        manifest.indexed_through,
        &manifest.object,
    )
    .await
    .unwrap();
    assert!(
        refs.iter().any(|r| r.key.ends_with("/lexical/members")),
        "missing primary lexical/members ref: {refs:?}"
    );
    assert!(
        refs.iter().any(|r| r.key.ends_with("/lexical/members/1")),
        "missing secondary lexical/members/1 chunk for >1 MiB members: {refs:?}"
    );

    // Live GC plan protects all chunked lexical/members objects.
    let live_gc = engine.gc_plan(&p, &id).await.unwrap();
    assert!(
        live_gc
            .protected
            .iter()
            .any(|r| r.key.ends_with("/lexical/members/1")),
        "gc_plan must protect chunked lexical/members/1"
    );
    assert!(
        !live_gc
            .candidates
            .iter()
            .any(|r| r.key.contains("/lexical/members")),
        "live lexical member chunks must not be GC candidates"
    );

    // Fresh cold engine opens lexical_pack with ZERO canonical float32 page reads and passes metadata filter!
    let (_cold_meta, _cold_blobs, cold_engine) = open_engine(shared_store.clone());
    shared_store.reset_stats();
    shared_store.fail_next_get_at("/packed-records/");
    shared_store.fail_next_get_at("/records/");
    let filter = Filter::Eq {
        field: "agent_id".into(),
        value: json!(format!("agent-{}", 42 % 8)),
    };
    let lex_hits = cold_engine
        .lexical_search(&p, &id, "quasar memory", 5, Some(&filter))
        .await
        .unwrap();
    assert_eq!(lex_hits.hits.len(), 1);
    assert_eq!(lex_hits.hits[0].key, "mem-0042");
    let single_cold_bytes = shared_store.stats().get_response_bytes;
    shared_store.clear_read_faults();

    // Four concurrent cold callers sharing one cold Engine coalesce on BaseTextIndexCacheKey instead of
    // bursting redundant lexical_pack downloads or tripping storage pending operation limits.
    let delayed_store = Arc::new(
        TestStore::wrapping(shared_store.clone())
            .with_io_delay(std::time::Duration::from_millis(2)),
    );
    delayed_store.fail_next_get_at("/packed-records/");
    delayed_store.fail_next_get_at("/records/");
    delayed_store.reset_stats();
    let (_concurrent_meta, _concurrent_blobs, cold_concurrent_engine) =
        open_engine(delayed_store.clone());
    let concurrent_results = futures::future::try_join_all((0..4).map(|_| {
        cold_concurrent_engine.lexical_search(&p, &id, "quasar memory", 5, Some(&filter))
    }))
    .await
    .unwrap();
    for res in &concurrent_results {
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].key, "mem-0042");
    }
    let concurrent_cold_bytes = delayed_store.stats().get_response_bytes;
    assert!(
        concurrent_cold_bytes < single_cold_bytes * 2,
        "expected singleflight coalescing on cold lexical_pack open (single={single_cold_bytes}, concurrent={concurrent_cold_bytes})"
    );

    // Clearing text on a follow-up checkpoint makes superseded chunked members eligible in gc_plan.
    let clear_mutations: Vec<Mutation> = (0..160usize)
        .map(|i| Mutation::Upsert {
            document: Document {
                key: format!("mem-{i:04}"),
                vector: vec![0.0, 1.0],
                metadata: BTreeMap::new(),
                text: None,
            },
        })
        .collect();
    for (batch_idx, batch) in clear_mutations.chunks(80).enumerate() {
        engine
            .apply(
                &p,
                &id,
                &writer,
                &format!("chunk-clear-{batch_idx}"),
                batch.to_vec(),
            )
            .await
            .unwrap();
    }
    let _cleared = engine.checkpoint(&p, &id, &writer, 1).await.unwrap();
    let post_gc = engine.gc_plan(&p, &id).await.unwrap();
    assert!(
        post_gc
            .candidates
            .iter()
            .any(|r| r.key.ends_with("/lexical/members"))
            && post_gc
                .candidates
                .iter()
                .any(|r| r.key.ends_with("/lexical/members/1")),
        "superseded chunked lexical members must surface in GC candidates"
    );
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn hybrid_parallel_score_breakdowns_and_text_fields_boosting() {
    let (api, verifier) = setup_api("hybrid-v2-tenant").await;
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();
    let creds = static_creds("s3search");

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "PUT",
        "/v1/namespaces/boost-ns",
        Some(&ns_body),
        None,
    )
    .await;
    assert_eq!(status, 201);

    let docs = serde_json::to_vec(&json!({
        "documents": [
            {
                "key": "body-match",
                "vector": [1.0, 0.0],
                "metadata": { "title": "storage engine", "category": "core" },
                "text": "quantum quantum quantum quantum architecture"
            },
            {
                "key": "title-match",
                "vector": [0.9, 0.435],
                "metadata": { "title": "quantum", "category": "core" },
                "text": "lightweight metadata wrapper"
            }
        ]
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/boost-ns/documents",
        Some(&docs),
        None,
    )
    .await;
    assert_eq!(status, 200);

    // Unboosted lexical search matches body-match first.
    let unboosted = serde_json::to_vec(&json!({
        "mode": "lexical",
        "text_query": "quantum",
        "top_k": 5
    }))
    .unwrap();
    let (status, err, resp_unboosted) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/boost-ns/query",
        Some(&unboosted),
        None,
    )
    .await;
    assert_eq!(status, 200, "unboosted: {err:?} {resp_unboosted}");
    assert_eq!(resp_unboosted["hits"][0]["key"], "body-match");

    // Multi-field title boost flips ranking to title-match deterministically with filter.
    let boosted = serde_json::to_vec(&json!({
        "mode": "lexical",
        "text_query": "quantum",
        "text_fields": { "title": 10.0, "text": 0.5 },
        "filter": { "category": { "$eq": "core" } },
        "top_k": 5
    }))
    .unwrap();
    let (status, err, resp_boosted) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/boost-ns/query",
        Some(&boosted),
        None,
    )
    .await;
    assert_eq!(status, 200, "boosted: {err:?} {resp_boosted}");
    assert_eq!(resp_boosted["hits"][0]["key"], "title-match");
    assert_eq!(resp_boosted["hits"][1]["key"], "body-match");

    // Hybrid query exposes vector_score, lexical_score, distance, vector_rank, lexical_rank.
    for fusion in [
        json!({ "type": "rrf", "k": 60 }),
        json!({ "type": "linear", "alpha": 0.5 }),
    ] {
        let hyb_req = serde_json::to_vec(&json!({
            "mode": "hybrid",
            "vector": [1.0, 0.0],
            "text_query": "quantum",
            "text_fields": { "title": 10.0, "text": 0.5 },
            "fusion": fusion,
            "top_k": 5
        }))
        .unwrap();
        let (status, err, hyb_resp) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/boost-ns/query",
            Some(&hyb_req),
            None,
        )
        .await;
        assert_eq!(status, 200, "hybrid breakdown: {err:?} {hyb_resp}");
        let hit0 = &hyb_resp["hits"][0];
        assert!(hit0["vector_score"].as_f64().is_some());
        assert!(hit0["lexical_score"].as_f64().is_some());
        assert!(hit0["distance"].as_f64().is_some());
        assert!(hit0["vector_rank"].as_u64().is_some());
        assert!(hit0["lexical_rank"].as_u64().is_some());
    }

    // Invalid text_fields weights or empty map -> 400 ValidationException.
    for invalid_fields in [
        json!({}),
        json!({ "title": 0.0 }),
        json!({ "title": 101.0 }),
    ] {
        let bad = serde_json::to_vec(&json!({
            "mode": "lexical",
            "text_query": "quantum",
            "text_fields": invalid_fields,
            "top_k": 5
        }))
        .unwrap();
        let (status, err, _) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/boost-ns/query",
            Some(&bad),
            None,
        )
        .await;
        assert_eq!(status, 400);
        assert_eq!(err.as_deref(), Some("ValidationException"));
    }

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn eventual_consistency_bypasses_snapshot_reads_and_invalidates_on_delete() {
    let store = Arc::new(TestStore::wrapping(Arc::new(InMemory::new())));
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "eventual-test", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "eventual-test", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(8 * 1024 * 1024));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "eventual-writer".into(),
            },
        )
        .unwrap(),
    );
    let verifier = Arc::new(
        SigV4Verifier::new(
            REGION.into(),
            vec![LocalCredential {
                access_key: ACCESS_KEY.into(),
                secret_key: SECRET_KEY.into(),
                tenant: "eventual-tenant".into(),
            }],
        )
        .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();
    let creds = static_creds("s3search");

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "PUT",
        "/v1/namespaces/ev-ns",
        Some(&ns_body),
        None,
    )
    .await;
    assert_eq!(status, 201);

    let first_doc = serde_json::to_vec(&json!({
        "documents": [{ "key": "d-initial", "vector": [1.0, 0.0] }]
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/documents",
        Some(&first_doc),
        None,
    )
    .await;
    assert_eq!(status, 200);

    // Warm eventual snapshot cache.
    let ev_query = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 5,
        "consistency": "eventual",
        "max_staleness_ms": 5000
    }))
    .unwrap();
    let (status, _, warm_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/query",
        Some(&ev_query),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(warm_resp["consistency"], "eventual");
    assert_eq!(warm_resp["hits"][0]["key"], "d-initial");

    // Append d-fresh after eventual cache warmup.
    let second_doc = serde_json::to_vec(&json!({
        "documents": [{ "key": "d-fresh", "vector": [0.0, 1.0] }]
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/documents",
        Some(&second_doc),
        None,
    )
    .await;
    assert_eq!(status, 200);

    // Eventual read within max_staleness_ms performs 0 metadata Root/Slot GETs and sees cached cut.
    store.reset_stats();
    let (status, _, cached_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/query",
        Some(&ev_query),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(cached_resp["consistency"], "eventual");
    assert_eq!(cached_resp["hits"].as_array().unwrap().len(), 1);
    assert_eq!(cached_resp["hits"][0]["key"], "d-initial");
    let stats = store.stats();
    assert_eq!((stats.root_get_calls, stats.slot_get_calls), (0, 0));

    // Strong read immediately sees d-fresh.
    let strong_query = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [0.0, 1.0],
        "top_k": 5
    }))
    .unwrap();
    let (status, _, strong_resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/query",
        Some(&strong_query),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(strong_resp["consistency"], "strong");
    assert_eq!(strong_resp["snapshot_age_ms"], 0);
    assert_eq!(strong_resp["hits"][0]["key"], "d-fresh");

    // Validation errors on invalid max_staleness_ms combinations.
    for bad in [
        json!({"mode":"vector","vector":[1.0,0.0],"top_k":1,"consistency":"strong","max_staleness_ms":1000}),
        json!({"mode":"vector","vector":[1.0,0.0],"top_k":1,"consistency":"eventual","max_staleness_ms":50}),
        json!({"mode":"vector","vector":[1.0,0.0],"top_k":1,"consistency":"eventual","max_staleness_ms":30_001}),
    ] {
        let payload = serde_json::to_vec(&bad).unwrap();
        let (status, err, _) = send_signed(
            &client,
            addr,
            creds,
            "POST",
            "/v1/namespaces/ev-ns/query",
            Some(&payload),
            None,
        )
        .await;
        assert_eq!(status, 400);
        assert_eq!(err.as_deref(), Some("ValidationException"));
    }

    // Namespace deletion invalidates eventual snapshot cache immediately.
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "DELETE",
        "/v1/namespaces/ev-ns",
        None,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let (status, err, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/ev-ns/query",
        Some(&ev_query),
        None,
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(err.as_deref(), Some("NotFoundException"));

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_query_batch_and_bearer_auth_contracts() {
    let bearer_token = "s3s_live_bearer-client-1_synthetic-secret-0001";
    let (api, base_verifier) = setup_api("bearer-batch-tenant").await;
    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "bearer-client-1".into(),
                bearer_token.into(),
                "bearer-batch-tenant".into(),
            )])
            .unwrap(),
    );
    let native_server = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        api.clone(),
        verifier.clone(),
    )
    .await
    .unwrap();
    let s3v_server =
        s3search::http::ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .unwrap();
    let native_addr = native_server.local_addr();
    let s3v_addr = s3v_server.local_addr();
    let client = reqwest::Client::new();

    // Valid Bearer creates namespace & upserts documents on NativeApiServer.
    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        native_addr,
        bearer_token,
        "PUT",
        "/v1/namespaces/batch-ns",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201, "bearer create: {err:?}");

    let docs = serde_json::to_vec(&json!({
        "documents": [
            { "key": "b1", "vector": [1.0, 0.0], "text": "alpha storage node" },
            { "key": "b2", "vector": [0.0, 1.0], "text": "beta vector index" }
        ]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        native_addr,
        bearer_token,
        "POST",
        "/v1/namespaces/batch-ns/documents",
        Some(&docs),
    )
    .await;
    assert_eq!(status, 200, "bearer upsert: {err:?}");

    // Invalid Bearer token rejected with 401 UnauthorizedException on NativeApiServer.
    let (status, err, _) = send_bearer(
        &client,
        native_addr,
        "invalid-native-bearer-token-9999",
        "GET",
        "/v1/namespaces",
        None,
    )
    .await;
    assert_eq!(status, 401);
    assert_eq!(err.as_deref(), Some("UnauthorizedException"));

    // S3 Vectors server strictly rejects Bearer auth even with valid native token.
    let (status, err, _) = send_bearer(
        &client,
        s3v_addr,
        bearer_token,
        "POST",
        "/ListVectorBuckets",
        Some(b"{}"),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // Multi-query batch POST /v1/namespaces/batch-ns/queries.
    #[cfg(feature = "lexical-search")]
    {
        let batch_body = serde_json::to_vec(&json!({
            "consistency": "strong",
            "queries": [
                { "mode": "vector", "vector": [1.0, 0.0], "top_k": 2 },
                { "mode": "lexical", "text_query": "beta", "top_k": 2 },
                {
                    "mode": "hybrid",
                    "vector": [1.0, 0.0],
                    "text_query": "alpha",
                    "top_k": 2,
                    "fusion": { "type": "linear", "alpha": 0.5 }
                }
            ]
        }))
        .unwrap();
        let (status, err, resp) = send_bearer(
            &client,
            native_addr,
            bearer_token,
            "POST",
            "/v1/namespaces/batch-ns/queries",
            Some(&batch_body),
        )
        .await;
        assert_eq!(status, 200, "query batch: {err:?} {resp}");
        assert_eq!(resp["consistency"], "strong");
        assert_eq!(resp["snapshot_age_ms"], 0);
        let results = resp["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["hits"][0]["key"], "b1");
        assert_eq!(results[1]["hits"][0]["key"], "b2");
        assert_eq!(results[2]["hits"][0]["key"], "b1");
        assert!(results[2]["hits"][0]["vector_score"].as_f64().is_some());
        assert!(results[2]["hits"][0]["lexical_score"].as_f64().is_some());
    }

    #[cfg(not(feature = "lexical-search"))]
    {
        let mixed_batch = serde_json::to_vec(&json!({
            "queries": [
                { "mode": "vector", "vector": [1.0, 0.0], "top_k": 1 },
                { "mode": "lexical", "text_query": "beta", "top_k": 1 }
            ]
        }))
        .unwrap();
        let (status, err, _) = send_bearer(
            &client,
            native_addr,
            bearer_token,
            "POST",
            "/v1/namespaces/batch-ns/queries",
            Some(&mixed_batch),
        )
        .await;
        assert_eq!(status, 501);
        assert_eq!(err.as_deref(), Some("NotImplementedException"));
    }

    // Pure-vector batch succeeds on both default and --no-default-features builds.
    let vector_batch = serde_json::to_vec(&json!({
        "consistency": "eventual",
        "max_staleness_ms": 2000,
        "queries": [
            { "mode": "vector", "vector": [1.0, 0.0], "top_k": 1 },
            { "mode": "vector", "vector": [0.0, 1.0], "top_k": 1 }
        ]
    }))
    .unwrap();
    let (status, err, resp) = send_bearer(
        &client,
        native_addr,
        bearer_token,
        "POST",
        "/v1/namespaces/batch-ns/queries",
        Some(&vector_batch),
    )
    .await;
    assert_eq!(status, 200, "vector batch: {err:?} {resp}");
    assert_eq!(resp["consistency"], "eventual");
    let results = resp["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["hits"][0]["key"], "b1");
    assert_eq!(results[1]["hits"][0]["key"], "b2");

    native_server.shutdown().await.unwrap();
    s3v_server.shutdown().await.unwrap();
}

#[tokio::test]
async fn query_batch_bounds_concurrency_under_tight_cpu_budget() {
    use s3search::{
        api::native::{
            NamespaceRef, NativeApi, NativeQueryBatchItem, NativeQueryMode, NativeQueryRequest,
            NativeUpsertRequest,
        },
        engine::{EngineLimits, Principal, ReadConsistency},
        model::{Document, IndexSchema, Metric},
        text::FusionStrategy,
    };

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "tight-cpu-batch", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "tight-cpu-batch", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(
        Engine::with_limits(
            metadata,
            blobs,
            EngineLimits {
                operations: 32,
                cpu_tasks: 4,
                background_operations: 2,
            },
        )
        .unwrap()
        .with_checkpoint_cache(8 * 1024 * 1024),
    );
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "tight-cpu-writer".into(),
            },
        )
        .unwrap(),
    );
    let native = NativeApi::new(api);
    let principal = Principal::local("tight-cpu-tenant".into()).unwrap();
    let ns = NamespaceRef {
        namespace: "tight-batch".into(),
        index: NativeApi::DEFAULT_INDEX_NAME.into(),
    };
    native
        .create_namespace(
            &principal,
            &ns,
            &IndexSchema {
                version: 1,
                dimension: 2,
                metric: Metric::Cosine,
            },
        )
        .await
        .unwrap();
    native
        .upsert(
            &principal,
            NativeUpsertRequest {
                namespace: ns.clone(),
                documents: vec![
                    Document {
                        key: "q-alpha".into(),
                        vector: vec![1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: Some("alpha vector storage".into()),
                    },
                    Document {
                        key: "q-beta".into(),
                        vector: vec![0.0, 1.0],
                        metadata: BTreeMap::new(),
                        text: Some("beta lexical retrieval".into()),
                    },
                    Document {
                        key: "q-gamma".into(),
                        vector: vec![-1.0, 0.0],
                        metadata: BTreeMap::new(),
                        text: Some("gamma hybrid fusion".into()),
                    },
                ],
                idempotency_key: None,
            },
        )
        .await
        .unwrap();

    let vec_item = |vec_query: Vec<f32>| NativeQueryBatchItem {
        request: NativeQueryRequest {
            namespace: ns.clone(),
            mode: NativeQueryMode::Vector,
            vector: Some(vec_query),
            text_query: None,
            top_k: 1,
            filter: None,
            fusion: FusionStrategy::default(),
            include_vector: false,
            include_metadata: false,
            include_text: false,
        },
        text_fields: None,
        facets: Vec::new(),
    };
    #[cfg(not(feature = "lexical-search"))]
    let items: Vec<NativeQueryBatchItem> = (0..12)
        .map(|i| match i % 3 {
            0 => vec_item(vec![1.0, 0.0]),
            1 => vec_item(vec![0.0, 1.0]),
            _ => vec_item(vec![-1.0, 0.0]),
        })
        .collect();
    #[cfg(feature = "lexical-search")]
    let items: Vec<NativeQueryBatchItem> = (0..12)
        .map(|i| match i % 3 {
            0 => vec_item(vec![1.0, 0.0]),
            1 => NativeQueryBatchItem {
                request: NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Lexical,
                    vector: None,
                    text_query: Some("beta".into()),
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                text_fields: None,
                facets: Vec::new(),
            },
            _ => NativeQueryBatchItem {
                request: NativeQueryRequest {
                    namespace: ns.clone(),
                    mode: NativeQueryMode::Hybrid,
                    vector: Some(vec![-1.0, 0.0]),
                    text_query: Some("gamma".into()),
                    top_k: 1,
                    filter: None,
                    fusion: FusionStrategy::default(),
                    include_vector: false,
                    include_metadata: false,
                    include_text: false,
                },
                text_fields: None,
                facets: Vec::new(),
            },
        })
        .collect();

    let resp = native
        .query_batch(&principal, &ns, items, ReadConsistency::Strong)
        .await
        .unwrap();
    assert_eq!(resp.results.len(), 12);
    for (i, result) in resp.results.iter().enumerate() {
        let expected = match i % 3 {
            0 => "q-alpha",
            1 => "q-beta",
            _ => "q-gamma",
        };
        assert_eq!(result.hits[0].key, expected, "batch order mismatch at {i}");
    }
}

#[tokio::test]
async fn native_http_facets_vector_lexical_hybrid_and_validation_contracts() {
    let bearer_token = "s3s_live_facet-client_synthetic-secret-0001";
    let (api, base_verifier) = setup_api("facet-tenant").await;
    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "facet-client".into(),
                bearer_token.into(),
                "facet-tenant".into(),
            )])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" },
        "non_filterable_metadata_keys": ["secret_note"]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        bearer_token,
        "PUT",
        "/v1/namespaces/facets-ns",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201, "create namespace: {err:?}");

    // 40 docs: top bucket "gamma" (4), tie "alpha" (2) and "beta" (2), plus 1 missing category
    // and 40 unique `bucket_many` values to verify MAX_FACET_BUCKETS_PER_FIELD (32) truncation.
    let mut docs = Vec::with_capacity(40);
    for i in 0..40usize {
        let angle = (i as f32) * 0.01;
        let mut meta = serde_json::Map::new();
        meta.insert("bucket_many".into(), json!(format!("val-{i:02}")));
        meta.insert("secret_note".into(), json!("confidential"));
        if i < 4 {
            meta.insert("category".into(), json!("gamma"));
        } else if i < 6 {
            meta.insert("category".into(), json!("beta"));
        } else if i < 8 {
            meta.insert("category".into(), json!("alpha"));
        } else if i == 8 {
            meta.insert("tier".into(), json!(1));
        } else {
            meta.insert("category".into(), json!("tail"));
        }
        docs.push(json!({
            "key": format!("doc-{i:02}"),
            "vector": [angle.cos(), angle.sin()],
            "metadata": meta,
            "text": "shared facet benchmark token"
        }));
    }
    let upsert_body = serde_json::to_vec(&json!({ "documents": docs })).unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/facets-ns/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 200, "upsert: {err:?}");

    // 1. Vector facets on top 9 docs with include_metadata=false:
    //    hits doc-00..doc-08 => gamma(4), alpha(2), beta(2); doc-08 lacks "category" (no null bucket!).
    let vec_req = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 9,
        "include_metadata": false,
        "facets": ["category", "bucket_many", "missing_field"]
    }))
    .unwrap();
    let (status, err, body) = send_bearer(
        &client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/facets-ns/query",
        Some(&vec_req),
    )
    .await;
    assert_eq!(status, 200, "vector facets: {err:?} {body}");
    let hits = body["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 9);
    for hit in hits {
        assert!(
            hit.get("metadata").is_none(),
            "include_metadata=false must omit hit metadata"
        );
    }
    assert_eq!(
        body["facets"]["category"],
        json!([
            { "value": "gamma", "count": 4 },
            { "value": "alpha", "count": 2 },
            { "value": "beta", "count": 2 }
        ])
    );
    assert_eq!(body["facets"]["missing_field"], json!([]));

    // Truncation at MAX_FACET_BUCKETS_PER_FIELD (32) with all 40 hits.
    let top40_req = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 40,
        "include_metadata": false,
        "facets": ["bucket_many"]
    }))
    .unwrap();
    let (status, _, top40_body) = send_bearer(
        &client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/facets-ns/query",
        Some(&top40_req),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(
        top40_body["facets"]["bucket_many"]
            .as_array()
            .unwrap()
            .len(),
        32
    );

    // 2. Filtered vector query facets + Batch /queries mixing faceted and non-faceted items.
    let batch_req = serde_json::to_vec(&json!({
        "queries": [
            {
                "mode": "vector",
                "vector": [1.0, 0.0],
                "top_k": 10,
                "filter": { "category": { "$in": ["alpha", "gamma"] } },
                "include_metadata": false,
                "facets": ["category"]
            },
            {
                "mode": "vector",
                "vector": [1.0, 0.0],
                "top_k": 2,
                "include_metadata": false
            }
        ]
    }))
    .unwrap();
    let (status, err, batch_body) = send_bearer(
        &client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/facets-ns/queries",
        Some(&batch_req),
    )
    .await;
    assert_eq!(status, 200, "batch facets: {err:?} {batch_body}");
    assert_eq!(
        batch_body["results"][0]["facets"]["category"],
        json!([
            { "value": "gamma", "count": 4 },
            { "value": "alpha", "count": 2 }
        ])
    );
    assert!(
        batch_body["results"][1].get("facets").is_none(),
        "empty facets must be omitted from JSON response"
    );

    // 3. Lexical and Hybrid facet parity (501 under --no-default-features).
    for mode in ["lexical", "hybrid"] {
        let mut req = json!({
            "mode": mode,
            "text_query": "shared facet",
            "top_k": 9,
            "filter": { "category": { "$in": ["alpha", "beta", "gamma"] } },
            "include_metadata": false,
            "facets": ["category"]
        });
        if mode == "hybrid" {
            req["vector"] = json!([1.0, 0.0]);
        }
        let body_bytes = serde_json::to_vec(&req).unwrap();
        let (status, err, resp_body) = send_bearer(
            &client,
            addr,
            bearer_token,
            "POST",
            "/v1/namespaces/facets-ns/query",
            Some(&body_bytes),
        )
        .await;
        if cfg!(feature = "lexical-search") {
            assert_eq!(status, 200, "{mode} facets failed: {err:?} {resp_body}");
            assert_eq!(
                resp_body["facets"]["category"],
                json!([
                    { "value": "gamma", "count": 4 },
                    { "value": "alpha", "count": 2 },
                    { "value": "beta", "count": 2 }
                ])
            );
            for hit in resp_body["hits"].as_array().unwrap() {
                assert!(hit.get("metadata").is_none());
            }
        } else {
            assert_eq!(status, 501);
            assert_eq!(err.as_deref(), Some("NotImplementedException"));
        }
    }

    // 4. Negative validation (400 ValidationException): non-filterable, >8 fields, empty, duplicate, >128 bytes.
    let long_field = "k".repeat(129);
    let invalid_facet_lists = vec![
        vec!["secret_note".to_string()],
        (0..9).map(|i| format!("f{i}")).collect::<Vec<_>>(),
        vec!["".to_string()],
        vec!["category".to_string(), "category".to_string()],
        vec![long_field],
    ];
    for bad_facets in invalid_facet_lists {
        let bad_req = serde_json::to_vec(&json!({
            "mode": "vector",
            "vector": [1.0, 0.0],
            "top_k": 5,
            "facets": bad_facets
        }))
        .unwrap();
        let (status, err, _) = send_bearer(
            &client,
            addr,
            bearer_token,
            "POST",
            "/v1/namespaces/facets-ns/query",
            Some(&bad_req),
        )
        .await;
        assert_eq!(status, 400);
        assert_eq!(err.as_deref(), Some("ValidationException"));
    }

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_scoped_bearer_roles_prefixes_and_expiry_contracts() {
    use s3search::auth::BearerRole;

    let tenant = "scoped-bearer-tenant";
    let (api, base_verifier) = setup_api(tenant).await;
    let admin_tok = "s3s_live_kadmin_secret_admin_0001";
    let writer_tok = "s3s_live_kwrite_secret_write_0002";
    let reader_tok = "s3s_live_kread_secret_read_0003";
    let multi_prefix_tok = "s3s_test_kmulti_secret_multi_0004";
    let expired_tok = "s3s_live_kexp_secret_expired_0005";

    let mut writer_cred = BearerCredential::new("kwrite".into(), writer_tok.into(), tenant.into());
    writer_cred.role = BearerRole::Write;
    writer_cred.namespace_prefixes = vec!["prod-".into()];

    let mut reader_cred = BearerCredential::new("kread".into(), reader_tok.into(), tenant.into());
    reader_cred.role = BearerRole::Read;
    reader_cred.namespace_prefixes = vec!["prod-".into()];

    let mut multi_cred =
        BearerCredential::new("kmulti".into(), multi_prefix_tok.into(), tenant.into());
    multi_cred.role = BearerRole::Read;
    multi_cred.namespace_prefixes = vec!["prod-".into(), "staging-".into()];

    let mut expired_cred = BearerCredential::new("kexp".into(), expired_tok.into(), tenant.into());
    expired_cred.expires_at_ms = Some(1);

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("kadmin".into(), admin_tok.into(), tenant.into()),
                writer_cred,
                reader_cred,
                multi_cred,
                expired_cred,
            ])
            .unwrap(),
    );

    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    // Admin creates namespaces inside and outside writer/reader prefixes.
    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    for ns in ["prod-alpha", "staging-beta"] {
        let (status, err, _) = send_bearer(
            &client,
            addr,
            admin_tok,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&ns_body),
        )
        .await;
        assert_eq!(status, 201, "admin create {ns}: {err:?}");
    }

    // Expired token rejected with 401 (RFC 6750 Bearer challenge).
    let (status, err, _) =
        send_bearer(&client, addr, expired_tok, "GET", "/v1/namespaces", None).await;
    assert_eq!(status, 401);
    assert_eq!(err.as_deref(), Some("UnauthorizedException"));

    // Write role denied admin routes (PUT/DELETE namespace) and disallowed namespace prefix.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        writer_tok,
        "PUT",
        "/v1/namespaces/prod-gamma",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    let upsert_body = serde_json::to_vec(&json!({
        "documents": [{
            "key": "doc-1",
            "vector": [1.0, 0.0],
            "metadata": { "env": "prod" }
        }]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        writer_tok,
        "POST",
        "/v1/namespaces/staging-beta/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // Write role succeeds on allowed `prod-alpha`.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        writer_tok,
        "POST",
        "/v1/namespaces/prod-alpha/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 200, "writer upsert failed: {err:?}");

    // Read role denied writes, allowed queries on `prod-alpha`, denied `staging-beta`.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        reader_tok,
        "POST",
        "/v1/namespaces/prod-alpha/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    let query_body = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 5
    }))
    .unwrap();
    let (status, err, qresp) = send_bearer(
        &client,
        addr,
        reader_tok,
        "POST",
        "/v1/namespaces/prod-alpha/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(status, 200, "reader query failed: {err:?}");
    assert_eq!(qresp["hits"][0]["key"], "doc-1");

    let (status, err, _) = send_bearer(
        &client,
        addr,
        reader_tok,
        "POST",
        "/v1/namespaces/staging-beta/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // Single-prefix reader auto-scopes ListNamespaces (`GET /v1/namespaces`) and rejects foreign ?prefix=.
    let (status, err, list_resp) =
        send_bearer(&client, addr, reader_tok, "GET", "/v1/namespaces", None).await;
    assert_eq!(status, 200, "single-prefix list failed: {err:?}");
    let listed: Vec<&str> = list_resp["namespaces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ns| ns["namespace"].as_str().unwrap())
        .collect();
    assert_eq!(listed, vec!["prod-alpha"]);

    let (status, _, _) = send_bearer(
        &client,
        addr,
        reader_tok,
        "GET",
        "/v1/namespaces?prefix=staging-",
        None,
    )
    .await;
    assert_eq!(status, 403);

    // Multi-prefix reader lists the union of allowed prefixes without ?prefix=,
    // and rejects disjoint ?prefix= filters.
    let (status, err, multi_unfiltered) = send_bearer(
        &client,
        addr,
        multi_prefix_tok,
        "GET",
        "/v1/namespaces",
        None,
    )
    .await;
    assert_eq!(status, 200, "multi-prefix list failed: {err:?}");
    let multi_listed: Vec<&str> = multi_unfiltered["namespaces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ns| ns["namespace"].as_str().unwrap())
        .collect();
    assert_eq!(multi_listed, vec!["prod-alpha", "staging-beta"]);

    let (status, _, _) = send_bearer(
        &client,
        addr,
        multi_prefix_tok,
        "GET",
        "/v1/namespaces?prefix=other-",
        None,
    )
    .await;
    assert_eq!(status, 403);

    let (status, _, multi_list) = send_bearer(
        &client,
        addr,
        multi_prefix_tok,
        "GET",
        "/v1/namespaces?prefix=staging-",
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(multi_list["namespaces"].as_array().unwrap().len(), 1);
    assert_eq!(multi_list["namespaces"][0]["namespace"], "staging-beta");

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_granular_bearer_actions_exact_namespaces_and_scoped_pagination() {
    use s3search::auth::BearerAction;

    let tenant = "granular-bearer-tenant";
    let (api, base_verifier) = setup_api(tenant).await;
    let admin_tok = "s3s_live_gadmin_secret_admin_0001";
    let exact_tok = "s3s_live_gexact_secret_exact_0002";
    let query_tok = "s3s_live_gquery_secret_query_0003";
    let upsert_tok = "s3s_live_gupsert_secret_upsert_0004";
    let nscreate_tok = "s3s_live_gnscreate_secret_create_0005";
    let multi_list_tok = "s3s_live_gmulti_secret_multi_0006";
    let alt_list_tok = "s3s_live_galt_secret_alt_0007";

    let mut exact_cred = BearerCredential::new("gexact".into(), exact_tok.into(), tenant.into());
    exact_cred.namespaces = vec!["prod".into()];

    let mut query_cred = BearerCredential::new("gquery".into(), query_tok.into(), tenant.into());
    query_cred.actions = Some(vec![BearerAction::Query]);
    query_cred.namespaces = vec!["prod".into()];

    let mut upsert_cred = BearerCredential::new("gupsert".into(), upsert_tok.into(), tenant.into());
    upsert_cred.actions = Some(vec![BearerAction::Upsert]);
    upsert_cred.namespaces = vec!["prod".into()];

    let mut nscreate_cred =
        BearerCredential::new("gnscreate".into(), nscreate_tok.into(), tenant.into());
    nscreate_cred.actions = Some(vec![BearerAction::NamespaceCreate]);
    nscreate_cred.namespace_prefixes = vec!["dyn-".into()];

    let mut multi_list_cred =
        BearerCredential::new("gmulti".into(), multi_list_tok.into(), tenant.into());
    multi_list_cred.actions = Some(vec![BearerAction::NamespaceList]);
    multi_list_cred.namespaces = vec!["exact-a".into()];
    multi_list_cred.namespace_prefixes = vec!["prod-".into(), "staging-".into()];

    let mut alt_list_cred =
        BearerCredential::new("galt".into(), alt_list_tok.into(), tenant.into());
    alt_list_cred.actions = Some(vec![BearerAction::NamespaceList]);
    alt_list_cred.namespaces = vec!["exact-a".into()];
    alt_list_cred.namespace_prefixes = vec!["prod-".into()];

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("gadmin".into(), admin_tok.into(), tenant.into()),
                exact_cred,
                query_cred,
                upsert_cred,
                nscreate_cred,
                multi_list_cred,
                alt_list_cred,
            ])
            .unwrap(),
    );

    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    for ns in [
        "prod",
        "prod-1",
        "prod-2",
        "prod-billing",
        "exact-a",
        "exact-a-extra",
        "staging-1",
        "other-1",
    ] {
        let (status, err, _) = send_bearer(
            &client,
            addr,
            admin_tok,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&ns_body),
        )
        .await;
        assert_eq!(status, 201, "create {ns}: {err:?}");
    }

    // 1. Exact namespace allowlist prevents prefix bleed into "prod-billing" or "prod-1".
    let (status, _, exact_list) =
        send_bearer(&client, addr, exact_tok, "GET", "/v1/namespaces", None).await;
    assert_eq!(status, 200);
    let exact_names: Vec<&str> = exact_list["namespaces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|ns| ns["namespace"].as_str().unwrap())
        .collect();
    assert_eq!(exact_names, vec!["prod"]);

    let (status, err, _) = send_bearer(
        &client,
        addr,
        exact_tok,
        "GET",
        "/v1/namespaces/prod-billing",
        None,
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // 2. Upsert-only token writes documents/memories/supersede but is denied delete, query, and admin.
    let upsert_doc = serde_json::to_vec(&json!({
        "documents": [{ "key": "doc-1", "vector": [1.0, 0.0], "metadata": { "k": "v" } }]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        upsert_tok,
        "POST",
        "/v1/namespaces/prod/documents",
        Some(&upsert_doc),
    )
    .await;
    assert_eq!(status, 200, "upsert doc failed: {err:?}");

    let upsert_mem = serde_json::to_vec(&json!({
        "memories": [{
            "id": "mem-1",
            "kind": "pinned",
            "text": "hello",
            "vector": [1.0, 0.0],
            "agent_id": "assistant",
            "user_id": "u-1",
            "created_at_ms": 1000,
            "valid_at_ms": 1000
        }]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        upsert_tok,
        "POST",
        "/v1/namespaces/prod/memories",
        Some(&upsert_mem),
    )
    .await;
    assert_eq!(status, 200, "upsert mem failed: {err:?}");

    let supersede_mem = serde_json::to_vec(&json!({
        "target_id": "mem-1",
        "invalidated_at_ms": 2000,
        "replacement": {
            "id": "mem-2",
            "kind": "pinned",
            "text": "hello-v2",
            "vector": [1.0, 0.0],
            "agent_id": "assistant",
            "user_id": "u-1",
            "created_at_ms": 2000,
            "valid_at_ms": 2000
        }
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        upsert_tok,
        "POST",
        "/v1/namespaces/prod/memories:supersede",
        Some(&supersede_mem),
    )
    .await;
    assert_eq!(status, 200, "supersede mem failed: {err:?}");

    let del_docs = serde_json::to_vec(&json!({ "keys": ["doc-1"] })).unwrap();
    let del_mems = serde_json::to_vec(&json!({ "ids": ["mem-2"] })).unwrap();
    let query_body =
        serde_json::to_vec(&json!({ "mode": "vector", "vector": [1.0, 0.0], "top_k": 5 })).unwrap();
    for (method, path, payload) in [
        (
            "POST",
            "/v1/namespaces/prod/documents:delete",
            Some(del_docs.as_slice()),
        ),
        (
            "POST",
            "/v1/namespaces/prod/memories:delete",
            Some(del_mems.as_slice()),
        ),
        (
            "POST",
            "/v1/namespaces/prod/query",
            Some(query_body.as_slice()),
        ),
        ("PUT", "/v1/namespaces/prod", Some(ns_body.as_slice())),
    ] {
        let (status, err, _) = send_bearer(&client, addr, upsert_tok, method, path, payload).await;
        assert_eq!(status, 403, "upsert-only must deny {method} {path}");
        assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    }

    // 3. Query-only token executes query, queries, and memories:recall, but is denied list/read/fetch/write.
    let batch_query = serde_json::to_vec(&json!({
        "queries": [{ "mode": "vector", "vector": [1.0, 0.0], "top_k": 5 }]
    }))
    .unwrap();
    let recall_body = serde_json::to_vec(&json!({
        "agent_id": "assistant",
        "user_id": "u-1",
        "query_vector": [1.0, 0.0],
        "top_k": 5,
        "as_of_ms": 3000
    }))
    .unwrap();
    let (status, err, qresp) = send_bearer(
        &client,
        addr,
        query_tok,
        "POST",
        "/v1/namespaces/prod/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(status, 200, "query failed: {err:?}");
    assert_eq!(qresp["hits"][0]["key"], "doc-1");

    let (status, err, _) = send_bearer(
        &client,
        addr,
        query_tok,
        "POST",
        "/v1/namespaces/prod/queries",
        Some(&batch_query),
    )
    .await;
    assert_eq!(status, 200, "batch query failed: {err:?}");

    let (status, err, _) = send_bearer(
        &client,
        addr,
        query_tok,
        "POST",
        "/v1/namespaces/prod/memories:recall",
        Some(&recall_body),
    )
    .await;
    assert_eq!(status, 200, "recall failed: {err:?}");

    let fetch_body = serde_json::to_vec(&json!({ "keys": ["doc-1"] })).unwrap();
    for (method, path, payload) in [
        ("GET", "/v1/namespaces", None),
        ("GET", "/v1/namespaces/prod", None),
        (
            "POST",
            "/v1/namespaces/prod/documents:fetch",
            Some(fetch_body.as_slice()),
        ),
        (
            "POST",
            "/v1/namespaces/prod/documents",
            Some(upsert_doc.as_slice()),
        ),
        (
            "POST",
            "/v1/namespaces/prod/documents:delete",
            Some(del_docs.as_slice()),
        ),
    ] {
        let (status, err, _) = send_bearer(&client, addr, query_tok, method, path, payload).await;
        assert_eq!(status, 403, "query-only must deny {method} {path}");
        assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    }

    // 4. namespace:create token can create matching namespace but cannot delete or query it.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        nscreate_tok,
        "PUT",
        "/v1/namespaces/dyn-new",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201, "namespace:create failed: {err:?}");
    let (status, _, _) = send_bearer(
        &client,
        addr,
        nscreate_tok,
        "DELETE",
        "/v1/namespaces/dyn-new",
        None,
    )
    .await;
    assert_eq!(status, 403);

    // 5. Multi-prefix + exact-namespace union pagination walks max_results=1 cleanly without leaks
    //    and binds continuation tokens to the caller's scope & prefix.
    let mut collected = Vec::new();
    let mut next_token: Option<String> = None;
    let mut first_token: Option<String> = None;
    loop {
        let target = match &next_token {
            Some(tok) => format!("/v1/namespaces?max_results=1&next_token={tok}"),
            None => "/v1/namespaces?max_results=1".to_string(),
        };
        let (status, err, page) =
            send_bearer(&client, addr, multi_list_tok, "GET", &target, None).await;
        assert_eq!(status, 200, "paginated list failed: {err:?}");
        for item in page["namespaces"].as_array().unwrap() {
            collected.push(item["namespace"].as_str().unwrap().to_owned());
        }
        next_token = page["next_token"].as_str().map(str::to_owned);
        if first_token.is_none() {
            first_token = next_token.clone();
        }
        if next_token.is_none() {
            break;
        }
    }
    assert_eq!(
        collected,
        vec!["exact-a", "prod-1", "prod-2", "prod-billing", "staging-1",]
    );

    let tok = first_token.expect("multi-page list emitted a next_token");
    // Replaying next_token with another bearer scope fails closed.
    let (status, _, _) = send_bearer(
        &client,
        addr,
        alt_list_tok,
        "GET",
        &format!("/v1/namespaces?max_results=1&next_token={tok}"),
        None,
    )
    .await;
    assert_eq!(status, 400);
    // Replaying next_token with a narrower ?prefix= also fails closed.
    let (status, _, _) = send_bearer(
        &client,
        addr,
        multi_list_tok,
        "GET",
        &format!("/v1/namespaces?prefix=prod-&max_results=1&next_token={tok}"),
        None,
    )
    .await;
    assert_eq!(status, 400);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_suspension_revocation_and_cache_eviction_contracts() {
    use s3search::{
        admission::{AdmissionClock, AdmissionConfig, LocalAdmission},
        policy::{AllocationLease, BudgetClass, EffectivePolicy, Limits, TenantStatus, TierRef},
    };
    use std::time::Duration;

    #[derive(Default)]
    struct ZeroClock;
    impl AdmissionClock for ZeroClock {
        fn now(&self) -> Duration {
            Duration::ZERO
        }
    }

    let tenant = "suspend-tenant";
    let key_primary = "s3s_live_kprimary_secret_value_0001";
    let key_backup = "s3s_live_kbackup_secret_value_0002";

    let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "suspend-test", None).unwrap());
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "suspend-test", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs).with_checkpoint_cache(16 * 1024 * 1024));

    let admission = Arc::new(
        LocalAdmission::new(
            AdmissionConfig {
                cell: "test-cell".into(),
                process: uuid::Uuid::new_v4().to_string(),
                tenants: vec![tenant.into()],
                tenant_foreground_concurrency: 4,
                tenant_maintenance_concurrency: 1,
                refresh_concurrency: 2,
                clock_uncertainty: Duration::from_secs(1),
            },
            Arc::new(ZeroClock),
        )
        .unwrap(),
    );

    let install_policy = |revision: u64, status: TenantStatus, revoked: Vec<String>| {
        let mut limits = Limits::development();
        limits.max_concurrency = 4;
        let policy = EffectivePolicy {
            tenant: tenant.into(),
            revision,
            tier: TierRef {
                tenant: None,
                id: "pro".into(),
                version: 1,
            },
            status,
            limits,
            revoked_access_keys: revoked,
            effective_by_ms: 30_000,
        };
        for class in [
            BudgetClass::Maintenance,
            BudgetClass::Query,
            BudgetClass::Write,
            BudgetClass::Admin,
        ] {
            if !policy.permits(class) {
                continue;
            }
            let attempt = admission.begin_refresh(tenant, class).unwrap();
            let concurrency = if class == BudgetClass::Maintenance {
                1
            } else {
                4
            };
            let lease = AllocationLease {
                allocation_id: attempt.allocation_id().into(),
                tenant: tenant.into(),
                cell: admission.cell().into(),
                process: admission.process().into(),
                budget: class,
                epoch: revision,
                policy_revision: revision,
                issued_at_ms: 60_000,
                expires_at_ms: 90_000,
                window: 1,
                units: 100,
                concurrency,
                policy: policy.clone(),
            };
            admission.install(&attempt, lease).unwrap();
        }
    };

    install_policy(1, TenantStatus::Active, vec![]);

    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "suspend-writer".into(),
            },
        )
        .unwrap()
        .with_admission(admission.clone()),
    );

    let verifier = Arc::new(
        SigV4Verifier::for_directory(REGION.into())
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("kprimary".into(), key_primary.into(), tenant.into()),
                BearerCredential::new("kbackup".into(), key_backup.into(), tenant.into()),
            ])
            .unwrap(),
    );

    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api.clone(), verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    // Active: create namespace, upsert, and populate eventual cache.
    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "PUT",
        "/v1/namespaces/app-main",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201);

    let doc_body = serde_json::to_vec(&json!({
        "documents": [{ "key": "d1", "vector": [1.0, 0.0] }]
    }))
    .unwrap();
    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/documents",
        Some(&doc_body),
    )
    .await;
    assert_eq!(status, 200);

    let eventual_query = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 5,
        "consistency": "eventual",
        "max_staleness_ms": 5000
    }))
    .unwrap();
    let (status, _, resp) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(resp["hits"][0]["key"], "d1");

    // Transition -> WriteBlocked: writes 403, admin 201, reads 200.
    install_policy(2, TenantStatus::WriteBlocked, vec![]);
    let (status, err, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/documents",
        Some(&doc_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "PUT",
        "/v1/namespaces/app-secondary",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201);

    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 200);

    // Transition -> ReadOnly: queries 200, writes & admin 403.
    install_policy(3, TenantStatus::ReadOnly, vec![]);
    let (status, err, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "PUT",
        "/v1/namespaces/app-blocked",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 200);

    // Transition -> Suspended: queries 403 AND resident eventual/RAM caches evicted!
    install_policy(4, TenantStatus::Suspended, vec![]);
    let (status, err, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    assert_eq!(
        api.evict_tenant_cache(tenant),
        0,
        "suspended block must have evicted eventual_snapshot_cache and tenant RAM caches"
    );

    // Restore Active + repopulate cache, then revoke `kprimary` -> kprimary 403 + cache evicted, kbackup 200.
    install_policy(5, TenantStatus::Active, vec![]);
    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 200);

    install_policy(6, TenantStatus::Active, vec!["kprimary".into()]);
    let (status, err, _) = send_bearer(
        &client,
        addr,
        key_primary,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    assert_eq!(
        api.evict_tenant_cache(tenant),
        0,
        "key revocation must have evicted tenant RAM caches"
    );

    let (status, _, _) = send_bearer(
        &client,
        addr,
        key_backup,
        "POST",
        "/v1/namespaces/app-main/query",
        Some(&eventual_query),
    )
    .await;
    assert_eq!(status, 200);

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_agent_memory_prefix_stability_supersede_ttl_decay_and_rbac() {
    use s3search::auth::BearerRole;

    let tenant = "memory-api-tenant";
    let (api, base_verifier) = setup_api(tenant).await;
    let admin_tok = "s3s_live_memadm_secret_admin_0001";
    let read_tok = "s3s_live_memread_secret_read_0002";

    let mut read_cred = BearerCredential::new("memread".into(), read_tok.into(), tenant.into());
    read_cred.role = BearerRole::Read;
    read_cred.namespace_prefixes = vec!["mem-".into()];

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("memadm".into(), admin_tok.into(), tenant.into()),
                read_cred,
            ])
            .unwrap(),
    );

    let server = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        api.clone(),
        verifier.clone(),
    )
    .await
    .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 4, "metric": "cosine" }
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "PUT",
        "/v1/namespaces/mem-ns",
        Some(&ns_body),
    )
    .await;
    assert_eq!(status, 201, "create mem-ns: {err:?}");

    // Reject reserved `_mem_*` custom metadata key with 400.
    let bad_body = serde_json::to_vec(&json!({
        "memories": [{
            "id": "bad-mem",
            "kind": "pinned",
            "text": "invalid reserved key",
            "vector": [1.0, 0.0, 0.0, 0.0],
            "agent_id": "assistant",
            "metadata": { "_mem_tamper": "x" }
        }]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories",
        Some(&bad_body),
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(err.as_deref(), Some("ValidationException"));

    // Read-scoped token is denied writes on memories routes (403).
    let upsert_body = serde_json::to_vec(&json!({
        "memories": [
            {
                "id": "pin-2",
                "kind": "pinned",
                "text": "User works out of San Francisco.",
                "vector": [0.0, 1.0, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "created_at_ms": 2000,
                "valid_at_ms": 1000,
                "metadata": { "tier": "core" }
            },
            {
                "id": "pin-1",
                "kind": "pinned",
                "text": "User prefers concise Rust code snippets.",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "created_at_ms": 1000,
                "valid_at_ms": 1000
            },
            {
                "id": "ep-old",
                "kind": "episodic",
                "text": "Earlier chat about sfo3 deployment.",
                "vector": [0.99, 0.05, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "session_id": "sess-1",
                "created_at_ms": 1000,
                "valid_at_ms": 1000
            },
            {
                "id": "ep-fresh",
                "kind": "episodic",
                "text": "Recent discussion about Canary rollback gates.",
                "vector": [0.95, 0.1, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "session_id": "sess-2",
                "created_at_ms": 10000,
                "valid_at_ms": 1000,
                "importance": 2.0
            },
            {
                "id": "ep-expired",
                "kind": "episodic",
                "text": "Expired OTP code hint.",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "created_at_ms": 1000,
                "valid_at_ms": 1000,
                "expires_at_ms": 5000
            },
            {
                "id": "ep-future",
                "kind": "episodic",
                "text": "Future scheduled sprint note.",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "agent_id": "assistant",
                "user_id": "u-1",
                "created_at_ms": 1000,
                "valid_at_ms": 20000
            }
        ]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    let (status, err, upsert_resp) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 200, "upsert memories: {err:?}");
    assert_eq!(upsert_resp["upserted"], 6);

    // Two distinct queries keep stable_prefix_memories, prefix_digest, and routing_affinity_key identical.
    let recall_a_body = serde_json::to_vec(&json!({
        "agent_id": "assistant",
        "user_id": "u-1",
        "query_vector": [1.0, 0.0, 0.0, 0.0],
        "top_k": 5,
        "pinned_limit": 8,
        "as_of_ms": 10000,
        "half_life_ms": 2000.0
    }))
    .unwrap();
    let (status, err, recall_a) = send_bearer(
        &client,
        addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:recall",
        Some(&recall_a_body),
    )
    .await;
    assert_eq!(status, 200, "recall A: {err:?}");

    let prefix_ids: Vec<&str> = recall_a["stable_prefix_memories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(prefix_ids, vec!["pin-1", "pin-2"]);
    assert_eq!(
        recall_a["stable_prefix_memories"][1]["metadata"]["tier"],
        "core"
    );
    let suffix_ids: Vec<&str> = recall_a["dynamic_suffix_memories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(suffix_ids, vec!["ep-fresh", "ep-old"]);

    let recall_b_body = serde_json::to_vec(&json!({
        "agent_id": "assistant",
        "user_id": "u-1",
        "query_vector": [0.0, 1.0, 0.0, 0.0],
        "top_k": 5,
        "pinned_limit": 8,
        "as_of_ms": 10000
    }))
    .unwrap();
    let (status, _, recall_b) = send_bearer(
        &client,
        addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:recall",
        Some(&recall_b_body),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(recall_a["prefix_digest"], recall_b["prefix_digest"]);
    assert_eq!(
        recall_a["routing_affinity_key"],
        recall_b["routing_affinity_key"]
    );

    // Supersede pin-2 -> pin-3 rotates prefix_digest & preserves audit record on memories:fetch.
    let supersede_body = serde_json::to_vec(&json!({
        "target_id": "pin-2",
        "invalidated_at_ms": 11000,
        "replacement": {
            "id": "pin-3",
            "kind": "pinned",
            "text": "User works out of New York.",
            "vector": [0.0, 1.0, 0.0, 0.0],
            "agent_id": "assistant",
            "user_id": "u-1",
            "created_at_ms": 11000,
            "valid_at_ms": 11000
        }
    }))
    .unwrap();
    let (status, err, sup_resp) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:supersede",
        Some(&supersede_body),
    )
    .await;
    assert_eq!(status, 200, "supersede: {err:?}");
    assert_eq!(sup_resp["superseded_id"], "pin-2");
    assert_eq!(sup_resp["replacement_id"], "pin-3");

    let recall_after_body = serde_json::to_vec(&json!({
        "agent_id": "assistant",
        "user_id": "u-1",
        "query_vector": [0.0, 1.0, 0.0, 0.0],
        "top_k": 5,
        "pinned_limit": 8,
        "as_of_ms": 12000
    }))
    .unwrap();
    let (status, _, recall_after) = send_bearer(
        &client,
        addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:recall",
        Some(&recall_after_body),
    )
    .await;
    assert_eq!(status, 200);
    assert_ne!(recall_after["prefix_digest"], recall_a["prefix_digest"]);
    let prefix_after_ids: Vec<&str> = recall_after["stable_prefix_memories"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(prefix_after_ids, vec!["pin-1", "pin-3"]);

    let fetch_body = serde_json::to_vec(&json!({
        "ids": ["pin-2", "pin-3"],
        "include_vector": false,
        "include_metadata": true
    }))
    .unwrap();
    let (status, _, fetched) = send_bearer(
        &client,
        addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:fetch",
        Some(&fetch_body),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(fetched["memories"][0]["active"], false);
    assert_eq!(fetched["memories"][0]["superseded_by"], "pin-3");
    assert_eq!(fetched["memories"][1]["active"], true);

    let del_body = serde_json::to_vec(&json!({ "ids": ["ep-future"] })).unwrap();
    let (status, _, del_resp) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:delete",
        Some(&del_body),
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(del_resp["deleted"], 1);

    server.shutdown().await.unwrap();

    // Read-only listener permits recall/fetch (200) and blocks mutations (403).
    let ro_server =
        NativeApiServer::bind_read_only("127.0.0.1:0".parse().unwrap(), true, api, verifier)
            .await
            .unwrap();
    let ro_addr = ro_server.local_addr();
    let (status, _, _) = send_bearer(
        &client,
        ro_addr,
        read_tok,
        "POST",
        "/v1/namespaces/mem-ns/memories:recall",
        Some(&recall_a_body),
    )
    .await;
    assert_eq!(status, 200);
    for path in ["memories", "memories:supersede", "memories:delete"] {
        let body_bytes = match path {
            "memories" => &upsert_body,
            "memories:supersede" => &supersede_body,
            _ => &del_body,
        };
        let (status, err, _) = send_bearer(
            &client,
            ro_addr,
            admin_tok,
            "POST",
            &format!("/v1/namespaces/mem-ns/{path}"),
            Some(body_bytes),
        )
        .await;
        assert_eq!(status, 403, "read_only must reject {path}");
        assert_eq!(err.as_deref(), Some("AccessDeniedException"));
    }
    ro_server.shutdown().await.unwrap();
}

#[cfg(feature = "lexical-search")]
#[tokio::test]
async fn native_http_agent_memory_hybrid_recall_and_eventual_consistency() {
    let tenant = "memory-hybrid-tenant";
    let (api, verifier) = setup_api(tenant).await;
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();
    let creds = static_creds("s3search");

    let ns_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 4, "metric": "cosine" }
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "PUT",
        "/v1/namespaces/mem-hybrid",
        Some(&ns_body),
        None,
    )
    .await;
    assert_eq!(status, 201);

    let upsert_body = serde_json::to_vec(&json!({
        "memories": [
            {
                "id": "pin-style",
                "kind": "pinned",
                "text": "Always cite deployment file links.",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "agent_id": "coder",
                "user_id": "dev-1",
                "created_at_ms": 100
            },
            {
                "id": "ep-kw",
                "kind": "episodic",
                "text": "Configured Argocd Gateway API canary rollback slope threshold.",
                "vector": [0.7, 0.7, 0.0, 0.0],
                "agent_id": "coder",
                "user_id": "dev-1",
                "created_at_ms": 500,
                "metadata": { "env": "prod" }
            },
            {
                "id": "ep-vec",
                "kind": "episodic",
                "text": "Edited server configuration JSON template for staging.",
                "vector": [0.99, 0.05, 0.0, 0.0],
                "agent_id": "coder",
                "user_id": "dev-1",
                "created_at_ms": 500,
                "metadata": { "env": "staging" }
            }
        ]
    }))
    .unwrap();
    let (status, _, _) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/mem-hybrid/memories",
        Some(&upsert_body),
        None,
    )
    .await;
    assert_eq!(status, 200);

    let recall_hybrid = serde_json::to_vec(&json!({
        "agent_id": "coder",
        "user_id": "dev-1",
        "mode": "hybrid",
        "query_vector": [0.98, 0.1, 0.0, 0.0],
        "text_query": "canary rollback gateway",
        "top_k": 5,
        "pinned_limit": 8,
        "consistency": "eventual",
        "max_staleness_ms": 5000,
        "filter": { "env": { "$eq": "prod" } }
    }))
    .unwrap();
    let (status, _, resp) = send_signed(
        &client,
        addr,
        creds,
        "POST",
        "/v1/namespaces/mem-hybrid/memories:recall",
        Some(&recall_hybrid),
        None,
    )
    .await;
    assert_eq!(status, 200, "hybrid recall: {resp}");
    assert_eq!(resp["mode"], "hybrid");
    assert_eq!(resp["consistency"], "eventual");
    assert_eq!(resp["stable_prefix_memories"][0]["id"], "pin-style");
    let suffix = resp["dynamic_suffix_memories"].as_array().unwrap();
    assert_eq!(suffix.len(), 1);
    assert_eq!(suffix[0]["id"], "ep-kw");

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_returns_413_401_www_authenticate_and_serves_h2c_concurrently() {
    use axum::{
        body::{Body, to_bytes},
        http::{Request, Version},
    };
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use tokio::net::TcpStream;

    let bearer_token = "s3s_live_f4-bearer_synthetic-secret-0001";
    let (api, base_verifier) = setup_api("f4-transport-tenant").await;
    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "f4-bearer".into(),
                bearer_token.into(),
                "f4-transport-tenant".into(),
            )])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let http1_client = reqwest::Client::new();

    // 1. Missing Authorization and invalid/empty Bearer tokens -> 401 + WWW-Authenticate: Bearer.
    for header in [None, Some("Bearer"), Some("Bearer wrong-bearer-token-0000")] {
        let mut req = http1_client.get(format!("http://{addr}/v1/namespaces"));
        if let Some(value) = header {
            req = req.header("authorization", value);
        }
        let resp = req.send().await.unwrap();
        assert_eq!(resp.status().as_u16(), 401, "header={header:?}");
        assert_eq!(
            resp.headers()
                .get("www-authenticate")
                .and_then(|v| v.to_str().ok()),
            Some("Bearer"),
            "header={header:?}"
        );
        assert_eq!(
            resp.headers()
                .get("x-amzn-errortype")
                .and_then(|v| v.to_str().ok()),
            Some("UnauthorizedException")
        );
    }

    // Invalid SigV4 signature stays 403 AccessDeniedException (no Bearer 401 prompt).
    let bad_sigv4 = Creds {
        secret_key: "wrong-secret-key",
        ..static_creds("s3search")
    };
    let (status, err, _) = send_signed(
        &http1_client,
        addr,
        bad_sigv4,
        "GET",
        "/v1/namespaces",
        None,
        None,
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // 2. Oversized query (> 1 MiB) and oversized documents batch (> 20 MiB) -> 413 PayloadTooLargeException.
    let oversized_query = vec![b' '; 1024 * 1024 + 1];
    let (status, err, _) = send_bearer(
        &http1_client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/f4-ns/query",
        Some(&oversized_query),
    )
    .await;
    assert_eq!(status, 413);
    assert_eq!(err.as_deref(), Some("PayloadTooLargeException"));

    let oversized_docs = vec![b' '; s3search::api::MAX_PUT_VECTORS_BODY_BYTES + 1];
    let (status, err, _) = send_bearer(
        &http1_client,
        addr,
        bearer_token,
        "POST",
        "/v1/namespaces/f4-ns/documents",
        Some(&oversized_docs),
    )
    .await;
    assert_eq!(status, 413);
    assert_eq!(err.as_deref(), Some("PayloadTooLargeException"));

    // 3. Prior-knowledge HTTP/2 (h2c) works on the same listener alongside HTTP/1.1.
    let stream = TcpStream::connect(addr).await.unwrap();
    let (mut h2_sender, h2_conn) =
        hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(stream))
            .await
            .unwrap();
    let h2_driver = tokio::spawn(async move {
        let _ = h2_conn.await;
    });

    let create_req = Request::builder()
        .method("PUT")
        .uri(format!("http://{addr}/v1/namespaces/f4-h2c-ns"))
        .version(Version::HTTP_2)
        .header("host", addr.to_string())
        .header("authorization", format!("Bearer {bearer_token}"))
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "vector": { "dimension": 2, "metric": "cosine" }
            }))
            .unwrap(),
        ))
        .unwrap();
    h2_sender.ready().await.unwrap();
    let create_resp = h2_sender.send_request(create_req).await.unwrap();
    assert_eq!(create_resp.version(), Version::HTTP_2);
    assert_eq!(create_resp.status().as_u16(), 201);

    let upsert_req = Request::builder()
        .method("POST")
        .uri(format!("http://{addr}/v1/namespaces/f4-h2c-ns/documents"))
        .version(Version::HTTP_2)
        .header("authorization", format!("Bearer {bearer_token}"))
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&json!({
                "documents": [
                    { "key": "h2c-1", "vector": [1.0, 0.0] },
                    { "key": "h2c-2", "vector": [0.0, 1.0] }
                ]
            }))
            .unwrap(),
        ))
        .unwrap();
    h2_sender.ready().await.unwrap();
    let upsert_resp = h2_sender.send_request(upsert_req).await.unwrap();
    assert_eq!(upsert_resp.version(), Version::HTTP_2);
    assert_eq!(upsert_resp.status().as_u16(), 200);

    // Multiplex concurrent HTTP/2 queries over the same h2c TCP stream.
    let mut query_futs = Vec::new();
    for vec in [[1.0_f32, 0.0], [0.0, 1.0]] {
        let req = Request::builder()
            .method("POST")
            .uri(format!("http://{addr}/v1/namespaces/f4-h2c-ns/query"))
            .version(Version::HTTP_2)
            .header("authorization", format!("Bearer {bearer_token}"))
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&json!({
                    "mode": "vector",
                    "vector": vec,
                    "top_k": 1
                }))
                .unwrap(),
            ))
            .unwrap();
        h2_sender.ready().await.unwrap();
        query_futs.push(h2_sender.send_request(req));
    }
    let responses = futures::future::join_all(query_futs).await;
    for (idx, resp) in responses.into_iter().enumerate() {
        let resp = resp.unwrap();
        assert_eq!(resp.version(), Version::HTTP_2);
        assert_eq!(resp.status().as_u16(), 200);
        let bytes = to_bytes(Body::new(resp.into_body()), 1024 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let expected_key = if idx == 0 { "h2c-1" } else { "h2c-2" };
        assert_eq!(body["hits"][0]["key"], expected_key);
    }

    // Confirm HTTP/1.1 still works against the exact same auto::Builder listener.
    let (status, err, resp) = send_bearer(
        &http1_client,
        addr,
        bearer_token,
        "GET",
        "/v1/namespaces/f4-h2c-ns",
        None,
    )
    .await;
    assert_eq!(status, 200, "http1 get after h2c: {err:?}");
    assert_eq!(resp["namespace"], "f4-h2c-ns");

    // Ordinary HTTP/2 clients send full `:scheme` + `:authority` URIs (often without `Host`),
    // while mismatched `Host` and HTTP/1.1 absolute-URI requests must still be rejected as 403.
    let authority_get = Request::builder()
        .method("GET")
        .uri(format!("http://{addr}/v1/namespaces/f4-h2c-ns"))
        .version(Version::HTTP_2)
        .header("authorization", format!("Bearer {bearer_token}"))
        .body(Body::empty())
        .unwrap();
    h2_sender.ready().await.unwrap();
    let authority_resp = h2_sender.send_request(authority_get).await.unwrap();
    assert_eq!(authority_resp.version(), Version::HTTP_2);
    assert_eq!(authority_resp.status().as_u16(), 200);

    let mismatched_host_req = Request::builder()
        .method("GET")
        .uri(format!("http://{addr}/v1/namespaces/f4-h2c-ns"))
        .version(Version::HTTP_2)
        .header("host", "mismatched.example.com")
        .header("authorization", format!("Bearer {bearer_token}"))
        .body(Body::empty())
        .unwrap();
    h2_sender.ready().await.unwrap();
    let mismatched_resp = h2_sender.send_request(mismatched_host_req).await.unwrap();
    assert_eq!(mismatched_resp.status().as_u16(), 403);

    drop(h2_sender);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), h2_driver).await;
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_sha256_hashed_bearer_authenticates_and_enforces_scope() {
    use s3search::auth::{BearerAction, BearerRole};

    let tenant = "hashed-bearer-tenant";
    let (api, base_verifier) = setup_api(tenant).await;

    let admin_secret = "hashed-admin-secret-0001";
    let admin_hex: String = Sha256::digest(admin_secret.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let admin_token = format!("s3s_live_k_a1b2c3d4e5f6_{admin_secret}");

    let scoped_secret = "hashed-query-secret-0002";
    let scoped_hex: String = Sha256::digest(scoped_secret.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let scoped_token = format!("s3s_test_hashed-query-1_{scoped_secret}");

    let mut scoped_cred =
        BearerCredential::from_secret_sha256("hashed-query-1".into(), scoped_hex, tenant.into());
    scoped_cred.role = BearerRole::Write;
    scoped_cred.actions = Some(vec![BearerAction::Query, BearerAction::NamespaceRead]);
    scoped_cred.namespaces = vec!["allowed-ns".into()];

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::from_secret_sha256(
                    "k_a1b2c3d4e5f6".into(),
                    admin_hex,
                    tenant.into(),
                ),
                scoped_cred,
            ])
            .unwrap(),
    );

    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    // Admin hashed credential (control-plane `k_<hex>` ID) creates namespaces and upserts docs.
    for ns in ["allowed-ns", "other-ns"] {
        let create_body = serde_json::to_vec(&json!({
            "vector": { "dimension": 2, "metric": "cosine" }
        }))
        .unwrap();
        let (status, err, _) = send_bearer(
            &client,
            addr,
            &admin_token,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&create_body),
        )
        .await;
        assert_eq!(status, 201, "hashed admin create {ns}: {err:?}");
    }

    let upsert_body = serde_json::to_vec(&json!({
        "documents": [{ "key": "doc-sha256-1", "vector": [1.0, 0.0] }]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        &admin_token,
        "POST",
        "/v1/namespaces/allowed-ns/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 200, "hashed admin upsert: {err:?}");

    // Scoped hashed credential (`s3s_test_` prefix) can read/query `allowed-ns`.
    let query_body = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 1
    }))
    .unwrap();
    let (status, err, resp) = send_bearer(
        &client,
        addr,
        &scoped_token,
        "POST",
        "/v1/namespaces/allowed-ns/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(status, 200, "hashed scoped query: {err:?}");
    assert_eq!(resp["hits"][0]["key"], "doc-sha256-1");

    // Action/namespace restrictions return 403 AccessDeniedException.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        &scoped_token,
        "POST",
        "/v1/namespaces/allowed-ns/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    let (status, err, _) = send_bearer(
        &client,
        addr,
        &scoped_token,
        "POST",
        "/v1/namespaces/other-ns/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // Wrong secret against hashed credential returns 401 + WWW-Authenticate: Bearer.
    let wrong_resp = client
        .get(format!("http://{addr}/v1/namespaces/allowed-ns"))
        .header(
            "authorization",
            "Bearer s3s_live_k_a1b2c3d4e5f6_wrongsecret",
        )
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_resp.status().as_u16(), 401);
    assert_eq!(
        wrong_resp
            .headers()
            .get("www-authenticate")
            .and_then(|v| v.to_str().ok()),
        Some("Bearer")
    );

    server.shutdown().await.unwrap();
}

#[test]
fn native_http_query_batch_and_cancellation_fit_within_2mib_thread_stack() {
    use futures::TryStreamExt;
    use s3search::{
        api::native::{
            NamespaceRef, NativeApi, NativeQueryBatchItem, NativeQueryMode, NativeQueryRequest,
        },
        engine::{Principal, ReadConsistency},
        text::FusionStrategy,
    };
    use std::sync::Mutex;

    struct DropContextRecorder(Arc<Mutex<Option<s3v_objstore::IoContext>>>);
    impl Drop for DropContextRecorder {
        fn drop(&mut self) {
            *self.0.lock().expect("drop observer lock") = Some(s3v_objstore::IoContext::capture());
        }
    }

    let handle = std::thread::Builder::new()
        .name("native-query-batch-2mib".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let backing = Arc::new(TestStore::new());
                let store: Arc<dyn object_store::ObjectStore> = backing.clone();
                let metadata = Arc::new(
                    ObjectMetadata::new(store.clone(), "stack-2mib-test", None)
                        .unwrap()
                        .with_collapsed_direct_wal(true),
                );
                let catalog = Arc::new(
                    ObjectCatalog::new(store.clone(), "stack-2mib-test", None, metadata.clone())
                        .unwrap(),
                );
                let blobs = Arc::new(ObjectStoreBlob::new(store.clone()).with_conditional_blobs());
                let engine = Arc::new(Engine::new(metadata, blobs));
                let api = Arc::new(
                    Api::new(
                        engine,
                        catalog,
                        ApiConfig {
                            region: REGION.into(),
                            account_id: ACCOUNT_ID.into(),
                            writer_owner: "stack-2mib-writer".into(),
                        },
                    )
                    .unwrap(),
                );
                let verifier = Arc::new(
                    SigV4Verifier::new_with_sessions(
                        REGION.into(),
                        vec![LocalCredential {
                            access_key: ACCESS_KEY.into(),
                            secret_key: SECRET_KEY.into(),
                            tenant: "stack-2mib-tenant".into(),
                        }],
                        vec![SessionCredential {
                            access_key: STS_ACCESS_KEY.into(),
                            secret_key: STS_SECRET_KEY.into(),
                            session_token: STS_TOKEN.into(),
                            tenant: "stack-2mib-tenant".into(),
                        }],
                    )
                    .unwrap(),
                );

                let server = NativeApiServer::bind(
                    "127.0.0.1:0".parse().unwrap(),
                    true,
                    Arc::clone(&api),
                    verifier,
                )
                .await
                .unwrap();
                let addr = server.local_addr();
                let client = reqwest::Client::new();
                let creds = static_creds("s3search");

                let create_body = serde_json::to_vec(&json!({
                    "vector": { "dimension": 4, "metric": "cosine" }
                }))
                .unwrap();
                let (status, err, _) = send_signed(
                    &client,
                    addr,
                    creds,
                    "PUT",
                    "/v1/namespaces/stack-batch-ns",
                    Some(&create_body),
                    None,
                )
                .await;
                assert_eq!(status, 201, "create namespace: {err:?}");

                let upsert_body = serde_json::to_vec(&json!({
                    "documents": [
                        { "key": "k1", "vector": [1.0, 0.0, 0.0, 0.0] },
                        { "key": "k2", "vector": [0.0, 1.0, 0.0, 0.0] }
                    ]
                }))
                .unwrap();
                let (status, err, _) = send_signed(
                    &client,
                    addr,
                    creds,
                    "POST",
                    "/v1/namespaces/stack-batch-ns/documents",
                    Some(&upsert_body),
                    None,
                )
                .await;
                assert_eq!(status, 200, "upsert docs: {err:?}");

                let batch_body = serde_json::to_vec(&json!({
                    "consistency": "strong",
                    "queries": [
                        { "mode": "vector", "vector": [1.0, 0.0, 0.0, 0.0], "top_k": 1 },
                        { "mode": "vector", "vector": [0.0, 1.0, 0.0, 0.0], "top_k": 1 }
                    ]
                }))
                .unwrap();

                // 1. Complete a full HTTP query batch on the 2 MiB stack.
                let (status, err, resp) = send_signed(
                    &client,
                    addr,
                    creds,
                    "POST",
                    "/v1/namespaces/stack-batch-ns/queries",
                    Some(&batch_body),
                    None,
                )
                .await;
                assert_eq!(status, 200, "query batch: {err:?} {resp}");
                let results = resp["results"].as_array().unwrap();
                assert_eq!(results.len(), 2);
                assert_eq!(results[0]["hits"][0]["key"], "k1");
                assert_eq!(results[1]["hits"][0]["key"], "k2");

                // 2. Deterministically block strong query_batch execution at a held object read,
                // cancel mid-flight, and verify destructor + ambient context restoration.
                let all_paths: Vec<object_store::path::Path> =
                    object_store::ObjectStore::list(backing.as_ref(), None)
                        .map_ok(|meta| meta.location)
                        .try_collect()
                        .await
                        .unwrap();
                assert!(!all_paths.is_empty(), "expected objects to hold");
                let held = backing.hold_reads_at(all_paths);

                let native = NativeApi::new(Arc::clone(&api));
                let principal = Principal::local("stack-2mib-tenant".into()).unwrap();
                let ns = NamespaceRef {
                    namespace: "stack-batch-ns".into(),
                    index: NativeApi::DEFAULT_INDEX_NAME.into(),
                };
                let vec_item = |vector: Vec<f32>| NativeQueryBatchItem {
                    request: NativeQueryRequest {
                        namespace: ns.clone(),
                        mode: NativeQueryMode::Vector,
                        vector: Some(vector),
                        text_query: None,
                        top_k: 1,
                        filter: None,
                        fusion: FusionStrategy::default(),
                        include_vector: false,
                        include_metadata: false,
                        include_text: false,
                    },
                    text_fields: None,
                    facets: Vec::new(),
                };
                let items = vec![
                    vec_item(vec![1.0, 0.0, 0.0, 0.0]),
                    vec_item(vec![0.0, 1.0, 0.0, 0.0]),
                ];

                let cancel_ctx = s3v_objstore::IoContext {
                    owner: Some(s3v_objstore::IoOwner::HotQuery),
                    read_scope: Some(777),
                    ..Default::default()
                };
                let drop_observed = Arc::new(Mutex::new(None));
                let mut batch_fut = Box::pin(cancel_ctx.clone().scope(async {
                    let _rec = DropContextRecorder(Arc::clone(&drop_observed));
                    native
                        .query_batch(&principal, &ns, items, ReadConsistency::Strong)
                        .await
                }));

                let cancelled = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    tokio::select! {
                        biased;
                        _ = held.wait_for(1) => true,
                        res = &mut batch_fut => {
                            panic!("query_batch completed instead of blocking on held read: {res:?}");
                        }
                    }
                })
                .await
                .expect("timed out waiting for query_batch to reach held object read");
                assert!(cancelled);
                drop(batch_fut);
                assert_eq!(
                    drop_observed.lock().expect("drop observer lock").take(),
                    Some(cancel_ctx)
                );
                assert_eq!(
                    s3v_objstore::IoContext::capture(),
                    s3v_objstore::IoContext::default()
                );
                held.release();

                // 3. Follow-up HTTP request still completes cleanly on the 2 MiB thread.
                let (status, err, resp) = send_signed(
                    &client,
                    addr,
                    creds,
                    "POST",
                    "/v1/namespaces/stack-batch-ns/queries",
                    Some(&batch_body),
                    None,
                )
                .await;
                assert_eq!(status, 200, "post-cancel query batch: {err:?} {resp}");
                let results = resp["results"].as_array().unwrap();
                assert_eq!(results.len(), 2);
                assert_eq!(results[0]["hits"][0]["key"], "k1");
                assert_eq!(results[1]["hits"][0]["key"], "k2");

                server.shutdown().await.unwrap();
            });
        })
        .unwrap();

    handle
        .join()
        .expect("native query batch and cancellation overflowed or panicked on 2 MiB stack");
}

#[tokio::test]
async fn native_http_hint_cache_warm_contracts_and_scoped_bearer_auth() {
    use s3search::auth::{BearerAction, BearerRole};

    let tenant = "warm-hint-tenant";
    let (api, base_verifier) = setup_api(tenant).await;
    let admin_tok = "s3s_live_warmadmin_secret_0001";
    let read_meta_only_tok = "s3s_live_warmmeta_secret_0002";
    let query_other_prefix_tok = "s3s_live_warmother_secret_0003";
    let query_warm_prefix_tok = "s3s_live_warmok_secret_0004";
    let other_tenant_tok = "s3s_live_warmalien_secret_0005";

    let mut meta_only =
        BearerCredential::new("warmmeta".into(), read_meta_only_tok.into(), tenant.into());
    meta_only.role = BearerRole::Read;
    meta_only.actions = Some(vec![BearerAction::NamespaceRead]);

    let mut other_prefix = BearerCredential::new(
        "warmother".into(),
        query_other_prefix_tok.into(),
        tenant.into(),
    );
    other_prefix.role = BearerRole::Read;
    other_prefix.actions = Some(vec![BearerAction::Query]);
    other_prefix.namespace_prefixes = vec!["other-".into()];

    let mut warm_prefix =
        BearerCredential::new("warmok".into(), query_warm_prefix_tok.into(), tenant.into());
    warm_prefix.role = BearerRole::Read;
    warm_prefix.actions = Some(vec![BearerAction::Query]);
    warm_prefix.namespace_prefixes = vec!["warm-".into()];

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("warmadmin".into(), admin_tok.into(), tenant.into()),
                meta_only,
                other_prefix,
                warm_prefix,
                BearerCredential::new(
                    "warmalien".into(),
                    other_tenant_tok.into(),
                    "other-warm-tenant".into(),
                ),
            ])
            .unwrap(),
    );

    let rw_server = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        Arc::clone(&api),
        Arc::clone(&verifier),
    )
    .await
    .unwrap();
    let rw_addr = rw_server.local_addr();
    let client = reqwest::Client::new();

    for (ns, shard_count) in [("warm-single", 1usize), ("warm-sharded", 4usize)] {
        let body = serde_json::to_vec(&json!({
            "vector": { "dimension": 4, "metric": "cosine" },
            "shard_count": shard_count
        }))
        .unwrap();
        let (status, err, _) = send_bearer(
            &client,
            rw_addr,
            admin_tok,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&body),
        )
        .await;
        assert_eq!(status, 201, "create {ns}: {err:?}");
    }
    rw_server.shutdown().await.unwrap();

    // Verify hint_cache_warm works on a read-only reader listener (`bind_read_only`) and
    // verify all HTTP method/validation/authorization error contracts.
    let ro_server = NativeApiServer::bind_read_only(
        "127.0.0.1:0".parse().unwrap(),
        true,
        Arc::clone(&api),
        verifier,
    )
    .await
    .unwrap();
    let ro_addr = ro_server.local_addr();

    // Missing RAM cache on `setup_api` returns `skipped`, while sharded metadata is accurate
    // and `x-s3search-shard-hint` is emitted.
    for (ns, expected_shards) in [("warm-single", 1usize), ("warm-sharded", 4usize)] {
        let resp = client
            .get(format!(
                "http://{ro_addr}/v1/namespaces/{ns}/hint_cache_warm"
            ))
            .header("authorization", format!("Bearer {admin_tok}"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(
            resp.headers()
                .get("x-s3search-shard-hint")
                .and_then(|v| v.to_str().ok()),
            Some(format!("{tenant}:{ns}").as_str())
        );
        let body_bytes = resp.bytes().await.unwrap();
        let json: Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json["namespace"], ns);
        assert_eq!(json["status"], "skipped");
        assert_eq!(json["shard_count"], expected_shards);
        assert_eq!(json["shards_scheduled"], 0);
    }

    // Table-driven error & auth scope cases.
    struct ContractCase<'a> {
        name: &'static str,
        token: &'a str,
        method: &'a str,
        target: &'a str,
        body: Option<&'a [u8]>,
        expected_status: u16,
        expected_err: Option<&'static str>,
    }

    let cases = [
        ContractCase {
            name: "missing_namespace_returns_404",
            token: admin_tok,
            method: "GET",
            target: "/v1/namespaces/warm-missing/hint_cache_warm",
            body: None,
            expected_status: 404,
            expected_err: Some("NotFoundException"),
        },
        ContractCase {
            name: "cross_tenant_isolation_returns_404",
            token: other_tenant_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 404,
            expected_err: Some("NotFoundException"),
        },
        ContractCase {
            name: "post_method_not_allowed",
            token: admin_tok,
            method: "POST",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 405,
            expected_err: Some("MethodNotAllowedException"),
        },
        ContractCase {
            name: "put_method_not_allowed",
            token: admin_tok,
            method: "PUT",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 405,
            expected_err: Some("MethodNotAllowedException"),
        },
        ContractCase {
            name: "delete_method_not_allowed",
            token: admin_tok,
            method: "DELETE",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 405,
            expected_err: Some("MethodNotAllowedException"),
        },
        ContractCase {
            name: "non_empty_get_body_rejected",
            token: admin_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: Some(b"{}"),
            expected_status: 400,
            expected_err: Some("ValidationException"),
        },
        ContractCase {
            name: "unexpected_query_string_rejected",
            token: admin_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm?foo=bar",
            body: None,
            expected_status: 400,
            expected_err: Some("ValidationException"),
        },
        ContractCase {
            name: "namespace_read_only_token_denied_query_action",
            token: read_meta_only_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 403,
            expected_err: Some("AccessDeniedException"),
        },
        ContractCase {
            name: "query_token_disallowed_prefix_denied",
            token: query_other_prefix_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 403,
            expected_err: Some("AccessDeniedException"),
        },
        ContractCase {
            name: "query_token_matching_prefix_allowed",
            token: query_warm_prefix_tok,
            method: "GET",
            target: "/v1/namespaces/warm-single/hint_cache_warm",
            body: None,
            expected_status: 200,
            expected_err: None,
        },
    ];

    for case in cases {
        let (status, err, resp) = send_bearer(
            &client,
            ro_addr,
            case.token,
            case.method,
            case.target,
            case.body,
        )
        .await;
        assert_eq!(
            status, case.expected_status,
            "case {}: unexpected status {status} (err={err:?}, body={resp})",
            case.name
        );
        if let Some(expected_err) = case.expected_err {
            assert_eq!(
                err.as_deref(),
                Some(expected_err),
                "case {}: unexpected err header",
                case.name
            );
        }
    }

    ro_server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_hint_cache_warm_cuts_first_query_gets_dedups_and_handles_saturation() {
    use s3search::{
        catalog::Catalog,
        engine::Principal,
        model::{Document, Mutation},
    };

    let tenant = "warm-effect-tenant";
    let backing = Arc::new(TestStore::wrapping(Arc::new(InMemory::new())));
    let shared_io_budget = s3search::storage::ImmutableIoBudget::with_concurrency(16).unwrap();
    let build_api = |with_ram_cache: bool| {
        let store: Arc<dyn object_store::ObjectStore> = backing.clone();
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), "warm-effect-test", None)
                .unwrap()
                .with_collapsed_direct_wal(true),
        );
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "warm-effect-test", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(
            ObjectStoreBlob::new(store)
                .with_conditional_blobs()
                .with_shared_io_budget(&shared_io_budget),
        );
        let mut engine = Engine::with_limits(
            metadata,
            blobs,
            s3search::engine::EngineLimits {
                background_operations: 4,
                ..s3search::engine::EngineLimits::default()
            },
        )
        .unwrap();
        if with_ram_cache {
            engine = engine
                .with_checkpoint_cache(32 * 1024 * 1024)
                .with_centroid_blocks(true);
        }
        let engine = Arc::new(engine);
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: REGION.into(),
                    account_id: ACCOUNT_ID.into(),
                    writer_owner: "warm-effect-writer".into(),
                },
            )
            .unwrap(),
        );
        (engine, catalog, api)
    };

    let tok = "s3s_live_warmeff_secret_0001";
    let verifier = Arc::new(
        SigV4Verifier::for_directory(REGION.into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "warmeff".into(),
                tok.into(),
                tenant.into(),
            )])
            .unwrap(),
    );

    let (seed_engine, seed_catalog, _seed_api) = {
        let store: Arc<dyn object_store::ObjectStore> = backing.clone();
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), "warm-effect-test", None)
                .unwrap()
                .with_collapsed_direct_wal(true),
        );
        let catalog = Arc::new(
            ObjectCatalog::new(store.clone(), "warm-effect-test", None, metadata.clone()).unwrap(),
        );
        let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
        let engine = Arc::new(Engine::new(metadata, blobs));
        let api = Arc::new(
            Api::new(
                Arc::clone(&engine),
                catalog.clone(),
                ApiConfig {
                    region: REGION.into(),
                    account_id: ACCOUNT_ID.into(),
                    writer_owner: "warm-effect-writer".into(),
                },
            )
            .unwrap(),
        );
        (engine, catalog, api)
    };
    let seed_srv = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        Arc::clone(&_seed_api),
        Arc::clone(&verifier),
    )
    .await
    .unwrap();
    let seed_addr = seed_srv.local_addr();
    let client = reqwest::Client::new();
    let principal = Principal::local(tenant.into()).unwrap();

    // Seed: 1-shard (MIN_RECORDS for IVF centroids), 4-shard, a cold foreground control namespace,
    // plus 5 saturation namespaces.
    let specs: [(&str, usize, usize); 3] = [
        ("ns-warm-1", 1, s3v_index::MIN_RECORDS),
        ("ns-warm-4", 4, 16),
        ("ns-cold-fg", 1, 8),
    ];
    let seed_namespace = |ns: &str, shard_count: usize, docs_per_shard: usize| {
        let client = &client;
        let seed_catalog = &seed_catalog;
        let seed_engine = &seed_engine;
        let principal = &principal;
        let ns = ns.to_owned();
        async move {
            let create_body = serde_json::to_vec(&json!({
                "vector": { "dimension": 4, "metric": "cosine" },
                "shard_count": shard_count
            }))
            .unwrap();
            let (status, err, _) = send_bearer(
                client,
                seed_addr,
                tok,
                "PUT",
                &format!("/v1/namespaces/{ns}"),
                Some(&create_body),
            )
            .await;
            assert_eq!(status, 201, "create {ns}: {err:?}");

            let record = seed_catalog
                .get_index(tenant, &ns, "default")
                .await
                .unwrap();
            for (s_idx, shard_id) in record.effective_shards().iter().enumerate() {
                let writer = seed_engine
                    .claim_writer(principal, shard_id, "seed-w")
                    .await
                    .unwrap();
                let mut offset = 0usize;
                while offset < docs_per_shard {
                    let batch_end = (offset + s3search::model::MAX_MUTATIONS).min(docs_per_shard);
                    let mutations: Vec<Mutation> = (offset..batch_end)
                        .map(|i| {
                            let angle = (i as f32) * 0.01 + (s_idx as f32) * 0.25;
                            Mutation::Upsert {
                                document: Document {
                                    key: format!("s{s_idx}-d{i:04}"),
                                    vector: vec![angle.cos(), angle.sin(), 0.0, 0.0],
                                    metadata: BTreeMap::from([(
                                        "tag".into(),
                                        json!(if i % 2 == 0 { "even" } else { "odd" }),
                                    )]),
                                    text: None,
                                },
                            }
                        })
                        .collect();
                    seed_engine
                        .apply(
                            principal,
                            shard_id,
                            &writer,
                            &format!("seed-{ns}-{s_idx}-{offset}"),
                            mutations,
                        )
                        .await
                        .unwrap();
                    offset = batch_end;
                }
                let manifest = seed_engine
                    .checkpoint(principal, shard_id, &writer, 0)
                    .await
                    .unwrap();
                assert_eq!(manifest.generation, 1);
            }
        }
    };

    for &(ns, shard_count, docs_per_shard) in &specs {
        seed_namespace(ns, shard_count, docs_per_shard).await;
    }
    let sat_names = ["sat-0", "sat-1", "sat-2", "sat-3", "sat-4"];
    for ns in sat_names {
        seed_namespace(ns, 1, 8).await;
    }
    seed_srv.shutdown().await.unwrap();

    let query_body = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0, 0.0, 0.0],
        "top_k": 5,
        "consistency": "eventual"
    }))
    .unwrap();

    // 1. Control unwarmed reader: measure cold GETs on first query for 1-shard & 4-shard.
    let (_, _, ctrl_api) = build_api(true);
    let ctrl_srv = NativeApiServer::bind_read_only(
        "127.0.0.1:0".parse().unwrap(),
        true,
        Arc::clone(&ctrl_api),
        Arc::clone(&verifier),
    )
    .await
    .unwrap();
    let ctrl_addr = ctrl_srv.local_addr();
    let mut unwarmed_query_gets = BTreeMap::new();
    for ns in ["ns-warm-1", "ns-warm-4"] {
        let before = backing.stats().get_calls;
        let (status, err, resp) = send_bearer(
            &client,
            ctrl_addr,
            tok,
            "POST",
            &format!("/v1/namespaces/{ns}/query"),
            Some(&query_body),
        )
        .await;
        assert_eq!(status, 200, "control query {ns}: {err:?}");
        assert!(!resp["hits"].as_array().unwrap().is_empty());
        unwarmed_query_gets.insert(ns, backing.stats().get_calls - before);
    }
    ctrl_srv.shutdown().await.unwrap();

    // 2. Warmed reader: hint_cache_warm cuts first query GETs, deduplicates via already_warm,
    //    and resets cooldown on evict_tenant_cache.
    let (warm_engine, _, warm_api) = build_api(true);
    let warm_srv = NativeApiServer::bind_read_only(
        "127.0.0.1:0".parse().unwrap(),
        true,
        Arc::clone(&warm_api),
        Arc::clone(&verifier),
    )
    .await
    .unwrap();
    let warm_addr = warm_srv.local_addr();

    for (ns, expected_shards) in [("ns-warm-1", 1usize), ("ns-warm-4", 4usize)] {
        let (status, err, resp) = send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            &format!("/v1/namespaces/{ns}/hint_cache_warm"),
            None,
        )
        .await;
        assert_eq!(status, 200, "hint {ns}: {err:?}");
        assert_eq!(resp["status"], "accepted");
        assert_eq!(resp["shard_count"], expected_shards);
        assert_eq!(resp["shards_scheduled"], expected_shards);

        warm_api.wait_for_warm_hint(tenant, ns, "default").await;

        // Immediate repeat hint returns already_warm with 0 extra storage GETs.
        let gets_before_dedup = backing.stats().get_calls;
        let (status2, err2, resp2) = send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            &format!("/v1/namespaces/{ns}/hint_cache_warm"),
            None,
        )
        .await;
        assert_eq!(status2, 200, "repeat hint {ns}: {err2:?}");
        assert_eq!(resp2["status"], "already_warm");
        assert_eq!(resp2["shards_scheduled"], 0);
        assert_eq!(
            backing.stats().get_calls,
            gets_before_dedup,
            "already_warm hint must perform zero storage GETs"
        );

        // First subsequent query performs strictly fewer GETs than the unwarmed control reader.
        let before_q = backing.stats().get_calls;
        let (q_status, q_err, q_resp) = send_bearer(
            &client,
            warm_addr,
            tok,
            "POST",
            &format!("/v1/namespaces/{ns}/query"),
            Some(&query_body),
        )
        .await;
        assert_eq!(q_status, 200, "warmed query {ns}: {q_err:?}");
        assert!(!q_resp["hits"].as_array().unwrap().is_empty());
        let warmed_gets = backing.stats().get_calls - before_q;
        let cold_gets = unwarmed_query_gets[ns];
        assert!(
            warmed_gets < cold_gets,
            "{ns}: expected warmed first query GETs ({warmed_gets}) < unwarmed ({cold_gets})"
        );
    }

    // Tenant cache eviction clears cooldown so hint_cache_warm is accepted again.
    warm_api.evict_tenant_cache(tenant);
    let (status_ev, err_ev, resp_ev) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/ns-warm-1/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(status_ev, 200, "post-evict hint: {err_ev:?}");
    assert_eq!(resp_ev["status"], "accepted");
    warm_api
        .wait_for_warm_hint(tenant, "ns-warm-1", "default")
        .await;

    // Warm query again to ensure ns-warm-1 is resident before saturation hold test.
    let (q_status, _, _) = send_bearer(
        &client,
        warm_addr,
        tok,
        "POST",
        "/v1/namespaces/ns-warm-1/query",
        Some(&query_body),
    )
    .await;
    assert_eq!(q_status, 200);

    // 3. Concurrent HTTP warm hints across `sat-0..3` plus foreground warm & cold storage-miss
    //    queries all succeed without starving foreground reads under shared ImmutableIoBudget
    //    (deterministic 4-permit saturation & skipped checks run under virtual time in unit tests).
    let cold_shard_index_id = seed_catalog
        .get_index(tenant, "ns-cold-fg", "default")
        .await
        .unwrap()
        .effective_shards()[0]
        .index
        .clone();
    backing.track_gets_containing(cold_shard_index_id.clone());
    let cold_gets_before = backing.stats().get_calls;
    let (hint_0, hint_1, hint_2, hint_3, fg_res, cold_res) = tokio::join!(
        send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            "/v1/namespaces/sat-0/hint_cache_warm",
            None
        ),
        send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            "/v1/namespaces/sat-1/hint_cache_warm",
            None
        ),
        send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            "/v1/namespaces/sat-2/hint_cache_warm",
            None
        ),
        send_bearer(
            &client,
            warm_addr,
            tok,
            "GET",
            "/v1/namespaces/sat-3/hint_cache_warm",
            None
        ),
        send_bearer(
            &client,
            warm_addr,
            tok,
            "POST",
            "/v1/namespaces/ns-warm-1/query",
            Some(&query_body)
        ),
        send_bearer(
            &client,
            warm_addr,
            tok,
            "POST",
            "/v1/namespaces/ns-cold-fg/query",
            Some(&query_body)
        ),
    );
    for (ns, (st, er, rp)) in [
        ("sat-0", hint_0),
        ("sat-1", hint_1),
        ("sat-2", hint_2),
        ("sat-3", hint_3),
    ] {
        assert_eq!(st, 200, "concurrent sat accept {ns}: {er:?}");
        assert_eq!(rp["status"], "accepted");
    }
    let (fg_st, fg_er, _) = fg_res;
    assert_eq!(
        fg_st, 200,
        "foreground warm query during warm hints: {fg_er:?}"
    );
    let (cold_st, cold_er, cold_rp) = cold_res;
    assert_eq!(
        cold_st, 200,
        "foreground cold storage-miss query during warm hints: {cold_er:?}"
    );
    assert!(!cold_rp["hits"].as_array().unwrap().is_empty());
    assert!(
        backing.stats().get_calls > cold_gets_before,
        "ns-cold-fg query must exercise a real cold storage miss alongside concurrent warm hints"
    );
    assert!(
        backing.tracked_get_calls(&cold_shard_index_id) > 0,
        "ns-cold-fg query must perform backing-store GETs on its own physical index {cold_shard_index_id} independently of concurrent warm hints"
    );

    for ns in ["sat-0", "sat-1", "sat-2", "sat-3"] {
        warm_api.wait_for_warm_hint(tenant, ns, "default").await;
    }

    let (st_after, er_after, rp_after) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/sat-4/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(st_after, 200, "sat-4 hint: {er_after:?}");
    assert_eq!(rp_after["status"], "accepted");
    warm_api
        .wait_for_warm_hint(tenant, "sat-4", "default")
        .await;

    // 4. Direct engine-level eviction resets `already_warm` without touching `Api`.
    let (st_pre_eng, _, rp_pre_eng) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/sat-4/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(st_pre_eng, 200);
    assert_eq!(rp_pre_eng["status"], "already_warm");
    warm_engine.evict_tenant_cache(tenant);
    let (st_post_eng, _, rp_post_eng) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/sat-4/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(st_post_eng, 200);
    assert_eq!(rp_post_eng["status"], "accepted");
    warm_api
        .wait_for_warm_hint(tenant, "sat-4", "default")
        .await;

    // 5. Failed shard read prevents cooldown (`accepted` again immediately after failure).
    warm_api.evict_tenant_cache(tenant);
    backing.fail_next_get_at("checkpoints");
    let (st_fail, _, rp_fail) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/sat-4/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(st_fail, 200);
    assert_eq!(rp_fail["status"], "accepted");
    warm_api
        .wait_for_warm_hint(tenant, "sat-4", "default")
        .await;
    backing.clear_read_faults();
    let (st_retry, _, rp_retry) = send_bearer(
        &client,
        warm_addr,
        tok,
        "GET",
        "/v1/namespaces/sat-4/hint_cache_warm",
        None,
    )
    .await;
    assert_eq!(st_retry, 200);
    assert_eq!(
        rp_retry["status"], "accepted",
        "failed prewarm must not establish already_warm cooldown"
    );
    warm_api
        .wait_for_warm_hint(tenant, "sat-4", "default")
        .await;

    warm_srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn test_store_tracked_get_calls_excludes_head_requests() {
    use object_store::{ObjectStoreExt, PutPayload, path::Path};

    let store = TestStore::new();
    let path = Path::from("indexes/probe-idx/manifest");
    store
        .put(&path, PutPayload::from_static(b"manifest-bytes"))
        .await
        .unwrap();
    store.track_gets_containing("probe-idx");

    let meta = store.head(&path).await.unwrap();
    assert_eq!(meta.size, b"manifest-bytes".len() as u64);
    assert_eq!(
        store.tracked_get_calls("probe-idx"),
        0,
        "HEAD requests must not increment tracked_get_calls"
    );

    let bytes = store.get(&path).await.unwrap().bytes().await.unwrap();
    assert_eq!(bytes.as_ref(), b"manifest-bytes");
    assert_eq!(
        store.tracked_get_calls("probe-idx"),
        1,
        "non-HEAD GET requests must increment tracked_get_calls"
    );
}

#[tokio::test]
async fn native_http_explain_contracts_isolation_and_redaction() {
    let token_a = "s3s_live_explain-a_synthetic-secret-alpha-0001";
    let token_b = "s3s_live_explain-b_synthetic-secret-beta-0002";
    let (api, base_verifier) = setup_api("explain-tenant-a").await;
    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new(
                    "explain-a".into(),
                    token_a.into(),
                    "explain-tenant-a".into(),
                ),
                BearerCredential::new(
                    "explain-b".into(),
                    token_b.into(),
                    "explain-tenant-b".into(),
                ),
            ])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api.clone(), verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    for (token, ns, docs) in [
        (
            token_a,
            "explain-ns-a",
            json!({
                "documents": [
                    { "key": "a1", "vector": [1.0, 0.0], "metadata": { "tag": "alpha" } },
                    { "key": "a2", "vector": [0.9, 0.1], "metadata": { "tag": "alpha" } },
                    { "key": "a3", "vector": [0.0, 1.0], "metadata": { "tag": "beta" } }
                ]
            }),
        ),
        (
            token_b,
            "explain-ns-b",
            json!({
                "documents": [
                    { "key": "b1", "vector": [0.0, 1.0], "metadata": { "tag": "gamma" } },
                    { "key": "b2", "vector": [0.1, 0.9], "metadata": { "tag": "gamma" } }
                ]
            }),
        ),
    ] {
        let create_body = serde_json::to_vec(&json!({
            "vector": { "dimension": 2, "metric": "cosine" }
        }))
        .unwrap();
        let (status, err, _) = send_bearer(
            &client,
            addr,
            token,
            "PUT",
            &format!("/v1/namespaces/{ns}"),
            Some(&create_body),
        )
        .await;
        assert_eq!(status, 201, "create {ns}: {err:?}");

        let upsert_body = serde_json::to_vec(&docs).unwrap();
        let (status, err, _) = send_bearer(
            &client,
            addr,
            token,
            "POST",
            &format!("/v1/namespaces/{ns}/documents"),
            Some(&upsert_body),
        )
        .await;
        assert_eq!(status, 200, "upsert {ns}: {err:?}");
    }

    // 1. Default / explain=false omits "explain" from wire JSON.
    let no_explain_body = serde_json::to_vec(&json!({
        "vector": [1.0, 0.0],
        "top_k": 2,
        "explain": false
    }))
    .unwrap();
    let (status, err, json) = send_bearer(
        &client,
        addr,
        token_a,
        "POST",
        "/v1/namespaces/explain-ns-a/query",
        Some(&no_explain_body),
    )
    .await;
    assert_eq!(status, 200, "explain=false: {err:?}");
    assert!(
        json.get("explain").is_none(),
        "explain=false must omit explain key: {json}"
    );

    // 2. Unknown field with explain=true is rejected with 400.
    let unknown_body = serde_json::to_vec(&json!({
        "vector": [1.0, 0.0],
        "top_k": 2,
        "explain": true,
        "bogus_field": true
    }))
    .unwrap();
    let (status, _, _) = send_bearer(
        &client,
        addr,
        token_a,
        "POST",
        "/v1/namespaces/explain-ns-a/query",
        Some(&unknown_body),
    )
    .await;
    assert_eq!(status, 400, "unknown field must return 400");

    // 3. Batch query with explain=true is rejected with 400.
    let batch_body = serde_json::to_vec(&json!({
        "queries": [
            { "vector": [1.0, 0.0], "top_k": 2, "explain": true }
        ]
    }))
    .unwrap();
    let (status, _, batch_json) = send_bearer(
        &client,
        addr,
        token_a,
        "POST",
        "/v1/namespaces/explain-ns-a/queries",
        Some(&batch_body),
    )
    .await;
    assert_eq!(
        status, 400,
        "batch explain=true must return 400: {batch_json}"
    );

    // 4. Cold vs warm explain=true queries keep estimates and observed strictly separated.
    let explain_body = serde_json::to_vec(&json!({
        "vector": [1.0, 0.0],
        "top_k": 2,
        "consistency": "eventual",
        "max_staleness_ms": 5000,
        "explain": true
    }))
    .unwrap();
    let (status1, err1, resp1) = send_bearer(
        &client,
        addr,
        token_a,
        "POST",
        "/v1/namespaces/explain-ns-a/query",
        Some(&explain_body),
    )
    .await;
    assert_eq!(status1, 200, "cold explain query: {err1:?}");
    let exp1 = resp1.get("explain").expect("explain present on cold query");
    assert_eq!(exp1["schema_version"], 1);
    assert!(exp1.get("plan").is_some());
    assert!(exp1.get("estimates").is_some());
    assert!(exp1.get("observed").is_some());
    assert_eq!(exp1["observed"]["eligible_shards"], 1);
    assert_eq!(exp1["observed"]["probed_shards"], 1);
    assert!(exp1["observed"]["scored_rows"].as_u64().unwrap() >= 2);
    let cold_gets = exp1["observed"]["io"]["physical_gets"].as_u64().unwrap();

    let (status2, err2, resp2) = send_bearer(
        &client,
        addr,
        token_a,
        "POST",
        "/v1/namespaces/explain-ns-a/query",
        Some(&explain_body),
    )
    .await;
    assert_eq!(status2, 200, "warm explain query: {err2:?}");
    let exp2 = resp2.get("explain").expect("explain present on warm query");
    let warm_gets = exp2["observed"]["io"]["physical_gets"].as_u64().unwrap();
    assert!(
        warm_gets <= cold_gets,
        "warm physical_gets ({warm_gets}) should not exceed cold ({cold_gets})"
    );

    // 5. Binary S3QB\x01 frame carries explain=true through meta_json.
    let bin_meta = br#"{"mode":"vector","top_k":2,"explain":true}"#;
    let bin_body =
        s3search::api::native_http::encode_binary_query_body(bin_meta, &[1.0_f32, 0.0_f32])
            .expect("encode binary query");
    let bin_resp = client
        .post(format!("http://{addr}/v1/namespaces/explain-ns-a/query"))
        .bearer_auth(token_a)
        .header("content-type", "application/vnd.s3search.query+bin")
        .body(bin_body)
        .send()
        .await
        .unwrap();
    assert_eq!(bin_resp.status(), 200);
    let bin_bytes = bin_resp.bytes().await.unwrap();
    let bin_json: Value = serde_json::from_slice(&bin_bytes).unwrap();
    assert_eq!(bin_json["explain"]["schema_version"], 1);
    assert!(
        bin_json["explain"]["observed"]["scored_rows"]
            .as_u64()
            .unwrap()
            >= 2
    );

    // 6. Concurrent asymmetric-tenant exact numerical isolation & strict redaction check.
    let body_a = serde_json::to_vec(&json!({
        "vector": [1.0, 0.0],
        "top_k": 2,
        "explain": true
    }))
    .unwrap();
    let body_b = serde_json::to_vec(&json!({
        "vector": [0.0, 1.0],
        "top_k": 1,
        "explain": true
    }))
    .unwrap();
    let (res_a, res_b) = tokio::join!(
        send_bearer(
            &client,
            addr,
            token_a,
            "POST",
            "/v1/namespaces/explain-ns-a/query",
            Some(&body_a),
        ),
        send_bearer(
            &client,
            addr,
            token_b,
            "POST",
            "/v1/namespaces/explain-ns-b/query",
            Some(&body_b),
        ),
    );
    assert_eq!(res_a.0, 200);
    assert_eq!(res_b.0, 200);
    assert_eq!(res_a.2["hits"].as_array().unwrap().len(), 2);
    assert_eq!(res_b.2["hits"].as_array().unwrap().len(), 1);
    // Exact pre-truncation scored population exceeds top_k for both tenants and stays isolated.
    assert_eq!(res_a.2["explain"]["observed"]["eligible_shards"], 1);
    assert_eq!(res_a.2["explain"]["observed"]["probed_shards"], 1);
    assert_eq!(res_a.2["explain"]["observed"]["scored_rows"], 3);
    assert_eq!(res_b.2["explain"]["observed"]["eligible_shards"], 1);
    assert_eq!(res_b.2["explain"]["observed"]["probed_shards"], 1);
    assert_eq!(res_b.2["explain"]["observed"]["scored_rows"], 2);
    let serialized_a = serde_json::to_string(&res_a.2["explain"]).unwrap();
    let serialized_b = serde_json::to_string(&res_b.2["explain"]).unwrap();
    for (label, text, other_tenant) in [
        ("tenant-a", serialized_a.as_str(), "explain-tenant-b"),
        ("tenant-b", serialized_b.as_str(), "explain-tenant-a"),
    ] {
        for forbidden in [
            "native-http-test",
            "v1/tenants/",
            "checkpoints/",
            "wal/slots/",
            "synthetic-secret",
            "arn:aws:kms",
            other_tenant,
        ] {
            assert!(
                !text.contains(forbidden),
                "{label} explain leaked forbidden substring {forbidden:?}: {text}"
            );
        }
    }

    server.shutdown().await.unwrap();
}

#[test]
fn openapi_disallows_batch_explain_and_documents_disk_cache_hits() {
    let spec = std::fs::read_to_string("docs/openapi/native-v1.yaml")
        .expect("read docs/openapi/native-v1.yaml");
    assert!(
        spec.contains("$ref: \"#/components/schemas/QueryBatchItemRequest\""),
        "QueryBatchRequest.queries.items must reference QueryBatchItemRequest"
    );
    let item_start = spec
        .find("    QueryBatchItemRequest:")
        .expect("QueryBatchItemRequest schema present");
    let item_end = spec[item_start..]
        .find("    QueryBatchRequest:")
        .expect("QueryBatchRequest follows QueryBatchItemRequest");
    let item_block = &spec[item_start..item_start + item_end];
    assert!(
        item_block.contains("$ref: \"#/components/schemas/QueryRequest\""),
        "QueryBatchItemRequest must extend QueryRequest (preserving additionalProperties: false)"
    );
    assert!(
        item_block.contains("const: false"),
        "QueryBatchItemRequest must constrain explain to const: false"
    );
    let io_start = spec
        .find("    ExplainIoCounters:")
        .expect("ExplainIoCounters schema present");
    let io_end = spec[io_start..]
        .find("    ExplainTimingsUs:")
        .expect("ExplainTimingsUs follows ExplainIoCounters");
    let io_block = &spec[io_start..io_start + io_end];
    assert!(
        io_block.contains("- disk_cache_hits") && io_block.contains("disk_cache_hits:"),
        "ExplainIoCounters must require and define disk_cache_hits"
    );

    let timings_start = spec
        .find("    ExplainTimingsUs:")
        .expect("ExplainTimingsUs schema present");
    let timings_end = spec[timings_start..]
        .find("    ExplainObserved:")
        .expect("ExplainObserved follows ExplainTimingsUs");
    let timings_block = &spec[timings_start..timings_start + timings_end];
    assert!(
        timings_block.contains("additionalProperties: false"),
        "ExplainTimingsUs must disallow additional properties"
    );

    let mut required = Vec::new();
    let mut properties: BTreeMap<String, (String, u64)> = BTreeMap::new();
    let mut section = "";
    let mut current_prop: Option<String> = None;
    let mut current_type: Option<String> = None;
    let mut current_min: Option<u64> = None;
    let flush_prop = |props: &mut BTreeMap<String, (String, u64)>,
                      prop: &mut Option<String>,
                      ty: &mut Option<String>,
                      min: &mut Option<u64>| {
        if let Some(name) = prop.take() {
            props.insert(
                name,
                (
                    ty.take().expect("property type present"),
                    min.take().expect("property minimum present"),
                ),
            );
        }
    };
    for line in timings_block.lines() {
        if line == "      required:" {
            section = "required";
            continue;
        }
        if line == "      properties:" {
            section = "properties";
            continue;
        }
        match section {
            "required" => {
                if let Some(field) = line.strip_prefix("        - ") {
                    required.push(field.trim().to_owned());
                }
            }
            "properties" => {
                if let Some(name) = line
                    .strip_prefix("        ")
                    .filter(|rest| !rest.starts_with(' '))
                    .and_then(|rest| rest.strip_suffix(':'))
                {
                    flush_prop(
                        &mut properties,
                        &mut current_prop,
                        &mut current_type,
                        &mut current_min,
                    );
                    current_prop = Some(name.to_owned());
                } else if let Some(ty) = line.strip_prefix("          type: ") {
                    current_type = Some(ty.trim().to_owned());
                } else if let Some(min) = line.strip_prefix("          minimum: ") {
                    current_min = Some(min.trim().parse::<u64>().expect("integer minimum"));
                }
            }
            _ => {}
        }
    }
    flush_prop(
        &mut properties,
        &mut current_prop,
        &mut current_type,
        &mut current_min,
    );

    for optional_field in ["request_decode", "response_encode"] {
        assert!(
            !required.iter().any(|field| field == optional_field),
            "{optional_field} must remain optional in ExplainTimingsUs.required"
        );
        assert_eq!(
            properties
                .get(optional_field)
                .map(|(t, m)| (t.as_str(), *m)),
            Some(("integer", 0)),
            "{optional_field} must be a nonnegative integer in ExplainTimingsUs.properties"
        );
    }

    let validate_timings = |label: &str, value: &Value| {
        let obj = value
            .as_object()
            .unwrap_or_else(|| panic!("{label}: timings_us must be an object"));
        for req in &required {
            assert!(
                obj.contains_key(req),
                "{label}: missing required ExplainTimingsUs field {req}"
            );
        }
        for (key, val) in obj {
            let (ty, min) = properties
                .get(key)
                .unwrap_or_else(|| panic!("{label}: unexpected ExplainTimingsUs field {key}"));
            assert_eq!(ty, "integer", "{label}: field {key} must be integer");
            let n = val
                .as_u64()
                .unwrap_or_else(|| panic!("{label}: field {key} must be nonnegative integer"));
            assert!(n >= *min, "{label}: field {key} ({n}) < minimum ({min})");
        }
    };

    // Validate an actual serialized QueryExplain containing both new fields.
    let mut explain = s3v_query::snapshot::QueryExplainCollector::new().finish();
    explain.observed.timings_us.request_decode = 19;
    explain.observed.timings_us.response_encode = 37;
    let explain_json = serde_json::to_value(&explain).expect("serialize QueryExplain");
    let timings_json = &explain_json["observed"]["timings_us"];
    assert_eq!(timings_json["request_decode"].as_u64(), Some(19));
    assert_eq!(timings_json["response_encode"].as_u64(), Some(37));
    validate_timings("serialized QueryExplain", timings_json);

    // Validate a legacy fixture omitting both additive fields.
    let legacy_json = json!({
        "total": 100,
        "admit_wait": 5,
        "routing_plan": 10,
        "snapshot_select": 15,
        "shard_probe": 50,
        "wave_quorum_gap_max": 3,
        "stage_b_merge": 12,
        "facet_compute": 5
    });
    validate_timings("legacy ExplainTimingsUs", &legacy_json);
    let legacy: s3v_query::snapshot::ExplainTimingsUs =
        serde_json::from_value(legacy_json).expect("deserialize legacy ExplainTimingsUs");
    assert_eq!(legacy.request_decode, 0);
    assert_eq!(legacy.response_encode, 0);
}

#[tokio::test]
async fn native_http_strong_and_hybrid_explain_match_backend_gets_and_initial_shards() {
    let token = "s3s_live_hybexp_synthetic-secret-hybrid-0001";
    let backing = Arc::new(TestStore::new());
    let store: Arc<dyn object_store::ObjectStore> = backing.clone();
    let metadata = Arc::new(
        ObjectMetadata::new(store.clone(), "hybrid-explain-test", None)
            .unwrap()
            .with_collapsed_direct_wal(true),
    );
    let catalog = Arc::new(
        ObjectCatalog::new(store.clone(), "hybrid-explain-test", None, metadata.clone()).unwrap(),
    );
    let blobs = Arc::new(ObjectStoreBlob::new(store).with_conditional_blobs());
    let engine = Arc::new(Engine::new(metadata, blobs));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "hybrid-explain-writer".into(),
            },
        )
        .unwrap(),
    );
    let verifier = Arc::new(
        SigV4Verifier::new_with_sessions(
            REGION.into(),
            vec![LocalCredential {
                access_key: ACCESS_KEY.into(),
                secret_key: SECRET_KEY.into(),
                tenant: "hybrid-explain-tenant".into(),
            }],
            vec![],
        )
        .unwrap()
        .with_bearer_credentials(vec![BearerCredential::new(
            "hybexp".into(),
            token.into(),
            "hybrid-explain-tenant".into(),
        )])
        .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api.clone(), verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    let client = reqwest::Client::new();

    let create_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" },
        "shard_count": 2
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        token,
        "PUT",
        "/v1/namespaces/hybrid-explain-ns",
        Some(&create_body),
    )
    .await;
    assert_eq!(status, 201, "create hybrid namespace: {err:?}");

    let upsert_body = serde_json::to_vec(&json!({
        "documents": [
            { "key": "d1", "vector": [1.0, 0.0], "text": "alpha beta", "metadata": { "tag": "a" } },
            { "key": "d2", "vector": [0.9, 0.1], "text": "alpha gamma", "metadata": { "tag": "a" } },
            { "key": "d3", "vector": [0.8, 0.2], "text": "alpha delta", "metadata": { "tag": "a" } },
            { "key": "d4", "vector": [0.0, 1.0], "text": "alpha epsilon", "metadata": { "tag": "b" } },
            { "key": "d5", "vector": [0.1, 0.9], "text": "alpha zeta", "metadata": { "tag": "b" } },
            { "key": "d6", "vector": [0.2, 0.8], "text": "alpha eta", "metadata": { "tag": "b" } }
        ]
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        token,
        "POST",
        "/v1/namespaces/hybrid-explain-ns/documents",
        Some(&upsert_body),
    )
    .await;
    assert_eq!(status, 200, "upsert hybrid docs: {err:?}");

    backing.track_gets_containing("v1/");
    let hybrid_body = serde_json::to_vec(&json!({
        "mode": "hybrid",
        "vector": [1.0, 0.0],
        "text_query": "alpha",
        "top_k": 2,
        "consistency": "strong",
        "explain": true
    }))
    .unwrap();
    let (status, err, resp) = send_bearer(
        &client,
        addr,
        token,
        "POST",
        "/v1/namespaces/hybrid-explain-ns/query",
        Some(&hybrid_body),
    )
    .await;
    assert_eq!(status, 200, "strong hybrid explain: {err:?}");
    let observed_gets = resp["explain"]["observed"]["io"]["physical_gets"]
        .as_u64()
        .unwrap();
    let observed_bytes = resp["explain"]["observed"]["io"]["stored_bytes_read"]
        .as_u64()
        .unwrap();
    let backend_gets = backing.tracked_get_calls("v1/") as u64;
    assert_eq!(
        observed_gets, backend_gets,
        "strong hybrid EXPLAIN physical_gets must match actual backend GETs (including conditional control reads)"
    );
    assert!(
        observed_gets >= 2,
        "expected conditional/data GETs, got {observed_gets}"
    );
    assert!(observed_bytes > 0, "expected positive stored_bytes_read");
    assert_eq!(resp["explain"]["observed"]["eligible_shards"], 2);
    assert_eq!(resp["explain"]["observed"]["probed_shards"], 2);
    assert_eq!(
        resp["explain"]["plan"]["global_tree_used"], false,
        "tree-less sharded hybrid query must not claim global_tree_used"
    );
    assert!(
        resp["explain"]["observed"]["scored_rows"].as_u64().unwrap() >= 6,
        "expected scored_rows >= 6, got {}",
        resp["explain"]["observed"]["scored_rows"]
    );

    // Filtered eligibility-only routing (no global tree) must also report global_tree_used == false.
    let elig_only_body = serde_json::to_vec(&json!({
        "mode": "vector",
        "vector": [1.0, 0.0],
        "top_k": 2,
        "filter": { "tag": { "$eq": "no-such-tag" } },
        "consistency": "strong",
        "explain": true
    }))
    .unwrap();
    let (status, err, elig_resp) = send_bearer(
        &client,
        addr,
        token,
        "POST",
        "/v1/namespaces/hybrid-explain-ns/query",
        Some(&elig_only_body),
    )
    .await;
    assert_eq!(status, 200, "eligibility-only vector explain: {err:?}");
    assert_eq!(
        elig_resp["explain"]["plan"]["global_tree_used"], false,
        "eligibility-only routing without a global tree must report global_tree_used == false"
    );

    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn native_http_publish_freshness_endpoint_contract() {
    use s3search::auth::BearerAction;

    let tenant = "freshness-http-tenant";
    // Verify default-disabled server rejects freshness:publish with 400.
    let (disabled_api, disabled_base_verifier) = setup_api_with_freshness(tenant, false).await;
    let admin_tok = "s3s_live_freshadm_secret_admin_0001";
    let query_tok = "s3s_live_freshqry_secret_query_0002";
    let disabled_verifier = Arc::new(
        Arc::try_unwrap(disabled_base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "freshadm".into(),
                admin_tok.into(),
                tenant.into(),
            )])
            .unwrap(),
    );
    let disabled_server = NativeApiServer::bind(
        "127.0.0.1:0".parse().unwrap(),
        true,
        disabled_api,
        disabled_verifier,
    )
    .await
    .unwrap();
    let disabled_addr = disabled_server.local_addr();
    let client = reqwest::Client::new();
    let (status, err, _) = send_bearer(
        &client,
        disabled_addr,
        admin_tok,
        "POST",
        "/v1/namespaces/freshness-ns/freshness:publish",
        None,
    )
    .await;
    assert_eq!(
        status, 400,
        "disabled freshness:publish must return 400: {err:?}"
    );
    disabled_server.shutdown().await.unwrap();

    let (api, base_verifier) = setup_api_with_freshness(tenant, true).await;

    let mut query_cred = BearerCredential::new("freshqry".into(), query_tok.into(), tenant.into());
    query_cred.actions = Some(vec![BearerAction::Query]);

    let verifier = Arc::new(
        Arc::try_unwrap(base_verifier)
            .ok()
            .unwrap()
            .with_bearer_credentials(vec![
                BearerCredential::new("freshadm".into(), admin_tok.into(), tenant.into()),
                query_cred,
            ])
            .unwrap(),
    );
    let server = NativeApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();

    let create_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" },
        "shard_count": 2
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "PUT",
        "/v1/namespaces/freshness-ns",
        Some(&create_body),
    )
    .await;
    assert_eq!(status, 201, "create freshness namespace: {err:?}");

    // Success: POST with empty body returns 200 and full response schema fields.
    let (status, err, body) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/freshness-ns/freshness:publish",
        None,
    )
    .await;
    assert_eq!(status, 200, "publish freshness: {err:?}");
    assert_eq!(body["namespace"], "freshness-ns");
    let epoch = body["epoch"].as_u64().expect("epoch must be u64");
    let shard_count = body["shard_count"]
        .as_u64()
        .expect("shard_count must be u64");
    let active_shards = body["active_shards"]
        .as_u64()
        .expect("active_shards must be u64");
    let clean_shards = body["clean_shards"]
        .as_u64()
        .expect("clean_shards must be u64");
    let updated_at_ms = body["updated_at_ms"]
        .as_u64()
        .expect("updated_at_ms must be u64");
    assert!(epoch >= 1, "expected positive epoch, got {epoch}");
    assert_eq!(shard_count, 2);
    assert_eq!(active_shards + clean_shards, shard_count);
    assert!(
        updated_at_ms > 0,
        "expected positive updated_at_ms, got {updated_at_ms}"
    );

    // Wrong method: GET -> 405 MethodNotAllowedException.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "GET",
        "/v1/namespaces/freshness-ns/freshness:publish",
        None,
    )
    .await;
    assert_eq!(status, 405);
    assert_eq!(err.as_deref(), Some("MethodNotAllowedException"));

    // Non-empty body: POST with {} -> 400 ValidationException.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/freshness-ns/freshness:publish",
        Some(b"{}"),
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(err.as_deref(), Some("ValidationException"));

    // Insufficient bearer scope: query-only token -> 403 AccessDeniedException.
    let (status, err, _) = send_bearer(
        &client,
        addr,
        query_tok,
        "POST",
        "/v1/namespaces/freshness-ns/freshness:publish",
        None,
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(err.as_deref(), Some("AccessDeniedException"));

    // Unsharded (single-shard) namespace: POST freshness:publish -> 400 ValidationException.
    let single_body = serde_json::to_vec(&json!({
        "vector": { "dimension": 2, "metric": "cosine" },
        "shard_count": 1
    }))
    .unwrap();
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "PUT",
        "/v1/namespaces/freshness-unsharded",
        Some(&single_body),
    )
    .await;
    assert_eq!(status, 201, "create unsharded namespace: {err:?}");
    let (status, err, _) = send_bearer(
        &client,
        addr,
        admin_tok,
        "POST",
        "/v1/namespaces/freshness-unsharded/freshness:publish",
        None,
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(err.as_deref(), Some("ValidationException"));

    server.shutdown().await.unwrap();
}
