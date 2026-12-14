//! Official AWS S3 Vectors wire-protocol compatibility suite against `ApiServer`.
//!
//! Exercises REST-JSON tagging (`/tags/{resourceArn}`), bucket policies,
//! `nonFilterableMetadataKeys`, 500-vector / 20 MiB `PutVectors` limits,
//! full metadata filters, segmented `ListVectors`, and STS `x-amz-security-token`
//! over loopback HTTP + SigV4 without external network dependencies.

use hmac::{Hmac, KeyInit, Mac};
use object_store::{ObjectStore, memory::InMemory};
use s3search::{
    api::{Api, ApiConfig},
    auth::{LocalCredential, SessionCredential, SigV4Verifier},
    catalog::ObjectCatalog,
    engine::Engine,
    http::ApiServer,
    metadata::object::ObjectMetadata,
    storage::ObjectStoreBlob,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{io::ErrorKind, net::SocketAddr, sync::Arc, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

const REGION: &str = "us-west-2";
const ACCOUNT_ID: &str = "123456789012";
const TENANT: &str = "sdk-compat";
const ACCESS_KEY: &str = "SYNTHETICSDKKEY1";
const SECRET_KEY: &str = "synthetic-sdk-secret-0001";
const STS_ACCESS_KEY: &str = "SYNTHETICSTSKEY1";
const STS_SECRET_KEY: &str = "synthetic-sts-secret-0001";
const STS_TOKEN: &str = "synthetic-sts-token-v1==";

struct Creds<'a> {
    access_key: &'a str,
    secret_key: &'a str,
    session_token: Option<&'a str>,
    sign_session_token: bool,
}

fn static_creds() -> Creds<'static> {
    Creds {
        access_key: ACCESS_KEY,
        secret_key: SECRET_KEY,
        session_token: None,
        sign_session_token: false,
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

fn canonical_tags_uri_and_query(target: &str) -> (String, String) {
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };
    let canonical_uri = if let Some(raw_arn) = raw_path.strip_prefix("/tags/") {
        format!("/tags/{}", uri_encode(raw_arn))
    } else {
        raw_path.to_owned()
    };
    let canonical_query = match raw_query {
        None => String::new(),
        Some(q) => {
            let mut pairs: Vec<(String, String)> = q
                .split('&')
                .filter_map(|p| p.split_once('='))
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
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

fn build_signed_headers(
    creds: &Creds<'_>,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
) -> (String, Vec<(String, String)>) {
    let body_bytes = body.unwrap_or(b"");
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (canonical_uri, canonical_query) = if target.starts_with("/tags/") {
        canonical_tags_uri_and_query(target)
    } else {
        (target.to_owned(), String::new())
    };

    let mut hdrs = vec![
        ("host".to_owned(), "localhost".to_owned()),
        ("x-amz-date".to_owned(), stamp),
    ];
    if body.is_some() {
        hdrs.push(("content-type".to_owned(), "application/json".to_owned()));
    }
    if creds.sign_session_token
        && let Some(token) = creds.session_token
    {
        hdrs.push(("x-amz-security-token".to_owned(), token.to_owned()));
    }
    hdrs.sort_by(|a, b| a.0.cmp(&b.0));

    let signed_headers = hdrs
        .iter()
        .map(|(k, _)| k.as_str())
        .collect::<Vec<_>>()
        .join(";");
    let mut canonical_headers = String::new();
    for (k, v) in &hdrs {
        canonical_headers.push_str(k);
        canonical_headers.push(':');
        canonical_headers.push_str(v);
        canonical_headers.push('\n');
    }
    let payload_hash = hex(&Sha256::digest(body_bytes));
    let canonical = format!(
        "{method}\n{canonical_uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!("{date}/{REGION}/s3vectors/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{}\n{scope}\n{}",
        hdrs.iter().find(|(k, _)| k == "x-amz-date").unwrap().1,
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(
        format!("AWS4{}", creds.secret_key).as_bytes(),
        date.as_bytes(),
    );
    let k_region = mac(&k_date, REGION.as_bytes());
    let k_service = mac(&k_region, b"s3vectors");
    let k_signing = mac(&k_service, b"aws4_request");
    let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={sig}",
        creds.access_key
    );
    (auth, hdrs)
}

fn try_decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = raw;
    loop {
        let line_end = rest.windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&rest[..line_end])
            .expect("chunk size line must be UTF-8")
            .split(';')
            .next()
            .unwrap()
            .trim();
        let chunk_len = usize::from_str_radix(size_line, 16).expect("chunk size must be valid hex");
        rest = &rest[line_end + 2..];
        if chunk_len == 0 {
            if rest.starts_with(b"\r\n") || rest.windows(4).any(|w| w == b"\r\n\r\n") {
                return Some(out);
            }
            return None;
        }
        if rest.len() < chunk_len + 2 {
            return None;
        }
        out.extend_from_slice(&rest[..chunk_len]);
        assert_eq!(
            &rest[chunk_len..chunk_len + 2],
            b"\r\n",
            "missing CRLF after HTTP/1.1 chunk"
        );
        rest = &rest[chunk_len + 2..];
    }
}

fn try_parse_http1_response(
    raw_resp: &[u8],
    eof: bool,
) -> Option<(u16, Option<String>, Option<String>, Value)> {
    let header_end = raw_resp.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head_str =
        std::str::from_utf8(&raw_resp[..header_end]).expect("HTTP/1.1 headers must be UTF-8");
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().expect("missing HTTP/1.1 status line");
    assert!(
        status_line.starts_with("HTTP/1."),
        "unexpected HTTP status line: {status_line}"
    );
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("missing HTTP status code")
        .parse()
        .expect("invalid HTTP status code");

    let mut req_id = None;
    let mut err_type = None;
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        let (name, val) = line
            .split_once(':')
            .expect("malformed HTTP/1.1 response header");
        let name = name.trim();
        let val = val.trim();
        if name.eq_ignore_ascii_case("x-amzn-requestid") {
            req_id = Some(val.to_owned());
        } else if name.eq_ignore_ascii_case("x-amzn-errortype") {
            err_type = Some(val.to_owned());
        } else if name.eq_ignore_ascii_case("content-length") {
            content_length = Some(val.parse().expect("invalid content-length"));
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && val.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
    }

    let raw_body = &raw_resp[header_end + 4..];
    let decoded;
    let body_slice = if is_chunked {
        decoded = try_decode_chunked_body(raw_body)?;
        decoded.as_slice()
    } else if let Some(len) = content_length {
        if raw_body.len() < len {
            if eof {
                panic!(
                    "truncated HTTP/1.1 response body: expected {len}, got {}",
                    raw_body.len()
                );
            }
            return None;
        }
        &raw_body[..len]
    } else if eof {
        raw_body
    } else {
        return None;
    };
    let json = serde_json::from_slice(body_slice).unwrap_or_else(|_| json!({}));
    Some((status, req_id, err_type, json))
}

/// Sends a signed raw HTTP/1.1 request while concurrently reading the response so an
/// intentional early 4xx close on an oversized body does not fail the client write loop.
async fn send_signed_raw_http1(
    addr: SocketAddr,
    creds: &Creds<'_>,
    method: &str,
    target: &str,
    body_bytes: &[u8],
) -> (u16, Option<String>, Option<String>, Value) {
    use std::fmt::Write as _;

    let (auth, hdrs) = build_signed_headers(creds, method, target, Some(body_bytes));
    let mut head = format!("{method} {target} HTTP/1.1\r\nauthorization: {auth}\r\n");
    for (k, v) in &hdrs {
        let _ = write!(&mut head, "{k}: {v}\r\n");
    }
    if !creds.sign_session_token
        && let Some(token) = creds.session_token
    {
        let _ = write!(&mut head, "x-amz-security-token: {token}\r\n");
    }
    let _ = write!(
        &mut head,
        "content-length: {}\r\nconnection: close\r\n\r\n",
        body_bytes.len()
    );

    let stream = TcpStream::connect(addr)
        .await
        .expect("raw HTTP/1.1 connect");
    let (mut reader, mut writer) = stream.into_split();

    let write_fut = async {
        if let Err(err) = writer.write_all(head.as_bytes()).await {
            assert!(
                matches!(
                    err.kind(),
                    ErrorKind::BrokenPipe
                        | ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted
                ),
                "raw HTTP/1.1 header write failed: {err}"
            );
            let _ = writer.shutdown().await;
            return;
        }
        let _ = writer.flush().await;
        tokio::task::yield_now().await;
        for chunk in body_bytes.chunks(16 * 1024) {
            if let Err(err) = writer.write_all(chunk).await {
                assert!(
                    matches!(
                        err.kind(),
                        ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionReset
                            | ErrorKind::ConnectionAborted
                    ),
                    "raw HTTP/1.1 body write failed: {err}"
                );
                break;
            }
            tokio::task::yield_now().await;
        }
        let _ = writer.shutdown().await;
    };

    let read_fut = async {
        let mut raw_resp = Vec::new();
        let mut buf = [0u8; 4096];
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match reader.read(&mut buf).await {
                    Ok(0) => {
                        return try_parse_http1_response(&raw_resp, true)
                            .expect("empty or incomplete raw HTTP/1.1 response");
                    }
                    Ok(n) => {
                        raw_resp.extend_from_slice(&buf[..n]);
                        if let Some(parsed) = try_parse_http1_response(&raw_resp, false) {
                            return parsed;
                        }
                    }
                    Err(err)
                        if matches!(
                            err.kind(),
                            ErrorKind::BrokenPipe
                                | ErrorKind::ConnectionReset
                                | ErrorKind::ConnectionAborted
                        ) =>
                    {
                        if let Some(parsed) = try_parse_http1_response(&raw_resp, true) {
                            return parsed;
                        }
                        panic!("raw HTTP/1.1 response read failed before complete response: {err}");
                    }
                    Err(err) => panic!("raw HTTP/1.1 response read failed: {err}"),
                }
            }
        })
        .await
        .expect("raw HTTP/1.1 response read timed out")
    };

    tokio::pin!(write_fut);
    tokio::pin!(read_fut);
    let mut write_done = false;
    loop {
        tokio::select! {
            parsed = &mut read_fut => return parsed,
            () = &mut write_fut, if !write_done => {
                write_done = true;
            }
        }
    }
}

async fn send_signed(
    client: &reqwest::Client,
    addr: SocketAddr,
    creds: &Creds<'_>,
    method: &str,
    target: &str,
    body: Option<&[u8]>,
) -> (u16, Option<String>, Option<String>, Value) {
    let body_bytes = body.unwrap_or(b"");
    let (auth, hdrs) = build_signed_headers(creds, method, target, body);

    let url = format!("http://{addr}{target}");
    let req_method = method.parse::<reqwest::Method>().unwrap();
    let mut req = client
        .request(req_method, url)
        .header("authorization", auth);
    for (k, v) in &hdrs {
        req = req.header(k.as_str(), v.as_str());
    }
    if !creds.sign_session_token
        && let Some(token) = creds.session_token
    {
        req = req.header("x-amz-security-token", token);
    }
    if !body_bytes.is_empty() {
        req = req.body(body_bytes.to_vec());
    }
    let resp = req.send().await.expect("HTTP request failed");
    let status = resp.status().as_u16();
    let req_id = resp
        .headers()
        .get("x-amzn-requestid")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let err_type = resp
        .headers()
        .get("x-amzn-errortype")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp.bytes().await.expect("HTTP body bytes");
    let json = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({}));
    (status, req_id, err_type, json)
}

async fn rpc(
    client: &reqwest::Client,
    addr: SocketAddr,
    creds: &Creds<'_>,
    op: &str,
    body: Value,
) -> (u16, Option<String>, Option<String>, Value) {
    let raw = body.to_string();
    send_signed(
        client,
        addr,
        creds,
        "POST",
        &format!("/{op}"),
        Some(raw.as_bytes()),
    )
    .await
}

async fn setup_server() -> (Arc<dyn ObjectStore>, ApiServer, SocketAddr) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let metadata = Arc::new(ObjectMetadata::new(store.clone(), "sdk-compat", None).unwrap());
    let catalog =
        Arc::new(ObjectCatalog::new(store.clone(), "sdk-compat", None, metadata.clone()).unwrap());
    let engine = Arc::new(Engine::new(
        metadata,
        Arc::new(ObjectStoreBlob::new(store.clone())),
    ));
    let api = Arc::new(
        Api::new(
            engine,
            catalog,
            ApiConfig {
                region: REGION.into(),
                account_id: ACCOUNT_ID.into(),
                writer_owner: "sdk-compat-writer".into(),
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
                tenant: TENANT.into(),
            }],
            vec![SessionCredential {
                access_key: STS_ACCESS_KEY.into(),
                secret_key: STS_SECRET_KEY.into(),
                session_token: STS_TOKEN.into(),
                tenant: TENANT.into(),
            }],
        )
        .unwrap(),
    );
    let server = ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
        .await
        .unwrap();
    let addr = server.local_addr();
    (store, server, addr)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aws_s3vectors_wire_protocol_conformance_suite() {
    let (store, server, addr) = setup_server().await;
    let client = reqwest::Client::new();
    let creds = static_creds();

    // 1. Lifecycle + AWS response headers (`x-amzn-requestid`, `x-amzn-errortype`).
    let (status, req_id, _, missing_err) = rpc(
        &client,
        addr,
        &creds,
        "GetVectorBucket",
        json!({"vectorBucketName": "missing-bucket"}),
    )
    .await;
    assert_eq!(status, 404);
    assert!(req_id.is_some());
    assert!(missing_err.get("message").is_some());

    let (status, _, _, create_bucket) = rpc(
        &client,
        addr,
        &creds,
        "CreateVectorBucket",
        json!({"vectorBucketName": "sdk-compat-bucket"}),
    )
    .await;
    assert_eq!(status, 200);
    let bucket_arn = create_bucket["vectorBucketArn"]
        .as_str()
        .unwrap()
        .to_owned();

    let (dup_status, _, _, dup_body) = rpc(
        &client,
        addr,
        &creds,
        "CreateVectorBucket",
        json!({"vectorBucketName": "sdk-compat-bucket"}),
    )
    .await;
    assert_eq!(dup_status, 200);
    assert_eq!(dup_body["vectorBucketArn"], bucket_arn);

    // Non-PutVectors >1 MiB body limit stays enforced at 1 MiB.
    let too_big_bucket_body = vec![b' '; 1024 * 1024 + 1];
    let (oversized_status, oversized_req_id, oversized_err, _) = send_signed_raw_http1(
        addr,
        &creds,
        "POST",
        "/CreateVectorBucket",
        &too_big_bucket_body,
    )
    .await;
    assert_eq!(oversized_status, 400);
    assert!(oversized_req_id.is_some());
    assert_eq!(oversized_err.as_deref(), Some("ValidationException"));

    // 2. Bucket policies (`PutVectorBucketPolicy`, `GetVectorBucketPolicy`, `DeleteVectorBucketPolicy`).
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "GetVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-compat-bucket"}),
        )
        .await
        .0,
        404
    );
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "PutVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-compat-bucket", "policy": "not-json"}),
        )
        .await
        .0,
        400
    );
    let policy_doc = r#"{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"s3vectors:GetVectors"}]}"#;
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "PutVectorBucketPolicy",
            json!({"vectorBucketArn": bucket_arn, "policy": policy_doc}),
        )
        .await
        .0,
        200
    );
    let (pol_status, _, _, pol_body) = rpc(
        &client,
        addr,
        &creds,
        "GetVectorBucketPolicy",
        json!({"vectorBucketName": "sdk-compat-bucket"}),
    )
    .await;
    assert_eq!(pol_status, 200);
    assert_eq!(pol_body["policy"], policy_doc);

    // 3. CreateIndex with nonFilterableMetadataKeys + GetIndex round-trip.
    let (idx_status, _, _, idx_body) = rpc(
        &client,
        addr,
        &creds,
        "CreateIndex",
        json!({
            "vectorBucketName": "sdk-compat-bucket",
            "indexName": "sdk.compat.idx",
            "dataType": "float32",
            "dimension": 128,
            "distanceMetric": "cosine",
            "metadataConfiguration": {
                "nonFilterableMetadataKeys": ["payload_note", "source_uri"]
            }
        }),
    )
    .await;
    assert_eq!(idx_status, 200);
    let index_arn = idx_body["indexArn"].as_str().unwrap().to_owned();
    let (dup_idx_status, _, dup_idx_err, _) = rpc(
        &client,
        addr,
        &creds,
        "CreateIndex",
        json!({
            "vectorBucketName": "sdk-compat-bucket",
            "indexName": "sdk.compat.idx",
            "dataType": "float32",
            "dimension": 128,
            "distanceMetric": "cosine"
        }),
    )
    .await;
    assert_eq!(dup_idx_status, 409);
    assert_eq!(dup_idx_err.as_deref(), Some("ConflictException"));
    let (get_idx_status, _, _, get_idx_body) = rpc(
        &client,
        addr,
        &creds,
        "GetIndex",
        json!({"indexArn": index_arn}),
    )
    .await;
    assert_eq!(get_idx_status, 200);
    assert_eq!(
        get_idx_body["index"]["metadataConfiguration"]["nonFilterableMetadataKeys"],
        json!(["payload_note", "source_uri"])
    );

    // 4. Official REST-JSON `/tags/{resourceArn}` endpoints + SigV4 + ObjectCatalog reload persistence.
    let encoded_bucket_arn = uri_encode(&bucket_arn);
    let encoded_index_arn = uri_encode(&index_arn);
    assert_eq!(
        send_signed(
            &client,
            addr,
            &creds,
            "POST",
            &format!("/tags/{encoded_bucket_arn}"),
            Some(
                json!({"tags": {"env": "staging", "team": "search"}})
                    .to_string()
                    .as_bytes()
            ),
        )
        .await
        .0,
        200
    );
    assert_eq!(
        send_signed(
            &client,
            addr,
            &creds,
            "POST",
            &format!("/tags/{encoded_index_arn}"),
            Some(
                json!({"tags": {"tier": "gold", "space key": "team alpha"}})
                    .to_string()
                    .as_bytes()
            ),
        )
        .await
        .0,
        200
    );
    let (tag_get_status, _, _, tag_get_body) = send_signed(
        &client,
        addr,
        &creds,
        "GET",
        &format!("/tags/{encoded_index_arn}"),
        None,
    )
    .await;
    assert_eq!(tag_get_status, 200);
    assert_eq!(
        tag_get_body["tags"],
        json!({"tier": "gold", "space key": "team alpha"})
    );

    // Verify ObjectCatalog persistence across cold catalog reload BEFORE untagging.
    let meta_reload = Arc::new(ObjectMetadata::new(store.clone(), "sdk-compat", None).unwrap());
    let catalog_reload =
        ObjectCatalog::new(store.clone(), "sdk-compat", None, meta_reload).unwrap();
    assert_eq!(
        s3search::catalog::Catalog::get_bucket_policy(&catalog_reload, TENANT, "sdk-compat-bucket")
            .await
            .unwrap()
            .as_deref(),
        Some(policy_doc)
    );
    assert_eq!(
        s3search::catalog::Catalog::list_tags_for_resource(
            &catalog_reload,
            TENANT,
            s3search::catalog::TagTarget::Index {
                bucket: "sdk-compat-bucket",
                index: "sdk.compat.idx"
            }
        )
        .await
        .unwrap()
        .get("tier")
        .map(String::as_str),
        Some("gold")
    );

    assert_eq!(
        send_signed(
            &client,
            addr,
            &creds,
            "DELETE",
            &format!(
                "/tags/{encoded_index_arn}?tagKeys={}",
                uri_encode("space key")
            ),
            None,
        )
        .await
        .0,
        200
    );
    let (_, _, _, after_untag) = send_signed(
        &client,
        addr,
        &creds,
        "GET",
        &format!("/tags/{encoded_index_arn}"),
        None,
    )
    .await;
    assert_eq!(after_untag["tags"], json!({"tier": "gold"}));

    // >50 tags rejected with 400; missing resource tags rejected with 404.
    let mut too_many_tags = serde_json::Map::new();
    for i in 0..51 {
        too_many_tags.insert(format!("k{i}"), json!("v"));
    }
    assert_eq!(
        send_signed(
            &client,
            addr,
            &creds,
            "POST",
            &format!("/tags/{encoded_bucket_arn}"),
            Some(
                json!({ "tags": Value::Object(too_many_tags) })
                    .to_string()
                    .as_bytes()
            ),
        )
        .await
        .0,
        400
    );
    let missing_arn = uri_encode(&format!(
        "arn:aws:s3vectors:{REGION}:{ACCOUNT_ID}:bucket/absent-bucket"
    ));
    assert_eq!(
        send_signed(
            &client,
            addr,
            &creds,
            "GET",
            &format!("/tags/{missing_arn}"),
            None,
        )
        .await
        .0,
        404
    );
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "DeleteVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-compat-bucket"}),
        )
        .await
        .0,
        200
    );
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "GetVectorBucketPolicy",
            json!({"vectorBucketName": "sdk-compat-bucket"}),
        )
        .await
        .0,
        404
    );

    // 5. PutVectors 500 vectors, >1 MiB body (~1.45 MiB), idempotent retry, 501 rejection.
    let pad = "p".repeat(1900);
    let make_vec = |seed: usize| -> Vec<f32> {
        (0..128)
            .map(|d| ((seed + d) % 97) as f32 * 0.123 + 0.1)
            .collect()
    };
    let batch_500: Vec<Value> = (0..500)
        .map(|i| {
            json!({
                "key": format!("k-{i:03}"),
                "data": {"float32": make_vec(i)},
                "metadata": {
                    "rank": i,
                    "group": if i % 2 == 0 { "even" } else { "odd" },
                    "payload_note": format!("note-{i}-{pad}")
                }
            })
        })
        .collect();
    let put_500_payload = json!({
        "vectorBucketName": "sdk-compat-bucket",
        "indexName": "sdk.compat.idx",
        "vectors": batch_500,
        "clientToken": "sdk-put-500-tok-1"
    });
    assert!(put_500_payload.to_string().len() > 1_200_000);
    assert_eq!(
        rpc(&client, addr, &creds, "PutVectors", put_500_payload.clone())
            .await
            .0,
        200
    );
    // Idempotent clientToken replay of multi-chunk 500-vector PutVectors succeeds (`200`).
    assert_eq!(
        rpc(&client, addr, &creds, "PutVectors", put_500_payload)
            .await
            .0,
        200
    );

    let batch_501: Vec<Value> = (0..501)
        .map(|i| json!({"key": format!("too-many-{i}"), "data": {"float32": make_vec(0)}}))
        .collect();
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "PutVectors",
            json!({
                "vectorBucketName": "sdk-compat-bucket",
                "indexName": "sdk.compat.idx",
                "vectors": batch_501
            }),
        )
        .await
        .0,
        400
    );

    // 6. Full filter matrix + nonFilterable rejection + metadata preservation + segmented ListVectors.
    let (filtered_status, _, _, filtered_body) = rpc(
        &client,
        addr,
        &creds,
        "QueryVectors",
        json!({
            "vectorBucketName": "sdk-compat-bucket",
            "indexName": "sdk.compat.idx",
            "topK": 5,
            "queryVector": {"float32": make_vec(0)},
            "filter": {
                "$and": [
                    {"rank": {"$gte": 100, "$lt": 120}},
                    {"group": {"$in": ["even"]}},
                    {"payload_note": {"$ne": "unused"}}
                ]
            }
        }),
    )
    .await;
    // Referencing nonFilterableMetadataKey (`payload_note`) must fail with 400!
    assert_eq!(filtered_status, 400);
    assert!(filtered_body.get("message").is_some());

    let (ok_filter_status, _, _, ok_filter_body) = rpc(
        &client,
        addr,
        &creds,
        "QueryVectors",
        json!({
            "vectorBucketName": "sdk-compat-bucket",
            "indexName": "sdk.compat.idx",
            "topK": 5,
            "queryVector": {"float32": make_vec(0)},
            "returnMetadata": true,
            "filter": {
                "$and": [
                    {"rank": {"$gte": 100, "$lte": 110}},
                    {"group": {"$ne": "odd"}},
                    {"group": {"$exists": true}}
                ]
            }
        }),
    )
    .await;
    assert_eq!(ok_filter_status, 200);
    let hits = ok_filter_body["vectors"].as_array().unwrap();
    assert_eq!(hits.len(), 5);
    assert!(hits[0]["metadata"]["payload_note"].as_str().is_some());

    // Segmented ListVectors disjoint union across 4 segments == 500 keys.
    let mut all_keys = Vec::new();
    for seg in 0..4 {
        let mut cursor = None;
        loop {
            let mut body = json!({
                "vectorBucketName": "sdk-compat-bucket",
                "indexName": "sdk.compat.idx",
                "maxResults": 200,
                "segmentCount": 4,
                "segmentIndex": seg
            });
            if let Some(tok) = cursor.take() {
                body["nextToken"] = tok;
            }
            let (ls_status, _, _, ls_body) = rpc(&client, addr, &creds, "ListVectors", body).await;
            assert_eq!(ls_status, 200);
            for item in ls_body["vectors"].as_array().unwrap() {
                all_keys.push(item["key"].as_str().unwrap().to_owned());
            }
            if let Some(tok) = ls_body.get("nextToken") {
                cursor = Some(tok.clone());
            } else {
                break;
            }
        }
    }
    all_keys.sort();
    all_keys.dedup();
    assert_eq!(all_keys.len(), 500);

    // 7. STS temporary credentials over live HTTP (`x-amz-security-token`).
    let sts_ok = Creds {
        access_key: STS_ACCESS_KEY,
        secret_key: STS_SECRET_KEY,
        session_token: Some(STS_TOKEN),
        sign_session_token: true,
    };
    assert_eq!(
        rpc(&client, addr, &sts_ok, "ListVectorBuckets", json!({}))
            .await
            .0,
        200
    );
    let sts_wrong_token = Creds {
        session_token: Some("wrong-sts-token"),
        ..sts_ok
    };
    let (bad_sts_status, _, bad_sts_err, _) = rpc(
        &client,
        addr,
        &sts_wrong_token,
        "ListVectorBuckets",
        json!({}),
    )
    .await;
    assert_eq!(bad_sts_status, 403);
    assert_eq!(bad_sts_err.as_deref(), Some("AccessDeniedException"));

    // DeleteVectors 501 rejected (`400`), 500 succeeds (`200`).
    let del_501: Vec<String> = (0..501).map(|i| format!("k-{i:03}")).collect();
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "DeleteVectors",
            json!({
                "vectorBucketName": "sdk-compat-bucket",
                "indexName": "sdk.compat.idx",
                "keys": del_501
            }),
        )
        .await
        .0,
        400
    );
    let del_500: Vec<String> = (0..500).map(|i| format!("k-{i:03}")).collect();
    assert_eq!(
        rpc(
            &client,
            addr,
            &creds,
            "DeleteVectors",
            json!({
                "vectorBucketName": "sdk-compat-bucket",
                "indexName": "sdk.compat.idx",
                "keys": del_500
            }),
        )
        .await
        .0,
        200
    );

    server.shutdown().await.unwrap();
}
