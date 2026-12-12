use proptest::prelude::*;
use s3search::auth::{
    AuthError, BearerCredential, BearerRole, LocalCredential, SessionCredential, SigV4Verifier,
    SignedRequest,
};
use serde::Deserialize;
#[derive(Clone, Deserialize)]
struct Fixture {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: String,
    now: i64,
}
#[derive(Deserialize)]
struct Fixtures {
    requests: Vec<Fixture>,
}
fn fixtures() -> Vec<Fixture> {
    serde_json::from_str::<Fixtures>(include_str!("../fixtures/auth_botocore.json"))
        .unwrap()
        .requests
}
fn verifier() -> SigV4Verifier {
    SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICSDK000000001".into(),
            secret_key: "synthetic-secret-only-not-aws-0001".into(),
            tenant: "synthetic_alpha".into(),
        }],
    )
    .unwrap()
}
fn check(v: &SigV4Verifier, f: &Fixture, now: i64) -> Result<String, AuthError> {
    v.verify(
        SignedRequest {
            method: &f.method,
            target: &f.target,
            headers: &f.headers,
            body: f.body.as_bytes(),
        },
        now,
    )
    .map(|a| a.tenant)
}
fn header(f: &mut Fixture, name: &str, value: &str) {
    let h = f
        .headers
        .iter_mut()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .unwrap();
    h.1 = value.into();
}
#[test]
fn botocore_golden_and_replay_window() {
    let v = verifier();
    for f in fixtures() {
        for delta in [-300, 0, 300] {
            assert_eq!(check(&v, &f, f.now + delta).unwrap(), "synthetic_alpha");
        }
        for delta in [-301, 301] {
            assert_eq!(
                check(&v, &f, f.now + delta).unwrap_err(),
                AuthError::Expired
            );
        }
        assert_eq!(check(&v, &f, f.now).unwrap(), check(&v, &f, f.now).unwrap());
    }
}
#[test]
fn tampering_and_unsupported_contract() {
    let base = fixtures().remove(0);
    let v = verifier();
    for (name, kind, expected) in [
        ("body", 0, AuthError::Unauthenticated),
        ("host", 1, AuthError::Unauthenticated),
        ("path", 2, AuthError::Unauthenticated),
        ("signature", 3, AuthError::Unauthenticated),
        ("region", 4, AuthError::Unauthenticated),
        ("service", 5, AuthError::Unauthenticated),
        ("temporary", 6, AuthError::Unsupported),
        ("query", 7, AuthError::Unsupported),
        ("duplicate", 8, AuthError::Malformed),
        ("unsigned x-amz", 9, AuthError::Malformed),
        ("missing authorization", 10, AuthError::Unauthenticated),
        ("unknown key", 11, AuthError::Unauthenticated),
        ("unsigned payload", 12, AuthError::Unsupported),
        ("noncanonical path", 13, AuthError::Unsupported),
        ("unsorted headers", 14, AuthError::Malformed),
    ] {
        let mut f = base.clone();
        match kind {
            0 => f.body.push(' '),
            1 => header(&mut f, "host", "127.0.0.1:4911"),
            2 => f.target = "/GetVectors".into(),
            3 => {
                let h = f
                    .headers
                    .iter_mut()
                    .find(|(n, _)| n == "Authorization")
                    .unwrap();
                let last = h.1.pop().unwrap();
                h.1.push(if last == '0' { '1' } else { '0' });
            }
            4 | 5 | 11 | 14 => {
                let h = f
                    .headers
                    .iter_mut()
                    .find(|(n, _)| n == "Authorization")
                    .unwrap();
                h.1 = match kind {
                    4 => h.1.replace("us-east-1", "us-west-2"),
                    5 => h.1.replace("/s3vectors/", "/s3/"),
                    11 => {
                        h.1.replace("SYNTHETICSDK000000001", "SYNTHETICUNKNOWNKEY01")
                    }
                    _ => h.1.replace(
                        "content-type;host;x-amz-date",
                        "host;content-type;x-amz-date",
                    ),
                };
            }
            6 => f
                .headers
                .push(("x-amz-security-token".into(), "synthetic".into())),
            7 => f.target.push_str("?X-Amz-Signature=synthetic"),
            8 => f.headers.push(("HOST".into(), "127.0.0.1:4910".into())),
            9 => f.headers.push(("x-amz-extra".into(), "value".into())),
            10 => f
                .headers
                .retain(|(n, _)| !n.eq_ignore_ascii_case("authorization")),
            12 => {
                f.headers
                    .push(("x-amz-content-sha256".into(), "UNSIGNED-PAYLOAD".into()));
                let h = f
                    .headers
                    .iter_mut()
                    .find(|(n, _)| n == "Authorization")
                    .unwrap();
                h.1 =
                    h.1.replace("host;x-amz-date", "host;x-amz-content-sha256;x-amz-date");
            }
            13 => f.target = "/%51ueryVectors".into(),
            _ => unreachable!(),
        };
        assert_eq!(check(&v, &f, f.now).unwrap_err(), expected, "{name}");
    }
}
#[test]
fn malformed_dates_are_rejected() {
    let v = verifier();
    for date in [
        "",
        "20261010",
        "20261010T120000",
        "20261310T120000Z",
        "20260230T120000Z",
        "20261010T240000Z",
        "20261010T120060Z",
        "é0261010T120000Z",
    ] {
        let mut f = fixtures().remove(0);
        header(&mut f, "x-amz-date", date);
        assert_eq!(
            check(&v, &f, f.now).unwrap_err(),
            AuthError::Malformed,
            "{date}"
        );
    }
}
#[test]
fn bounds_precede_authentication() {
    let v = verifier();
    for (size, expected) in [
        (1048575, AuthError::Unauthenticated),
        (1048576, AuthError::Unauthenticated),
        (1048577, AuthError::TooLarge),
    ] {
        let body = vec![b' '; size];
        let error = v
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/QueryVectors",
                    headers: &[],
                    body: &body,
                },
                0,
            )
            .err()
            .unwrap();
        assert_eq!(error, expected, "body {size}");
    }
    for (count, expected) in [
        (63, AuthError::Unauthenticated),
        (64, AuthError::Unauthenticated),
        (65, AuthError::TooLarge),
    ] {
        let headers = (0..count)
            .map(|i| (format!("x-test-{i}"), "a".into()))
            .collect::<Vec<_>>();
        assert_eq!(
            v.verify(
                SignedRequest {
                    method: "POST",
                    target: "/QueryVectors",
                    headers: &headers,
                    body: &[]
                },
                0
            )
            .err()
            .unwrap(),
            expected,
            "headers {count}"
        );
    }
}
#[test]
fn strict_secret_safe_configuration() {
    let value = serde_json::json!({"format_version":1,"credentials":[{"access_key":"SYNTHETICSDK000000001","secret_key":"synthetic-secret-only-not-aws-0001","tenant":"synthetic_alpha"}]});
    let bytes = serde_json::to_vec(&value).unwrap();
    let mut at = bytes.clone();
    at.resize(s3search::auth::MAX_AUTH_CONFIG_BYTES, b' ');
    assert!(SigV4Verifier::from_json("us-east-1".into(), &at).is_ok());
    at.push(b' ');
    assert_eq!(
        SigV4Verifier::from_json("us-east-1".into(), &at)
            .err()
            .unwrap(),
        AuthError::TooLarge
    );
    for (name, value) in [
        (
            "wrong version",
            serde_json::json!({"format_version":2,"credentials":[]}),
        ),
        (
            "unknown field",
            serde_json::json!({"format_version":1,"credentials":[],"secret":"do-not-display"}),
        ),
        (
            "empty",
            serde_json::json!({"format_version":1,"credentials":[]}),
        ),
    ] {
        assert_eq!(
            SigV4Verifier::from_json("us-east-1".into(), &serde_json::to_vec(&value).unwrap())
                .err()
                .unwrap(),
            AuthError::InvalidConfiguration,
            "{name}"
        );
    }
}
proptest! {#[test]fn parser_never_panics(target in ".{0,160}",headers in prop::collection::vec((".{0,140}",".{0,200}"),0..67),body in prop::collection::vec(any::<u8>(),0..256),now in any::<i64>()){let v=verifier();let _=v.verify(SignedRequest{method:"POST",target:&target,headers:&headers,body:&body},now);}}
#[test]
fn credential_count_and_secret_boundaries() {
    for count in [0, 1, 64, 65, 1_000] {
        let credentials = (0..count)
            .map(|i| LocalCredential {
                access_key: format!("SYNTHETIC_{i}"),
                secret_key: "synthetic-secret-not-aws".into(),
                tenant: "synthetic".into(),
            })
            .collect();
        let result = SigV4Verifier::new("us-east-1".into(), credentials);
        assert_eq!(result.is_ok(), count > 0, "count {count}");
        if count == 0 {
            assert_eq!(result.err().unwrap(), AuthError::InvalidConfiguration);
        }
    }
    for length in [15, 16, 128, 129] {
        let result = SigV4Verifier::new(
            "us-east-1".into(),
            vec![LocalCredential {
                access_key: "SYNTHETIC".into(),
                secret_key: "x".repeat(length),
                tenant: "synthetic".into(),
            }],
        );
        assert_eq!(
            result.is_ok(),
            (16..=128).contains(&length),
            "secret length {length}"
        );
    }
}
#[test]
fn header_byte_limit_and_scope_identity() {
    let v = verifier();
    // Four bounded values and four one-byte names exactly meet the aggregate cap.
    for size in [16383, 16384, 16385] {
        let payload = size - 4;
        let headers = (0..4)
            .map(|i| ((b'a' + i as u8) as char).to_string())
            .enumerate()
            .map(|(i, name)| (name, "x".repeat(payload / 4 + usize::from(i < payload % 4))))
            .collect::<Vec<_>>();
        let error = v
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/QueryVectors",
                    headers: &headers,
                    body: &[],
                },
                0,
            )
            .err()
            .unwrap();
        assert_eq!(
            error,
            if size > 16384 {
                AuthError::TooLarge
            } else {
                AuthError::Unauthenticated
            },
            "bytes {size}"
        );
    }
    let f = fixtures().remove(0);
    let another_mapping = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICSDK000000001".into(),
            secret_key: "synthetic-secret-only-not-aws-0001".into(),
            tenant: "synthetic_beta".into(),
        }],
    )
    .unwrap();
    assert_eq!(
        check(&another_mapping, &f, f.now).unwrap(),
        "synthetic_beta"
    );
}
proptest! {
 #[test]
 fn authentication_fields_never_panic(authorization in ".{0,4200}",date in ".{0,40}",now in any::<i64>()) {
  let v=verifier();let mut f=fixtures().remove(0);
  header(&mut f,"Authorization",&authorization);header(&mut f,"x-amz-date",&date);
  let _=check(&v,&f,now);
  let mut dated=fixtures().remove(0);header(&mut dated,"x-amz-date",&date);let _=check(&v,&dated,now);
 }
}
#[test]
fn resource_guard_extension_must_be_signed_and_untampered() {
    let v = verifier();
    let mut unsigned = fixtures().remove(0);
    unsigned.headers.push((
        "x-s3search-expected-resource-id".into(),
        "12345678901234567890123456789012".into(),
    ));
    assert_eq!(
        check(&v, &unsigned, unsigned.now).unwrap_err(),
        AuthError::Malformed
    );
    let mut signed = fixtures().pop().unwrap();
    assert_eq!(check(&v, &signed, signed.now).unwrap(), "synthetic_alpha");
    header(
        &mut signed,
        "x-s3search-expected-resource-id",
        "22345678901234567890123456789012",
    );
    assert_eq!(
        check(&v, &signed, signed.now).unwrap_err(),
        AuthError::Unauthenticated
    );
}

#[test]
fn partial_credential_parse_failures_keep_errors_secret_free() {
    for (name, bytes) in [
        ("later field type", br#"{"format_version":1,"credentials":[{"access_key":"synthetic","secret_key":"synthetic_secret_never_log_12345","tenant":7}]}"#.as_slice()),
        ("later unknown field", br#"{"format_version":1,"credentials":[{"access_key":"synthetic","secret_key":"synthetic_secret_never_log_12345","tenant":"alpha","unexpected":true}]}"#.as_slice()),
        ("later credential truncated", br#"{"format_version":1,"credentials":[{"access_key":"synthetic","secret_key":"synthetic_secret_never_log_12345","tenant":"alpha"},{"secret_key":"synthetic_secret_never_log_12345""#.as_slice()),
    ] {
        let error = SigV4Verifier::from_json("us-west-2".into(), bytes).err().unwrap();
        assert_eq!(error, AuthError::InvalidConfiguration, "{name}");
        assert!(!format!("{error:?} {error}").contains("synthetic_secret"), "{name}");
    }
}

#[test]
fn programmatic_credentials_respect_the_shared_byte_budget() {
    let credentials = (0..8_000)
        .map(|i| LocalCredential {
            access_key: format!("SYNTHETIC_{i}"),
            secret_key: "x".repeat(128),
            tenant: "synthetic".into(),
        })
        .collect();
    assert_eq!(
        SigV4Verifier::new("us-east-1".into(), credentials).err(),
        Some(AuthError::TooLarge)
    );
}

fn sign_request(
    access_key: &str,
    secret_key: &str,
    session_token: Option<&str>,
    sign_session_token: bool,
) -> (Vec<(String, String)>, i64) {
    use hmac::{Hmac, KeyInit, Mac};
    use sha2::{Digest, Sha256};

    fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
        let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
        m.update(data);
        m.finalize().into_bytes().to_vec()
    }
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (signed_headers, extra) = match session_token {
        Some(token) if sign_session_token => (
            "content-type;host;x-amz-date;x-amz-security-token",
            format!("x-amz-security-token:{token}\n"),
        ),
        _ => ("content-type;host;x-amz-date", String::new()),
    };
    let payload_hash = hex(&Sha256::digest(b"{}"));
    let canonical = format!(
        "POST\n/ListVectorBuckets\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{stamp}\n{extra}\n{signed_headers}\n{payload_hash}"
    );
    let scope = format!("{date}/us-east-1/s3vectors/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = mac(format!("AWS4{secret_key}").as_bytes(), date.as_bytes());
    let k_region = mac(&k_date, b"us-east-1");
    let k_service = mac(&k_region, b"s3vectors");
    let k_signing = mac(&k_service, b"aws4_request");
    let signature = hex(&mac(&k_signing, to_sign.as_bytes()));
    let mut headers = vec![
        ("host".into(), "localhost".into()),
        ("content-type".into(), "application/json".into()),
        ("x-amz-date".into(), stamp),
        (
            "authorization".into(),
            format!(
                "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
            ),
        ),
    ];
    if let Some(token) = session_token {
        headers.push(("x-amz-security-token".into(), token.into()));
    }
    (headers, now.unix_timestamp())
}

#[test]
fn sts_session_tokens_enforce_signing_binding_mismatch_and_json_reload() {
    let static_access = "SYNTHETICSTATIC1";
    let static_secret = "synthetic-static-secret-0001";
    let sts_access = "SYNTHETICSTS0001";
    let sts_secret = "synthetic-sts-secret-value-1";
    let sts_token = "synthetic-sts-session-token-v1==";

    let verifier = SigV4Verifier::new_with_sessions(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: static_access.into(),
            secret_key: static_secret.into(),
            tenant: "static-tenant".into(),
        }],
        vec![SessionCredential {
            access_key: sts_access.into(),
            secret_key: sts_secret.into(),
            session_token: sts_token.into(),
            tenant: "sts-tenant".into(),
        }],
    )
    .unwrap();

    let check_signed = |v: &SigV4Verifier, headers: &[(String, String)], now: i64| {
        v.verify(
            SignedRequest {
                method: "POST",
                target: "/ListVectorBuckets",
                headers,
                body: b"{}",
            },
            now,
        )
        .map(|auth| auth.tenant)
    };

    // Valid signed session token succeeds.
    let (ok_headers, now) = sign_request(sts_access, sts_secret, Some(sts_token), true);
    assert_eq!(
        check_signed(&verifier, &ok_headers, now).unwrap(),
        "sts-tenant"
    );

    // Wrong session token (even properly signed) is rejected as Unauthenticated.
    let (wrong_headers, now) = sign_request(sts_access, sts_secret, Some("wrong-token"), true);
    assert_eq!(
        check_signed(&verifier, &wrong_headers, now).unwrap_err(),
        AuthError::Unauthenticated
    );

    // Missing session token against STS credential is rejected as Unauthenticated.
    let (missing_headers, now) = sign_request(sts_access, sts_secret, None, false);
    assert_eq!(
        check_signed(&verifier, &missing_headers, now).unwrap_err(),
        AuthError::Unauthenticated
    );

    // Unsigned x-amz-security-token header is rejected as Unsupported.
    let (unsigned_headers, now) = sign_request(sts_access, sts_secret, Some(sts_token), false);
    assert_eq!(
        check_signed(&verifier, &unsigned_headers, now).unwrap_err(),
        AuthError::Unsupported
    );

    // Static credential rejects signed x-amz-security-token with Unsupported.
    let (static_sts_headers, now) =
        sign_request(static_access, static_secret, Some(sts_token), true);
    assert_eq!(
        check_signed(&verifier, &static_sts_headers, now).unwrap_err(),
        AuthError::Unsupported
    );

    // JSON loading and reload_from_json support rotating STS credentials cleanly.
    let rotated_token = "synthetic-sts-session-token-v2==";
    let rotated_json = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": sts_access,
            "secret_key": "synthetic-sts-secret-value-2",
            "session_token": rotated_token,
            "tenant": "sts-tenant-rotated"
        }]
    })
    .to_string();
    verifier.reload_from_json(rotated_json.as_bytes()).unwrap();
    assert_eq!(
        check_signed(&verifier, &ok_headers, now).unwrap_err(),
        AuthError::Unauthenticated
    );
    let (rotated_headers, rotated_now) = sign_request(
        sts_access,
        "synthetic-sts-secret-value-2",
        Some(rotated_token),
        true,
    );
    assert_eq!(
        check_signed(&verifier, &rotated_headers, rotated_now).unwrap(),
        "sts-tenant-rotated"
    );
}

#[test]
fn tags_rest_routes_enforce_sigv4_canonicalization_and_reject_unsupported_queries() {
    use hmac::{Hmac, KeyInit, Mac};
    use sha2::{Digest, Sha256};

    fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
        let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
        m.update(data);
        m.finalize().into_bytes().to_vec()
    }
    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    let access_key = "SYNTHETICTAGSKEY1";
    let secret_key = "synthetic-tags-secret-0001";
    let verifier = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: access_key.into(),
            secret_key: secret_key.into(),
            tenant: "tags-tenant".into(),
        }],
    )
    .unwrap();

    let sign_tags = |method: &str,
                     target: &str,
                     canon_uri: &str,
                     canon_query: &str,
                     body: &[u8]| {
        let now = time::OffsetDateTime::now_utc();
        let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
        let stamp = format!(
            "{date}T{:02}{:02}{:02}Z",
            now.hour(),
            now.minute(),
            now.second()
        );
        let payload_hash = hex(&Sha256::digest(body));
        let canonical = format!(
            "{method}\n{canon_uri}\n{canon_query}\nhost:localhost\nx-amz-date:{stamp}\n\nhost;x-amz-date\n{payload_hash}"
        );
        let scope = format!("{date}/us-east-1/s3vectors/aws4_request");
        let to_sign = format!(
            "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
            hex(&Sha256::digest(canonical.as_bytes()))
        );
        let k_date = mac(format!("AWS4{secret_key}").as_bytes(), date.as_bytes());
        let k_region = mac(&k_date, b"us-east-1");
        let k_service = mac(&k_region, b"s3vectors");
        let k_signing = mac(&k_service, b"aws4_request");
        let sig = hex(&mac(&k_signing, to_sign.as_bytes()));
        let headers = vec![
            ("host".into(), "localhost".into()),
            ("x-amz-date".into(), stamp),
            (
                "authorization".into(),
                format!(
                    "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=host;x-amz-date, Signature={sig}"
                ),
            ),
        ];
        (headers, now.unix_timestamp(), target.to_owned())
    };

    let wire_arn = "arn%3Aaws%3As3vectors%3Aus-east-1%3A123456789012%3Abucket%2Fdemo";
    let canon_arn = "arn%253Aaws%253As3vectors%253Aus-east-1%253A123456789012%253Abucket%252Fdemo";

    // DELETE sorts multi-value tagKeys in canonical query string cleanly.
    let (del_headers, now, del_target) = sign_tags(
        "DELETE",
        &format!("/tags/{wire_arn}?tagKeys=zeta&tagKeys=alpha%20key"),
        &format!("/tags/{canon_arn}"),
        "tagKeys=alpha%20key&tagKeys=zeta",
        b"",
    );
    assert_eq!(
        verifier
            .verify(
                SignedRequest {
                    method: "DELETE",
                    target: &del_target,
                    headers: &del_headers,
                    body: b"",
                },
                now,
            )
            .unwrap()
            .tenant,
        "tags-tenant"
    );

    // Query params on GET/POST and non-tagKeys query params on DELETE are rejected.
    for (method, target, err) in [
        (
            "GET",
            format!("/tags/{wire_arn}?tagKeys=a"),
            AuthError::Unsupported,
        ),
        (
            "POST",
            format!("/tags/{wire_arn}?tagKeys=a"),
            AuthError::Unsupported,
        ),
        (
            "DELETE",
            format!("/tags/{wire_arn}?other=a"),
            AuthError::Unsupported,
        ),
        (
            "DELETE",
            format!("/tags/{wire_arn}?X-Amz-Signature=deadbeef"),
            AuthError::Unsupported,
        ),
    ] {
        let body = if method == "POST" {
            b"{}".as_slice()
        } else {
            b"".as_slice()
        };
        let (hdrs, ts, t) = sign_tags(method, &target, &format!("/tags/{canon_arn}"), "", body);
        assert_eq!(
            verifier
                .verify(
                    SignedRequest {
                        method,
                        target: &t,
                        headers: &hdrs,
                        body,
                    },
                    ts,
                )
                .map(|auth| auth.tenant)
                .unwrap_err(),
            err,
            "{method} {target}"
        );
    }
}

#[test]
fn scoped_bearer_keys_lookup_expiry_and_validation_contracts() {
    let live_tok = "s3s_live_k_live_secret_value_0001";
    let test_tok = "s3s_test_ktest_secret_value_0002";
    let unstructured_tok = "synthetic-legacy-bearer-token-003";

    // Note: split_once('_') after `s3s_live_` yields id=`k`, secret=`live_secret_value_0001`.
    let creds_json = serde_json::json!({
        "format_version": 1,
        "credentials": [
            {
                "id": "k",
                "token": live_tok,
                "tenant": "org-alpha",
                "role": "write",
                "namespace_prefixes": ["prod-", "shared-"],
                "expires_at_ms": 2_000_000_000_000u64
            },
            {
                "id": "ktest",
                "token": test_tok,
                "tenant": "org-beta",
                "role": "read",
                "namespace_prefixes": ["staging-"]
            }
        ]
    })
    .to_string();

    let verifier = SigV4Verifier::for_directory("us-east-1".into())
        .unwrap()
        .with_bearer_credentials_from_json(creds_json.as_bytes())
        .unwrap();

    // Table-driven auth checks covering structured live/test keys, unstructured rejection, wrong secret, and expiry boundary.
    enum Expect {
        Ok {
            tenant: &'static str,
            id: &'static str,
            role: BearerRole,
            prefixes: &'static [&'static str],
        },
        Err(AuthError),
    }

    let cases: [(&str, &str, i64, Expect); 7] = [
        (
            "structured live just before expiry",
            live_tok,
            1_999_999_999,
            Expect::Ok {
                tenant: "org-alpha",
                id: "k",
                role: BearerRole::Write,
                prefixes: &["prod-", "shared-"],
            },
        ),
        (
            "structured live exact expiry boundary",
            live_tok,
            2_000_000_000,
            Expect::Err(AuthError::Expired),
        ),
        (
            "structured live past expiry",
            live_tok,
            2_000_000_001,
            Expect::Err(AuthError::Expired),
        ),
        (
            "structured test key valid",
            test_tok,
            2_000_000_001,
            Expect::Ok {
                tenant: "org-beta",
                id: "ktest",
                role: BearerRole::Read,
                prefixes: &["staging-"],
            },
        ),
        (
            "unstructured token rejected in O(1)",
            unstructured_tok,
            2_000_000_001,
            Expect::Err(AuthError::Unauthenticated),
        ),
        (
            "structured known id wrong secret",
            "s3s_live_k_wrong_secret_value_00",
            1_000,
            Expect::Err(AuthError::Unauthenticated),
        ),
        (
            "structured unknown id",
            "s3s_live_unknown_secret_value_0001",
            1_000,
            Expect::Err(AuthError::Unauthenticated),
        ),
    ];

    for (name, token, now_secs, expected) in cases {
        let headers = vec![("authorization".into(), format!("Bearer {token}"))];
        let actual = verifier.verify_native_bearer_at(&headers, now_secs);
        match expected {
            Expect::Ok {
                tenant,
                id,
                role,
                prefixes,
            } => {
                let auth = actual.unwrap_or_else(|e| panic!("{name}: unexpected error {e:?}"));
                assert_eq!(auth.tenant, tenant, "{name}");
                assert_eq!(auth.access_key, id, "{name}");
                let scope = auth.scope.expect("bearer must attach scope");
                assert_eq!(scope.role, role, "{name}");
                let expected_prefixes: Vec<String> =
                    prefixes.iter().map(|p| (*p).to_owned()).collect();
                assert_eq!(scope.namespace_prefixes, expected_prefixes, "{name}");
            }
            Expect::Err(err) => {
                assert_eq!(actual.err(), Some(err), "{name}: expected {err:?}");
            }
        }
    }

    // Check BearerRole::permits & BearerScope helpers explicitly.
    assert!(BearerRole::Admin.permits(BearerRole::Admin));
    assert!(BearerRole::Admin.permits(BearerRole::Write));
    assert!(BearerRole::Admin.permits(BearerRole::Read));
    assert!(!BearerRole::Write.permits(BearerRole::Admin));
    assert!(BearerRole::Write.permits(BearerRole::Write));
    assert!(BearerRole::Write.permits(BearerRole::Read));
    assert!(!BearerRole::Read.permits(BearerRole::Write));
    assert!(BearerRole::Read.permits(BearerRole::Read));

    let single_prefix_scope = verifier
        .verify_native_bearer_at(
            &[("authorization".into(), format!("Bearer {test_tok}"))],
            100,
        )
        .unwrap()
        .scope
        .unwrap();
    assert!(single_prefix_scope.allows_namespace("staging-eu"));
    assert!(!single_prefix_scope.allows_namespace("prod-eu"));
    assert_eq!(
        single_prefix_scope.resolve_list_prefix(None),
        Ok(Some("staging-".into()))
    );
    assert_eq!(
        single_prefix_scope.resolve_list_prefix(Some("staging-a")),
        Ok(Some("staging-a".into()))
    );
    assert_eq!(
        single_prefix_scope.resolve_list_prefix(Some("prod-a")),
        Err(AuthError::Unauthenticated)
    );

    let multi_prefix_scope = verifier
        .verify_native_bearer_at(
            &[("authorization".into(), format!("Bearer {live_tok}"))],
            100,
        )
        .unwrap()
        .scope
        .unwrap();
    assert_eq!(
        multi_prefix_scope.resolve_list_prefix(None),
        Err(AuthError::Unauthenticated)
    );
    assert_eq!(
        multi_prefix_scope.resolve_list_prefix(Some("shared-1")),
        Ok(Some("shared-1".into()))
    );

    // Table-driven malformed configuration rejections.
    let too_many: Vec<String> = (0..33).map(|i| format!("ns-{i}")).collect();
    let too_long = "p".repeat(65);
    let invalid_configs: [(&str, Vec<String>); 5] = [
        ("too many prefixes (>32)", too_many),
        ("empty prefix", vec!["".into()]),
        ("too long prefix (>64)", vec![too_long]),
        ("invalid slash in prefix", vec!["prod/eu".into()]),
        ("duplicate prefix", vec!["prod-".into(), "prod-".into()]),
    ];
    for (case_name, prefixes) in invalid_configs {
        let mut cred = BearerCredential::new(
            "bad-key".into(),
            "s3s_live_bad-key_secret_value_0001".into(),
            "org-bad".into(),
        );
        cred.namespace_prefixes = prefixes;
        let res = SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred]);
        assert!(
            matches!(res, Err(AuthError::InvalidConfiguration)),
            "case `{case_name}` must reject InvalidConfiguration"
        );
    }

    // Reject unstructured configured bearer tokens and structured id mismatches at config load.
    for (case_name, id, token) in [
        (
            "unstructured configured token",
            "legacy-key",
            "synthetic-legacy-bearer-token-003",
        ),
        (
            "structured token embedded id mismatch",
            "bad-key",
            "s3s_live_other-key_secret_value_0001",
        ),
        (
            "wrong prefix s3s_dev",
            "bad-key",
            "s3s_dev_bad-key_secret_value_0001",
        ),
    ] {
        let res = SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                id.into(),
                token.into(),
                "org-bad".into(),
            )]);
        assert!(
            matches!(res, Err(AuthError::InvalidConfiguration)),
            "case `{case_name}` must reject InvalidConfiguration via with_bearer_credentials"
        );

        let bad_json = serde_json::json!({
            "format_version": 1,
            "credentials": [
                {
                    "id": id,
                    "token": token,
                    "tenant": "org-bad"
                }
            ]
        })
        .to_string();
        let json_res = SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials_from_json(bad_json.as_bytes());
        assert!(
            matches!(json_res, Err(AuthError::InvalidConfiguration)),
            "case `{case_name}` must reject InvalidConfiguration via JSON"
        );
    }

    // Dedicated JSON bearer files can start empty or revoke the final token to empty `credentials: []`.
    let empty_bearer_json = serde_json::json!({
        "format_version": 1,
        "credentials": []
    })
    .to_string();
    let initial_bearer_json = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "id": "b1",
            "token": "s3s_live_b1_secret_value_0001",
            "tenant": "org-alpha"
        }]
    })
    .to_string();
    let verifier = SigV4Verifier::for_directory("us-east-1".into())
        .unwrap()
        .with_bearer_credentials_from_json(initial_bearer_json.as_bytes())
        .unwrap();
    let headers = vec![(
        "authorization".to_owned(),
        "Bearer s3s_live_b1_secret_value_0001".to_owned(),
    )];
    assert!(verifier.verify_native_bearer(&headers).is_ok());
    verifier
        .reload_bearer_credentials_from_json(empty_bearer_json.as_bytes())
        .unwrap();
    assert!(verifier.bearer_identities().is_empty());
    assert_eq!(
        verifier.verify_native_bearer(&headers).err(),
        Some(AuthError::Unauthenticated)
    );
}
