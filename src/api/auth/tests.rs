use super::*;

fn sign_empty_list(access_key: &str, secret_key: &str) -> (String, String, i64) {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let scope = format!("{date}/us-east-1/s3vectors/aws4_request");
    let payload_hash = hex(&Sha256::digest(b"{}"));
    let canonical = format!(
        "POST\n/ListVectorBuckets\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{stamp}\n\ncontent-type;host;x-amz-date\n{payload_hash}"
    );
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = hmac(format!("AWS4{secret_key}").as_bytes(), date.as_bytes());
    let k_region = hmac(&k_date, b"us-east-1");
    let k_service = hmac(&k_region, b"s3vectors");
    let k_signing = hmac(&k_service, b"aws4_request");
    let sig = hex(&hmac(&k_signing, to_sign.as_bytes()));
    (
        stamp,
        format!(
            "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={sig}"
        ),
        now.unix_timestamp(),
    )
}

#[test]
fn credential_fingerprint_distinguishes_same_length_secret_rotation() {
    let a = CredentialBinding::try_from(LocalCredential {
        access_key: "SYNTHETICKEY1".into(),
        secret_key: "secret-same-len-0001".into(),
        tenant: "tenant-a".into(),
    })
    .unwrap();
    let b = CredentialBinding::try_from(LocalCredential {
        access_key: "SYNTHETICKEY1".into(),
        secret_key: "secret-same-len-0002".into(),
        tenant: "tenant-a".into(),
    })
    .unwrap();
    assert_eq!(a.field_bytes(), b.field_bytes());
    assert_ne!(a.credential_fingerprint(), b.credential_fingerprint());
}

#[test]
fn reload_credentials_is_atomic_and_preserves_old_roster_on_error() {
    let verifier = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICKEY1".into(),
            secret_key: "secret-old-value-0001".into(),
            tenant: "tenant-a".into(),
        }],
    )
    .unwrap();
    assert!(verifier.reload_from_json(b"{invalid").is_err());
    assert!(verifier.reload_credentials(Vec::new()).is_err());
    let (stamp, auth_old, now) = sign_empty_list("SYNTHETICKEY1", "secret-old-value-0001");
    let headers = vec![
        ("host".into(), "localhost".into()),
        ("content-type".into(), "application/json".into()),
        ("x-amz-date".into(), stamp.clone()),
        ("authorization".into(), auth_old.clone()),
    ];
    assert!(
        verifier
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/ListVectorBuckets",
                    headers: &headers,
                    body: b"{}",
                },
                now,
            )
            .is_ok()
    );

    let rotated = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHETICKEY1",
            "secret_key": "secret-new-value-0002",
            "tenant": "tenant-a"
        }]
    })
    .to_string();
    verifier.reload_from_json(rotated.as_bytes()).unwrap();
    assert!(
        verifier
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/ListVectorBuckets",
                    headers: &headers,
                    body: b"{}",
                },
                now,
            )
            .is_err()
    );
    let (stamp_new, auth_new, now_new) = sign_empty_list("SYNTHETICKEY1", "secret-new-value-0002");
    let headers_new = vec![
        ("host".into(), "localhost".into()),
        ("content-type".into(), "application/json".into()),
        ("x-amz-date".into(), stamp_new),
        ("authorization".into(), auth_new),
    ];
    assert_eq!(
        verifier
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/ListVectorBuckets",
                    headers: &headers_new,
                    body: b"{}",
                },
                now_new,
            )
            .unwrap()
            .tenant,
        "tenant-a"
    );
}

fn sign_native_request(
    access_key: &str,
    secret_key: &str,
    service: &str,
    method: &str,
    target: &str,
    body: &[u8],
    extra_signed: &[(&str, &str)],
) -> (Vec<(String, String)>, i64) {
    let now = time::OffsetDateTime::now_utc();
    let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
    let stamp = format!(
        "{date}T{:02}{:02}{:02}Z",
        now.hour(),
        now.minute(),
        now.second()
    );
    let (canonical_uri, canonical_query) = parse_native_canonical_target(method, target).unwrap();
    let mut header_map = BTreeMap::from([
        ("host".to_owned(), "localhost".to_owned()),
        ("x-amz-date".to_owned(), stamp.clone()),
    ]);
    for (name, value) in extra_signed {
        header_map.insert(name.to_ascii_lowercase(), (*value).to_owned());
    }
    let signed_headers = header_map.keys().cloned().collect::<Vec<_>>().join(";");
    let payload_hash = hex(&Sha256::digest(body));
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
    let scope = format!("{date}/us-east-1/{service}/aws4_request");
    let to_sign = format!(
        "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
        hex(&Sha256::digest(canonical.as_bytes()))
    );
    let k_date = hmac(format!("AWS4{secret_key}").as_bytes(), date.as_bytes());
    let k_region = hmac(&k_date, b"us-east-1");
    let k_service = hmac(&k_region, service.as_bytes());
    let k_signing = hmac(&k_service, b"aws4_request");
    let sig = hex(&hmac(&k_signing, to_sign.as_bytes()));
    let auth = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={sig}"
    );
    let mut headers: Vec<(String, String)> = header_map.into_iter().collect();
    headers.push(("authorization".into(), auth));
    (headers, now.unix_timestamp())
}

#[test]
fn native_sigv4_accepts_s3search_and_s3vectors_routes_and_enforces_limits() {
    let verifier = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICKEY1".into(),
            secret_key: "secret-native-value-001".into(),
            tenant: "tenant-native".into(),
        }],
    )
    .unwrap();

    for (service, method, target) in [
        (
            "s3search",
            "GET",
            "/v1/namespaces?prefix=docs&max_results=10",
        ),
        ("s3vectors", "GET", "/v1/namespaces/app-ns"),
        ("s3search", "PUT", "/v1/namespaces/app-ns"),
        ("s3search", "POST", "/v1/namespaces/app-ns/documents"),
        ("s3search", "POST", "/v1/namespaces/app-ns/documents:delete"),
        ("s3vectors", "POST", "/v1/namespaces/app-ns/query"),
        ("s3search", "DELETE", "/v1/namespaces/app-ns"),
    ] {
        let body = if matches!(method, "PUT" | "POST") {
            b"{}".as_slice()
        } else {
            b"".as_slice()
        };
        let extra = if target.ends_with("/documents") {
            vec![
                ("content-type", "application/json"),
                ("idempotency-key", "req-native-1"),
            ]
        } else if !body.is_empty() {
            vec![("content-type", "application/json")]
        } else {
            Vec::new()
        };
        let (headers, now) = sign_native_request(
            "SYNTHETICKEY1",
            "secret-native-value-001",
            service,
            method,
            target,
            body,
            &extra,
        );
        let auth = verifier
            .verify_native(
                SignedRequest {
                    method,
                    target,
                    headers: &headers,
                    body,
                },
                now,
            )
            .unwrap();
        assert_eq!(auth.tenant, "tenant-native");
    }

    // 2 MiB body is permitted on POST .../documents, rejected on /query.
    let large_body = vec![b' '; 2 * 1024 * 1024];
    let (doc_headers, doc_now) = sign_native_request(
        "SYNTHETICKEY1",
        "secret-native-value-001",
        "s3search",
        "POST",
        "/v1/namespaces/app-ns/documents",
        &large_body,
        &[("content-type", "application/json")],
    );
    assert!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "POST",
                    target: "/v1/namespaces/app-ns/documents",
                    headers: &doc_headers,
                    body: &large_body,
                },
                doc_now,
            )
            .is_ok()
    );
    let (query_headers, query_now) = sign_native_request(
        "SYNTHETICKEY1",
        "secret-native-value-001",
        "s3search",
        "POST",
        "/v1/namespaces/app-ns/query",
        &large_body,
        &[("content-type", "application/json")],
    );
    assert_eq!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "POST",
                    target: "/v1/namespaces/app-ns/query",
                    headers: &query_headers,
                    body: &large_body,
                },
                query_now,
            )
            .err(),
        Some(AuthError::TooLarge)
    );

    // Unsigned idempotency-key or invalid path/method are rejected.
    let (mut unsigned_idem, now) = sign_native_request(
        "SYNTHETICKEY1",
        "secret-native-value-001",
        "s3search",
        "POST",
        "/v1/namespaces/app-ns/documents",
        b"{}",
        &[("content-type", "application/json")],
    );
    unsigned_idem.push(("idempotency-key".into(), "tampered".into()));
    assert_eq!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "POST",
                    target: "/v1/namespaces/app-ns/documents",
                    headers: &unsigned_idem,
                    body: b"{}",
                },
                now,
            )
            .err(),
        Some(AuthError::Malformed)
    );

    let (empty_headers, now_bad) = (Vec::<(String, String)>::new(), now);
    assert_eq!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "POST",
                    target: "/PutVectors",
                    headers: &empty_headers,
                    body: b"{}",
                },
                now_bad,
            )
            .err(),
        Some(AuthError::Unsupported)
    );
    assert_eq!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "PATCH",
                    target: "/v1/namespaces/app-ns",
                    headers: &empty_headers,
                    body: b"{}",
                },
                now_bad,
            )
            .err(),
        Some(AuthError::Unsupported)
    );
    assert_eq!(
        verifier
            .prepare_native(
                SignedRequest {
                    method: "GET",
                    target: "/v1/namespaces/../secret",
                    headers: &empty_headers,
                    body: b"",
                },
                now_bad,
            )
            .err(),
        Some(AuthError::Malformed)
    );
}

#[test]
fn signing_key_cache_reuses_entries_and_clears_on_reload() {
    let verifier = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICKEY1".into(),
            secret_key: "secret-cache-value-0001".into(),
            tenant: "tenant-cache".into(),
        }],
    )
    .unwrap();
    let (headers, now) = sign_native_request(
        "SYNTHETICKEY1",
        "secret-cache-value-0001",
        "s3search",
        "GET",
        "/v1/namespaces",
        b"",
        &[],
    );
    for _ in 0..3 {
        let auth = verifier
            .verify_native(
                SignedRequest {
                    method: "GET",
                    target: "/v1/namespaces",
                    headers: &headers,
                    body: b"",
                },
                now,
            )
            .unwrap();
        assert_eq!(auth.tenant, "tenant-cache");
    }
    assert_eq!(
        verifier
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .keys
            .len(),
        1
    );

    let (s3v_headers, s3v_now) = sign_native_request(
        "SYNTHETICKEY1",
        "secret-cache-value-0001",
        "s3vectors",
        "GET",
        "/v1/namespaces",
        b"",
        &[],
    );
    assert!(
        verifier
            .verify_native(
                SignedRequest {
                    method: "GET",
                    target: "/v1/namespaces",
                    headers: &s3v_headers,
                    body: b"",
                },
                s3v_now,
            )
            .is_ok()
    );
    assert_eq!(
        verifier
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .keys
            .len(),
        2
    );

    verifier
        .reload_credentials(vec![LocalCredential {
            access_key: "SYNTHETICKEY1".into(),
            secret_key: "secret-cache-value-0002".into(),
            tenant: "tenant-cache".into(),
        }])
        .unwrap();
    assert_eq!(
        verifier
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .keys
            .len(),
        0
    );
    assert!(
        verifier
            .verify_native(
                SignedRequest {
                    method: "GET",
                    target: "/v1/namespaces",
                    headers: &headers,
                    body: b"",
                },
                now,
            )
            .is_err()
    );
}

#[test]
fn native_bearer_credentials_verify_constant_time_and_reject_on_sigv4_verify() {
    let verifier = SigV4Verifier::new(
        "us-east-1".into(),
        vec![LocalCredential {
            access_key: "SYNTHETICKEY1".into(),
            secret_key: "secret-native-value-001".into(),
            tenant: "tenant-native".into(),
        }],
    )
    .unwrap()
    .with_bearer_credentials(vec![BearerCredential::new(
        "native-bearer-1".into(),
        "s3s_live_native-bearer-1_synthetic-secret-0001".into(),
        "tenant-bearer-only".into(),
    )])
    .unwrap();

    assert!(verifier.file_serves("tenant-bearer-only"));
    let headers = vec![(
        "authorization".into(),
        "Bearer s3s_live_native-bearer-1_synthetic-secret-0001".into(),
    )];
    let auth = verifier.verify_native_bearer(&headers).unwrap();
    assert_eq!(auth.tenant, "tenant-bearer-only");
    assert_eq!(auth.access_key, "native-bearer-1");

    // Wrong token, unstructured/malformed tokens, and SigV4 /verify path all fail closed.
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer wrong-bearer-token-0000".into(),
            )])
            .is_err()
    );
    assert!(
        verifier
            .verify_native_bearer(&[(
                "authorization".into(),
                "Bearer s3s_live_native-bearer-1_wrong-secret-0000".into(),
            )])
            .is_err()
    );
    assert!(
        verifier
            .verify_native_bearer(&[("authorization".into(), "Bearer short".into())])
            .is_err()
    );
    assert!(matches!(
        SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![BearerCredential::new(
                "native-bearer-1".into(),
                "unstructured-legacy-token-0001".into(),
                "tenant-bearer-only".into(),
            )]),
        Err(AuthError::InvalidConfiguration)
    ));
    assert!(
        verifier
            .verify(
                SignedRequest {
                    method: "POST",
                    target: "/ListVectorBuckets",
                    headers: &headers,
                    body: b"{}",
                },
                0,
            )
            .is_err()
    );
}

#[test]
fn reload_from_json_clears_bearer_roster_when_emptied_and_caches_unknown_signing_key() {
    let initial_json = serde_json::json!({
        "format_version": 1,
        "credentials": [
            {
                "access_key": "SYNTHETICKEY1",
                "secret_key": "secret-sigv4-value-001",
                "tenant": "tenant-sigv4"
            }
        ],
        "bearer_credentials": [
            {
                "id": "b1",
                "token": "s3s_live_b1_secret_value_0001",
                "tenant": "tenant-sigv4"
            }
        ]
    })
    .to_string();
    let verifier = SigV4Verifier::from_json("us-east-1".into(), initial_json.as_bytes())
        .expect("valid mixed credentials");
    let bearer_headers = vec![(
        "authorization".to_owned(),
        "Bearer s3s_live_b1_secret_value_0001".to_owned(),
    )];
    assert!(verifier.verify_native_bearer(&bearer_headers).is_ok());

    // Reloading with empty/absent bearer_credentials must revoke all previously loaded tokens.
    let cleared_json = serde_json::json!({
        "format_version": 1,
        "credentials": [
            {
                "access_key": "SYNTHETICKEY1",
                "secret_key": "secret-sigv4-value-001",
                "tenant": "tenant-sigv4"
            }
        ],
        "bearer_credentials": []
    })
    .to_string();
    verifier
        .reload_from_json(cleared_json.as_bytes())
        .expect("empty bearer_credentials reload succeeds");
    assert!(verifier.bearer_identities().is_empty());
    assert_eq!(
        verifier.verify_native_bearer(&bearer_headers).err(),
        Some(AuthError::Unauthenticated)
    );

    // Unknown access key caches its dummy derived signing key per (day, region, service).
    let input = SigningInput {
        access_key: "NONEXISTENTKEY1".into(),
        day: "20261209".into(),
        service: "s3search".into(),
        to_sign:
            "AWS4-HMAC-SHA256\n20261209T000000Z\n20261209/us-east-1/s3search/aws4_request\nabc"
                .into(),
        signature: [0u8; 32],
        session_token: None,
    };
    assert_eq!(
        verifier.authenticate(&input, None).err(),
        Some(AuthError::Unauthenticated)
    );
    assert_eq!(
        verifier
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .keys
            .len(),
        1
    );
    assert_eq!(
        verifier.authenticate(&input, None).err(),
        Some(AuthError::Unauthenticated)
    );
    assert_eq!(
        verifier
            .derived_keys
            .lock()
            .expect("sigv4 derived key lock")
            .keys
            .len(),
        1
    );
}

#[test]
fn reload_bearer_credentials_clears_last_token_and_sigv4_only_preserves_bearer_roster() {
    let sigv4_json = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHSIGV4A1",
            "secret_key": "secret-sigv4-value-001",
            "tenant": "tenant-a"
        }]
    })
    .to_string();
    let bearer_json = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "id": "b1",
            "token": "s3s_live_b1_secret_value_0001",
            "tenant": "tenant-a"
        }]
    })
    .to_string();
    let verifier = SigV4Verifier::from_json("us-east-1".into(), sigv4_json.as_bytes())
        .unwrap()
        .with_bearer_credentials_from_json(bearer_json.as_bytes())
        .unwrap();
    let bearer_headers = vec![(
        "authorization".to_owned(),
        "Bearer s3s_live_b1_secret_value_0001".to_owned(),
    )];
    assert!(verifier.verify_native_bearer(&bearer_headers).is_ok());

    // Reloading SigV4-only JSON updates SigV4 without touching externally owned bearer tokens,
    // and rejects files that smuggle inline bearer_credentials.
    let sigv4_rotated = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHSIGV4A2",
            "secret_key": "secret-sigv4-value-002",
            "tenant": "tenant-a"
        }]
    })
    .to_string();
    verifier
        .reload_sigv4_only_from_json(sigv4_rotated.as_bytes())
        .expect("sigv4-only reload succeeds");
    assert!(verifier.file_credential("SYNTHSIGV4A2").is_some());
    assert!(verifier.verify_native_bearer(&bearer_headers).is_ok());

    let sigv4_conflicting = serde_json::json!({
        "format_version": 1,
        "credentials": [{
            "access_key": "SYNTHSIGV4A2",
            "secret_key": "secret-sigv4-value-002",
            "tenant": "tenant-a"
        }],
        "bearer_credentials": [{
            "id": "b2",
            "token": "s3s_live_b2_secret_value_0002",
            "tenant": "tenant-a"
        }]
    })
    .to_string();
    assert_eq!(
        verifier
            .reload_sigv4_only_from_json(sigv4_conflicting.as_bytes())
            .err(),
        Some(AuthError::InvalidConfiguration)
    );
    assert!(verifier.verify_native_bearer(&bearer_headers).is_ok());

    // Empty dedicated bearer file clears the entire bearer roster cleanly.
    let empty_bearer = serde_json::json!({
        "format_version": 1,
        "credentials": []
    })
    .to_string();
    verifier
        .reload_bearer_credentials_from_json(empty_bearer.as_bytes())
        .expect("empty dedicated bearer file revokes last token");
    assert!(verifier.bearer_identities().is_empty());
    assert_eq!(
        verifier.verify_native_bearer(&bearer_headers).err(),
        Some(AuthError::Unauthenticated)
    );
}

#[test]
fn granular_bearer_actions_and_exact_namespaces_validation_contracts() {
    let base_sigv4 = serde_json::json!([{
        "access_key": "SYNTHSIGV4A1",
        "secret_key": "secret-sigv4-value-001",
        "tenant": "tenant-a"
    }]);

    // 1. actions-only without role defaults role to Admin and grants only those actions.
    let query_only_json = serde_json::json!({
        "format_version": 1,
        "credentials": base_sigv4,
        "bearer_credentials": [{
            "id": "bq1",
            "token": "s3s_live_bq1_secret_value_0001",
            "tenant": "tenant-a",
            "actions": ["query", "namespace:read"],
            "namespaces": ["prod", "staging-app"],
            "namespace_prefixes": ["logs-"]
        }]
    })
    .to_string();
    let verifier = SigV4Verifier::from_json("us-east-1".into(), query_only_json.as_bytes())
        .expect("valid granular bearer config");
    let auth = verifier
        .verify_native_bearer(&[(
            "authorization".to_owned(),
            "Bearer s3s_live_bq1_secret_value_0001".to_owned(),
        )])
        .expect("granular token authenticates");
    let scope = auth.scope.expect("bearer scope populated");
    assert!(scope.allows_action(BearerAction::Query));
    assert!(scope.allows_action(BearerAction::NamespaceRead));
    assert!(!scope.allows_action(BearerAction::Fetch));
    assert!(!scope.allows_action(BearerAction::NamespaceList));
    assert!(!scope.allows_action(BearerAction::Upsert));
    assert!(!scope.allows_role(BearerRole::Read));

    // Exact namespaces allow exact match and reject prefix lookalikes unless covered by prefixes.
    for (ns, expected) in [
        ("prod", true),
        ("prod-billing", false),
        ("pro", false),
        ("staging-app", true),
        ("staging-app-2", false),
        ("logs-2026", true),
        ("other", false),
    ] {
        assert_eq!(
            scope.allows_namespace(ns),
            expected,
            "allows_namespace mismatch for {ns}"
        );
    }

    // can_match_prefix table across exact + prefix rules.
    for (prefix, expected) in [
        ("p", true),
        ("prod", true),
        ("prod-billing", false),
        ("logs", true),
        ("logs-2026", true),
        ("other", false),
    ] {
        assert_eq!(
            scope.can_match_prefix(prefix),
            expected,
            "can_match_prefix mismatch for {prefix}"
        );
    }

    // 2. Role + narrowing actions succeeds; role escalation or malformed fields fail closed.
    let valid_narrow = serde_json::json!({
        "format_version": 1,
        "credentials": base_sigv4,
        "bearer_credentials": [{
            "id": "bn1",
            "token": "s3s_live_bn1_secret_value_0001",
            "tenant": "tenant-a",
            "role": "write",
            "actions": ["upsert"]
        }]
    })
    .to_string();
    assert!(SigV4Verifier::from_json("us-east-1".into(), valid_narrow.as_bytes()).is_ok());

    let max_namespaces: Vec<String> = (0..MAX_BEARER_NAMESPACES)
        .map(|i| format!("ns-{i:03}"))
        .collect();
    let max_ok = serde_json::json!({
        "format_version": 1,
        "credentials": base_sigv4,
        "bearer_credentials": [{
            "id": "bmax",
            "token": "s3s_live_bmax_secret_value_0001",
            "tenant": "tenant-a",
            "namespaces": max_namespaces
        }]
    })
    .to_string();
    assert!(SigV4Verifier::from_json("us-east-1".into(), max_ok.as_bytes()).is_ok());

    let too_many_namespaces: Vec<String> = (0..=MAX_BEARER_NAMESPACES)
        .map(|i| format!("ns-{i:03}"))
        .collect();
    let invalid_cases = [
        (
            "empty actions",
            serde_json::json!({ "role": "read", "actions": [] }),
        ),
        (
            "duplicate actions",
            serde_json::json!({ "actions": ["query", "query"] }),
        ),
        (
            "role read escalating to delete",
            serde_json::json!({ "role": "read", "actions": ["delete"] }),
        ),
        (
            "role write escalating to namespace:create",
            serde_json::json!({ "role": "write", "actions": ["namespace:create"] }),
        ),
        (
            "duplicate exact namespaces",
            serde_json::json!({ "namespaces": ["prod", "prod"] }),
        ),
        (
            "too short exact namespace",
            serde_json::json!({ "namespaces": ["ab"] }),
        ),
        (
            "uppercase exact namespace",
            serde_json::json!({ "namespaces": ["PROD"] }),
        ),
        (
            "underscore in exact namespace",
            serde_json::json!({ "namespaces": ["bad_ns"] }),
        ),
        (
            "leading hyphen exact namespace",
            serde_json::json!({ "namespaces": ["-prod"] }),
        ),
        (
            "too many exact namespaces",
            serde_json::json!({ "namespaces": too_many_namespaces }),
        ),
    ];

    for (name, extra) in invalid_cases {
        let mut entry = serde_json::json!({
            "id": "bad1",
            "token": "s3s_live_bad1_secret_value_0001",
            "tenant": "tenant-a",
        });
        entry
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let doc = serde_json::json!({
            "format_version": 1,
            "credentials": base_sigv4,
            "bearer_credentials": [entry]
        })
        .to_string();
        assert_eq!(
            SigV4Verifier::from_json("us-east-1".into(), doc.as_bytes()).err(),
            Some(AuthError::InvalidConfiguration),
            "expected InvalidConfiguration for case '{name}'"
        );
    }
}
