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

#[test]
fn sha256_hashed_bearer_verification_and_prefix_contracts() {
    let secret_a = "synthetic-sha256-secret-0001";
    let secret_a_hex = hex(&Sha256::digest(secret_a.as_bytes()));
    let secret_cp = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let secret_cp_hex = hex(&Sha256::digest(secret_cp.as_bytes()));

    let mut cred_a =
        BearerCredential::from_secret_sha256("cp-key-1".into(), secret_a_hex, "tenant-a".into());
    cred_a.role = BearerRole::Write;
    cred_a.actions = Some(vec![BearerAction::Query, BearerAction::Upsert]);
    cred_a.namespaces = vec!["prod-docs".into()];
    cred_a.expires_at_ms = Some(10_000);

    let mut cred_cp = BearerCredential::from_secret_sha256(
        "k_0123456789ab".into(),
        secret_cp_hex,
        "tenant-cp".into(),
    );
    cred_cp.role = BearerRole::Read;

    let verifier = SigV4Verifier::for_directory("us-east-1".into())
        .unwrap()
        .with_bearer_credentials(vec![cred_a, cred_cp])
        .unwrap();

    type AuthCase<'a> = (&'a str, &'a str, i64, Result<(&'a str, &'a str), AuthError>);
    let cases: [AuthCase<'_>; 8] = [
        (
            "valid s3s_live secret_sha256_hex",
            "Bearer s3s_live_cp-key-1_synthetic-sha256-secret-0001",
            9,
            Ok(("tenant-a", "cp-key-1")),
        ),
        (
            "valid s3s_test secret_sha256_hex",
            "Bearer s3s_test_cp-key-1_synthetic-sha256-secret-0001",
            9,
            Ok(("tenant-a", "cp-key-1")),
        ),
        (
            "valid control-plane k_<12hex> key id",
            "Bearer s3s_live_k_0123456789ab_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            9,
            Ok(("tenant-cp", "k_0123456789ab")),
        ),
        (
            "wrong secret rejected",
            "Bearer s3s_live_cp-key-1_wrong-secret-value-0001",
            9,
            Err(AuthError::Unauthenticated),
        ),
        (
            "wrong key id rejected",
            "Bearer s3s_live_other-key_synthetic-sha256-secret-0001",
            9,
            Err(AuthError::Unauthenticated),
        ),
        (
            "unstructured token rejected",
            "Bearer synthetic-sha256-secret-0001",
            9,
            Err(AuthError::Unauthenticated),
        ),
        (
            "missing secret after underscore rejected",
            "Bearer s3s_live_cp-key-1_",
            9,
            Err(AuthError::Unauthenticated),
        ),
        (
            "expired hashed credential rejected",
            "Bearer s3s_live_cp-key-1_synthetic-sha256-secret-0001",
            10,
            Err(AuthError::Expired),
        ),
    ];

    for (name, header, now_secs, expected) in cases {
        let headers = vec![("authorization".to_owned(), header.to_owned())];
        let actual = verifier.verify_native_bearer_at(&headers, now_secs);
        match expected {
            Ok((exp_tenant, exp_id)) => {
                let auth = actual.unwrap_or_else(|e| panic!("case '{name}' failed: {e:?}"));
                assert_eq!(auth.tenant, exp_tenant, "case '{name}' tenant");
                assert_eq!(auth.access_key, exp_id, "case '{name}' access_key");
                if exp_id == "cp-key-1" {
                    let scope = auth.scope.expect("scope populated");
                    assert!(scope.allows_action(BearerAction::Query));
                    assert!(scope.allows_action(BearerAction::Upsert));
                    assert!(!scope.allows_action(BearerAction::Delete));
                    assert!(scope.allows_namespace("prod-docs"));
                    assert!(!scope.allows_namespace("prod-docs-2"));
                }
            }
            Err(exp_err) => {
                assert_eq!(actual.err(), Some(exp_err), "case '{name}' error");
            }
        }
    }
}

#[test]
fn sha256_bearer_config_validation_xor_and_hex_rejections() {
    let valid_hex = hex(&Sha256::digest(b"valid-secret-0001"));
    let upper_hex = valid_hex.to_ascii_uppercase();
    let short_hex = valid_hex[..63].to_owned();
    let long_hex = format!("{valid_hex}0");
    let non_hex = format!("{}g", &valid_hex[..63]);

    // Programmatic BearerCredential XOR and hex checks.
    let mut both_set =
        BearerCredential::from_secret_sha256("k1".into(), valid_hex.clone(), "tenant-a".into());
    both_set.token = "s3s_live_k1_secret_value_0001".into();

    let programmatic_invalid = [
        ("programmatic both set", both_set),
        (
            "programmatic neither set (empty token)",
            BearerCredential::new("k1".into(), String::new(), "tenant-a".into()),
        ),
        (
            "programmatic uppercase hex",
            BearerCredential::from_secret_sha256("k1".into(), upper_hex.clone(), "tenant-a".into()),
        ),
        (
            "programmatic short hex",
            BearerCredential::from_secret_sha256("k1".into(), short_hex.clone(), "tenant-a".into()),
        ),
        (
            "programmatic long hex",
            BearerCredential::from_secret_sha256("k1".into(), long_hex.clone(), "tenant-a".into()),
        ),
        (
            "programmatic non-hex",
            BearerCredential::from_secret_sha256("k1".into(), non_hex.clone(), "tenant-a".into()),
        ),
    ];
    for (name, cred) in programmatic_invalid {
        let res = SigV4Verifier::for_directory("us-east-1".into())
            .unwrap()
            .with_bearer_credentials(vec![cred]);
        assert_eq!(
            res.err(),
            Some(AuthError::InvalidConfiguration),
            "expected InvalidConfiguration for '{name}'"
        );
    }

    // JSON wire XOR, hex, and unknown-field rejections across both versioned and bare-array shapes.
    let json_invalid_entries = [
        (
            "both token and secret_sha256_hex",
            serde_json::json!({
                "id": "k1",
                "token": "s3s_live_k1_secret_value_0001",
                "secret_sha256_hex": valid_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "empty token with secret_sha256_hex",
            serde_json::json!({
                "id": "k1",
                "token": "",
                "secret_sha256_hex": valid_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "neither token nor secret_sha256_hex",
            serde_json::json!({
                "id": "k1",
                "tenant": "tenant-a"
            }),
        ),
        (
            "uppercase hex",
            serde_json::json!({
                "id": "k1",
                "secret_sha256_hex": upper_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "short hex",
            serde_json::json!({
                "id": "k1",
                "secret_sha256_hex": short_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "long hex",
            serde_json::json!({
                "id": "k1",
                "secret_sha256_hex": long_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "non-hex",
            serde_json::json!({
                "id": "k1",
                "secret_sha256_hex": non_hex,
                "tenant": "tenant-a"
            }),
        ),
        (
            "unknown field rejected",
            serde_json::json!({
                "id": "k1",
                "secret_sha256_hex": valid_hex,
                "tenant": "tenant-a",
                "unexpected": true
            }),
        ),
    ];
    for (name, entry) in json_invalid_entries {
        let versioned = serde_json::json!({
            "format_version": 1,
            "credentials": [entry.clone()]
        })
        .to_string();
        assert_eq!(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials_from_json(versioned.as_bytes())
                .err(),
            Some(AuthError::InvalidConfiguration),
            "versioned JSON expected InvalidConfiguration for '{name}'"
        );

        let bare_array = serde_json::Value::Array(vec![entry]).to_string();
        assert_eq!(
            SigV4Verifier::for_directory("us-east-1".into())
                .unwrap()
                .with_bearer_credentials_from_json(bare_array.as_bytes())
                .err(),
            Some(AuthError::InvalidConfiguration),
            "bare JSON array expected InvalidConfiguration for '{name}'"
        );
    }
}

#[test]
fn bare_control_plane_bearer_tokens_json_loads_and_reloads_atomically() {
    let secret_1 = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let secret_1_hex = hex(&Sha256::digest(secret_1.as_bytes()));
    let secret_2 = "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100";
    let secret_2_hex = hex(&Sha256::digest(secret_2.as_bytes()));

    // Matches services/control-plane's DataPlaneBearerTokenEntry[] export in bearer-tokens.json.
    let initial_bare = serde_json::json!([
        {
            "id": "k_aabbccddeeff",
            "secret_sha256_hex": secret_1_hex,
            "tenant": "org-cp-1",
            "role": "write",
            "actions": ["query", "namespace:read"],
            "namespaces": ["prod-exact"],
            "namespace_prefixes": ["logs-"],
            "expires_at_ms": 50_000
        }
    ])
    .to_string();

    let verifier = SigV4Verifier::for_directory("us-east-1".into())
        .unwrap()
        .with_bearer_credentials_from_json(initial_bare.as_bytes())
        .expect("bare control-plane bearer-tokens.json loads");
    assert!(verifier.file_serves("org-cp-1"));

    let headers_1 = vec![(
        "authorization".to_owned(),
        format!("Bearer s3s_live_k_aabbccddeeff_{secret_1}"),
    )];
    let auth = verifier
        .verify_native_bearer_at(&headers_1, 49)
        .expect("valid before expiry");
    assert_eq!(auth.tenant, "org-cp-1");
    assert_eq!(auth.access_key, "k_aabbccddeeff");
    let scope = auth.scope.expect("scope populated");
    assert_eq!(scope.role, BearerRole::Write);
    assert!(scope.allows_action(BearerAction::Query));
    assert!(scope.allows_action(BearerAction::NamespaceRead));
    assert!(!scope.allows_action(BearerAction::Upsert));
    assert!(scope.allows_namespace("prod-exact"));
    assert!(!scope.allows_namespace("prod-exact-2"));
    assert!(scope.allows_namespace("logs-2026"));

    assert_eq!(
        verifier.verify_native_bearer_at(&headers_1, 50).err(),
        Some(AuthError::Expired)
    );

    // Invalid reload leaves existing roster intact.
    assert_eq!(
        verifier
            .reload_bearer_credentials_from_json(b"[{\"id\":\"bad\"}]")
            .err(),
        Some(AuthError::InvalidConfiguration)
    );
    assert!(verifier.verify_native_bearer_at(&headers_1, 49).is_ok());

    // Oversized payload fails closed with TooLarge and preserves existing roster.
    let mut oversized = vec![b' '; MAX_AUTH_CONFIG_BYTES + 1];
    oversized[0] = b'[';
    oversized[1] = b']';
    assert_eq!(
        verifier
            .reload_bearer_credentials_from_json(&oversized)
            .err(),
        Some(AuthError::TooLarge)
    );
    assert!(verifier.verify_native_bearer_at(&headers_1, 49).is_ok());

    // Rotate to a new bare array entry (no optional fields).
    let rotated_bare = serde_json::json!([
        {
            "id": "k_112233445566",
            "secret_sha256_hex": secret_2_hex,
            "tenant": "org-cp-2",
            "role": "read"
        }
    ])
    .to_string();
    verifier
        .reload_bearer_credentials_from_json(rotated_bare.as_bytes())
        .expect("bare array reload rotates token");
    assert_eq!(
        verifier.verify_native_bearer_at(&headers_1, 49).err(),
        Some(AuthError::Unauthenticated)
    );
    let headers_2 = vec![(
        "authorization".to_owned(),
        format!("Bearer s3s_live_k_112233445566_{secret_2}"),
    )];
    let auth_2 = verifier
        .verify_native_bearer_at(&headers_2, 49)
        .expect("rotated bare array token succeeds");
    assert_eq!(auth_2.tenant, "org-cp-2");
    assert_eq!(auth_2.access_key, "k_112233445566");

    // Empty bare array clears the roster cleanly.
    verifier
        .reload_bearer_credentials_from_json(b"  [] \n")
        .expect("empty bare array clears bearer roster");
    assert!(verifier.bearer_identities().is_empty());
    assert_eq!(
        verifier.verify_native_bearer_at(&headers_2, 49).err(),
        Some(AuthError::Unauthenticated)
    );
}
