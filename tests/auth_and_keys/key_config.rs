use s3search::{
    Error,
    crypto::{KeyContext, inspect_envelope},
    key_config::KeyProfile,
    model::IndexId,
};
use serde_json::{Value, json};
fn version(id: &str, byte: &str) -> Value {
    json!({"key_id":id,"key_hex":byte.repeat(32)})
}
fn tenant(name: &str, current: &str, keys: Vec<Value>) -> Value {
    json!({"tenant":name,"current_key_id":current,"keys":keys})
}
fn profile(tenants: Vec<Value>) -> Value {
    json!({"format_version":1,"provider":"development","allow_development_keys":true,"tenants":tenants})
}
fn context(tenant: &str) -> KeyContext {
    KeyContext {
        index: IndexId {
            tenant: tenant.into(),
            index: "index".into(),
        },
        object_key: format!(
            "v1/tenants/{tenant}/indexes/index/wal/11111111-1111-4111-8111-111111111111"
        ),
    }
}
async fn load(value: &Value) -> s3search::Result<KeyProfile> {
    KeyProfile::from_json(&serde_json::to_vec(value).unwrap()).await
}
#[tokio::test]
async fn scoped_rotation_retains_old_version_and_selects_declared_current() {
    let old = load(&profile(vec![
        tenant("alpha", "old", vec![version("old", "11")]),
        tenant("beta", "old", vec![version("old", "22")]),
    ]))
    .await
    .unwrap();
    old.validate_tenants(vec!["beta".into(), "alpha".into()])
        .unwrap();
    assert!(matches!(
        old.validate_tenants(vec!["alpha".into()]),
        Err(Error::Invalid(_))
    ));
    let cipher = old
        .codec
        .encrypt(&context("alpha"), b"synthetic payload")
        .await
        .unwrap();
    let mut self_managed = profile(vec![
        tenant(
            "alpha",
            "new",
            vec![version("new", "33"), version("old", "11")],
        ),
        tenant("beta", "old", vec![version("old", "22")]),
    ]);
    self_managed["provider"] = json!("self_managed");
    self_managed
        .as_object_mut()
        .unwrap()
        .remove("allow_development_keys");
    let rotated = load(&self_managed).await.unwrap();
    assert_eq!(
        rotated
            .codec
            .decrypt(&context("alpha"), &cipher)
            .await
            .unwrap()
            .as_ref(),
        b"synthetic payload"
    );
    let new = rotated
        .codec
        .encrypt(&context("alpha"), b"synthetic new payload")
        .await
        .unwrap();
    assert_eq!(inspect_envelope(&new).unwrap().key_id, "new");
    assert!(matches!(
        rotated.codec.decrypt(&context("beta"), &cipher).await,
        Err(Error::Corrupt(_))
    ));
    assert!(matches!(
        rotated
            .codec
            .encrypt(&context("unknown"), b"synthetic")
            .await,
        Err(Error::Unauthorized)
    ));
    assert!(matches!(
        old.codec.decrypt(&context("alpha"), &new).await,
        Err(Error::Dependency(_))
    ));
}
#[tokio::test]
async fn strict_profile_rejects_unsupported_and_malformed_config_safely() {
    let base = profile(vec![tenant("alpha", "key", vec![version("key", "11")])]);
    let mut cases = Vec::new();
    for (name, field, value) in [
        ("missing_optin", "allow_development_keys", json!(false)),
        ("wrong_provider", "provider", json!("vault")),
        ("wrong_version", "format_version", json!(2)),
        ("unknown_field", "extra", json!(true)),
    ] {
        let mut input = base.clone();
        input[field] = value;
        cases.push((name, input));
    }
    cases.extend([
        ("empty_tenants", profile(vec![])),
        (
            "duplicate_tenant",
            profile(vec![
                tenant("alpha", "key", vec![version("key", "11")]),
                tenant("alpha", "key", vec![version("key", "22")]),
            ]),
        ),
        (
            "non_ascii_tenant",
            profile(vec![tenant("álpha", "key", vec![version("key", "11")])]),
        ),
        (
            "path_tenant",
            profile(vec![tenant("../alpha", "key", vec![version("key", "11")])]),
        ),
        (
            "missing_current",
            profile(vec![tenant("alpha", "absent", vec![version("key", "11")])]),
        ),
        ("empty_keys", profile(vec![tenant("alpha", "key", vec![])])),
        (
            "duplicate_keyid",
            profile(vec![tenant(
                "alpha",
                "key",
                vec![version("key", "11"), version("key", "22")],
            )]),
        ),
        (
            "bad_hex",
            profile(vec![tenant("alpha", "key", vec![version("key", "gg")])]),
        ),
        (
            "short_hex",
            profile(vec![tenant(
                "alpha",
                "key",
                vec![json!({"key_id":"key","key_hex":"11"})],
            )]),
        ),
        (
            "non_ascii_hex",
            profile(vec![tenant(
                "alpha",
                "key",
                vec![json!({"key_id":"key","key_hex":"é".repeat(32)})],
            )]),
        ),
        (
            "invalid_keyid",
            profile(vec![tenant(
                "alpha",
                "bad key",
                vec![version("bad key", "11")],
            )]),
        ),
    ]);
    for (name, value) in cases {
        let error = load(&value).await.err().expect(name);
        assert!(matches!(error, Error::Invalid(_)), "{name}: {error}");
        assert!(
            !error.to_string().contains(&"11".repeat(32)),
            "secret leaked in {name}"
        );
    }
    for raw in [
        br#"{"format_version":1,"format_version":1}"#.as_slice(),
        br#"{"format_version":1"#.as_slice(),
    ] {
        assert!(matches!(
            KeyProfile::from_json(raw).await,
            Err(Error::Invalid(_))
        ));
    }
}
#[tokio::test]
async fn key_and_file_limits_cover_boundaries() {
    for count in [31, 32, 33] {
        let value = profile(vec![tenant(
            "alpha",
            "k0",
            (0..count)
                .map(|i| version(&format!("k{i}"), "AB"))
                .collect(),
        )]);
        assert_eq!(load(&value).await.is_ok(), count <= 32, "keys {count}");
    }
    for count in [64, 65, 1_000] {
        let value = profile(
            (0..count)
                .map(|i| tenant(&format!("tenant_{i}"), "key", vec![version("key", "11")]))
                .collect(),
        );
        assert!(load(&value).await.is_ok(), "tenants {count}");
    }
    for total in [127, 128, 129] {
        let value = profile(
            (0..5)
                .map(|i| {
                    let count = (total / 5) + usize::from(i < total % 5);
                    tenant(
                        &format!("tenant_{i}"),
                        "k0",
                        (0..count)
                            .map(|j| version(&format!("k{j}"), "11"))
                            .collect(),
                    )
                })
                .collect(),
        );
        assert!(load(&value).await.is_ok(), "versions {total}");
    }
    let bytes = serde_json::to_vec(&profile(vec![tenant(
        "alpha",
        "key",
        vec![version("key", "11")],
    )]))
    .unwrap();
    let limit = s3search::config::MAX_PRIVATE_PROFILE_BYTES;
    for size in [limit - 1, limit, limit + 1] {
        let mut padded = bytes.clone();
        padded.resize(size, b' ');
        assert_eq!(
            KeyProfile::from_json(&padded).await.is_ok(),
            size <= limit,
            "file size {size}"
        );
    }
}

#[tokio::test]
async fn large_credential_and_key_profiles_preserve_tenant_scope() {
    use s3search::auth::SigV4Verifier;

    let mut credentials = Vec::new();
    let mut tenants = Vec::new();
    for i in 0..1_000 {
        let name = format!("tenant_{i}");
        credentials.push(json!({
            "tenant": name, "access_key": format!("synthetic_{i}"),
            "secret_key": "synthetic-test-secret"
        }));
        tenants.push(json!({
            "tenant": name, "current_key_id": "active",
            "keys": [{"key_id": "active", "key_hex": format!("{i:064x}")}]
        }));
    }
    let auth =
        serde_json::to_vec(&json!({"format_version": 1, "credentials": credentials})).unwrap();
    let verifier = SigV4Verifier::from_json("us-east-1".into(), &auth).unwrap();
    let keys = load(&json!({
        "format_version": 1, "provider": "self_managed", "tenants": tenants
    }))
    .await
    .unwrap();
    keys.validate_tenants(verifier.identities().into_iter().map(|(tenant, _)| tenant))
        .unwrap();
    let owner = context("tenant_999");
    let encoded = keys.codec.encrypt(&owner, b"scoped").await.unwrap();
    assert_eq!(
        keys.codec.decrypt(&owner, &encoded).await.unwrap().as_ref(),
        b"scoped"
    );
    assert!(matches!(
        keys.codec.decrypt(&context("tenant_998"), &encoded).await,
        Err(Error::Corrupt(_))
    ));
}
