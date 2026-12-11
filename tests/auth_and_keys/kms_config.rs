use s3search::{Error, key_config::KeyProfile};
use serde_json::{Value, json};
const KEY: &str = "arn:aws:kms:us-west-2:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab";
fn profile() -> Value {
    json!({"format_version":1,"provider":"aws_kms","region":"us-west-2","credentials":{"access_key_id":"synthetic-key","secret_access_key":"synthetic-secret"},"tenants":[{"tenant":"synthetic_kms","active_key_arn":KEY,"permitted_key_arns":[KEY]}]})
}
async fn parse(value: Value) -> s3search::Result<KeyProfile> {
    KeyProfile::from_json(&serde_json::to_vec(&value).unwrap()).await
}
#[tokio::test]
async fn kms_feature_profile_is_explicit_and_offline() {
    let parsed = parse(profile()).await;
    #[cfg(feature = "kms")]
    {
        let parsed = parsed.unwrap();
        parsed.validate_tenants(["synthetic_kms".into()]).unwrap();
        assert!(matches!(
            parsed.validate_tenants(["foreign".into()]),
            Err(Error::Invalid(_))
        ));
    }
    #[cfg(not(feature = "kms"))]
    assert!(
        matches!(parsed,Err(Error::Invalid(message)) if message=="AWS KMS support is not enabled")
    );
}
#[tokio::test]
async fn kms_profile_rejects_unknown_fields_without_exposing_values() {
    for (name, mut value, path) in [
        ("root", profile(), 0),
        ("credentials", profile(), 1),
        ("tenant", profile(), 2),
    ] {
        let object = match path {
            0 => value.as_object_mut().unwrap(),
            1 => value["credentials"].as_object_mut().unwrap(),
            _ => value["tenants"][0].as_object_mut().unwrap(),
        };
        object.insert("unexpected".into(), json!("secret-marker-must-not-appear"));
        assert!(
            matches!(parse(value).await,Err(Error::Invalid(message)) if message=="invalid encryption configuration"),
            "{name}"
        );
    }
}
#[cfg(feature = "kms")]
#[tokio::test]
async fn kms_config_variations_fail_before_network() {
    for name in [
        "region",
        "regional mismatch",
        "alias",
        "missing active",
        "duplicate keys",
        "duplicate tenant",
        "invalid tenant",
        "empty tenants",
        "empty credentials",
        "empty token",
        "version",
    ] {
        let mut value = profile();
        match name {
            "region" => value["region"] = json!("https://untrusted.invalid"),
            "regional mismatch" => value["region"] = json!("us-east-1"),
            "alias" => {
                value["tenants"][0]["active_key_arn"] = json!("alias/unsupported");
                value["tenants"][0]["permitted_key_arns"] = json!(["alias/unsupported"]);
            }
            "missing active" => value["tenants"][0]["permitted_key_arns"] = json!([]),
            "duplicate keys" => value["tenants"][0]["permitted_key_arns"] = json!([KEY, KEY]),
            "duplicate tenant" => {
                let tenant = value["tenants"][0].clone();
                value["tenants"].as_array_mut().unwrap().push(tenant);
            }
            "invalid tenant" => value["tenants"][0]["tenant"] = json!("../foreign"),
            "empty tenants" => value["tenants"] = json!([]),
            "empty credentials" => value["credentials"]["secret_access_key"] = json!(""),
            "empty token" => value["credentials"]["session_token"] = json!(""),
            "version" => value["format_version"] = json!(2),
            _ => unreachable!(),
        }
        assert!(
            matches!(parse(value).await, Err(Error::Invalid(_))),
            "{name}"
        );
    }
    let mut with_token = profile();
    with_token["credentials"]["session_token"] = json!("synthetic-token");
    parse(with_token).await.unwrap();
}
#[cfg(feature = "kms")]
fn keys(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| {
            format!("arn:aws:kms:us-west-2:111122223333:key/{i:08x}-12ab-34cd-56ef-1234567890ab")
        })
        .collect()
}
#[cfg(feature = "kms")]
#[tokio::test]
async fn tenant_and_version_limits_are_checked_at_boundaries() {
    for (name, tenants, versions, valid) in [
        ("larger tenant profile", 1_000, 1, true),
        ("above former tenant limit", 65, 1, true),
        ("per tenant at", 1, 32, true),
        ("per tenant above", 1, 33, false),
        ("aggregate at", 4, 32, true),
        ("above former aggregate limit", 5, 26, true),
    ] {
        let mut value = profile();
        let arns = keys(versions);
        value["tenants"]=Value::Array((0..tenants).map(|i|json!({"tenant":format!("synthetic_{i}"),"active_key_arn":arns[0],"permitted_key_arns":arns})).collect());
        assert_eq!(parse(value).await.is_ok(), valid, "{name}");
    }
}
#[tokio::test]
async fn json_size_boundary_is_independent_of_provider_feature() {
    let mut bytes = serde_json::to_vec(&profile()).unwrap();
    bytes.resize(s3search::config::MAX_PRIVATE_PROFILE_BYTES, b' ');
    let parsed = KeyProfile::from_json(&bytes).await;
    #[cfg(feature = "kms")]
    assert!(parsed.is_ok());
    #[cfg(not(feature = "kms"))]
    assert!(
        matches!(parsed,Err(Error::Invalid(message)) if message=="AWS KMS support is not enabled")
    );
    bytes.push(b' ');
    assert!(
        matches!(KeyProfile::from_json(&bytes).await,Err(Error::Invalid(message)) if message=="encryption configuration exceeds limit")
    );
}
