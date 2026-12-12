//! Opt-in real-provider checks. Every key belongs to a fresh explicitly selected prefix.
use bytes::Bytes;
use s3search::{
    Error, Result,
    model::{MAX_BATCH_BYTES, ObjectRef},
    storage::{BlobStore, ObjectStoreBlob, S3Config, checksum, encode_envelope},
};

const ENDPOINT: &str = "https://sfo3.digitaloceanspaces.com";

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("required provider-test variable {name} missing"))
}
fn checked<T>(result: Result<T>) -> T {
    // Error::Display is sanitized; SDK Debug/source chains can include sensitive URLs.
    result.unwrap_or_else(|error| panic!("provider operation failed: {error}"))
}

#[tokio::test]
#[ignore = "real Spaces requests require explicit bucket and unique synthetic prefix"]
async fn isolated_spaces_roundtrip_integrity_and_immutable_retry() {
    assert_eq!(
        env("S3SEARCH_SPACES_TESTS"),
        "1",
        "remote tests require explicit opt-in"
    );
    assert!(
        env("S3SEARCH_ENDPOINT") == ENDPOINT,
        "only the selected regional HTTPS endpoint is permitted"
    );
    let prefix = env("S3SEARCH_SPACES_PREFIX");
    let unique = prefix
        .strip_prefix("s3search-provider-tests/")
        .expect("synthetic provider-test prefix required");
    let uuid = uuid::Uuid::parse_str(unique).expect("prefix must contain exactly one UUID");
    assert_eq!(
        uuid.to_string(),
        unique,
        "prefix must use canonical UUID spelling"
    );
    let bucket = env("S3SEARCH_BUCKET");
    assert!(!bucket.is_empty(), "explicit bucket required");
    tokio::time::timeout(std::time::Duration::from_secs(90), async {
        for (style, virtual_hosted_style) in [("path", false), ("virtual", true)] {
            let store = checked(ObjectStoreBlob::s3(S3Config {
                endpoint: ENDPOINT.into(),
                region: "sfo3".into(),
                bucket: bucket.clone(),
                access_key_id: env("S3SEARCH_ACCESS_KEY_ID"),
                secret_access_key: env("S3SEARCH_SECRET_ACCESS_KEY"),
                allow_http: false,
                virtual_hosted_style,
            }));
            verify_style(&store, &prefix, style).await;
        }
    }).await.expect("real-provider test exceeded 90-second watchdog; upload outcome may be unknown; retain prefix");
}

async fn verify_style(store: &ObjectStoreBlob, prefix: &str, style: &str) {
    let payload = Bytes::from_static(b"s3search synthetic Spaces adapter verification v1");
    let key = format!("{prefix}/{style}-roundtrip");
    let reference = checked(store.put(&key, payload.clone()).await);
    let expected = checked(encode_envelope(&payload));
    assert_eq!(
        reference.bytes,
        expected.len() as u64,
        "reference physical size"
    );
    assert_eq!(
        reference.sha256,
        checksum(&expected),
        "reference physical integrity"
    );
    assert_eq!(
        checked(store.get(&reference).await),
        payload,
        "real-provider immediate read after PUT"
    );
    assert_eq!(
        checked(store.put(&key, payload.clone()).await),
        reference,
        "same-content immutable retry"
    );
    assert!(
        matches!(
            store
                .put(&key, Bytes::from_static(b"different synthetic bytes"))
                .await,
            Err(Error::IdempotencyConflict)
        ),
        "different-content retry must conflict"
    );
    assert_eq!(
        checked(store.get(&reference).await),
        payload,
        "conflict cannot overwrite original bytes"
    );
    let corrupt_reference = ObjectRef {
        sha256: "0".repeat(64),
        ..reference.clone()
    };
    assert!(
        matches!(store.get(&corrupt_reference).await, Err(Error::Corrupt(_))),
        "incorrect authoritative checksum must fail closed"
    );
    let missing_reference = ObjectRef {
        key: format!("{prefix}/{style}-missing"),
        ..reference
    };
    assert!(
        matches!(store.get(&missing_reference).await, Err(Error::Corrupt(_))),
        "missing object in test-owned prefix must fail closed"
    );
    let limit_payload = Bytes::from(vec![0x53; MAX_BATCH_BYTES]);
    let limit_reference = checked(
        store
            .put(&format!("{prefix}/{style}-limit"), limit_payload.clone())
            .await,
    );
    assert_eq!(
        checked(store.get(&limit_reference).await),
        limit_payload,
        "maximum format payload on real provider"
    );
    println!(
        "Spaces {style} addressing passed; retained test-owned objects: {prefix}/{style}-roundtrip, {prefix}/{style}-limit"
    );
}
