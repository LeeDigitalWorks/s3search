use async_trait::async_trait;
use s3search::{
    Error,
    crypto::{KeyContext, KeyManager, WrappedKey},
    kms::{DecryptedKey, EncryptionContext, GeneratedKey, KmsClient, KmsFailure, KmsKeyManager},
    model::IndexId,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::sync::{Mutex, Semaphore};
use zeroize::Zeroizing;
const KEY: &str = "arn:aws:kms:us-west-2:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab";
const OLD: &str = "arn:aws:kms:us-west-2:111122223333:key/2234abcd-12ab-34cd-56ef-1234567890ab";
fn context() -> KeyContext {
    KeyContext {
        index: IndexId {
            tenant: "synthetic_kms".into(),
            index: "index".into(),
        },
        object_key:
            "v1/tenants/synthetic_kms/indexes/index/wal/11111111-1111-4111-8111-111111111111".into(),
    }
}
struct Mock {
    calls: AtomicUsize,
    requests: Mutex<Vec<(String, EncryptionContext)>>,
    key: Option<String>,
    bytes: usize,
    ciphertext: usize,
    fail: Option<KmsFailure>,
    gate: Option<Arc<Semaphore>>,
    entered: Arc<Semaphore>,
}
impl Mock {
    fn normal() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            requests: Mutex::new(vec![]),
            key: None,
            bytes: 32,
            ciphertext: 60,
            fail: None,
            gate: None,
            entered: Arc::new(Semaphore::new(0)),
        }
    }
    async fn call(&self, key: &str, context: EncryptionContext) -> Result<(), KmsFailure> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.requests.lock().await.push((key.into(), context));
        self.entered.add_permits(1);
        if let Some(gate) = &self.gate {
            gate.acquire().await.unwrap().forget();
        }
        if let Some(error) = self.fail {
            return Err(error);
        }
        Ok(())
    }
}
#[async_trait]
impl KmsClient for Mock {
    async fn generate(
        &self,
        key: &str,
        context: EncryptionContext,
    ) -> Result<GeneratedKey, KmsFailure> {
        self.call(key, context).await?;
        Ok(GeneratedKey {
            key_id: self.key.clone().unwrap_or_else(|| key.into()),
            plaintext: Zeroizing::new(vec![7; self.bytes]),
            ciphertext: vec![9; self.ciphertext],
        })
    }
    async fn decrypt(
        &self,
        key: &str,
        _ciphertext: &[u8],
        context: EncryptionContext,
    ) -> Result<DecryptedKey, KmsFailure> {
        self.call(key, context).await?;
        Ok(DecryptedKey {
            key_id: self.key.clone().unwrap_or_else(|| key.into()),
            plaintext: Zeroizing::new(vec![7; self.bytes]),
        })
    }
}
fn manager(client: Arc<Mock>) -> KmsKeyManager {
    KmsKeyManager::new(
        "synthetic_kms".into(),
        KEY.into(),
        vec![KEY.into(), OLD.into()],
        client,
    )
    .unwrap()
}
#[tokio::test]
async fn scoped_context_and_old_key_rotation() {
    let client = Arc::new(Mock::normal());
    let manager = manager(client.clone());
    let context = context();
    let generated = manager.generate_data_key(&context).await.unwrap();
    assert_eq!(generated.plaintext.as_bytes(), &[7; 32]);
    assert_eq!(generated.wrapped.key_id, KEY);
    let old = WrappedKey {
        key_id: OLD.into(),
        bytes: vec![9; 60],
    };
    assert_eq!(
        manager
            .unwrap_data_key(&context, &old)
            .await
            .unwrap()
            .as_bytes(),
        &[7; 32]
    );
    let requests = client.requests.lock().await;
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].0, KEY);
    assert_eq!(requests[1].0, OLD);
    let expected = std::collections::BTreeMap::from([
        ("s3search:tenant".into(), "synthetic_kms".into()),
        ("s3search:index".into(), "index".into()),
        ("s3search:logical-object".into(), context.object_key),
    ]);
    assert_eq!(requests[0].1, expected);
    assert_eq!(requests[1].1, expected);
}
#[tokio::test]
async fn invalid_scope_and_descriptor_make_no_calls() {
    let client = Arc::new(Mock::normal());
    let manager = manager(client.clone());
    let mut foreign = context();
    foreign.index.tenant = "foreign".into();
    foreign.object_key = foreign.object_key.replace("synthetic_kms", "foreign");
    assert!(matches!(
        manager.generate_data_key(&foreign).await,
        Err(Error::Unauthorized)
    ));
    for (name, key, bytes) in [
        ("unlisted", KEY.replace("1234abcd", "3234abcd"), 60),
        ("empty", KEY.into(), 0),
        ("oversize", KEY.into(), 6145),
    ] {
        assert!(
            matches!(
                manager
                    .unwrap_data_key(
                        &context(),
                        &WrappedKey {
                            key_id: key,
                            bytes: vec![0; bytes]
                        }
                    )
                    .await,
                Err(Error::Unauthorized)
            ),
            "{name}"
        );
    }
    assert_eq!(client.calls.load(Ordering::SeqCst), 0);
}
#[tokio::test]
async fn malformed_responses_fail_closed() {
    for (name, key, bytes, ciphertext) in [
        ("substituted", Some(OLD.into()), 32, 60),
        ("short", None, 31, 60),
        ("long", None, 33, 60),
        ("empty ciphertext", None, 32, 0),
        ("long ciphertext", None, 32, 6145),
    ] {
        let mut mock = Mock::normal();
        mock.key = key;
        mock.bytes = bytes;
        mock.ciphertext = ciphertext;
        let client = Arc::new(mock);
        let manager = manager(client.clone());
        assert!(
            matches!(manager.generate_data_key(&context()).await,Err(Error::Dependency(message)) if message=="KMS invalid response"),
            "{name}"
        );
        assert_eq!(client.calls.load(Ordering::SeqCst), 1, "{name}");
        if name == "substituted" || name == "short" || name == "long" {
            assert!(
                matches!(manager.unwrap_data_key(&context(),&WrappedKey{key_id:KEY.into(),bytes:vec![9;60]}).await,Err(Error::Dependency(message)) if message=="KMS invalid response"),
                "decrypt {name}"
            );
        }
    }
}
#[test]
fn configuration_rejects_aliases_unlisted_active_duplicates_and_long_arns() {
    for (name, active, permitted) in [
        (
            "alias",
            "alias/example".into(),
            vec!["alias/example".into()],
        ),
        ("unlisted", KEY.into(), vec![OLD.into()]),
        ("duplicate", KEY.into(), vec![KEY.into(), KEY.into()]),
        ("empty", KEY.into(), vec![]),
        (
            "long",
            format!(
                "arn:aws:kms:{}:111122223333:key/1234abcd-12ab-34cd-56ef-1234567890ab",
                "x".repeat(100)
            ),
            vec![KEY.into()],
        ),
    ] {
        assert!(
            matches!(
                KmsKeyManager::new(
                    "synthetic_kms".into(),
                    active,
                    permitted,
                    Arc::new(Mock::normal())
                ),
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
    }
}
#[tokio::test(start_paused = true)]
async fn timeout_and_provider_failure_have_fixed_errors() {
    let mut mock = Mock::normal();
    mock.gate = Some(Arc::new(Semaphore::new(0)));
    let manager = manager(Arc::new(mock));
    assert!(
        matches!(manager.generate_data_key(&context()).await,Err(Error::Dependency(message)) if message=="KMS unavailable")
    );
    for failure in [
        KmsFailure::Denied,
        KmsFailure::Unavailable,
        KmsFailure::InvalidResponse,
    ] {
        let mut mock = Mock::normal();
        mock.fail = Some(failure);
        let client = Arc::new(mock);
        assert!(matches!(
            manager_for(client.clone())
                .generate_data_key(&context())
                .await,
            Err(Error::Dependency(_))
        ));
        assert_eq!(client.calls.load(Ordering::SeqCst), 1);
    }
}
fn manager_for(client: Arc<Mock>) -> KmsKeyManager {
    manager(client)
}
#[tokio::test]
async fn concurrency_is_bounded_and_cancellation_releases_permit() {
    let mut mock = Mock::normal();
    mock.gate = Some(Arc::new(Semaphore::new(0)));
    let client = Arc::new(mock);
    let manager = Arc::new(manager(client.clone()));
    let mut handles = vec![];
    for _ in 0..16 {
        let manager = manager.clone();
        handles.push(tokio::spawn(async move {
            manager.generate_data_key(&context()).await
        }));
    }
    client.entered.acquire_many(16).await.unwrap().forget();
    assert!(matches!(
        manager.generate_data_key(&context()).await,
        Err(Error::Capacity(_))
    ));
    assert_eq!(client.calls.load(Ordering::SeqCst), 16);
    let cancelled = handles.remove(0);
    cancelled.abort();
    assert!(matches!(cancelled.await, Err(error) if error.is_cancelled()));
    let replacement = {
        let manager = manager.clone();
        tokio::spawn(async move { manager.generate_data_key(&context()).await })
    };
    client.entered.acquire().await.unwrap().forget();
    assert_eq!(client.calls.load(Ordering::SeqCst), 17);
    // Join cancellation before testing released admission, rather than guessing a delay.
    for handle in &handles {
        assert!(!handle.is_finished());
    }
    client.gate.as_ref().unwrap().add_permits(16);
    for handle in handles {
        handle.await.unwrap().unwrap();
    }
    replacement.await.unwrap().unwrap();
}
#[cfg(feature = "kms")]
#[test]
fn sdk_construction_is_offline_and_region_is_validated() {
    use s3search::kms::AwsKmsClient;
    let credentials = || {
        aws_sdk_kms::config::Credentials::new(
            "synthetic-key",
            "synthetic-secret",
            None,
            None,
            "synthetic-test",
        )
    };
    assert!(AwsKmsClient::new("us-west-2".into(), credentials()).is_ok());
    assert!(matches!(
        AwsKmsClient::new("https://untrusted.invalid".into(), credentials()),
        Err(Error::Invalid(_))
    ));
}
