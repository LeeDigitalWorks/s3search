use super::*;
use object_store::{ObjectStoreExt, memory::InMemory};

#[tokio::test]
async fn checkpoint_disk_cache_verifies_bytes_and_still_requires_keys() {
    use crate::crypto::{
        DataKey, EnvelopeCodec, KeyContext, KeyManager, LocalKeyManager, SecretKey, WrappedKey,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Keys {
        inner: LocalKeyManager,
        unavailable: AtomicBool,
    }

    #[async_trait]
    impl KeyManager for Keys {
        async fn generate_data_key(&self, context: &KeyContext) -> Result<DataKey> {
            self.inner.generate_data_key(context).await
        }

        async fn unwrap_data_key(
            &self,
            context: &KeyContext,
            wrapped: &WrappedKey,
        ) -> Result<SecretKey> {
            if self.unavailable.load(Ordering::Relaxed) {
                return Err(Error::Dependency("synthetic key outage".into()));
            }
            self.inner.unwrap_data_key(context, wrapped).await
        }
    }

    let root = tempfile::tempdir().unwrap();
    let backend = Arc::new(InMemory::new());
    let id = IndexId {
        tenant: "tenant".into(),
        index: "index".into(),
    };
    let keys = Arc::new(Keys {
        inner: LocalKeyManager::new(
            id.tenant.clone(),
            "dev:key:1".into(),
            SecretKey::new([41; 32]),
        )
        .unwrap(),
        unavailable: AtomicBool::new(false),
    });
    let store = ObjectStoreBlob::new(backend.clone())
        .with_encryption(Arc::new(EnvelopeCodec::new(keys.clone())))
        .with_checkpoint_disk_cache(root.path())
        .unwrap();
    let key =
        "v1/tenants/tenant/indexes/index/checkpoints/11111111-1111-4111-8111-111111111111/manifest";
    let path = checked_path(key).unwrap();
    let payload = Bytes::from_static(b"encrypted checkpoint");
    let reference = store.put(key, payload.clone()).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), payload);
    store.checkpoint_disk_cache_idle().await;
    let directory = std::fs::read_dir(root.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let cached = std::fs::read_dir(directory)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut encoded = std::fs::read(&cached).unwrap();
    assert!(encoded.starts_with(b"S3SE"));
    assert_eq!(checksum(&encoded), reference.sha256);
    let last = encoded.len() - 1;
    encoded[last] ^= 1;
    std::fs::write(cached, encoded).unwrap();
    // A checksum mismatch on disk repairs from the authoritative backend.
    assert_eq!(store.get(&reference).await.unwrap(), payload);
    store.checkpoint_disk_cache_idle().await;
    backend.delete(&path).await.unwrap();
    assert_eq!(store.get(&reference).await.unwrap(), payload);
    store.checkpoint_disk_cache_idle().await;
    assert!(matches!(
        store.read_encrypted_ciphertext(&id, &reference).await,
        Err(Error::Corrupt(_))
    ));
    keys.unavailable.store(true, Ordering::Relaxed);
    assert!(matches!(
        store.get(&reference).await,
        Err(Error::Dependency(_))
    ));
}

#[tokio::test]
async fn checkpoint_upload_metrics_count_only_new_checkpoint_puts() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let metrics = Arc::new(crate::metrics::Metrics::default());
    let store = ObjectStoreBlob::new(Arc::new(InMemory::new())).with_metrics(metrics.clone());
    let checkpoint = "v1/tenants/tenant/indexes/index/checkpoints/build/manifest";
    let payload = Bytes::from_static(b"checkpoint payload");
    let uploaded = store.put(checkpoint, payload.clone()).await.unwrap();
    store.put(checkpoint, payload.clone()).await.unwrap();
    store
        .put("v1/tenants/tenant/indexes/index/wal/1", payload)
        .await
        .unwrap();

    let exporter = crate::metrics::MetricsServer::bind("127.0.0.1:0".parse().unwrap(), metrics)
        .await
        .unwrap();
    let mut socket = tokio::net::TcpStream::connect(exporter.local_addr())
        .await
        .unwrap();
    socket
        .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).await.unwrap();
    assert!(
        response
            .lines()
            .any(|line| line == "s3search_checkpoint_uploaded_objects_total 1")
    );
    let expected = format!(
        "s3search_checkpoint_uploaded_bytes_total {}",
        uploaded.bytes
    );
    assert!(response.lines().any(|line| line == expected));
    exporter.shutdown().await.unwrap();
}
