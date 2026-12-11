use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use s3search::{
    Error, Result,
    engine::{Engine, Principal},
    metadata::{Metadata, memory::MemoryMetadata},
    model::{Document, IndexId, IndexSchema, Metric, Mutation, ObjectRef, WriterToken},
    storage::{BlobStore, PreparedBlob},
};

fn id() -> IndexId {
    IndexId {
        tenant: "ingest-adapter-test".into(),
        index: "records".into(),
    }
}

fn principal() -> Principal {
    Principal::local(id().tenant).unwrap()
}

fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 1,
        metric: Metric::Euclidean,
    }
}

fn put() -> Vec<Mutation> {
    vec![Mutation::Upsert {
        document: Document {
            key: "a".into(),
            vector: vec![1.0],
            metadata: Default::default(),
            text: None,
        },
    }]
}

async fn fixture(blobs: Arc<dyn BlobStore>) -> Result<(Engine, Arc<MemoryMetadata>, WriterToken)> {
    let metadata = Arc::new(MemoryMetadata::new());
    let engine = Engine::new(metadata.clone(), blobs);
    engine.create_index(&principal(), &id(), &schema()).await?;
    let writer = engine.claim_writer(&principal(), &id(), "writer").await?;
    Ok((engine, metadata, writer))
}

struct ProviderFailure;

#[async_trait]
impl BlobStore for ProviderFailure {
    async fn put(&self, _key: &str, _bytes: Bytes) -> Result<ObjectRef> {
        Err(Error::Dependency("raw PUT shortcut invoked".into()))
    }

    async fn get(&self, _reference: &ObjectRef) -> Result<Bytes> {
        Err(Error::Dependency("unexpected object read".into()))
    }

    async fn prepare_put(&self, _key: &str, _payload: Bytes) -> Result<PreparedBlob> {
        Err(Error::ObjectStorage {
            category: "ingest-provider-test",
            source: object_store::Error::Generic {
                store: "ingest-adapter",
                source: Box::new(std::io::Error::other("provider unavailable")),
            },
        })
    }
}

#[tokio::test]
async fn root_workflow_recovers_exact_object_storage_category_and_source() {
    let (engine, metadata, writer) = fixture(Arc::new(ProviderFailure)).await.unwrap();
    let error = engine
        .apply(&principal(), &id(), &writer, "provider-failure", put())
        .await
        .unwrap_err();
    let Error::ObjectStorage { category, source } = error else {
        panic!("expected original object storage error");
    };
    assert_eq!(category, "ingest-provider-test");
    assert!(matches!(source, object_store::Error::Generic { .. }));
    assert_eq!(
        std::error::Error::source(&source).unwrap().to_string(),
        "provider unavailable"
    );
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 0);
}

struct MismatchedPreparedPut;

#[async_trait]
impl BlobStore for MismatchedPreparedPut {
    async fn put(&self, _key: &str, _bytes: Bytes) -> Result<ObjectRef> {
        Err(Error::Dependency("raw PUT shortcut invoked".into()))
    }

    async fn get(&self, _reference: &ObjectRef) -> Result<Bytes> {
        Err(Error::Dependency("unexpected object read".into()))
    }

    async fn prepare_put(&self, key: &str, payload: Bytes) -> Result<PreparedBlob> {
        let encoded = s3search::storage::encode_envelope(&payload)?;
        Ok(PreparedBlob::new(key, payload, encoded))
    }

    async fn put_prepared(&self, prepared: PreparedBlob) -> Result<ObjectRef> {
        Ok(ObjectRef {
            key: format!("{}/mismatch", prepared.reference().key),
            ..prepared.reference().clone()
        })
    }
}

#[tokio::test]
async fn root_guard_rejects_changed_prepared_identity_before_commit() {
    let (engine, metadata, writer) = fixture(Arc::new(MismatchedPreparedPut)).await.unwrap();
    let error = engine
        .apply(&principal(), &id(), &writer, "identity-mismatch", put())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        Error::Corrupt(message)
            if message == "upload disagrees with reserved envelope identity"
    ));
    assert_eq!(metadata.snapshot(&id()).await.unwrap().cursor, 0);
}

#[test]
fn native_provider_errors_remain_recoverable_through_the_root_adapter() {
    let error = Error::from(s3v_ingest::IngestError::Backend(Box::new(
        s3v_objstore::Error::ObjectStorage {
            category: "native-provider-test",
            source: object_store::Error::Generic {
                store: "native-ingest",
                source: Box::new(std::io::Error::other("native provider unavailable")),
            },
        },
    )));
    let Error::ObjectStorage { category, source } = error else {
        panic!("expected native provider error conversion");
    };
    assert_eq!(category, "native-provider-test");
    assert_eq!(
        std::error::Error::source(&source).unwrap().to_string(),
        "native provider unavailable"
    );

    let unknown = Error::from(s3v_ingest::IngestError::Backend(Box::new(
        s3v_commit::CommitError::UnknownOutcome,
    )));
    assert!(matches!(unknown, Error::UnknownOutcome));
}
