use bytes::Bytes;
use futures::TryStreamExt;
use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
use s3search::{
    Error,
    checkpoint::{load_checkpoint, save_checkpoint},
    model::*,
    storage::{BlobStore, ObjectStoreBlob, checksum, encode_envelope},
    text::{TextArchive, TextFile},
};
use std::{collections::BTreeMap, sync::Arc};

fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "checkpoint".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn archive(files: Vec<TextFile>) -> TextArchive {
    TextArchive {
        format_version: 1,
        files,
    }
}
fn records(count: usize, text_bytes: usize) -> BTreeMap<String, VersionedDocument> {
    (0..count)
        .map(|number| {
            let key = format!("key_{number:04}");
            (
                key.clone(),
                VersionedDocument {
                    sequence: number as u64 + 1,
                    document: Document {
                        key,
                        vector: vec![1., 2.],
                        metadata: BTreeMap::new(),
                        text: Some("s".repeat(text_bytes)),
                    },
                },
            )
        })
        .collect()
}
async fn rewrite(
    backend: &InMemory,
    reference: &ObjectRef,
    value: &serde_json::Value,
) -> ObjectRef {
    let payload = serde_json::to_vec(value).unwrap();
    let encoded = encode_envelope(&payload).unwrap();
    backend
        .put(&Path::from(reference.key.clone()), encoded.clone().into())
        .await
        .unwrap();
    ObjectRef {
        key: reference.key.clone(),
        bytes: encoded.len() as u64,
        sha256: checksum(&encoded),
    }
}

#[tokio::test]
async fn multipage_canonical_and_chunked_native_files_roundtrip() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend);
    let records = records(22, 50_000);
    let text = archive(vec![
        TextFile {
            name: ".managed.json".into(),
            bytes: vec![],
        },
        TextFile {
            name: "segment.store".into(),
            bytes: vec![7; MAX_BATCH_BYTES + 17],
        },
    ]);
    let reference = save_checkpoint(&store, &id(), &schema(), 22, &records, &text)
        .await
        .unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&store.get(&reference).await.unwrap()).unwrap();
    assert_eq!(manifest["records_pages"].as_array().unwrap().len(), 2);
    assert_eq!(
        manifest["text_files"][1]["chunks"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let (actual_records, actual_text) = load_checkpoint(&store, &id(), &schema(), 22, &reference)
        .await
        .unwrap();
    assert_eq!(actual_records, records);
    assert_eq!(actual_text.format_version, 1);
    assert_eq!(actual_text.files.len(), text.files.len());
    for (actual, expected) in actual_text.files.iter().zip(&text.files) {
        assert_eq!(actual.name, expected.name);
        assert_eq!(actual.bytes, expected.bytes);
    }
}

#[tokio::test]
async fn zero_records_and_local_filesystem_reopen() {
    let root = tempfile::tempdir().unwrap();
    let text = archive(vec![]);
    let reference = {
        let store = ObjectStoreBlob::local(root.path()).unwrap();
        save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &text)
            .await
            .unwrap()
    };
    let store = ObjectStoreBlob::local(root.path()).unwrap();
    let (records, text) = load_checkpoint(&store, &id(), &schema(), 0, &reference)
        .await
        .unwrap();
    assert!(records.is_empty());
    assert!(text.files.is_empty());
}

#[tokio::test]
async fn invalid_save_inputs_fail_before_upload() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    for name in ["../meta.json", "/meta.json", "..", ".", "a/b", "a\\b", ""] {
        let text = archive(vec![TextFile {
            name: name.into(),
            bytes: vec![],
        }]);
        assert!(
            matches!(
                save_checkpoint(&store, &id(), &schema(), 1, &records(1, 0), &text).await,
                Err(Error::Invalid(_))
            ),
            "{name}"
        );
    }
    let duplicate = archive(vec![
        TextFile {
            name: "meta.json".into(),
            bytes: vec![],
        },
        TextFile {
            name: "meta.json".into(),
            bytes: vec![],
        },
    ]);
    assert!(matches!(
        save_checkpoint(&store, &id(), &schema(), 1, &records(1, 0), &duplicate).await,
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        save_checkpoint(
            &store,
            &id(),
            &schema(),
            0,
            &records(1, 0),
            &archive(vec![])
        )
        .await,
        Err(Error::Invalid(_))
    ));
    let too_many = archive(
        (0..129)
            .map(|n| TextFile {
                name: format!("file_{n}"),
                bytes: vec![],
            })
            .collect(),
    );
    assert!(matches!(
        save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &too_many).await,
        Err(Error::Capacity(_))
    ));
    let oversized = archive(vec![TextFile {
        name: "large.store".into(),
        bytes: vec![0; 32 * MAX_BATCH_BYTES + 1],
    }]);
    assert!(matches!(
        save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &oversized).await,
        Err(Error::Capacity(_))
    ));
    assert!(
        backend
            .list(None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn malformed_manifest_and_cross_scope_refs_fail_closed() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let reference = save_checkpoint(
        &store,
        &id(),
        &schema(),
        1,
        &records(1, 0),
        &archive(vec![TextFile {
            name: "segment.store".into(),
            bytes: vec![1],
        }]),
    )
    .await
    .unwrap();
    let original: serde_json::Value =
        serde_json::from_slice(&store.get(&reference).await.unwrap()).unwrap();
    for name in [
        "version",
        "tenant",
        "schema",
        "cursor",
        "outside_ref",
        "path",
        "duplicate_file",
        "file_size",
        "chunk_size",
    ] {
        let mut value = original.clone();
        match name {
            "version" => value["format_version"] = 2.into(),
            "tenant" => value["index"]["tenant"] = "other".into(),
            "schema" => value["schema"]["dimension"] = 3.into(),
            "cursor" => value["indexed_through"] = 2.into(),
            "outside_ref" => {
                value["records_pages"][0]["key"] =
                    "v1/tenants/other/indexes/x/checkpoints/other/records/0".into()
            }
            "path" => value["text_files"][0]["name"] = "../meta.json".into(),
            "duplicate_file" => {
                let file = value["text_files"][0].clone();
                value["text_files"].as_array_mut().unwrap().push(file);
            }
            "file_size" => value["text_files"][0]["bytes"] = u64::MAX.into(),
            "chunk_size" => value["text_files"][0]["chunks"][0]["bytes"] = 0.into(),
            _ => unreachable!(),
        }
        let tampered = rewrite(&backend, &reference, &value).await;
        assert!(
            matches!(
                load_checkpoint(&store, &id(), &schema(), 1, &tampered).await,
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
}

#[tokio::test]
async fn canonical_sequence_order_scope_and_missing_objects_fail_closed() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let reference = save_checkpoint(
        &store,
        &id(),
        &schema(),
        2,
        &records(2, 0),
        &archive(vec![]),
    )
    .await
    .unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&store.get(&reference).await.unwrap()).unwrap();
    let page_reference: ObjectRef =
        serde_json::from_value(manifest["records_pages"][0].clone()).unwrap();
    let page: serde_json::Value =
        serde_json::from_slice(&store.get(&page_reference).await.unwrap()).unwrap();
    for name in [
        "zero",
        "future",
        "duplicate_seq",
        "order",
        "scope",
        "version",
        "empty",
    ] {
        let mut value = page.clone();
        match name {
            "zero" => value["records"][0]["sequence"] = 0.into(),
            "future" => value["records"][0]["sequence"] = 3.into(),
            "duplicate_seq" => value["records"][1]["sequence"] = 1.into(),
            "order" => value["records"].as_array_mut().unwrap().swap(0, 1),
            "scope" => value["index"]["index"] = "other".into(),
            "version" => value["schema_version"] = 2.into(),
            "empty" => value["records"] = serde_json::json!([]),
            _ => unreachable!(),
        }
        let bad_page = rewrite(&backend, &page_reference, &value).await;
        let mut current_manifest = manifest.clone();
        current_manifest["records_pages"][0] = serde_json::to_value(bad_page).unwrap();
        let bad_manifest = rewrite(&backend, &reference, &current_manifest).await;
        assert!(
            matches!(
                load_checkpoint(&store, &id(), &schema(), 2, &bad_manifest).await,
                Err(Error::Corrupt(_))
            ),
            "{name}"
        );
    }
    let restored_page = rewrite(&backend, &page_reference, &page).await;
    let mut current_manifest = manifest;
    current_manifest["records_pages"][0] = serde_json::to_value(restored_page).unwrap();
    let restored_manifest = rewrite(&backend, &reference, &current_manifest).await;
    backend
        .delete(&Path::from(page_reference.key))
        .await
        .unwrap();
    assert!(matches!(
        load_checkpoint(&store, &id(), &schema(), 2, &restored_manifest).await,
        Err(Error::Corrupt(_))
    ));
    backend
        .delete(&Path::from(reference.key.clone()))
        .await
        .unwrap();
    assert!(matches!(
        load_checkpoint(&store, &id(), &schema(), 2, &reference).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn file_checksum_and_corrupt_envelope_fail_closed() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let reference = save_checkpoint(
        &store,
        &id(),
        &schema(),
        0,
        &BTreeMap::new(),
        &archive(vec![TextFile {
            name: "segment.store".into(),
            bytes: vec![1],
        }]),
    )
    .await
    .unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&store.get(&reference).await.unwrap()).unwrap();
    manifest["text_files"][0]["sha256"] = "0".repeat(64).into();
    let bad_manifest = rewrite(&backend, &reference, &manifest).await;
    assert!(matches!(
        load_checkpoint(&store, &id(), &schema(), 0, &bad_manifest).await,
        Err(Error::Corrupt(_))
    ));
    backend
        .put(
            &Path::from(reference.key.clone()),
            Bytes::from_static(b"corrupt").into(),
        )
        .await
        .unwrap();
    assert!(matches!(
        load_checkpoint(&store, &id(), &schema(), 0, &reference).await,
        Err(Error::Corrupt(_))
    ));
}

#[tokio::test]
async fn canonical_capacity_rejects_before_upload() {
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let oversized_records = records(258, 65_536);
    assert!(matches!(
        save_checkpoint(
            &store,
            &id(),
            &schema(),
            258,
            &oversized_records,
            &archive(vec![])
        )
        .await,
        Err(Error::Capacity(_))
    ));
    assert!(
        backend
            .list(None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn all_manifest_reference_scopes_are_checked_before_page_io() {
    use async_trait::async_trait;
    use s3search::Result;
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct ReadCounter {
        inner: ObjectStoreBlob,
        reads: AtomicUsize,
    }
    #[async_trait]
    impl BlobStore for ReadCounter {
        async fn put(&self, key: &str, payload: Bytes) -> Result<ObjectRef> {
            self.inner.put(key, payload).await
        }
        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.inner.get(reference).await
        }
    }
    let backend = Arc::new(InMemory::new());
    let store = ObjectStoreBlob::new(backend.clone());
    let reference = save_checkpoint(
        &store,
        &id(),
        &schema(),
        22,
        &records(22, 50_000),
        &archive(vec![]),
    )
    .await
    .unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&store.get(&reference).await.unwrap()).unwrap();
    manifest["records_pages"][1]["key"] = "unrelated/prefix".into();
    let tampered = rewrite(&backend, &reference, &manifest).await;
    let counter = ReadCounter {
        inner: store,
        reads: AtomicUsize::new(0),
    };
    assert!(matches!(
        load_checkpoint(&counter, &id(), &schema(), 22, &tampered).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(
        counter.reads.load(Ordering::SeqCst),
        1,
        "only manifest read is permitted when any child reference is out of scope"
    );
    let other = IndexId {
        tenant: "other".into(),
        index: id().index,
    };
    assert!(matches!(
        load_checkpoint(&counter, &other, &schema(), 22, &reference).await,
        Err(Error::Corrupt(_))
    ));
    assert_eq!(
        counter.reads.load(Ordering::SeqCst),
        1,
        "manifest wrong tenant scope must fail before object retrieval"
    );
}
