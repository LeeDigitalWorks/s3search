//! Applicable before/after pure planning extraction: unchanged public save behavior.
use async_trait::async_trait;
use bytes::Bytes;
use object_store::memory::InMemory;
use s3search::{
    Error, Result,
    checkpoint::save_checkpoint,
    model::{Document, IndexId, IndexSchema, Metric, ObjectRef, VersionedDocument},
    storage::{BlobStore, ObjectStoreBlob},
    text::{TextArchive, TextFile},
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
struct Recorder {
    inner: ObjectStoreBlob,
    puts: Mutex<Vec<(String, Bytes, ObjectRef)>>,
}
impl Recorder {
    fn new() -> Self {
        Self {
            inner: ObjectStoreBlob::new(Arc::new(InMemory::new())),
            puts: Mutex::new(Vec::new()),
        }
    }
}
#[async_trait]
impl BlobStore for Recorder {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        let reference = self.inner.put(key, bytes.clone()).await?;
        self.puts
            .lock()
            .unwrap()
            .push((key.into(), bytes, reference.clone()));
        Ok(reference)
    }
    async fn get(&self, r: &ObjectRef) -> Result<Bytes> {
        self.inner.get(r).await
    }
    async fn delete(&self, id: &IndexId, r: &ObjectRef) -> Result<()> {
        self.inner.delete(id, r).await
    }
}
fn id() -> IndexId {
    IndexId {
        tenant: "synthetic".into(),
        index: "planned".into(),
    }
}
fn schema() -> IndexSchema {
    IndexSchema {
        version: 1,
        dimension: 2,
        metric: Metric::Euclidean,
    }
}
fn records() -> BTreeMap<String, VersionedDocument> {
    BTreeMap::from([(
        "doc".into(),
        VersionedDocument {
            sequence: 1,
            document: Document {
                key: "doc".into(),
                vector: vec![1., 2.],
                metadata: BTreeMap::new(),
                text: None,
            },
        },
    )])
}
fn archive() -> TextArchive {
    TextArchive {
        format_version: 1,
        files: vec![
            TextFile {
                name: ".managed.json".into(),
                bytes: Vec::new(),
            },
            TextFile {
                name: "segment.store".into(),
                bytes: b"abc".to_vec(),
            },
        ],
    }
}
#[tokio::test]
async fn invalid_checkpoint_input_still_has_zero_puts() {
    for (name, category) in [
        ("archive version", "invalid"),
        ("filename", "invalid"),
        ("duplicate filename", "invalid"),
        ("record key", "invalid"),
        ("dimension", "invalid"),
        ("text chunk cap", "capacity"),
    ] {
        let mut archive = archive();
        let mut records = records();
        match name {
            "archive version" => archive.format_version = 99,
            "filename" => archive.files[0].name = "../escape".into(),
            "duplicate filename" => archive.files[1].name = archive.files[0].name.clone(),
            "record key" => records.get_mut("doc").unwrap().document.key = "different".into(),
            "dimension" => records.get_mut("doc").unwrap().document.vector = vec![1.],
            "text chunk cap" => {
                archive.files = (0..128)
                    .map(|n| TextFile {
                        name: format!("file{n}"),
                        bytes: if n == 0 {
                            vec![1; s3search::model::MAX_BATCH_BYTES + 1]
                        } else {
                            vec![1]
                        },
                    })
                    .collect();
            }
            _ => unreachable!(),
        }
        let store = Recorder::new();
        let result = save_checkpoint(&store, &id(), &schema(), 1, &records, &archive).await;
        assert!(
            matches!(
                (category, &result),
                ("invalid", Err(Error::Invalid(_))) | ("capacity", Err(Error::Capacity(_)))
            ),
            "{name}: expected typed {category}"
        );
        assert!(
            store.puts.lock().unwrap().is_empty(),
            "{name}: invalid input before all puts"
        );
    }
}
#[tokio::test]
async fn public_checkpoint_golden_children_and_manifest_are_unchanged() {
    let store = Recorder::new();
    let result = save_checkpoint(&store, &id(), &schema(), 1, &records(), &archive())
        .await
        .unwrap();
    let puts = store.puts.lock().unwrap();
    assert_eq!(puts.len(), 3);
    let prefix = puts[0].0.strip_suffix("/records/0").unwrap();
    let suffix = prefix
        .strip_prefix("v1/tenants/synthetic/indexes/planned/checkpoints/")
        .unwrap();
    assert_eq!(uuid::Uuid::parse_str(suffix).unwrap().to_string(), suffix);
    assert_eq!(puts[0].1.as_ref(),br#"{"format_version":1,"index":{"tenant":"synthetic","index":"planned"},"schema_version":1,"indexed_through":1,"records":[{"sequence":1,"document":{"key":"doc","vector":[1.0,2.0],"metadata":{},"text":null}}]}"#);
    assert_eq!(puts[1].0, format!("{prefix}/text/1/0"));
    assert_eq!(puts[1].1.as_ref(), b"abc");
    assert_eq!(puts[2].0, format!("{prefix}/manifest"));
    assert_eq!(result, puts[2].2);
    let manifest: serde_json::Value = serde_json::from_slice(&puts[2].1).unwrap();
    let expected = serde_json::json!({"format_version":1,"index":{"tenant":"synthetic","index":"planned"},"schema":{"version":1,"dimension":2,"metric":"euclidean"},"indexed_through":1,"records_pages":[puts[0].2],"text_files":[{"name":".managed.json","chunks":[],"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},{"name":"segment.store","chunks":[puts[1].2],"bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]});
    assert_eq!(manifest, expected);
}

#[tokio::test]
async fn empty_codec_checkpoint_writes_only_its_manifest() {
    let store = Recorder::new();
    let archive = TextArchive {
        format_version: 1,
        files: Vec::new(),
    };
    let result = save_checkpoint(&store, &id(), &schema(), 0, &BTreeMap::new(), &archive)
        .await
        .unwrap();
    let puts = store.puts.lock().unwrap();
    assert_eq!(puts.len(), 1);
    assert_eq!(result, puts[0].2);
    assert!(puts[0].0.ends_with("/manifest"));
    assert_eq!(
        puts[0].1.as_ref(),
        br#"{"format_version":1,"index":{"tenant":"synthetic","index":"planned"},"schema":{"version":1,"dimension":2,"metric":"euclidean"},"indexed_through":0,"records_pages":[],"text_files":[]}"#
    );
}

#[test]
fn pure_checkpoint_plan_has_stable_keys_and_bounded_manifest_dependencies() {
    let prefix =
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111";
    let archive = archive();
    let plan =
        s3search::checkpoint::plan_checkpoint(&id(), &schema(), 1, &records(), &archive, prefix)
            .unwrap();
    assert_eq!(plan.children().len(), 2);
    assert_eq!(plan.children()[0].key(), format!("{prefix}/records/0"));
    assert_eq!(plan.children()[1].key(), format!("{prefix}/text/1/0"));
    assert_eq!(plan.children()[1].plaintext(), b"abc");
    assert_eq!(
        plan.plaintext_bytes(),
        plan.children()
            .iter()
            .map(|child| child.plaintext().len() as u64)
            .sum::<u64>()
    );
    let references = plan
        .children()
        .iter()
        .map(|child| ObjectRef {
            key: child.key().into(),
            bytes: 16 + child.plaintext().len() as u64,
            sha256: "0".repeat(64),
        })
        .collect::<Vec<_>>();
    let manifest = plan.manifest(&references).unwrap();
    assert_eq!(manifest.key(), format!("{prefix}/manifest"));
    let decoded: serde_json::Value = serde_json::from_slice(manifest.plaintext()).unwrap();
    assert_eq!(decoded["records_pages"][0]["key"], references[0].key);
    assert_eq!(
        decoded["text_files"][1]["chunks"][0]["key"],
        references[1].key
    );
    assert!(
        matches!(plan.manifest(&references[..1]),Err(Error::Invalid(ref s)) if s=="checkpoint reference count")
    );
    let mut wrong = references.clone();
    wrong.swap(0, 1);
    assert!(
        matches!(plan.manifest(&wrong),Err(Error::Corrupt(ref s)) if s=="checkpoint invalid or out-of-scope object reference")
    );
}
#[test]
fn pure_plan_keeps_existing_text_chunk_limit_below_at_above() {
    let prefix =
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111";
    for (name, first_bytes, expected) in [
        ("below", 0, true),
        ("at", s3search::model::MAX_BATCH_BYTES, true),
        ("above", s3search::model::MAX_BATCH_BYTES + 1, false),
    ] {
        let archive = TextArchive {
            format_version: 1,
            files: (0..128)
                .map(|n| TextFile {
                    name: format!("file{n}"),
                    bytes: vec![1; if n == 0 { first_bytes } else { 1 }],
                })
                .collect(),
        };
        let result = s3search::checkpoint::plan_checkpoint(
            &id(),
            &schema(),
            1,
            &records(),
            &archive,
            prefix,
        );
        match result {
            Ok(plan) => {
                assert!(expected, "{name}: unexpected success");
                assert!(
                    plan.children().len()
                        <= s3search::checkpoint::MAX_RECORD_PAGES
                            + s3search::checkpoint::MAX_TEXT_CHUNKS
                );
                assert!(plan.plaintext_bytes() <= 48 * 1024 * 1024);
                assert!(
                    plan.children()
                        .iter()
                        .all(|c| c.plaintext().len() <= s3search::model::MAX_BATCH_BYTES)
                );
            }
            Err(Error::Capacity(reason)) => {
                assert!(!expected, "{name}: unexpected capacity");
                assert_eq!(reason, "text archive bytes/chunks");
            }
            Err(_) => panic!("{name}: wrong category"),
        }
    }
}
proptest::proptest! {
    #[test]
    fn arbitrary_plan_prefix_never_panics(prefix in ".{0,256}") {
        let _=s3search::checkpoint::plan_checkpoint(&id(),&schema(),0,&BTreeMap::new(),&TextArchive{format_version:1,files:Vec::new()},&prefix);
    }
}

#[test]
fn empty_plan_retains_explicit_empty_manifest() {
    let archive = TextArchive {
        format_version: 1,
        files: Vec::new(),
    };
    let prefix =
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111";
    let plan = s3search::checkpoint::plan_checkpoint(
        &id(),
        &schema(),
        0,
        &BTreeMap::new(),
        &archive,
        prefix,
    )
    .unwrap();
    assert!(plan.children().is_empty());
    assert_eq!(plan.plaintext_bytes(), 0);
    let manifest = plan.manifest(&[]).unwrap();
    let json: serde_json::Value = serde_json::from_slice(manifest.plaintext()).unwrap();
    assert_eq!(json["records_pages"], serde_json::json!([]));
    assert_eq!(json["text_files"], serde_json::json!([]));
    assert_eq!(json["indexed_through"], 0);
}
#[test]
fn plan_rejects_foreign_noncanonical_and_malformed_prefixes() {
    let archive = archive();
    for prefix in [
        "v1/tenants/foreign/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111",
        "v1/tenants/synthetic/indexes/foreign/checkpoints/11111111-1111-4111-8111-111111111111",
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111111141118111111111111111",
        "v1/tenants/synthetic/indexes/planned/checkpoints/AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA",
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111/extra",
        "v1/tenants/synthetic/indexes/planned/checkpoints/../escape",
        "",
    ] {
        assert!(
            matches!(s3search::checkpoint::plan_checkpoint(&id(), &schema(), 1, &records(), &archive, prefix), Err(Error::Invalid(ref reason)) if reason == "checkpoint prefix"),
            "prefix rejected before provider access"
        );
    }
    let prefix =
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111";
    let plan =
        s3search::checkpoint::plan_checkpoint(&id(), &schema(), 1, &records(), &archive, prefix)
            .unwrap();
    let refs = plan
        .children()
        .iter()
        .map(|child| ObjectRef {
            key: child.key().replace(
                "11111111-1111-4111-8111-111111111111",
                "22222222-2222-4222-8222-222222222222",
            ),
            bytes: child.plaintext().len() as u64 + 16,
            sha256: "0".repeat(64),
        })
        .collect::<Vec<_>>();
    assert!(
        matches!(plan.manifest(&refs), Err(Error::Corrupt(ref reason)) if reason == "checkpoint invalid or out-of-scope object reference")
    );
}
#[test]
fn maximum_native_archive_is_borrowed_and_chunked_without_a_second_archive_copy() {
    let prefix =
        "v1/tenants/synthetic/indexes/planned/checkpoints/11111111-1111-4111-8111-111111111111";
    for size in [32 * 1024 * 1024 - 1, 32 * 1024 * 1024, 32 * 1024 * 1024 + 1] {
        let archive = TextArchive {
            format_version: 1,
            files: vec![TextFile {
                name: "opaque.store".into(),
                bytes: vec![7; size],
            }],
        };
        let result = s3search::checkpoint::plan_checkpoint(
            &id(),
            &schema(),
            0,
            &BTreeMap::new(),
            &archive,
            prefix,
        );
        if size > 32 * 1024 * 1024 {
            assert!(
                matches!(result, Err(Error::Capacity(ref reason)) if reason == "text archive bytes/chunks")
            );
            continue;
        }
        let plan = result.unwrap();
        assert_eq!(plan.children().len(), 32);
        assert_eq!(plan.plaintext_bytes(), size as u64);
        let mut offset = 0;
        for child in plan.children() {
            assert_eq!(
                child.plaintext().as_ptr(),
                archive.files[0].bytes[offset..].as_ptr()
            );
            assert!(child.plaintext().len() <= s3search::model::MAX_BATCH_BYTES);
            offset += child.plaintext().len();
        }
        assert_eq!(offset, size);
    }
}
