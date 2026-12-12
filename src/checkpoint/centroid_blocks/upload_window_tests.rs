use super::*;
use crate::storage::ObjectStoreBlob;
use futures::poll;
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot};

struct Gate {
    store: ObjectStoreBlob,
    starts: mpsc::UnboundedSender<(String, oneshot::Sender<bool>)>,
    completed: Mutex<Vec<ObjectRef>>,
}

#[async_trait::async_trait]
impl BlobStore for Gate {
    async fn put(&self, key: &str, bytes: Bytes) -> Result<ObjectRef> {
        let (send, receive) = oneshot::channel();
        self.starts.send((key.to_owned(), send)).unwrap();
        if !receive.await.unwrap() {
            return Err(Error::Dependency("injected posting failure".into()));
        }
        let reference = self.store.put(key, bytes).await?;
        self.completed.lock().unwrap().push(reference.clone());
        Ok(reference)
    }

    async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
        self.store.get(reference).await
    }
}

fn plan() -> PlannedClusters {
    [2, 0, 1, 3]
        .into_iter()
        .enumerate()
        .map(|(cluster, count)| PlannedCluster {
            center: vec![cluster as f64],
            pages: (0..count)
                .map(|page| Bytes::from(format!("cluster-{cluster}-page-{page}")))
                .collect(),
            rerank_pages: Vec::new(),
            filter_terms: Some(vec![cluster as u64]),
            filter_hints: None,
        })
        .collect()
}

#[tokio::test]
async fn shared_window_orders_completions_and_preserves_partial_uploads_on_failure() {
    for fail in [false, true] {
        let (starts, mut uploads) = mpsc::unbounded_channel();
        let gate = Gate {
            store: ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new())),
            starts,
            completed: Mutex::new(Vec::new()),
        };
        let prefix = "v1/tenants/synthetic/indexes/test/checkpoints/attempt";
        let candidate = SHARED_POSTING_UPLOAD_WINDOW.scope(
            true,
            upload(&gate, prefix, "packed-centroids", None, None, plan()),
        );
        tokio::pin!(candidate);
        assert!(poll!(&mut candidate).is_pending());
        let mut first = Vec::new();
        for suffix in ["0/0", "0/1", "2/0", "3/0"] {
            let (key, release) = uploads.try_recv().unwrap();
            assert_eq!(key, format!("{prefix}/packed-centroids/{suffix}"));
            first.push(release);
        }
        assert!(uploads.try_recv().is_err());
        let first_release = first.remove(0);
        for release in first.into_iter().rev() {
            release.send(true).unwrap();
            assert!(poll!(&mut candidate).is_pending());
            assert!(uploads.try_recv().is_err());
        }
        first_release.send(!fail).unwrap();
        if fail {
            assert!(matches!(candidate.await, Err(Error::Dependency(_))));
            assert!(uploads.try_recv().is_err());
            let completed = gate.completed.lock().unwrap().clone();
            assert_eq!(completed.len(), 3);
            for reference in completed {
                assert!(!gate.get(&reference).await.unwrap().is_empty());
            }
        } else {
            assert!(poll!(&mut candidate).is_pending());
            for suffix in ["3/1", "3/2"] {
                let (key, release) = uploads.try_recv().unwrap();
                assert_eq!(key, format!("{prefix}/packed-centroids/{suffix}"));
                release.send(true).unwrap();
            }
            let candidate = candidate.await.unwrap();
            let control = upload(&gate.store, prefix, "packed-centroids", None, None, plan())
                .await
                .unwrap();
            assert_eq!(
                serde_json::to_value(control).unwrap(),
                serde_json::to_value(candidate).unwrap()
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn serial_posting_output_avoids_sibling_waiter_refusal_and_preserves_cluster_references() {
    use crate::storage::ImmutableIoBudget;
    let budget = ImmutableIoBudget::with_bounded_checkpoint_admission(1)
        .unwrap()
        .with_admission_trace();
    let store = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()))
        .with_shared_io_budget(&budget);
    let id = IndexId {
        tenant: "synthetic".into(),
        index: "test".into(),
    };
    let prefix = "v1/tenants/synthetic/indexes/test/checkpoints/attempt";
    let expected = upload(&store, prefix, "packed-centroids", None, None, plan())
        .await
        .unwrap();
    for serial in [false, true] {
        let first = store
            .prepare_put("hold/first", Bytes::from_static(b"first"))
            .await
            .unwrap();
        let second = store
            .prepare_put("hold/second", Bytes::from_static(b"second"))
            .await
            .unwrap();
        let result = s3v_objstore::with_checkpoint_build_index(
            &id,
            SERIAL_POSTING_UPLOADS.scope(
                serial,
                upload(&store, prefix, "packed-centroids", None, None, plan()),
            ),
        );
        tokio::pin!(result);
        assert!(poll!(&mut result).is_pending());
        let (samples, dropped) = budget.take_checkpoint_admission_samples();
        assert_eq!(dropped, 0);
        assert!(
            samples
                .iter()
                .any(|s| s.operation == "checkpoint_put" && s.outcome == "waiting")
        );
        assert_eq!(
            samples.iter().any(|s| s.outcome == "waiter_busy"
                && s.waiter_operation == Some("checkpoint_put")
                && s.build_scope.is_some()
                && s.build_scope == s.waiter_build_scope),
            !serial
        );
        drop(first);
        drop(second);
        if serial {
            assert_eq!(
                serde_json::to_value(result.await.unwrap()).unwrap(),
                serde_json::to_value(&expected).unwrap()
            );
        } else {
            assert!(matches!(result.await, Err(Error::Capacity(_))));
        }
        budget.take_checkpoint_admission_samples();
    }
}
