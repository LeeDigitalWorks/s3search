//! Logical immutable checkpoint puts grouped by build. Confirmed encoded bytes
//! include idempotent responses. They do not measure provider transfers or GC.
use crate::{
    Error, Result,
    model::{ClaimedJob, ManifestRef},
};
use serde::Serialize;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy, Default, Serialize)]
struct Volume {
    calls: u64,
    plaintext_bytes: u64,
    encoded_known_calls: u64,
    encoded_bytes: u64,
}

impl Volume {
    fn add(&mut self, plaintext: u64, encoded: Option<u64>) {
        self.calls += 1;
        self.plaintext_bytes += plaintext;
        if let Some(bytes) = encoded {
            self.encoded_known_calls += 1;
            self.encoded_bytes += bytes;
        }
    }
}

#[derive(Default, Serialize)]
struct Family {
    attempted: Volume,
    confirmed: Volume,
    failed_before_transfer: Volume,
    transfer_unconfirmed: Volume,
}

#[derive(Default, Serialize)]
struct Outputs {
    postings: Family,
    records: Family,
    manifest: Family,
    other: Family,
}

#[derive(Clone, Copy)]
enum Kind {
    Postings,
    Records,
    Manifest,
    Other,
}

impl Kind {
    fn parse(key: &str) -> Self {
        // v1/tenants/<tenant>/indexes/<index>/checkpoints/<uuid>/<family>/...
        let mut parts = key.split('/').skip(5);
        if parts.next() != Some("checkpoints") || parts.next().is_none() {
            return Self::Other;
        }
        match parts.next() {
            Some(
                "packed-centroids" | "compact-centroids" | "centroids" | "scaled-postings"
                | "candidate-bundles" | "centroid-rerank",
            ) => Self::Postings,
            Some("packed-records" | "records") => Self::Records,
            Some("manifest") => Self::Manifest,
            _ => Self::Other,
        }
    }

    fn counters(self, outputs: &mut Outputs) -> &mut Family {
        match self {
            Self::Postings => &mut outputs.postings,
            Self::Records => &mut outputs.records,
            Self::Manifest => &mut outputs.manifest,
            Self::Other => &mut outputs.other,
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Accounting(Arc<Mutex<Outputs>>);

pub(crate) struct Put<'a> {
    accounting: &'a Accounting,
    kind: Kind,
    plaintext: u64,
    encoded: Option<u64>,
    transfer_started: bool,
    confirmed: bool,
}

impl Accounting {
    pub(crate) fn begin(&self, key: &str, plaintext: usize) -> Put<'_> {
        Put {
            accounting: self,
            kind: Kind::parse(key),
            plaintext: plaintext as u64,
            encoded: None,
            transfer_started: false,
            confirmed: false,
        }
    }
}

impl Put<'_> {
    pub(crate) fn prepared(&mut self, encoded: u64) {
        self.encoded = Some(encoded);
    }
    pub(crate) fn transferring(&mut self) {
        self.transfer_started = true;
    }
    pub(crate) fn confirmed(&mut self) {
        self.confirmed = true;
    }
}

impl Drop for Put<'_> {
    fn drop(&mut self) {
        let mut totals = self.accounting.0.lock().unwrap();
        let family = self.kind.counters(&mut totals);
        family.attempted.add(self.plaintext, self.encoded);
        let outcome = if self.confirmed {
            &mut family.confirmed
        } else if self.transfer_started {
            &mut family.transfer_unconfirmed
        } else {
            &mut family.failed_before_transfer
        };
        outcome.add(self.plaintext, self.encoded);
    }
}

tokio::task_local! {
    static CPU_BUILD: (u64, std::cell::Cell<u32>);
}

pub(crate) async fn with_cpu_build<F: std::future::Future>(
    attempt: Option<u64>,
    work: F,
) -> F::Output {
    match attempt {
        Some(id) => CPU_BUILD.scope((id, std::cell::Cell::new(0)), work).await,
        None => work.await,
    }
}

/// Sample the first 16 contended admissions per build. Always support a
/// final refusal snapshot, even after ordinary wait sampling reached its cap.
pub(crate) fn cpu_wait_sample() -> Option<(u64, bool)> {
    CPU_BUILD
        .try_with(|(id, n)| {
            let count = n.get();
            n.set(count.saturating_add(1));
            if count == 16 {
                eprintln!(
                    "{}",
                    serde_json::json!({"event":"checkpoint_cpu_sample_cap","build_scope":id})
                );
            }
            (*id, count < 16)
        })
        .ok()
}

pub(crate) fn output_family(key: &str) -> &'static str {
    match Kind::parse(key) {
        Kind::Postings => "postings",
        Kind::Records => "records",
        Kind::Manifest => "manifest",
        Kind::Other => "other",
    }
}

pub(crate) struct Attempt<'a> {
    job: &'a ClaimedJob,
    pub(crate) attempt: u64,
    pub(crate) accounting: Accounting,
    outcome: &'static str,
    cause: Option<&'static str>,
}

impl<'a> Attempt<'a> {
    pub(crate) fn start(job: &'a ClaimedJob) -> Option<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        super::active().then(|| Self {
            job,
            attempt: NEXT.fetch_add(1, Ordering::Relaxed),
            accounting: Accounting::default(),
            outcome: "build_cancelled",
            cause: None,
        })
    }

    pub(crate) fn build_failed(&mut self, error: &Error) {
        self.outcome = "build_failed";
        self.cause = Some(super::maintenance_error_cause(error));
    }

    pub(crate) fn publishing(&mut self) {
        // Dropping a pending conditional publication cannot establish its outcome.
        self.outcome = "publication_unknown";
    }

    pub(crate) fn published(&mut self, result: &Result<ManifestRef>) {
        self.outcome = match result {
            Ok(_) => "selected",
            Err(
                Error::GenerationConflict
                | Error::Fenced
                | Error::LeaseExpired
                | Error::RecoveryProtected,
            ) => "publication_rejected",
            Err(_) => "publication_unknown",
        };
        self.cause = result.as_ref().err().map(super::maintenance_error_cause);
    }
}

impl Drop for Attempt<'_> {
    fn drop(&mut self) {
        eprintln!(
            "{}",
            serde_json::json!({"event":"checkpoint_output_bytes", "api_version":1,
            "unix_time_ms":super::unix_time_ms(), "index":self.job.token.index,
            "job_id":self.job.token.job_id, "epoch":self.job.token.epoch, "attempt":self.attempt, "build_scope":self.attempt,
            "cursor":self.job.snapshot.cursor, "expected_generation":self.job.record.base.expected_generation,
            "outcome":self.outcome, "cause":self.cause, "families": &*self.accounting.0.lock().unwrap()})
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        metadata::memory::MemoryMetadata,
        model::{IndexId, ObjectRef},
        quota::{ReservedBlobStore, UploadClass},
        storage::{BlobStore, ObjectStoreBlob},
    };
    use bytes::Bytes;

    struct Interrupted(ObjectStoreBlob);

    #[async_trait::async_trait]
    impl BlobStore for Interrupted {
        async fn put(&self, key: &str, body: Bytes) -> Result<ObjectRef> {
            if key.ends_with("/packed-centroids/0/1") {
                return Err(Error::UnknownOutcome);
            }
            if key.ends_with("/packed-centroids/0/2") {
                return std::future::pending().await;
            }
            self.0.put(key, body).await
        }

        async fn get(&self, reference: &ObjectRef) -> Result<Bytes> {
            self.0.get(reference).await
        }
    }

    #[tokio::test]
    async fn checkpoint_output_bytes_partition_partial_uploads_and_cancellation() {
        let accounting = Accounting::default();
        let id = IndexId {
            tenant: "tenant".into(),
            index: "idx".into(),
        };
        let backend = ObjectStoreBlob::new(Arc::new(object_store::memory::InMemory::new()));
        let mut store = ReservedBlobStore::new(
            Arc::new(Interrupted(backend)),
            Arc::new(MemoryMetadata::new()),
            id.clone(),
            UploadClass::Maintenance,
        );
        store.checkpoint_outputs = Some(accounting.clone());
        let prefix = s3v_format::layout::checkpoint_prefix(&id, uuid::Uuid::new_v4()).unwrap();
        let body = Bytes::from_static(b"checkpoint fixture");
        let put = |key: String| {
            let body = body.clone();
            let store = &store;
            async move { store.put(&key, body).await }
        };
        let first = put(format!("{prefix}/packed-centroids/0/0")).await.unwrap();
        assert!(matches!(
            put(format!("{prefix}/packed-centroids/0/1")).await,
            Err(Error::UnknownOutcome)
        ));
        let mut cancelled = Box::pin(put(format!("{prefix}/packed-centroids/0/2")));
        assert!(futures::poll!(&mut cancelled).is_pending());
        drop(cancelled);
        put(format!("{prefix}/packed-records/0")).await.unwrap();
        put(format!("{prefix}/manifest")).await.unwrap();
        assert!(put(format!("{prefix}/records/bad")).await.is_err()); // prepared, refused before transfer
        assert!(put(String::from("../invalid")).await.is_err()); // no encoded length
        let totals = accounting.0.lock().unwrap();
        assert_eq!(
            (
                totals.postings.attempted.calls,
                totals.postings.confirmed.calls,
                totals.postings.transfer_unconfirmed.calls
            ),
            (3, 1, 2)
        );
        assert_eq!(
            totals.postings.attempted.plaintext_bytes,
            3 * body.len() as u64
        );
        assert_eq!(
            totals.postings.transfer_unconfirmed.encoded_bytes,
            2 * first.bytes
        );
        assert_eq!(totals.postings.confirmed.encoded_bytes, first.bytes);
        assert_eq!(totals.records.confirmed.calls, 1);
        assert_eq!(totals.records.failed_before_transfer.encoded_known_calls, 1);
        assert_eq!(totals.manifest.confirmed.calls, 1);
        assert_eq!(totals.other.failed_before_transfer.calls, 1);
        assert_eq!(totals.other.failed_before_transfer.encoded_known_calls, 0);
    }
}
