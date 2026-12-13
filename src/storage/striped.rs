//! Dedicated per-tenant multi-bucket `ObjectStore` router.
//!
//! All buckets in a [`StripedObjectStore`] pool belong exclusively to one
//! tenant; physical index subtrees `v1/tenants/{tenant}/indexes/{index_id}/...`
//! and per-index coordination keys (`slot-control`, `head`, `writer-lease`,
//! `requests`, `request-members`) are deterministically striped via
//! [`s3v_format::bucket_index_for_index`], while tenant-wide `catalog`,
//! `probe`, and `global-trees` paths live in bucket `0`.

use crate::{Error, Result};
use async_trait::async_trait;
use bytes::Bytes;
use futures::{
    StreamExt, TryStreamExt,
    future::{join_all, try_join_all},
    stream::{self, BoxStream},
};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path,
};
use std::{
    collections::{BTreeSet, HashMap},
    fmt,
    ops::Range,
    sync::{Arc, RwLock},
};

/// Shared per-shard pinned bucket placement registry used by [`StripedObjectStore`].
#[derive(Clone, Default)]
pub struct StripedPlacement {
    bucket_names: Arc<Vec<String>>,
    name_to_ord: Arc<HashMap<String, usize>>,
    shard_to_ord: Arc<RwLock<HashMap<String, usize>>>,
}

impl fmt::Debug for StripedPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pinned_shards = self
            .shard_to_ord
            .read()
            .expect("striped placement lock poisoned")
            .len();
        f.debug_struct("StripedPlacement")
            .field("bucket_count", &self.bucket_names.len())
            .field("pinned_shards", &pinned_shards)
            .finish()
    }
}

impl StripedPlacement {
    /// Creates an empty placement table mapping logical bucket names to store ordinals.
    pub fn new(bucket_names: Vec<String>) -> Self {
        let name_to_ord = bucket_names
            .iter()
            .enumerate()
            .map(|(ord, name)| (name.clone(), ord))
            .collect();
        Self {
            bucket_names: Arc::new(bucket_names),
            name_to_ord: Arc::new(name_to_ord),
            shard_to_ord: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Returns the ordered bucket names owned by this placement table.
    pub fn bucket_names(&self) -> &[String] {
        &self.bucket_names
    }

    /// Returns the pinned bucket ordinal for `index_id`, if registered.
    pub fn ordinal_for_index(&self, index_id: &str) -> Option<usize> {
        self.shard_to_ord
            .read()
            .expect("striped placement lock poisoned")
            .get(index_id)
            .copied()
    }

    /// Registers `(shard_index_id, bucket_name)` pins, ignoring unknown buckets safely.
    pub fn register_assignments<'a>(&self, pairs: impl IntoIterator<Item = (&'a str, &'a str)>) {
        let mut it = pairs.into_iter();
        let mut pending: Vec<(&'a str, usize)> = Vec::new();
        {
            let map = self
                .shard_to_ord
                .read()
                .expect("striped placement lock poisoned");
            for (shard_id, bucket_name) in &mut it {
                if let Some(&ord) = self.name_to_ord.get(bucket_name)
                    && map.get(shard_id) != Some(&ord)
                {
                    pending.push((shard_id, ord));
                    break;
                }
            }
        }
        if pending.is_empty() {
            return;
        }
        let mut map = self
            .shard_to_ord
            .write()
            .expect("striped placement lock poisoned");
        for (shard_id, ord) in pending {
            if map.get(shard_id) != Some(&ord) {
                map.insert(shard_id.to_string(), ord);
            }
        }
        for (shard_id, bucket_name) in it {
            if let Some(&ord) = self.name_to_ord.get(bucket_name)
                && map.get(shard_id) != Some(&ord)
            {
                map.insert(shard_id.to_string(), ord);
            }
        }
    }

    /// Registers pinned shard bucket assignments from a catalog [`IndexRecord`].
    pub fn register_record(&self, record: &crate::catalog::IndexRecord) {
        let shards = record.effective_shards();
        if record.shard_buckets.len() != shards.len() || shards.is_empty() {
            return;
        }
        self.register_assignments(
            shards
                .iter()
                .zip(record.shard_buckets.iter())
                .map(|(shard_id, bucket)| (shard_id.index.as_str(), bucket.as_str())),
        );
    }
}

/// Routes immutable/conditional object keys across a dedicated pool of buckets.
#[derive(Clone)]
pub struct StripedObjectStore {
    buckets: Vec<Arc<dyn ObjectStore>>,
    placement: Option<StripedPlacement>,
}

impl fmt::Debug for StripedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StripedObjectStore")
            .field("bucket_count", &self.buckets.len())
            .field("placement", &self.placement)
            .finish()
    }
}

impl fmt::Display for StripedObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StripedObjectStore(buckets={})", self.buckets.len())
    }
}

impl StripedObjectStore {
    /// Constructs a striped object store over a non-empty bucket slice.
    pub fn new(buckets: Vec<Arc<dyn ObjectStore>>) -> Result<Self> {
        if buckets.is_empty() {
            return Err(Error::Invalid(
                "striped object store requires at least one bucket".into(),
            ));
        }
        Ok(Self {
            buckets,
            placement: None,
        })
    }

    /// Constructs a striped object store bound to named buckets and a shared [`StripedPlacement`].
    pub fn with_named_buckets_and_placement(
        named_buckets: Vec<(String, Arc<dyn ObjectStore>)>,
        placement: StripedPlacement,
    ) -> Result<Self> {
        if named_buckets.is_empty() {
            return Err(Error::Invalid(
                "striped object store requires at least one bucket".into(),
            ));
        }
        let expected_names: Vec<&str> = named_buckets
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        let actual_names: Vec<&str> = placement
            .bucket_names()
            .iter()
            .map(String::as_str)
            .collect();
        if expected_names != actual_names {
            return Err(Error::Invalid(
                "striped placement bucket names must match named buckets in order".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        let mut buckets = Vec::with_capacity(named_buckets.len());
        for (name, store) in named_buckets {
            if name.trim().is_empty() || !seen.insert(name) {
                return Err(Error::Invalid(
                    "striped named buckets must be distinct and non-empty".into(),
                ));
            }
            buckets.push(store);
        }
        Ok(Self {
            buckets,
            placement: Some(placement),
        })
    }

    /// Constructs a striped object store with a fresh [`StripedPlacement`] for `named_buckets`.
    pub fn with_named_buckets(named_buckets: Vec<(String, Arc<dyn ObjectStore>)>) -> Result<Self> {
        let names = named_buckets.iter().map(|(name, _)| name.clone()).collect();
        Self::with_named_buckets_and_placement(named_buckets, StripedPlacement::new(names))
    }

    /// Returns the shared placement registry if this store uses named-bucket pinning.
    pub fn placement(&self) -> Option<&StripedPlacement> {
        self.placement.as_ref()
    }

    /// Returns the number of physical buckets in this tenant pool.
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    fn index_id_for_path_str(path: &str) -> Option<&str> {
        let mut parts = path.split('/');
        match parts.next()? {
            "v1" => {
                if parts.next()? == "tenants"
                    && parts.next().is_some()
                    && parts.next()? == "indexes"
                {
                    parts.next().filter(|id| !id.is_empty())
                } else {
                    None
                }
            }
            "s3search-coordination" => {
                if parts.next()? == "v1"
                    && parts.next().is_some()
                    && parts.next().is_some()
                    && matches!(
                        parts.next()?,
                        "slot-control" | "head" | "writer-lease" | "requests" | "request-members"
                    )
                {
                    parts.next().filter(|id| !id.is_empty())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn resolve_index_bucket(&self, index_id: &str) -> usize {
        if let Some(ord) = self
            .placement
            .as_ref()
            .and_then(|p| p.ordinal_for_index(index_id))
            .filter(|&ord| ord < self.buckets.len())
        {
            return ord;
        }
        s3v_format::bucket_index_for_index(index_id, self.buckets.len())
    }

    /// Deterministically resolves the bucket ordinal for one object path.
    pub fn bucket_index_for_path(&self, path: &Path) -> usize {
        if self.buckets.len() <= 1 {
            return 0;
        }
        match Self::index_id_for_path_str(path.as_ref()) {
            Some(index_id) => self.resolve_index_bucket(index_id),
            None => 0,
        }
    }

    fn list_scope_bucket(&self, prefix: Option<&Path>) -> Option<usize> {
        if self.buckets.len() <= 1 {
            return Some(0);
        }
        let path = prefix?.as_ref();
        let mut parts = path.split('/');
        match parts.next()? {
            "v1" => {
                if parts.next()? != "tenants" || parts.next().is_none() {
                    return None;
                }
                let family = parts.next()?;
                if family == "indexes" {
                    let index_id = parts.next().filter(|id| !id.is_empty())?;
                    Some(self.resolve_index_bucket(index_id))
                } else {
                    Some(0)
                }
            }
            "s3search-coordination" => {
                if parts.next()? != "v1" || parts.next().is_none() || parts.next().is_none() {
                    return None;
                }
                match parts.next()? {
                    "slot-control" | "head" | "writer-lease" | "requests" | "request-members" => {
                        let index_id = parts.next().filter(|id| !id.is_empty())?;
                        Some(self.resolve_index_bucket(index_id))
                    }
                    "catalog" | "probe" => Some(0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn merge_list_streams(
        mut streams: Vec<BoxStream<'static, object_store::Result<ObjectMeta>>>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        stream::once(async move {
            let heads = join_all(streams.iter_mut().map(StreamExt::next)).await;
            let mut slots = Vec::with_capacity(streams.len());
            for (head, stream) in heads.into_iter().zip(streams) {
                match head {
                    Some(Ok(meta)) => slots.push((meta, stream)),
                    Some(Err(err)) => return Err(err),
                    None => {}
                }
            }
            Ok(stream::unfold(
                (slots, None::<object_store::Error>),
                |(mut slots, pending_err)| async move {
                    if let Some(err) = pending_err {
                        return Some((Err(err), (Vec::new(), None)));
                    }
                    let min_idx = slots
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.0.location.cmp(&b.1.0.location))
                        .map(|(idx, _)| idx)?;
                    let (min_meta, mut stream) = slots.swap_remove(min_idx);
                    match stream.next().await {
                        Some(Ok(next_meta)) => {
                            slots.push((next_meta, stream));
                            Some((Ok(min_meta), (slots, None)))
                        }
                        Some(Err(err)) => Some((Ok(min_meta), (Vec::new(), Some(err)))),
                        None => Some((Ok(min_meta), (slots, None))),
                    }
                },
            ))
        })
        .try_flatten()
        .boxed()
    }
}

#[async_trait]
impl ObjectStore for StripedObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let idx = self.bucket_index_for_path(location);
        self.buckets[idx].put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let idx = self.bucket_index_for_path(location);
        self.buckets[idx].put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let idx = self.bucket_index_for_path(location);
        self.buckets[idx].get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let idx = self.bucket_index_for_path(location);
        self.buckets[idx].get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if self.buckets.len() == 1 {
            return self.buckets[0].delete_stream(locations);
        }
        let this = self.clone();
        locations
            .and_then(move |location| {
                let this = this.clone();
                async move {
                    let idx = this.bucket_index_for_path(&location);
                    this.buckets[idx].delete(&location).await?;
                    Ok(location)
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if let Some(idx) = self.list_scope_bucket(prefix) {
            return self.buckets[idx].list(prefix);
        }
        let streams = self
            .buckets
            .iter()
            .map(|bucket| bucket.list(prefix))
            .collect();
        Self::merge_list_streams(streams)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if let Some(idx) = self.list_scope_bucket(prefix) {
            return self.buckets[idx].list_with_offset(prefix, offset);
        }
        let streams = self
            .buckets
            .iter()
            .map(|bucket| bucket.list_with_offset(prefix, offset))
            .collect();
        Self::merge_list_streams(streams)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        if let Some(idx) = self.list_scope_bucket(prefix) {
            return self.buckets[idx].list_with_delimiter(prefix).await;
        }
        let results = try_join_all(
            self.buckets
                .iter()
                .map(|bucket| bucket.list_with_delimiter(prefix)),
        )
        .await?;
        let mut objects = Vec::new();
        let mut prefixes = BTreeSet::new();
        for res in results {
            objects.extend(res.objects);
            prefixes.extend(res.common_prefixes);
        }
        objects.sort_by(|a, b| a.location.cmp(&b.location));
        Ok(ListResult {
            common_prefixes: prefixes.into_iter().collect(),
            objects,
            extensions: Default::default(),
        })
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        let from_idx = self.bucket_index_for_path(from);
        let to_idx = self.bucket_index_for_path(to);
        if from_idx != to_idx {
            return Err(object_store::Error::NotSupported {
                source: "cross-bucket copy is outside the striped object store contract".into(),
            });
        }
        self.buckets[from_idx].copy_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::{ObjectStoreExt, memory::InMemory};

    #[tokio::test]
    async fn empty_pool_is_rejected() {
        assert!(matches!(
            StripedObjectStore::new(Vec::new()),
            Err(Error::Invalid(_))
        ));
    }

    #[tokio::test]
    async fn deterministic_striping_single_bucket_index_list_and_sorted_cross_bucket_merge() {
        for bucket_count in [4_usize, 16, 32, 64] {
            let mems: Vec<Arc<InMemory>> = (0..bucket_count)
                .map(|_| Arc::new(InMemory::new()))
                .collect();
            let stores: Vec<Arc<dyn ObjectStore>> = mems
                .iter()
                .map(|m| Arc::clone(m) as Arc<dyn ObjectStore>)
                .collect();
            let striped = StripedObjectStore::new(stores).unwrap();
            assert_eq!(striped.bucket_count(), bucket_count);

            // Tenant-wide catalog, probe, and global read tree keys always land in bucket 0.
            let catalog_key = Path::from("s3search-coordination/v1/ns/tenant-a/catalog/head");
            let probe_key = Path::from("s3search-coordination/v1/ns/tenant-a/probe/health");
            let tree_head = Path::from("v1/tenants/tenant-a/global-trees/logical-idx/head");
            assert_eq!(striped.bucket_index_for_path(&catalog_key), 0);
            assert_eq!(striped.bucket_index_for_path(&probe_key), 0);
            assert_eq!(striped.bucket_index_for_path(&tree_head), 0);
            assert_eq!(
                striped.list_scope_bucket(Some(&Path::from(
                    "s3search-coordination/v1/ns/tenant-a/catalog"
                ))),
                Some(0)
            );
            assert_eq!(
                striped.list_scope_bucket(Some(&Path::from(
                    "s3search-coordination/v1/ns/tenant-a/probe"
                ))),
                Some(0)
            );
            assert_eq!(
                striped
                    .list_scope_bucket(Some(&Path::from("s3search-coordination/v1/ns/tenant-a"))),
                None
            );
            assert_eq!(
                striped.list_scope_bucket(Some(&Path::from(
                    "s3search-coordination/v1/ns/tenant-a/slot-control"
                ))),
                None
            );
            striped
                .put(&catalog_key, PutPayload::from_static(b"cat"))
                .await
                .unwrap();
            striped
                .put(&probe_key, PutPayload::from_static(b"probe"))
                .await
                .unwrap();
            striped
                .put(&tree_head, PutPayload::from_static(b"tree"))
                .await
                .unwrap();
            assert!(mems[0].get(&catalog_key).await.is_ok());
            assert!(mems[0].get(&probe_key).await.is_ok());
            assert!(mems[0].get(&tree_head).await.is_ok());

            let mut used_buckets = vec![false; bucket_count];
            let mut expected_keys = Vec::new();
            let mut expected_slot_controls = Vec::new();
            expected_keys.push(tree_head.clone());

            let digest = "a".repeat(64);
            for i in 0..(bucket_count * 4) {
                let idx_id = format!("shard-{i:04}");
                let p = Path::from(format!("v1/tenants/tenant-a/indexes/{idx_id}/wal/w1"));
                let slot_control = Path::from(format!(
                    "s3search-coordination/v1/ns/tenant-a/slot-control/{idx_id}"
                ));
                let writer_lease = Path::from(format!(
                    "s3search-coordination/v1/ns/tenant-a/writer-lease/{idx_id}"
                ));
                let head = Path::from(format!(
                    "s3search-coordination/v1/ns/tenant-a/head/{idx_id}"
                ));
                let request = Path::from(format!(
                    "s3search-coordination/v1/ns/tenant-a/requests/{idx_id}/{digest}"
                ));
                let request_member = Path::from(format!(
                    "s3search-coordination/v1/ns/tenant-a/request-members/{idx_id}/{digest}"
                ));
                let target = striped.bucket_index_for_path(&p);
                assert_eq!(
                    target,
                    s3v_format::bucket_index_for_index(&idx_id, bucket_count)
                );
                assert_eq!(striped.bucket_index_for_path(&slot_control), target);
                assert_eq!(striped.bucket_index_for_path(&writer_lease), target);
                assert_eq!(striped.bucket_index_for_path(&head), target);
                assert_eq!(striped.bucket_index_for_path(&request), target);
                assert_eq!(striped.bucket_index_for_path(&request_member), target);
                assert_eq!(striped.list_scope_bucket(Some(&slot_control)), Some(target));
                used_buckets[target] = true;
                for (path, payload) in [
                    (&p, format!("v-{i}")),
                    (&slot_control, format!("sc-{i}")),
                    (&writer_lease, format!("wl-{i}")),
                    (&head, format!("hd-{i}")),
                    (&request, format!("rq-{i}")),
                    (&request_member, format!("rm-{i}")),
                ] {
                    striped.put(path, PutPayload::from(payload)).await.unwrap();
                    assert!(mems[target].get(path).await.is_ok());
                    for (b, mem) in mems.iter().enumerate() {
                        if b != target {
                            assert!(mem.get(path).await.is_err());
                        }
                    }
                }
                expected_keys.push(p);
                expected_slot_controls.push(slot_control);
            }
            assert!(used_buckets.iter().all(|&used| used));

            // Broader coordination prefixes merge deterministically sorted across all B buckets.
            expected_slot_controls.sort();
            let slot_control_prefix =
                Path::from("s3search-coordination/v1/ns/tenant-a/slot-control");
            let listed_slot_controls: Vec<Path> = striped
                .list(Some(&slot_control_prefix))
                .map_ok(|m| m.location)
                .try_collect()
                .await
                .unwrap();
            assert_eq!(listed_slot_controls, expected_slot_controls);

            let slot_control_delim = striped
                .list_with_delimiter(Some(&slot_control_prefix))
                .await
                .unwrap();
            let delim_locations: Vec<Path> = slot_control_delim
                .objects
                .into_iter()
                .map(|m| m.location)
                .collect();
            assert_eq!(delim_locations, expected_slot_controls);

            let requests_delim = striped
                .list_with_delimiter(Some(&Path::from(
                    "s3search-coordination/v1/ns/tenant-a/requests",
                )))
                .await
                .unwrap();
            assert_eq!(requests_delim.common_prefixes.len(), bucket_count * 4);
            assert!(
                requests_delim
                    .common_prefixes
                    .windows(2)
                    .all(|pair| pair[0] < pair[1])
            );

            // Scoped single-index list touches only that index's bucket.
            let scoped_prefix = Path::from("v1/tenants/tenant-a/indexes/shard-0000");
            let scoped_items: Vec<Path> = striped
                .list(Some(&scoped_prefix))
                .map_ok(|m| m.location)
                .try_collect()
                .await
                .unwrap();
            assert_eq!(
                scoped_items,
                vec![Path::from("v1/tenants/tenant-a/indexes/shard-0000/wal/w1")]
            );

            // Listing above `indexes/{id}` merges sorted across all buckets.
            expected_keys.sort();
            let tenant_prefix = Path::from("v1/tenants/tenant-a");
            let listed: Vec<Path> = striped
                .list(Some(&tenant_prefix))
                .map_ok(|m| m.location)
                .try_collect()
                .await
                .unwrap();
            assert_eq!(listed, expected_keys);

            let delim = striped
                .list_with_delimiter(Some(&Path::from("v1/tenants/tenant-a/indexes")))
                .await
                .unwrap();
            assert_eq!(delim.common_prefixes.len(), bucket_count * 4);
            assert!(
                delim
                    .common_prefixes
                    .windows(2)
                    .all(|pair| pair[0] < pair[1])
            );

            // Deleting one index only removes that index's object without affecting others.
            let delete_target = Path::from("v1/tenants/tenant-a/indexes/shard-0001/wal/w1");
            striped
                .delete_stream(stream::iter([Ok(delete_target.clone())]).boxed())
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(striped.get(&delete_target).await.is_err());
            assert!(
                striped
                    .get(&Path::from("v1/tenants/tenant-a/indexes/shard-0000/wal/w1"))
                    .await
                    .is_ok()
            );
        }
    }

    #[tokio::test]
    async fn named_buckets_and_placement_override_modulo_hash_on_expanded_pool() {
        let b4_names: Vec<String> = (0..4).map(|i| format!("b-{i}")).collect();
        let mems4: Vec<Arc<InMemory>> = (0..4).map(|_| Arc::new(InMemory::new())).collect();
        let named4: Vec<(String, Arc<dyn ObjectStore>)> = b4_names
            .iter()
            .cloned()
            .zip(mems4.iter().cloned().map(|m| m as Arc<dyn ObjectStore>))
            .collect();
        let store4 = StripedObjectStore::with_named_buckets(named4).unwrap();
        assert_eq!(store4.placement().unwrap().bucket_names(), &b4_names);

        // Find a shard whose modulo-8 bucket != modulo-4 bucket.
        let shard_id = (0..256)
            .map(|i| format!("shard-exp-{i:03}"))
            .find(|s| {
                s3v_format::bucket_index_for_index(s, 4) != s3v_format::bucket_index_for_index(s, 8)
            })
            .expect("exists shard whose modulo differs between 4 and 8");
        let old_ord = s3v_format::bucket_index_for_index(&shard_id, 4);
        let old_bucket_name = format!("b-{old_ord}");
        let key = Path::from(format!("v1/tenants/t/indexes/{shard_id}/wal/w1"));
        let sc = Path::from(format!(
            "s3search-coordination/v1/ns/t/slot-control/{shard_id}"
        ));
        store4
            .put(&key, PutPayload::from_static(b"data"))
            .await
            .unwrap();
        store4
            .put(&sc, PutPayload::from_static(b"ctrl"))
            .await
            .unwrap();

        // Expand pool from 4 -> 8 buckets with an explicit placement pin back to `old_ord`.
        let mems8: Vec<Arc<InMemory>> = mems4
            .into_iter()
            .chain((4..8).map(|_| Arc::new(InMemory::new())))
            .collect();
        let named8: Vec<(String, Arc<dyn ObjectStore>)> = (0..8)
            .map(|i| format!("b-{i}"))
            .zip(mems8.iter().cloned().map(|m| m as Arc<dyn ObjectStore>))
            .collect();
        let placement8 = StripedPlacement::new((0..8).map(|i| format!("b-{i}")).collect());
        placement8.register_assignments([
            (shard_id.as_str(), old_bucket_name.as_str()),
            ("ignored-shard", "unknown-bucket"),
        ]);
        let store8 =
            StripedObjectStore::with_named_buckets_and_placement(named8, placement8).unwrap();

        assert_eq!(store8.bucket_index_for_path(&key), old_ord);
        assert_eq!(store8.bucket_index_for_path(&sc), old_ord);
        assert_eq!(store8.list_scope_bucket(Some(&sc)), Some(old_ord));
        assert!(store8.get(&key).await.is_ok());
        assert!(store8.get(&sc).await.is_ok());

        // Mismatched bucket-name order or duplicate names fail closed.
        let mem_a = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        assert!(matches!(
            StripedObjectStore::with_named_buckets(vec![
                ("dup".into(), Arc::clone(&mem_a)),
                ("dup".into(), Arc::clone(&mem_a)),
            ]),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            StripedObjectStore::with_named_buckets_and_placement(
                vec![("b-0".into(), mem_a)],
                StripedPlacement::new(vec!["b-1".into()]),
            ),
            Err(Error::Invalid(_))
        ));
    }
}
