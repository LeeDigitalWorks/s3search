//! Immutable evidence selected by the lifecycle root. A page alone grants no
//! deletion authority. Keep the original tickets and retirement fences intact.
use super::*;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Mutex as StdMutex;

const PAGED_ROOT: u32 = 3;
const PAGED_RECOVERY_ROOT: u32 = 4;
const PAGE_BYTES: usize = 128 * 1024;
const MAX_PAGES: usize = 512;
const EVIDENCE_BYTES: usize = PAGE_BYTES * MAX_PAGES;
const CACHE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Page {
    Fences(Vec<ObjectRef>),
    Tickets(Vec<crate::StoredTicket>),
}

fn corrupt() -> CommitError {
    CommitError::Corrupt("invalid retirement evidence page".into())
}

fn capacity() -> CommitError {
    CommitError::Capacity(RETIREMENT_PAGE_BUDGET.into())
}

fn page_reference(id: &IndexId, reference: &ObjectRef) -> Result<()> {
    let digest = reference.key.rsplit('/').next().ok_or_else(corrupt)?;
    let expected = layout::retirement_page_key(id, digest).map_err(|_| corrupt())?;
    slot::validate_immutable_reference(id, reference, &expected).map_err(crate::slot_claim::codec)
}

fn decode_page(id: &IndexId, key: &str, body: &[u8]) -> Result<Page> {
    if body.len() > MAX_BATCH_BYTES {
        return Err(capacity());
    }
    if layout::retirement_page_key(id, &layout::checksum(body))? != key {
        return Err(corrupt());
    }
    let page: Page = serde_json::from_slice(body).map_err(|_| corrupt())?;
    // A legacy ticket may exceed the normal page target. Keep it on its
    // own page, within the immutable-object and aggregate evidence ceilings.
    if body.len() > PAGE_BYTES && !matches!(&page, Page::Tickets(rows) if rows.len() == 1) {
        return Err(capacity());
    }
    let check = |object: &ObjectRef| {
        // Evidence is never a data object eligible for deletion by a ticket.
        if object.key.split('/').nth(5) == Some("slot-retirements") {
            return Err(corrupt());
        }
        slot::validate_immutable_reference(id, object, &object.key)
            .map_err(crate::slot_claim::codec)
    };
    match &page {
        Page::Fences(rows) => {
            if rows.is_empty() {
                return Err(corrupt());
            }
            rows.iter().try_for_each(check)?;
        }
        Page::Tickets(rows) => {
            if rows.is_empty() {
                return Err(corrupt());
            }
            for stored in rows {
                let ticket = &stored.ticket;
                if ticket.index != *id
                    || ticket.next_object > ticket.objects.len()
                    || ticket.completed && ticket.next_object != ticket.objects.len()
                {
                    return Err(corrupt());
                }
                layout::slot_archive_path(id, layout::SlotArchiveKind::Ticket, &ticket.ticket_id)
                    .map_err(|_| corrupt())?;
                ticket.objects.iter().try_for_each(check)?;
            }
        }
    }
    Ok(page)
}

pub(in crate::object) fn validate_retirement_page(
    id: &IndexId,
    key: &str,
    body: &[u8],
) -> Result<()> {
    decode_page(id, key, body).map(drop)
}

// Cache only previously authenticated, exact physical references. The page
// byte and entry bounds apply across tenants on this runtime.
#[derive(Default)]
pub(super) struct PageCache(StdMutex<CachedPages>);

#[derive(Default)]
struct CachedPages {
    bytes: usize,
    pages: VecDeque<(ObjectRef, usize, Arc<Page>)>,
}

impl PageCache {
    fn get(&self, reference: &ObjectRef) -> Option<(usize, Arc<Page>)> {
        self.0
            .lock()
            .expect("retirement cache")
            .pages
            .iter()
            .find(|(cached, _, _)| cached == reference)
            .map(|(_, bytes, page)| (*bytes, page.clone()))
    }

    fn insert(&self, reference: ObjectRef, bytes: usize, page: Arc<Page>) {
        let mut cache = self.0.lock().expect("retirement cache");
        if cache
            .pages
            .iter()
            .any(|(cached, _, _)| *cached == reference)
        {
            return;
        }
        while cache.pages.len() >= MAX_PAGES || cache.bytes + bytes > CACHE_BYTES {
            let (_, evicted, _) = cache.pages.pop_front().expect("bounded page");
            cache.bytes -= evicted;
        }
        cache.bytes += bytes;
        cache.pages.push_back((reference, bytes, page));
    }
}

// Exclusive to one bounded physical inventory. No objects or evidence are
// inherited from a serving runtime or reused for a later inventory.
pub(super) struct InventoryPages {
    budget: Arc<crate::object::inventory::InventoryBudget>,
    pages: StdMutex<HashMap<ObjectRef, (usize, Arc<Page>)>>,
}

impl InventoryPages {
    pub(super) fn new(budget: Arc<crate::object::inventory::InventoryBudget>) -> Self {
        Self {
            budget,
            pages: StdMutex::new(HashMap::new()),
        }
    }

    async fn read(
        &self,
        blobs: &ObjectStoreBlob,
        id: &IndexId,
        reference: &ObjectRef,
    ) -> Result<(usize, Arc<Page>)> {
        let cached = self
            .pages
            .lock()
            .expect("inventory page cache")
            .get(reference)
            .cloned();
        let (bytes, page) = match cached {
            Some(hit) => hit,
            None => {
                let body = blobs.get(reference).await?;
                (
                    body.len(),
                    Arc::new(decode_page(id, &reference.key, &body)?),
                )
            }
        };
        let rows = match page.as_ref() {
            Page::Fences(rows) => rows.len(),
            Page::Tickets(tickets) => tickets
                .iter()
                .map(|t| 1 + t.ticket.objects.len() + t.ticket.generations.len())
                .sum(),
        };
        self.budget.charge_expansion(rows, bytes)?;
        self.pages
            .lock()
            .expect("inventory page cache")
            .entry(reference.clone())
            .or_insert_with(|| (bytes, page.clone()));
        Ok((bytes, page))
    }
}

// Rows arrive in deterministic key order. Keep each ticket whole so its
// progress cursor and exact object list always authenticate together.
fn pack_rows<'a, T: Serialize + 'a>(
    pages: &mut Vec<Bytes>,
    prefix: &[u8],
    rows: impl Iterator<Item = &'a T>,
) -> Result<()> {
    let mut page = prefix.to_vec();
    for row in rows {
        let encoded = serde_json::to_vec(row)?;
        if prefix.len() + encoded.len() + 2 > MAX_BATCH_BYTES {
            return Err(capacity());
        }
        if page.len() > prefix.len() && page.len() + 1 + encoded.len() + 2 > PAGE_BYTES {
            page.extend_from_slice(b"]}");
            pages.push(Bytes::from(std::mem::replace(&mut page, prefix.to_vec())));
            if pages.len() >= MAX_PAGES
                || pages.iter().map(Bytes::len).sum::<usize>() >= EVIDENCE_BYTES
            {
                return Err(capacity());
            }
        }
        if page.len() > prefix.len() {
            page.push(b',');
        }
        page.extend_from_slice(&encoded);
    }
    if page.len() > prefix.len() {
        page.extend_from_slice(b"]}");
        pages.push(Bytes::from(page));
    }
    if pages.len() > MAX_PAGES || pages.iter().map(Bytes::len).sum::<usize>() > EVIDENCE_BYTES {
        return Err(capacity());
    }
    Ok(())
}

impl SlotRoot {
    pub(super) fn encode_reusing_pages(&mut self, refs: Vec<ObjectRef>) -> Result<Bytes> {
        if refs.is_empty() {
            return Ok(Bytes::from(serde_json::to_vec(self)?));
        }
        self.format = if self.recovery.is_some() {
            PAGED_RECOVERY_ROOT
        } else {
            PAGED_ROOT
        };
        self.retirement_pages = refs;
        let fences = std::mem::take(&mut self.retired_objects);
        let tickets = std::mem::take(&mut self.tickets);
        let body = serde_json::to_vec(self);
        self.retired_objects = fences;
        self.tickets = tickets;
        Ok(Bytes::from(body?))
    }
}

impl SlotRuntime {
    pub(super) async fn encode_retirement_root(
        &self,
        root: &mut SlotRoot,
        loaded: &Loaded,
    ) -> Result<Bytes> {
        if root.tickets.is_empty() && root.retired_objects.is_empty() {
            return root.encode_reusing_pages(Vec::new());
        }
        if !self.retirement_pages && loaded.retirement_pages.is_empty() {
            let body = root.encode_reusing_pages(Vec::new())?;
            if body.len() > MAX_BATCH_BYTES {
                // Automatically spill oversized retirement evidence into content-addressed
                // pages so inline runtimes never hit ROOT_WRITE_BYTES during cleanup/recovery.
                return Box::pin(self.write_retirement_pages(root, loaded)).await;
            }
            return Ok(body);
        }
        if !loaded.retirement_pages.is_empty()
            && root.tickets == loaded.state.tickets
            && root.retired_objects == loaded.state.retired_objects
        {
            return root.encode_reusing_pages(loaded.retirement_pages.clone());
        }
        // Do not embed storage and encryption futures in every append or
        // compaction future, including those that reuse unchanged evidence.
        Box::pin(self.write_retirement_pages(root, loaded)).await
    }

    async fn write_retirement_pages(&self, root: &mut SlotRoot, loaded: &Loaded) -> Result<Bytes> {
        if root.retired_objects.iter().any(|(k, v)| *k != v.key)
            || root.tickets.iter().any(|(k, v)| *k != v.ticket.ticket_id)
        {
            return Err(corrupt());
        }
        let mut pages = Vec::new();
        pack_rows(&mut pages, br#"{"fences":["#, root.retired_objects.values())?;
        pack_rows(&mut pages, br#"{"tickets":["#, root.tickets.values())?;
        let mut refs = Vec::with_capacity(pages.len());
        for payload in pages {
            let key = layout::retirement_page_key(&loaded.id, &layout::checksum(&payload))?;
            if let Some(previous) = loaded.retirement_pages.iter().find(|r| r.key == key) {
                refs.push(previous.clone());
                continue;
            }
            let page = Arc::new(decode_page(&loaded.id, &key, &payload)?);
            let bytes = payload.len();
            // Conditional create and authenticated readback permit competing
            // encrypted publishers to converge on the winning ciphertext.
            let reference = self.blobs.create_verified_projection(key, payload).await?;
            self.retirement_cache.insert(reference.clone(), bytes, page);
            refs.push(reference);
        }
        root.encode_reusing_pages(refs)
    }

    pub(super) async fn hydrate_retirement_pages(
        &self,
        id: &IndexId,
        root: &mut SlotRoot,
        cache: bool,
    ) -> Result<Vec<ObjectRef>> {
        if root.retirement_pages.is_empty() {
            return Ok(Vec::new());
        }
        Box::pin(self.read_retirement_pages(id, root, cache)).await
    }

    async fn read_retirement_pages(
        &self,
        id: &IndexId,
        root: &mut SlotRoot,
        cache: bool,
    ) -> Result<Vec<ObjectRef>> {
        if root.retirement_pages.len() > MAX_PAGES {
            return Err(capacity());
        }
        if root.index != *id
            || !root.retired_objects.is_empty()
            || !root.tickets.is_empty()
            || !matches!(
                (root.format, root.recovery.is_some()),
                (PAGED_ROOT, false) | (PAGED_RECOVERY_ROOT, true)
            )
        {
            return Err(corrupt());
        }
        let refs = std::mem::take(&mut root.retirement_pages);
        let mut seen = BTreeSet::new();
        let mut bytes = 0;
        for reference in &refs {
            page_reference(id, reference)?;
            if !seen.insert(&reference.key) {
                return Err(corrupt());
            }
            let (size, page) = if let Some(inventory) = &self.inventory_retirement_pages {
                inventory.read(&self.blobs, id, reference).await?
            } else {
                match cache
                    .then(|| self.retirement_cache.get(reference))
                    .flatten()
                {
                    Some(page) => page,
                    None => {
                        let body = self.blobs.get(reference).await?;
                        let page = Arc::new(decode_page(id, &reference.key, &body)?);
                        if cache {
                            self.retirement_cache.insert(
                                reference.clone(),
                                body.len(),
                                page.clone(),
                            );
                        }
                        (body.len(), page)
                    }
                }
            };
            bytes += size;
            if bytes > EVIDENCE_BYTES {
                return Err(capacity());
            }
            match page.as_ref() {
                Page::Fences(rows) => {
                    for object in rows {
                        if root
                            .retired_objects
                            .insert(object.key.clone(), object.clone())
                            .is_some()
                        {
                            return Err(corrupt());
                        }
                    }
                }
                Page::Tickets(rows) => {
                    for stored in rows {
                        if root
                            .tickets
                            .insert(stored.ticket.ticket_id.clone(), stored.clone())
                            .is_some()
                        {
                            return Err(corrupt());
                        }
                    }
                }
            }
        }
        root.format = if root.recovery.is_some() {
            RECOVERY_ROOT_FORMAT
        } else {
            ROOT_FORMAT
        };
        Ok(refs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RetirementRequest;

    #[tokio::test]
    async fn oversized_evidence_roundtrips_through_small_selected_root_and_reuses_pages() {
        let backend = Arc::new(object_store::memory::InMemory::new());
        let publisher = crate::ObjectMetadata::new(backend.clone(), "retirement_test", None)
            .unwrap()
            .with_retirement_pages(true);
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        publisher.create_index(&id, &schema).await.unwrap();
        let runtime = &publisher.slots;
        let initial = runtime.load(&id).await.unwrap();
        let mut state = initial.state.clone();
        for i in 1..7000 {
            let key = format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/manifest",
                uuid::Uuid::from_u128(i)
            );
            let object = ObjectRef {
                key: key.clone(),
                bytes: 128,
                sha256: "a".repeat(64),
            };
            state.retired_objects.insert(key, object);
        }
        let expected = state.retired_objects.clone();
        let inline = SlotRoot::from_state(&id, state.clone());
        assert!(serde_json::to_vec(&inline).unwrap().len() > MAX_BATCH_BYTES);
        runtime
            .publish(&initial, state, None, ())
            .await
            .unwrap()
            .unwrap();
        // A fresh runtime with the writer switch disabled must fully understand
        // roots already created with it, including their anti-resurrection state.
        let fresh = crate::ObjectMetadata::new(backend, "retirement_test", None).unwrap();
        let loaded = fresh.slots.load(&id).await.unwrap();
        assert_eq!(loaded.state.retired_objects, expected);
        assert!(loaded.retirement_pages.len() > 1);
        assert!(loaded.root_bytes.as_ref().unwrap().len() < 16 * 1024);
        let before = loaded.selected.control.root.clone();
        fresh
            .slots
            .publish(&loaded, loaded.state.clone(), None, ())
            .await
            .unwrap()
            .unwrap();
        let after = fresh.slots.load(&id).await.unwrap();
        assert_eq!(after.selected.control.root, before);
        assert_eq!(after.retirement_pages, loaded.retirement_pages);
        let mut wire: SlotRoot =
            serde_json::from_slice(after.root_bytes.as_ref().unwrap()).unwrap();
        wire.retirement_pages.push(wire.retirement_pages[0].clone());
        assert!(matches!(
            fresh
                .slots
                .hydrate_retirement_pages(&id, &mut wire, false)
                .await,
            Err(CommitError::Corrupt(_))
        ));
    }

    #[test]
    fn large_legacy_ticket_keeps_its_cursor_and_grace_in_one_page() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let objects = (1..=1024)
            .map(|i| ObjectRef {
                key: format!(
                    "v1/tenants/tenant/indexes/index/checkpoints/{}/manifest",
                    uuid::Uuid::from_u128(i)
                ),
                sha256: "a".repeat(64),
                bytes: 128,
            })
            .collect();
        let ticket = crate::StoredTicket {
            fingerprint: "b".repeat(64),
            not_before_ms: 360_001,
            ticket: RetirementTicket {
                index: id.clone(),
                next_object: 43,
                objects,
                kind: RetirementKind::Manifests,
                ticket_id: uuid::Uuid::from_u128(5).to_string(),
                revision: 8,
                wal_floor: 4,
                generations: vec![1],
                completed: false,
            },
        };
        let mut pages = Vec::new();
        pack_rows(&mut pages, br#"{"tickets":["#, std::iter::once(&ticket)).unwrap();
        assert_eq!(pages.len(), 1);
        assert!(pages[0].len() > PAGE_BYTES);
        let key = layout::retirement_page_key(&id, &layout::checksum(&pages[0])).unwrap();
        let Page::Tickets(rows) = decode_page(&id, &key, &pages[0]).unwrap() else {
            panic!("ticket page")
        };
        assert!(rows == [ticket]);
    }

    #[test]
    fn retirement_evidence_allows_above_legacy_64_pages_up_to_512_pages() {
        let fences: Vec<ObjectRef> = (1..=46_000u128)
            .map(|i| ObjectRef {
                key: format!(
                    "v1/tenants/tenant/indexes/index/checkpoints/{}/manifest",
                    uuid::Uuid::from_u128(i)
                ),
                sha256: "a".repeat(64),
                bytes: 128,
            })
            .collect();
        let mut pages = Vec::new();
        pack_rows(&mut pages, br#"{"fences":["#, fences.iter()).unwrap();
        assert!(pages.len() > 64 && pages.len() <= MAX_PAGES);
        assert!(pages.iter().map(Bytes::len).sum::<usize>() <= EVIDENCE_BYTES);

        // 513th single-item page exceeds MAX_PAGES and is rejected with Capacity.
        let mut oversized_pages = vec![Bytes::from_static(b"{}"); MAX_PAGES];
        let one = [fences[0].clone()];
        let err = pack_rows(&mut oversized_pages, br#"{"fences":["#, one.iter()).unwrap_err();
        assert!(matches!(err, CommitError::Capacity(_)));
    }

    #[test]
    fn retirement_page_rejects_wrong_scope_digest_and_oversize() {
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let body = br#"{"fences":[{"key":"v1/tenants/other/indexes/index/checkpoints/01234567-89ab-cdef-0123-456789abcdef/manifest","bytes":128,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}"#;
        let key = layout::retirement_page_key(&id, &layout::checksum(body)).unwrap();
        assert!(validate_retirement_page(&id, &key, body).is_err());
        assert!(validate_retirement_page(&id, &key, b"{}").is_err());
        assert!(matches!(
            validate_retirement_page(&id, &key, &vec![0; MAX_BATCH_BYTES + 1]),
            Err(CommitError::Capacity(_))
        ));
    }

    #[tokio::test]
    async fn inline_runtime_spills_oversized_retirement_evidence_drains_tickets_and_captures_recovery()
     {
        let backend = Arc::new(object_store::memory::InMemory::new());
        // Inline runtime with retirement_pages disabled by default.
        let publisher =
            crate::ObjectMetadata::new(backend.clone(), "inline_spill_test", None).unwrap();
        assert!(!publisher.slots.retirement_pages);

        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        publisher.create_index(&id, &schema).await.unwrap();
        let initial = publisher.slots.load(&id).await.unwrap();

        let mut state = initial.state.clone();
        let mut ticket_objects = Vec::new();
        for i in 1..=7000u128 {
            let key = format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/manifest",
                uuid::Uuid::from_u128(i)
            );
            let object = ObjectRef {
                key: key.clone(),
                bytes: 128,
                sha256: "a".repeat(64),
            };
            if i <= 4 {
                ticket_objects.push(object.clone());
            }
            state.retired_objects.insert(key, object);
        }
        let ticket_id = uuid::Uuid::from_u128(99).to_string();
        state.revision += 1;
        state.tickets.insert(
            ticket_id.clone(),
            crate::StoredTicket {
                fingerprint: "b".repeat(64),
                not_before_ms: 1,
                ticket: RetirementTicket {
                    index: id.clone(),
                    next_object: 0,
                    objects: ticket_objects,
                    kind: RetirementKind::Manifests,
                    ticket_id: ticket_id.clone(),
                    revision: state.revision,
                    wal_floor: 0,
                    generations: Vec::new(),
                    completed: false,
                },
            },
        );
        let inline = SlotRoot::from_state(&id, state.clone());
        assert!(serde_json::to_vec(&inline).unwrap().len() > MAX_BATCH_BYTES);

        // Must automatically spill to retirement_pages rather than failing with ROOT_WRITE_BYTES.
        publisher
            .slots
            .publish(&initial, state, None, ())
            .await
            .unwrap()
            .unwrap();

        let loaded = publisher.slots.load(&id).await.unwrap();
        assert!(loaded.retirement_pages.len() > 1);
        assert!(loaded.root_bytes.as_ref().unwrap().len() < 16 * 1024);
        assert_eq!(loaded.state.retired_objects.len(), 7000);

        // Ticket advances and completes cleanly on the same inline runtime.
        publisher
            .advance_retirement_ticket_to(&id, &ticket_id, 0, 4)
            .await
            .unwrap();
        publisher
            .complete_retirement_ticket(&id, &ticket_id)
            .await
            .unwrap();
        assert!(
            publisher
                .retirement_ticket(&id, &ticket_id)
                .await
                .unwrap()
                .completed
        );

        // Recovery point capture succeeds and preserves paged retirement evidence.
        let point_id = uuid::Uuid::new_v4().to_string();
        let capture = publisher
            .capture_slot_recovery(&id, &point_id)
            .await
            .unwrap();
        assert_eq!(capture.hold.point_id, point_id);
        let after_capture = publisher.slots.load(&id).await.unwrap();
        assert!(after_capture.retirement_pages.len() > 1);
        assert_eq!(after_capture.state.retired_objects.len(), 7000);
        assert!(
            after_capture
                .recovery
                .as_ref()
                .is_some_and(|r| r.active.contains_key(&point_id))
        );
    }

    #[tokio::test]
    async fn chunked_manifest_retirement_persists_pages_and_drains_above_2048_objects() {
        let backend = Arc::new(object_store::memory::InMemory::new());
        let publisher = crate::ObjectMetadata::new(backend.clone(), "chunked_retire_test", None)
            .unwrap()
            .with_retirement_pages(true);
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        let schema = IndexSchema {
            version: FORMAT_VERSION,
            dimension: 2,
            metric: Metric::Euclidean,
        };
        publisher.create_index(&id, &schema).await.unwrap();
        let writer = publisher.claim_writer(&id, "writer").await.unwrap();

        let manifest_ref = |generation: u64| ManifestRef {
            format_version: FORMAT_VERSION,
            generation,
            indexed_through: 0,
            object: ObjectRef {
                key: format!(
                    "v1/tenants/tenant/indexes/index/checkpoints/{}/manifest",
                    uuid::Uuid::from_u128(generation as u128 + 10_000)
                ),
                sha256: "a".repeat(64),
                bytes: 256,
            },
        };
        let gen1 = manifest_ref(1);
        let gen2 = manifest_ref(2);
        let gen3 = manifest_ref(3);
        for manifest in [&gen1, &gen2, &gen3] {
            publisher
                .publish_manifest(PublishManifestRequest {
                    id: &id,
                    writer: &writer,
                    expected_generation: manifest.generation - 1,
                    manifest,
                })
                .await
                .unwrap();
        }

        // <= 256 objects preserves request.ticket_id as a single StoredTicket.
        let mut single_objects = vec![gen1.object.clone()];
        single_objects.extend((1..256usize).map(|n| ObjectRef {
            key: format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/packed-records/0",
                uuid::Uuid::from_u128(n as u128 + 100_000)
            ),
            sha256: "b".repeat(64),
            bytes: 512,
        }));
        let single_tid = uuid::Uuid::from_u128(1).to_string();
        let rev = publisher.lifecycle_view(&id).await.unwrap().revision;
        let single_ticket = publisher
            .retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &single_tid,
                expected_revision: rev,
                generations: &[1],
                objects: &single_objects,
            })
            .await
            .unwrap();
        assert_eq!(single_ticket.ticket_id, single_tid);
        assert_eq!(single_ticket.objects.len(), 256);
        assert_eq!(
            publisher
                .lifecycle_view(&id)
                .await
                .unwrap()
                .pending_tickets
                .len(),
            1
        );
        publisher
            .advance_retirement_ticket_to(&id, &single_tid, 0, single_ticket.objects.len())
            .await
            .unwrap();
        publisher
            .complete_retirement_ticket(&id, &single_tid)
            .await
            .unwrap();

        // > 2,048 objects (5,000 objects) chunks into 3 StoredTickets <= 2,048 each.
        let mut chunked_objects = vec![gen2.object.clone()];
        chunked_objects.extend((1..5_000usize).map(|n| ObjectRef {
            key: format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/packed-records/0",
                uuid::Uuid::from_u128(n as u128 + 200_000)
            ),
            sha256: "c".repeat(64),
            bytes: 512,
        }));
        let chunk_tid = uuid::Uuid::from_u128(2).to_string();
        let rev = publisher.lifecycle_view(&id).await.unwrap().revision;
        let first_chunk = publisher
            .retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &chunk_tid,
                expected_revision: rev,
                generations: &[2],
                objects: &chunked_objects,
            })
            .await
            .unwrap();
        assert_eq!(first_chunk.ticket_id, chunk_tid);
        assert_eq!(first_chunk.objects.len(), crate::MAX_RETIREMENT_OBJECTS);

        // Retrying the identical chunked request replays idempotently.
        assert_eq!(
            publisher
                .retire_manifests(RetirementRequest {
                    id: &id,
                    ticket_id: &chunk_tid,
                    expected_revision: rev,
                    generations: &[2],
                    objects: &chunked_objects,
                })
                .await
                .unwrap(),
            first_chunk
        );

        let view = publisher.lifecycle_view(&id).await.unwrap();
        assert_eq!(view.pending_tickets.len(), 3);
        let lengths: Vec<usize> = view
            .pending_tickets
            .iter()
            .map(|t| t.objects.len())
            .collect();
        assert_eq!(
            lengths,
            vec![
                crate::MAX_RETIREMENT_OBJECTS,
                crate::MAX_RETIREMENT_OBJECTS,
                5_000 - 2 * crate::MAX_RETIREMENT_OBJECTS
            ]
        );
        for ticket in &view.pending_tickets {
            assert!(ticket.objects.len() <= crate::MAX_RETIREMENT_OBJECTS);
            publisher
                .advance_retirement_ticket_to(&id, &ticket.ticket_id, 0, ticket.objects.len())
                .await
                .unwrap();
            publisher
                .complete_retirement_ticket(&id, &ticket.ticket_id)
                .await
                .unwrap();
        }
        assert!(
            publisher
                .lifecycle_view(&id)
                .await
                .unwrap()
                .pending_tickets
                .is_empty()
        );

        // Verify exact MAX_TREE_RETIREMENT_OBJECTS (131,072 -> 64 chunks) and +1 rejection on state.
        let mut state = crate::IndexState::new(schema, false);
        state.manifest = Some(gen3.clone());
        state.manifests.insert(gen1.generation, gen1.clone());
        state.manifests.insert(gen3.generation, gen3);
        let mut exact_max = vec![gen1.object.clone()];
        exact_max.extend((1..crate::MAX_TREE_RETIREMENT_OBJECTS).map(|n| ObjectRef {
            key: format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/packed-records/0",
                uuid::Uuid::from_u128(n as u128 + 300_000)
            ),
            sha256: "d".repeat(64),
            bytes: 512,
        }));
        let mut too_many = exact_max.clone();
        too_many.push(ObjectRef {
            key: format!(
                "v1/tenants/tenant/indexes/index/checkpoints/{}/packed-records/0",
                uuid::Uuid::from_u128(999_999)
            ),
            sha256: "e".repeat(64),
            bytes: 512,
        });
        let over_tid = uuid::Uuid::from_u128(3).to_string();
        assert!(matches!(
            state.retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &over_tid,
                expected_revision: state.revision,
                generations: &[gen1.generation],
                objects: &too_many,
            }),
            Err(CommitError::Capacity(_))
        ));
        let max_tid = uuid::Uuid::from_u128(4).to_string();
        state
            .retire_manifests(RetirementRequest {
                id: &id,
                ticket_id: &max_tid,
                expected_revision: state.revision,
                generations: &[gen1.generation],
                objects: &exact_max,
            })
            .unwrap();
        assert_eq!(state.tickets.len(), 64);
        assert!(
            state
                .tickets
                .values()
                .all(|t| t.ticket.objects.len() <= crate::MAX_RETIREMENT_OBJECTS)
        );
    }
}
