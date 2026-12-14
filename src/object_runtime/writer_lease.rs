//! Automated conditional writer-lease acquisition, renewal, and expiry failover.
use crate::{
    Error, Result,
    api::writer_routes::{PlacementAssignment, PlacementSource, PlacementUpdate, WriterRoutes},
    metadata::{Metadata, object::ObjectMetadata},
    model::IndexId,
    query,
};
use s3v_commit::WriterLease;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::watch;

const MIN_LEASE_TTL_MS: u64 = 1_000;

#[derive(Clone)]
struct HeldLease {
    lease: WriterLease,
    slot_claimed: bool,
    claimed_fence_epoch: Option<u64>,
    claimed_lease_epoch: Option<u64>,
}

/// Maintains active object-backed [`WriterLease`] ownership across configured indexes.
pub struct WriterLeaseSupervisor {
    metadata: Arc<ObjectMetadata>,
    owner: String,
    endpoint: String,
    ttl: Duration,
    indexes: Vec<IndexId>,
    observe_only: bool,
    routes: Option<Arc<WriterRoutes>>,
    cell_placement: Option<Arc<crate::cell_placement::CellPlacementFence>>,
    leases: Mutex<BTreeMap<IndexId, HeldLease>>,
    updates_tx: watch::Sender<Option<PlacementUpdate>>,
    updates_rx: tokio::sync::Mutex<watch::Receiver<Option<PlacementUpdate>>>,
}

fn validate_ttl_and_indexes(ttl: Duration, indexes: &[IndexId]) -> Result<()> {
    if u64::try_from(ttl.as_millis())
        .ok()
        .is_none_or(|ms| ms < MIN_LEASE_TTL_MS)
    {
        return Err(Error::Invalid(
            "writer lease TTL must be at least 1000 ms".into(),
        ));
    }
    for id in indexes {
        query::validate_id(id)?;
    }
    Ok(())
}

impl WriterLeaseSupervisor {
    pub fn new(
        metadata: Arc<ObjectMetadata>,
        owner: String,
        endpoint: String,
        ttl: Duration,
        indexes: Vec<IndexId>,
    ) -> Result<Self> {
        crate::cell_placement::validate_base_writer_owner(&owner)?;
        if endpoint.is_empty()
            || endpoint.len() > 256
            || !endpoint.bytes().all(|b| (33..=126).contains(&b))
        {
            return Err(Error::Invalid("invalid writer lease endpoint".into()));
        }
        validate_ttl_and_indexes(ttl, &indexes)?;
        let (updates_tx, updates_rx) = watch::channel(None);
        Ok(Self {
            metadata,
            owner,
            endpoint,
            ttl,
            indexes,
            observe_only: false,
            routes: None,
            cell_placement: None,
            leases: Mutex::new(BTreeMap::new()),
            updates_tx,
            updates_rx: tokio::sync::Mutex::new(updates_rx),
        })
    }

    pub fn new_observer(
        metadata: Arc<ObjectMetadata>,
        ttl: Duration,
        indexes: Vec<IndexId>,
    ) -> Result<Self> {
        validate_ttl_and_indexes(ttl, &indexes)?;
        let (updates_tx, updates_rx) = watch::channel(None);
        Ok(Self {
            metadata,
            owner: String::new(),
            endpoint: String::new(),
            ttl,
            indexes,
            observe_only: true,
            routes: None,
            cell_placement: None,
            leases: Mutex::new(BTreeMap::new()),
            updates_tx,
            updates_rx: tokio::sync::Mutex::new(updates_rx),
        })
    }

    pub fn with_routes(mut self, routes: Arc<WriterRoutes>) -> Self {
        self.routes = Some(routes);
        self
    }

    pub fn with_cell_placement_fence(
        mut self,
        fence: Arc<crate::cell_placement::CellPlacementFence>,
    ) -> Self {
        self.cell_placement = Some(fence);
        self
    }

    async fn claim_slot_for_lease(
        &self,
        id: &IndexId,
        lease: &WriterLease,
        required_fence_epoch: Option<u64>,
    ) -> Result<()> {
        match required_fence_epoch {
            Some(fence_epoch) => {
                self.metadata
                    .claim_writer_for_lease_fence(id, fence_epoch, &lease.owner, lease.epoch)
                    .await?;
            }
            None => {
                self.metadata.claim_writer(id, &self.owner).await?;
            }
        }
        Ok(())
    }

    pub fn renew_interval(&self) -> Duration {
        (self.ttl / 3).max(Duration::from_millis(1))
    }

    pub fn active_leases(&self) -> BTreeMap<IndexId, WriterLease> {
        self.leases
            .lock()
            .expect("writer lease map")
            .iter()
            .map(|(id, held)| (id.clone(), held.lease.clone()))
            .collect()
    }

    async fn resolve_active_assignments(
        &self,
        owned_ready: &BTreeMap<IndexId, WriterLease>,
        unready: &BTreeSet<IndexId>,
    ) -> Result<Vec<PlacementAssignment>> {
        let mut assignments = Vec::new();
        for id in &self.indexes {
            if unready.contains(id) {
                continue;
            }
            if let Some(lease) = owned_ready.get(id) {
                assignments.push(PlacementAssignment::from_lease(id.clone(), lease));
                continue;
            }
            match self.metadata.read_active_writer_lease(id).await {
                Ok(Some(lease)) => {
                    if !self.observe_only && lease.owner == self.owner {
                        continue;
                    }
                    assignments.push(PlacementAssignment::from_lease(id.clone(), &lease));
                }
                Ok(None) => {}
                Err(err) => return Err(err),
            }
        }
        Ok(assignments)
    }

    async fn publish_assignments(&self, assignments: Vec<PlacementAssignment>) {
        if let Some(routes) = &self.routes {
            let _ = routes
                .apply_placement_update(PlacementUpdate::Assignments(assignments.clone()))
                .await;
        }
        let _ = self
            .updates_tx
            .send_replace(Some(PlacementUpdate::Assignments(assignments)));
    }

    async fn sync_and_publish(
        &self,
        owned_ready: &BTreeMap<IndexId, WriterLease>,
        unready: &BTreeSet<IndexId>,
    ) {
        let Ok(assignments) = self.resolve_active_assignments(owned_ready, unready).await else {
            return;
        };
        self.publish_assignments(assignments).await;
    }

    /// Execute one acquire/renew/takeover pass over every configured index.
    pub async fn step(&self) -> BTreeMap<IndexId, Result<WriterLease>> {
        if self.observe_only {
            let mut outcomes = BTreeMap::new();
            let mut assignments = Vec::new();
            let mut read_error = false;
            for id in &self.indexes {
                match self.metadata.read_active_writer_lease(id).await {
                    Ok(Some(lease)) => {
                        assignments.push(PlacementAssignment::from_lease(id.clone(), &lease));
                        outcomes.insert(id.clone(), Ok(lease));
                    }
                    Ok(None) => {
                        outcomes.insert(id.clone(), Err(Error::NotFound));
                    }
                    Err(err) => {
                        read_error = true;
                        outcomes.insert(id.clone(), Err(err));
                    }
                }
            }
            if !read_error {
                self.publish_assignments(assignments).await;
            }
            return outcomes;
        }
        let mut outcomes = BTreeMap::new();
        let mut owned_ready = BTreeMap::new();
        let mut unready = BTreeSet::new();
        for id in &self.indexes {
            let required_fence_epoch = if let Some(fence) = &self.cell_placement {
                match fence.resolve_write_fence(&id.tenant) {
                    Ok(epoch) => epoch,
                    Err(err) => {
                        let held_lease = self
                            .leases
                            .lock()
                            .expect("writer lease map")
                            .remove(id)
                            .map(|h| h.lease);
                        if let Some(lease) = held_lease {
                            let _ = self
                                .metadata
                                .release_writer_lease(id, &lease.owner, lease.epoch)
                                .await;
                        }
                        unready.insert(id.clone());
                        outcomes.insert(id.clone(), Err(err));
                        continue;
                    }
                }
            } else {
                None
            };
            let held = self
                .leases
                .lock()
                .expect("writer lease map")
                .get(id)
                .cloned();
            let outcome = match held {
                Some(current) => {
                    let renewed = self
                        .metadata
                        .renew_writer_lease(
                            id,
                            &self.owner,
                            current.lease.epoch,
                            &self.endpoint,
                            self.ttl,
                        )
                        .await;
                    match renewed {
                        Ok(lease) => {
                            let claim_res = if current.slot_claimed
                                && current.claimed_fence_epoch == required_fence_epoch
                                && current.claimed_lease_epoch == Some(lease.epoch)
                            {
                                Ok(())
                            } else {
                                self.claim_slot_for_lease(id, &lease, required_fence_epoch)
                                    .await
                            };
                            match claim_res {
                                Ok(()) => {
                                    self.leases.lock().expect("writer lease map").insert(
                                        id.clone(),
                                        HeldLease {
                                            lease: lease.clone(),
                                            slot_claimed: true,
                                            claimed_fence_epoch: required_fence_epoch,
                                            claimed_lease_epoch: Some(lease.epoch),
                                        },
                                    );
                                    owned_ready.insert(id.clone(), lease.clone());
                                    Ok(lease)
                                }
                                Err(Error::Fenced) => {
                                    let _ = self
                                        .metadata
                                        .release_writer_lease(id, &lease.owner, lease.epoch)
                                        .await;
                                    self.leases.lock().expect("writer lease map").remove(id);
                                    unready.insert(id.clone());
                                    Err(Error::Fenced)
                                }
                                Err(_) => {
                                    self.leases.lock().expect("writer lease map").insert(
                                        id.clone(),
                                        HeldLease {
                                            lease: lease.clone(),
                                            slot_claimed: false,
                                            claimed_fence_epoch: None,
                                            claimed_lease_epoch: None,
                                        },
                                    );
                                    unready.insert(id.clone());
                                    Ok(lease)
                                }
                            }
                        }
                        Err(err @ (Error::GenerationConflict | Error::NotFound)) => {
                            self.leases.lock().expect("writer lease map").remove(id);
                            Err(err)
                        }
                        Err(err) => {
                            if !current.slot_claimed {
                                unready.insert(id.clone());
                            }
                            Err(err)
                        }
                    }
                }
                None => {
                    let result = match self.metadata.read_writer_lease(id).await {
                        Ok(None) => {
                            self.metadata
                                .acquire_writer_lease(id, &self.owner, &self.endpoint, self.ttl)
                                .await
                        }
                        Ok(Some(_)) => {
                            self.metadata
                                .takeover_expired_writer_lease(
                                    id,
                                    &self.owner,
                                    &self.endpoint,
                                    self.ttl,
                                )
                                .await
                        }
                        Err(err) => Err(err),
                    };
                    match result {
                        Ok(lease) => {
                            match self
                                .claim_slot_for_lease(id, &lease, required_fence_epoch)
                                .await
                            {
                                Ok(()) => {
                                    self.leases.lock().expect("writer lease map").insert(
                                        id.clone(),
                                        HeldLease {
                                            lease: lease.clone(),
                                            slot_claimed: true,
                                            claimed_fence_epoch: required_fence_epoch,
                                            claimed_lease_epoch: Some(lease.epoch),
                                        },
                                    );
                                    owned_ready.insert(id.clone(), lease.clone());
                                    Ok(lease)
                                }
                                Err(Error::Fenced) => {
                                    let _ = self
                                        .metadata
                                        .release_writer_lease(id, &lease.owner, lease.epoch)
                                        .await;
                                    unready.insert(id.clone());
                                    Err(Error::Fenced)
                                }
                                Err(_) => {
                                    self.leases.lock().expect("writer lease map").insert(
                                        id.clone(),
                                        HeldLease {
                                            lease: lease.clone(),
                                            slot_claimed: false,
                                            claimed_fence_epoch: None,
                                            claimed_lease_epoch: None,
                                        },
                                    );
                                    unready.insert(id.clone());
                                    Ok(lease)
                                }
                            }
                        }
                        Err(err) => Err(err),
                    }
                }
            };
            outcomes.insert(id.clone(), outcome);
        }
        self.sync_and_publish(&owned_ready, &unready).await;
        outcomes
    }

    /// Renew leases every `ttl / 3` until signaled, then release all held leases.
    pub async fn run(&self, mut stop: watch::Receiver<bool>) {
        let _ = self.step().await;
        let mut interval = tokio::time::interval(self.renew_interval());
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        interval.tick().await;
        loop {
            tokio::select! {
                biased;
                changed = stop.changed() => {
                    if changed.is_err() || *stop.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    if *stop.borrow() {
                        break;
                    }
                    let _ = self.step().await;
                }
            }
        }
        self.release_all().await;
    }

    pub async fn release_all(&self) {
        let held: Vec<(IndexId, WriterLease)> = {
            let mut guard = self.leases.lock().expect("writer lease map");
            std::mem::take(&mut *guard)
                .into_iter()
                .map(|(id, entry)| (id, entry.lease))
                .collect()
        };
        if !self.observe_only {
            for (id, lease) in held {
                let _ = self
                    .metadata
                    .release_writer_lease(&id, &lease.owner, lease.epoch)
                    .await;
            }
        }
        self.sync_and_publish(&BTreeMap::new(), &BTreeSet::new())
            .await;
    }
}

#[async_trait::async_trait]
impl PlacementSource for WriterLeaseSupervisor {
    async fn snapshot(&self) -> Result<PlacementUpdate> {
        let (owned_ready, unready) = if self.observe_only {
            (BTreeMap::new(), BTreeSet::new())
        } else {
            let guard = self.leases.lock().expect("writer lease map");
            let mut owned_ready = BTreeMap::new();
            let mut unready = BTreeSet::new();
            for (id, held) in guard.iter() {
                if held.slot_claimed {
                    owned_ready.insert(id.clone(), held.lease.clone());
                } else {
                    unready.insert(id.clone());
                }
            }
            (owned_ready, unready)
        };
        let assignments = self
            .resolve_active_assignments(&owned_ready, &unready)
            .await?;
        Ok(PlacementUpdate::Assignments(assignments))
    }

    async fn next_update(&self) -> Result<Option<PlacementUpdate>> {
        let mut rx = self.updates_rx.lock().await;
        if rx.changed().await.is_err() {
            return Ok(None);
        }
        Ok(rx.borrow_and_update().clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{IndexSchema, Metric},
        object_coordinator::TestStore,
    };
    use std::sync::atomic::{AtomicU64, Ordering};

    struct LeaseClock(AtomicU64);

    impl LeaseClock {
        fn new(now_ms: u64) -> Self {
            Self(AtomicU64::new(now_ms))
        }

        fn advance(&self, delta: Duration) {
            self.0
                .fetch_add(u64::try_from(delta.as_millis()).unwrap(), Ordering::SeqCst);
        }
    }

    impl s3v_commit::Clock for LeaseClock {
        fn now_ms(&self) -> s3v_commit::Result<u64> {
            Ok(self.0.load(Ordering::SeqCst))
        }
    }

    #[tokio::test(start_paused = true)]
    async fn supervisor_acquires_renews_periodically_and_releases_on_stop() {
        let store = Arc::new(TestStore::new());
        let clock = Arc::new(LeaseClock::new(10_000));
        let metadata = Arc::new(
            ObjectMetadata::new(store, "lease-loop", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        metadata
            .create_index(
                &id,
                &IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();

        let ttl = Duration::from_secs(9);
        let supervisor = Arc::new(
            WriterLeaseSupervisor::new(
                metadata.clone(),
                "writer-a".into(),
                "https://writer-a.internal:8443".into(),
                ttl,
                vec![id.clone()],
            )
            .unwrap(),
        );
        assert_eq!(supervisor.renew_interval(), Duration::from_secs(3));
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = {
            let supervisor = supervisor.clone();
            tokio::spawn(async move { supervisor.run(stop_rx).await })
        };
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        let initial = supervisor.active_leases()[&id].clone();
        assert_eq!(initial.owner, "writer-a");
        assert_eq!(initial.epoch, 1);
        assert_eq!(initial.expires_at_ms, 19_000);

        for expected_expiry in [22_000, 25_000] {
            clock.advance(Duration::from_secs(3));
            tokio::time::advance(Duration::from_secs(3)).await;
            for _ in 0..5 {
                tokio::task::yield_now().await;
            }
            let renewed = supervisor.active_leases()[&id].clone();
            assert_eq!(renewed.epoch, 1);
            assert_eq!(renewed.expires_at_ms, expected_expiry);
        }

        stop_tx.send(true).unwrap();
        task.await.unwrap();
        assert!(supervisor.active_leases().is_empty());
        let after_stop = metadata.read_writer_lease(&id).await.unwrap().unwrap();
        assert_eq!(after_stop.expires_at_ms, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn standby_supervisor_blocked_before_expiry_and_takes_over_after_ttl() {
        let store = Arc::new(TestStore::new());
        let clock = Arc::new(LeaseClock::new(10_000));
        let metadata = Arc::new(
            ObjectMetadata::new(store, "lease-failover", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let id = IndexId {
            tenant: "tenant".into(),
            index: "index".into(),
        };
        metadata
            .create_index(
                &id,
                &IndexSchema {
                    version: 1,
                    dimension: 2,
                    metric: Metric::Euclidean,
                },
            )
            .await
            .unwrap();

        let ttl = Duration::from_secs(9);
        let primary = WriterLeaseSupervisor::new(
            metadata.clone(),
            "writer-a".into(),
            "https://writer-a.internal:8443".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap();
        let standby = Arc::new(
            WriterLeaseSupervisor::new(
                metadata.clone(),
                "writer-b".into(),
                "https://writer-b.internal:8443".into(),
                ttl,
                vec![id.clone()],
            )
            .unwrap(),
        );

        assert!(primary.step().await[&id].is_ok());
        assert_eq!(primary.active_leases()[&id].expires_at_ms, 19_000);

        // Before expires_at_ms, standby failover fails closed.
        clock.0.store(18_999, Ordering::SeqCst);
        assert!(matches!(
            standby.step().await[&id],
            Err(Error::GenerationConflict)
        ));
        assert!(standby.active_leases().is_empty());
        assert_eq!(
            metadata
                .read_writer_lease(&id)
                .await
                .unwrap()
                .unwrap()
                .owner,
            "writer-a"
        );

        // Once clock crosses expires_at_ms, standby acquires with incremented epoch,
        // and stale primary renewal fails closed.
        clock.0.store(19_000, Ordering::SeqCst);
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = {
            let standby = standby.clone();
            tokio::spawn(async move { standby.run(stop_rx).await })
        };
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        let taken = standby.active_leases()[&id].clone();
        assert_eq!(taken.owner, "writer-b");
        assert_eq!(taken.epoch, 2);
        assert_eq!(taken.expires_at_ms, 28_000);

        assert!(matches!(
            primary.step().await[&id],
            Err(Error::GenerationConflict)
        ));
        assert!(primary.active_leases().is_empty());

        stop_tx.send(true).unwrap();
        task.await.unwrap();
    }

    fn sign_body(
        access_key: &str,
        secret_key: &str,
        path: &str,
        body: &str,
    ) -> (String, String, String) {
        use hmac::{Hmac, KeyInit, Mac};
        use sha2::{Digest, Sha256};

        fn mac(key: &[u8], data: &str) -> Vec<u8> {
            let mut m = Hmac::<Sha256>::new_from_slice(key).unwrap();
            m.update(data.as_bytes());
            m.finalize().into_bytes().to_vec()
        }
        fn hex(bytes: &[u8]) -> String {
            bytes.iter().map(|b| format!("{b:02x}")).collect()
        }

        let now = time::OffsetDateTime::now_utc();
        let date = format!("{:04}{:02}{:02}", now.year(), now.month() as u8, now.day());
        let stamp = format!(
            "{date}T{:02}{:02}{:02}Z",
            now.hour(),
            now.minute(),
            now.second()
        );
        let payload_hash = hex(&Sha256::digest(body.as_bytes()));
        let canonical = format!(
            "POST\n{path}\n\ncontent-type:application/json\nhost:localhost\nx-amz-date:{stamp}\n\ncontent-type;host;x-amz-date\n{payload_hash}"
        );
        let scope = format!("{date}/us-west-2/s3vectors/aws4_request");
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{}",
            hex(&Sha256::digest(canonical.as_bytes()))
        );
        let k_date = mac(format!("AWS4{secret_key}").as_bytes(), &date);
        let k_region = mac(&k_date, "us-west-2");
        let k_service = mac(&k_region, "s3vectors");
        let k_signing = mac(&k_service, "aws4_request");
        let signature = hex(&mac(&k_signing, &string_to_sign));
        let auth = format!(
            "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders=content-type;host;x-amz-date, Signature={signature}"
        );
        (stamp, auth, body.to_string())
    }

    async fn post_signed(
        client: &reqwest::Client,
        addr: std::net::SocketAddr,
        path: &str,
        body: serde_json::Value,
    ) -> (u16, serde_json::Value) {
        let (stamp, auth, raw) = sign_body(
            "SYNTHETICLEASE1",
            "synthetic-lease-secret-0001",
            path,
            &body.to_string(),
        );
        let resp = client
            .post(format!("http://{addr}{path}"))
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("x-amz-date", stamp)
            .header("authorization", auth)
            .body(raw)
            .send()
            .await
            .unwrap();
        let status = resp.status().as_u16();
        let bytes = resp.bytes().await.unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).unwrap_or_else(|_| serde_json::json!({}));
        (status, json)
    }

    struct LeaseRoutePod {
        metadata: Arc<ObjectMetadata>,
        catalog: Arc<crate::catalog::ObjectCatalog>,
        server: Option<crate::http::ApiServer>,
        addr: std::net::SocketAddr,
        routes: Arc<WriterRoutes>,
    }

    async fn spawn_pod(
        store: Arc<dyn object_store::ObjectStore>,
        namespace: &str,
        clock: Arc<LeaseClock>,
        verifier: Arc<crate::auth::SigV4Verifier>,
        owner: &str,
    ) -> LeaseRoutePod {
        let metadata = Arc::new(
            ObjectMetadata::new(store.clone(), namespace, None)
                .unwrap()
                .with_clock(clock),
        );
        let catalog = Arc::new(
            crate::catalog::ObjectCatalog::new(store.clone(), namespace, None, metadata.clone())
                .unwrap(),
        );
        let routes = Arc::new(WriterRoutes::empty_with_mtls(4, None).unwrap());
        let engine = Arc::new(crate::engine::Engine::new(
            metadata.clone(),
            Arc::new(crate::storage::ObjectStoreBlob::new(store)),
        ));
        let api = Arc::new(
            crate::api::Api::new(
                engine,
                catalog.clone(),
                crate::api::ApiConfig {
                    region: "us-west-2".into(),
                    account_id: "000000000000".into(),
                    writer_owner: owner.into(),
                },
            )
            .unwrap()
            .with_writer_routes(routes.clone()),
        );
        let server =
            crate::http::ApiServer::bind("127.0.0.1:0".parse().unwrap(), true, api, verifier)
                .await
                .unwrap();
        let addr = server.local_addr();
        LeaseRoutePod {
            metadata,
            catalog,
            server: Some(server),
            addr,
            routes,
        }
    }

    fn setup_route_harness() -> (
        Arc<LeaseClock>,
        Arc<crate::auth::SigV4Verifier>,
        Arc<dyn object_store::ObjectStore>,
    ) {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let clock = Arc::new(LeaseClock::new(10_000));
        let verifier = Arc::new(
            crate::auth::SigV4Verifier::from_json(
                "us-west-2".into(),
                serde_json::json!({
                    "format_version": 1,
                    "credentials": [{
                        "access_key": "SYNTHETICLEASE1",
                        "secret_key": "synthetic-lease-secret-0001",
                        "tenant": "tenant-a"
                    }]
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap(),
        );
        (clock, verifier, store)
    }

    async fn create_test_index(
        client: &reqwest::Client,
        addr: std::net::SocketAddr,
        catalog: &crate::catalog::ObjectCatalog,
    ) -> IndexId {
        use crate::catalog::Catalog;

        assert_eq!(
            post_signed(
                client,
                addr,
                "/CreateVectorBucket",
                serde_json::json!({ "vectorBucketName": "bucket-a" }),
            )
            .await
            .0,
            200
        );
        assert_eq!(
            post_signed(
                client,
                addr,
                "/CreateIndex",
                serde_json::json!({
                    "vectorBucketName": "bucket-a",
                    "indexName": "index-a",
                    "dataType": "float32",
                    "dimension": 2,
                    "distanceMetric": "euclidean"
                }),
            )
            .await
            .0,
            200
        );
        catalog
            .get_index("tenant-a", "bucket-a", "index-a")
            .await
            .unwrap()
            .id
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn supervisor_updates_routes_across_acquisition_takeover_and_release() {
        let namespace = "lease-routes-handoff";
        let (clock, verifier, store) = setup_route_harness();
        let mut pod_a = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-a",
        )
        .await;
        let mut pod_b = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-b",
        )
        .await;

        let client = reqwest::Client::new();
        let id = create_test_index(&client, pod_a.addr, &pod_a.catalog).await;
        let put_vec = |key: &str, v0: f32| {
            serde_json::json!({
                "vectorBucketName": "bucket-a",
                "indexName": "index-a",
                "vectors": [{ "key": key, "data": { "float32": [v0, 1.0] } }]
            })
        };

        // Before lease acquisition, routes are empty and writes fail closed with 503.
        assert_eq!(
            post_signed(&client, pod_b.addr, "/PutVectors", put_vec("v0", 0.0))
                .await
                .0,
            503
        );

        let ttl = Duration::from_secs(9);
        let sup_a = WriterLeaseSupervisor::new(
            pod_a.metadata.clone(),
            "writer-a".into(),
            format!("http://{}", pod_a.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_routes(pod_a.routes.clone());
        let sup_b = WriterLeaseSupervisor::new(
            pod_b.metadata.clone(),
            "writer-b".into(),
            format!("http://{}", pod_b.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_routes(pod_b.routes.clone());

        assert!(sup_a.step().await[&id].is_ok());
        assert!(matches!(
            sup_b.step().await[&id],
            Err(Error::GenerationConflict)
        ));
        assert!(sup_b.active_leases().is_empty());

        // Pod B forwards to Pod A (owner = writer-a, epoch = 1) via synced WriterRoutes.
        assert_eq!(
            post_signed(&client, pod_b.addr, "/PutVectors", put_vec("v1", 1.0))
                .await
                .0,
            200
        );

        // Pod A dies without releasing; once TTL expires, Pod B takes over epoch 2 and updates its route.
        if let Some(server) = pod_a.server.take() {
            server.shutdown().await.unwrap();
        }
        clock.advance(ttl);
        let taken = sup_b.step().await.remove(&id).unwrap().unwrap();
        assert_eq!(taken.owner, "writer-b");
        assert_eq!(taken.epoch, 2);

        assert_eq!(
            post_signed(&client, pod_b.addr, "/PutVectors", put_vec("v2", 2.0))
                .await
                .0,
            200
        );

        // Releasing leases clears the released route on Pod B so writes return 503 again.
        sup_b.release_all().await;
        assert!(sup_b.active_leases().is_empty());
        assert_eq!(
            post_signed(&client, pod_b.addr, "/PutVectors", put_vec("v3", 3.0))
                .await
                .0,
            503
        );

        if let Some(server) = pod_b.server.take() {
            server.shutdown().await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn observer_tracks_failover_without_claiming_lease() {
        let namespace = "lease-routes-observer";
        let (clock, verifier, store) = setup_route_harness();
        let mut pod_a = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-a",
        )
        .await;
        let mut pod_b = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-b",
        )
        .await;
        let mut ingress = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "ingress-obs",
        )
        .await;

        let client = reqwest::Client::new();
        let id = create_test_index(&client, pod_a.addr, &pod_a.catalog).await;
        let ttl = Duration::from_secs(9);
        let sup_a = WriterLeaseSupervisor::new(
            pod_a.metadata.clone(),
            "writer-a".into(),
            format!("http://{}", pod_a.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_routes(pod_a.routes.clone());
        let sup_b = WriterLeaseSupervisor::new(
            pod_b.metadata.clone(),
            "writer-b".into(),
            format!("http://{}", pod_b.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_routes(pod_b.routes.clone());
        let observer =
            WriterLeaseSupervisor::new_observer(ingress.metadata.clone(), ttl, vec![id.clone()])
                .unwrap()
                .with_routes(ingress.routes.clone());

        // Observer starts with no active leases and never acquires one even when unowned.
        assert!(matches!(observer.step().await[&id], Err(Error::NotFound)));
        assert!(observer.active_leases().is_empty());
        assert!(
            ingress
                .metadata
                .read_active_writer_lease(&id)
                .await
                .unwrap()
                .is_none()
        );

        let put_vec = |key: &str, v0: f32| {
            serde_json::json!({
                "vectorBucketName": "bucket-a",
                "indexName": "index-a",
                "vectors": [{ "key": key, "data": { "float32": [v0, 1.0] } }]
            })
        };
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("before", 0.0))
                .await
                .0,
            503
        );

        // Pod A acquires epoch 1 -> observer tracks Pod A without claiming any lease.
        assert!(sup_a.step().await[&id].is_ok());
        assert_eq!(
            observer.step().await[&id].as_ref().unwrap().owner,
            "writer-a"
        );
        assert!(observer.active_leases().is_empty());
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("obs-a", 1.0))
                .await
                .0,
            200
        );

        // Fail over to Pod B -> observer tracks Pod B without claiming any lease.
        if let Some(server) = pod_a.server.take() {
            server.shutdown().await.unwrap();
        }
        clock.advance(ttl);
        assert_eq!(sup_b.step().await[&id].as_ref().unwrap().epoch, 2);
        let observed = observer.step().await.remove(&id).unwrap().unwrap();
        assert_eq!(observed.owner, "writer-b");
        assert_eq!(observed.epoch, 2);
        assert!(observer.active_leases().is_empty());
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("obs-b", 2.0))
                .await
                .0,
            200
        );

        sup_b.release_all().await;
        assert!(matches!(observer.step().await[&id], Err(Error::NotFound)));
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("after", 3.0))
                .await
                .0,
            503
        );

        if let Some(server) = ingress.server.take() {
            server.shutdown().await.unwrap();
        }
        if let Some(server) = pod_b.server.take() {
            server.shutdown().await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn supervisor_as_placement_source_drives_routes_through_acquire_failover_and_release() {
        let namespace = "lease-placement-source";
        let (clock, verifier, store) = setup_route_harness();
        let mut pod_a = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-a",
        )
        .await;
        let mut pod_b = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "writer-b",
        )
        .await;
        let mut ingress = spawn_pod(
            store.clone(),
            namespace,
            clock.clone(),
            verifier.clone(),
            "ingress-obs",
        )
        .await;

        let client = reqwest::Client::new();
        let id = create_test_index(&client, pod_a.addr, &pod_a.catalog).await;
        let ttl = Duration::from_secs(9);
        // Construct supervisors without `.with_routes(...)` and drive routes via PlacementSource.
        let sup_a = WriterLeaseSupervisor::new(
            pod_a.metadata.clone(),
            "writer-a".into(),
            format!("http://{}", pod_a.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap();
        let sup_b = WriterLeaseSupervisor::new(
            pod_b.metadata.clone(),
            "writer-b".into(),
            format!("http://{}", pod_b.addr),
            ttl,
            vec![id.clone()],
        )
        .unwrap();
        let observer =
            WriterLeaseSupervisor::new_observer(ingress.metadata.clone(), ttl, vec![id.clone()])
                .unwrap();

        assert_eq!(ingress.routes.sync_from(&observer).await.unwrap(), 0);
        assert!(sup_a.step().await[&id].is_ok());
        assert_eq!(pod_a.routes.step_from(&sup_a).await.unwrap(), Some(1));
        assert!(observer.step().await[&id].is_ok());
        assert_eq!(ingress.routes.step_from(&observer).await.unwrap(), Some(1));

        let put_vec = |key: &str, v0: f32| {
            serde_json::json!({
                "vectorBucketName": "bucket-a",
                "indexName": "index-a",
                "vectors": [{ "key": key, "data": { "float32": [v0, 1.0] } }]
            })
        };
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("ps-a", 1.0))
                .await
                .0,
            200
        );

        // Fail over to writer-b at epoch 2 and release cleanly.
        if let Some(server) = pod_a.server.take() {
            server.shutdown().await.unwrap();
        }
        clock.advance(ttl);
        assert_eq!(sup_b.step().await[&id].as_ref().unwrap().epoch, 2);
        assert_eq!(pod_b.routes.step_from(&sup_b).await.unwrap(), Some(1));
        assert_eq!(observer.step().await[&id].as_ref().unwrap().epoch, 2);
        assert_eq!(ingress.routes.step_from(&observer).await.unwrap(), Some(2));
        assert_eq!(
            post_signed(&client, ingress.addr, "/PutVectors", put_vec("ps-b", 2.0))
                .await
                .0,
            200
        );

        sup_b.release_all().await;
        assert!(matches!(observer.step().await[&id], Err(Error::NotFound)));
        assert_eq!(ingress.routes.step_from(&observer).await.unwrap(), Some(3));
        assert_eq!(
            post_signed(
                &client,
                ingress.addr,
                "/PutVectors",
                put_vec("ps-after", 3.0)
            )
            .await
            .0,
            503
        );

        if let Some(server) = ingress.server.take() {
            server.shutdown().await.unwrap();
        }
        if let Some(server) = pod_b.server.take() {
            server.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn writer_lease_supervisor_enforces_cell_placement_fence_against_partitioned_takeover() {
        let store = Arc::new(TestStore::new());
        let clock = Arc::new(LeaseClock::new(100_000));
        let meta_a = Arc::new(
            ObjectMetadata::new(store.clone(), "leasefence", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let meta_b = Arc::new(
            ObjectMetadata::new(store, "leasefence", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        meta_a.create_index(&id, &schema).await.unwrap();

        let v1_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        let v2_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-b",
                "placement_version": 2,
                "writer_fence_epoch": 2
            }
        }"#;
        let fence_a =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v1_json).unwrap());
        let fence_b =
            Arc::new(crate::CellPlacementFence::from_json("cell-b".into(), v2_json).unwrap());
        let ttl = Duration::from_millis(5_000);

        let sup_a = WriterLeaseSupervisor::new(
            meta_a.clone(),
            "api".into(),
            "http://127.0.0.1:9001".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_cell_placement_fence(fence_a.clone());
        assert!(sup_a.step().await[&id].is_ok());

        // Lease expires and cell-b supervisor takes over at writer_fence_epoch = 2 (same "api").
        clock.advance(ttl);
        let sup_b = WriterLeaseSupervisor::new(
            meta_b.clone(),
            "api".into(),
            "http://127.0.0.1:9002".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_cell_placement_fence(fence_b);
        assert!(sup_b.step().await[&id].is_ok());

        // Partitioned fresh supervisor in cell-a (same owner "api", stale fence_epoch 1) tries
        // after TTL expires: slot claim sees durable cf2__api > 1, returns Fenced, and releases
        // the lease cleanly rather than stealing ownership back.
        clock.advance(ttl);
        let sup_a_partitioned = WriterLeaseSupervisor::new(
            meta_a,
            "api".into(),
            "http://127.0.0.1:9003".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_cell_placement_fence(fence_a.clone());
        let res = sup_a_partitioned.step().await;
        assert!(matches!(res[&id], Err(Error::Fenced)), "{res:?}");
        assert!(sup_a_partitioned.active_leases().is_empty());

        // Once original sup_a reloads v2_json, it releases its stale local lease immediately.
        fence_a.reload_from_json(v2_json).unwrap();
        let reloaded_res = sup_a.step().await;
        assert!(
            matches!(reloaded_res[&id], Err(Error::Fenced)),
            "{reloaded_res:?}"
        );
        assert!(sup_a.active_leases().is_empty());
    }

    #[tokio::test]
    async fn same_cell_lease_failover_across_different_owners_succeeds_and_rejects_stale_lease_holder()
     {
        let store = Arc::new(TestStore::new());
        let clock = Arc::new(LeaseClock::new(200_000));
        let meta_a = Arc::new(
            ObjectMetadata::new(store.clone(), "samecelllease", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let meta_b = Arc::new(
            ObjectMetadata::new(store, "samecelllease", None)
                .unwrap()
                .with_clock(clock.clone()),
        );
        let id = IndexId {
            tenant: "acme".into(),
            index: "idx".into(),
        };
        let schema = IndexSchema {
            version: crate::model::FORMAT_VERSION,
            dimension: 2,
            metric: crate::model::Metric::Euclidean,
        };
        meta_a.create_index(&id, &schema).await.unwrap();

        let v1_json = br#"{
            "acme": {
                "org_id": "acme",
                "cell_id": "cell-a",
                "placement_version": 1,
                "writer_fence_epoch": 1
            }
        }"#;
        let fence_a =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v1_json).unwrap());
        let fence_b =
            Arc::new(crate::CellPlacementFence::from_json("cell-a".into(), v1_json).unwrap());
        let ttl = Duration::from_millis(5_000);

        let sup_a = WriterLeaseSupervisor::new(
            meta_a.clone(),
            "writer-a".into(),
            "http://127.0.0.1:9101".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_cell_placement_fence(fence_a);
        let lease_a = sup_a.step().await.remove(&id).unwrap().unwrap();
        assert_eq!(lease_a.owner, "writer-a");

        // Primary fails and lease expires while placement stays on cell-a generation 1.
        clock.advance(ttl);
        let sup_b = WriterLeaseSupervisor::new(
            meta_b.clone(),
            "writer-b".into(),
            "http://127.0.0.1:9102".into(),
            ttl,
            vec![id.clone()],
        )
        .unwrap()
        .with_cell_placement_fence(fence_b);
        let lease_b = sup_b.step().await.remove(&id).unwrap().unwrap();
        assert_eq!(lease_b.owner, "writer-b");

        // Stale lease holder writer-a (expired lease epoch 1) cannot reclaim the slot.
        let stale_claim = meta_a
            .claim_writer_for_lease_fence(&id, 1, "writer-a", lease_a.epoch)
            .await
            .unwrap_err();
        assert!(matches!(stale_claim, Error::Fenced), "{stale_claim:?}");

        // Ordinary (non-lease) API acquisition for a different owner in the same generation still
        // fails closed rather than displacing writer-b.
        let rogue_api = meta_a
            .claim_writer_for_fence_epoch(&id, "cf1__writer-c", 1)
            .await
            .unwrap_err();
        assert!(matches!(rogue_api, Error::Fenced), "{rogue_api:?}");

        // Active lease holder writer-b keeps its slot and lease cleanly.
        assert_eq!(sup_b.active_leases()[&id].owner, "writer-b");
        assert!(sup_b.step().await[&id].is_ok());
    }
}
