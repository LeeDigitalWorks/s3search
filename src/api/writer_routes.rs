//! Operator-published assignments for the loopback signed-writer prototype.
use super::{Api, ApiResult, Failure, Principal, StrictValue, invalid, unavailable};
use crate::{
    Error, Result,
    model::{IndexId, WriterToken},
};
use axum::{
    body::Body,
    http::{HeaderMap, Response},
};
use bytes::Bytes;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    net::{IpAddr, SocketAddr},
    sync::{Arc, Mutex, RwLock, Weak},
};

use tokio::sync::{OwnedRwLockReadGuard, RwLock as AsyncRwLock, watch};

pub(super) type RoutePermit = Arc<OwnedRwLockReadGuard<()>>;

/// A forwarded request can only narrow its eligible destination. Each process
/// authenticates the original signed message and resolves its own catalog.
const HOP: &str = "s3search-writer-target";
const MAX_ASSIGNMENTS: usize = 4096;

/// Mutual TLS credentials for non-loopback `https://host:port` writer forwarding.
/// Only certificates chaining to `ca_certificates_pem` with a peer SAN matching
/// `row.owner` are trusted.
#[derive(Clone)]
pub struct WriterMtlsConfig {
    pub client_identity_pem: zeroize::Zeroizing<Vec<u8>>,
    pub ca_certificates_pem: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum Endpoint {
    LoopbackHttp(SocketAddr),
    Https { origin: String },
}

impl Endpoint {
    fn is_https(&self) -> bool {
        matches!(self, Self::Https { .. })
    }

    fn url(&self, operation: &str) -> String {
        match self {
            Self::LoopbackHttp(addr) => format!("http://{addr}/{operation}"),
            Self::Https { origin } => format!("{origin}/{operation}"),
        }
    }
}

fn parse_explicit_port(url: &url::Url) -> Option<u16> {
    let authority = url.authority();
    let after_host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split_once("]:")?.1
    } else {
        authority.rsplit_once(':')?.1
    };
    let port: u16 = after_host.parse().ok()?;
    (port != 0).then_some(port)
}

fn parse_endpoint(raw: &str) -> Result<Endpoint> {
    if let Some((_, _)) = raw.split_once("://") {
        let parsed = url::Url::parse(raw)
            .map_err(|_| Error::Invalid("invalid writer route endpoint URL".into()))?;
        if !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
            || !matches!(parsed.path(), "" | "/")
        {
            return Err(Error::Invalid(
                "writer route endpoint URL must be scheme://host:port".into(),
            ));
        }
        let port = parse_explicit_port(&parsed)
            .ok_or_else(|| Error::Invalid("writer route endpoint requires explicit port".into()))?;
        let host = parsed
            .host_str()
            .filter(|h| !h.is_empty())
            .ok_or_else(|| Error::Invalid("writer route endpoint requires host".into()))?;
        match parsed.scheme() {
            "http" => {
                let ip_str = host.trim_start_matches('[').trim_end_matches(']');
                let ip: IpAddr = ip_str.parse().map_err(|_| {
                    Error::Invalid("plaintext HTTP writer route must be a loopback IP".into())
                })?;
                if !ip.is_loopback() {
                    return Err(Error::Invalid(
                        "non-loopback plaintext HTTP writer route is forbidden".into(),
                    ));
                }
                Ok(Endpoint::LoopbackHttp(SocketAddr::new(ip, port)))
            }
            "https" => Ok(Endpoint::Https {
                origin: format!("https://{host}:{port}"),
            }),
            _ => Err(Error::Invalid(
                "unsupported writer route endpoint scheme".into(),
            )),
        }
    } else {
        let addr: SocketAddr = raw
            .parse()
            .map_err(|_| Error::Invalid("invalid writer route endpoint".into()))?;
        if !addr.ip().is_loopback() || addr.port() == 0 {
            return Err(Error::Invalid(
                "non-loopback plaintext HTTP writer route is forbidden".into(),
            ));
        }
        Ok(Endpoint::LoopbackHttp(addr))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RouteAuthority {
    Predecessor(WriterToken),
    LeaseEpoch(u64),
}

/// Single-writer route assignment published via a [`PlacementSource`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementAssignment {
    pub id: IndexId,
    pub owner: String,
    pub endpoint: String,
    pub paused: bool,
    pub authority: RouteAuthority,
}

impl PlacementAssignment {
    /// Builds a `LeaseEpoch` placement assignment from a durable object-store [`s3v_commit::WriterLease`].
    pub fn from_lease(id: IndexId, lease: &s3v_commit::WriterLease) -> Self {
        Self {
            id,
            owner: lease.owner.clone(),
            endpoint: lease.endpoint.clone(),
            paused: false,
            authority: RouteAuthority::LeaseEpoch(lease.epoch),
        }
    }
}

/// Revision-ordered set of single-writer route assignments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacementSnapshot {
    pub revision: u64,
    pub assignments: Vec<PlacementAssignment>,
    pub finish_groups: Option<IndexId>,
}

impl PlacementSnapshot {
    /// Parses an operator-published writer route JSON document into a [`PlacementSnapshot`].
    pub fn from_json(document: &str) -> Result<Self> {
        if document.len() > 1024 * 1024 {
            return Err(Error::Invalid("writer route document exceeds 1 MiB".into()));
        }
        let doc: Document = serde_json::from_str(document)?;
        if doc.revision == 0 || doc.assignments.len() > MAX_ASSIGNMENTS {
            return Err(Error::Invalid(
                "invalid writer route revision or assignment count".into(),
            ));
        }
        let assignments = doc
            .assignments
            .into_iter()
            .map(|row| PlacementAssignment {
                id: IndexId {
                    tenant: row.tenant,
                    index: row.index,
                },
                owner: row.owner,
                endpoint: row.endpoint,
                paused: row.paused,
                authority: RouteAuthority::Predecessor(row.predecessor),
            })
            .collect();
        Ok(Self {
            revision: doc.revision,
            assignments,
            finish_groups: doc.finish_groups,
        })
    }
}

/// Authoritative route update produced by a [`PlacementSource`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementUpdate {
    /// Explicit revisioned snapshot (`Predecessor` or `LeaseEpoch`).
    Snapshot(PlacementSnapshot),
    /// Unrevisioned authoritative assignment set; [`WriterRoutes`] advances revision on change.
    Assignments(Vec<PlacementAssignment>),
}

/// Composable source of single-writer placement updates for [`WriterRoutes`].
#[async_trait::async_trait]
pub trait PlacementSource: Send + Sync {
    /// Resolves the current authoritative placement snapshot or assignment set.
    async fn snapshot(&self) -> Result<PlacementUpdate>;

    /// Waits until the next placement update is ready, returning `Ok(None)` once closed.
    async fn next_update(&self) -> Result<Option<PlacementUpdate>>;
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAssignment {
    tenant: String,
    index: String,
    owner: String,
    endpoint: String,
    #[serde(default)]
    paused: bool,
    predecessor: WriterToken,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Assignment {
    tenant: String,
    index: String,
    owner: String,
    endpoint: Endpoint,
    paused: bool,
    pub(super) authority: RouteAuthority,
}

impl Assignment {
    fn guard(&self) -> String {
        match &self.authority {
            RouteAuthority::Predecessor(prior) => format!(
                "{}/{}/{}/{}",
                self.tenant,
                self.index,
                self.owner,
                prior.epoch + 1
            ),
            RouteAuthority::LeaseEpoch(epoch) => {
                format!(
                    "{}/{}/{}/lease-{epoch}",
                    self.tenant, self.index, self.owner
                )
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    revision: u64,
    assignments: Vec<RawAssignment>,
    #[serde(default)]
    finish_groups: Option<IndexId>,
}

#[derive(PartialEq, Eq)]
struct Snapshot {
    revision: u64,
    assignments: BTreeMap<IndexId, Assignment>,
    finish_groups: Option<IndexId>,
}

fn validate_https_mtls(endpoint: &Endpoint, mtls_configured: bool) -> Result<()> {
    if endpoint.is_https() && !mtls_configured {
        return Err(Error::Invalid(
            "https writer route requires mTLS configuration".into(),
        ));
    }
    Ok(())
}

fn assignments_from_placement(
    rows: Vec<PlacementAssignment>,
    mtls_configured: bool,
) -> Result<BTreeMap<IndexId, Assignment>> {
    if rows.len() > MAX_ASSIGNMENTS {
        return Err(Error::Invalid(
            "writer assignment count exceeds limit".into(),
        ));
    }
    let mut assignments = BTreeMap::new();
    for row in rows {
        crate::query::validate_id(&row.id)?;
        crate::query::validate_request_id(&row.owner)?;
        match &row.authority {
            RouteAuthority::Predecessor(prior) => {
                crate::query::validate_request_id(&prior.owner)?;
                if prior.epoch == 0 || prior.epoch == u64::MAX || row.owner == prior.owner {
                    return Err(Error::Invalid("invalid or duplicate writer route".into()));
                }
            }
            RouteAuthority::LeaseEpoch(epoch) => {
                if *epoch == 0 {
                    return Err(Error::Invalid("writer lease epoch must be positive".into()));
                }
            }
        }
        let endpoint = parse_endpoint(&row.endpoint)?;
        validate_https_mtls(&endpoint, mtls_configured)?;
        let assignment = Assignment {
            tenant: row.id.tenant.clone(),
            index: row.id.index.clone(),
            owner: row.owner,
            endpoint,
            paused: row.paused,
            authority: row.authority,
        };
        if assignments.insert(row.id, assignment).is_some() {
            return Err(Error::Invalid("invalid or duplicate writer route".into()));
        }
    }
    Ok(assignments)
}

fn snapshot_from_placement(
    placement: PlacementSnapshot,
    mtls_configured: bool,
) -> Result<Snapshot> {
    if placement.revision == 0
        && (!placement.assignments.is_empty() || placement.finish_groups.is_some())
    {
        return Err(Error::Invalid(
            "invalid writer route revision or assignment count".into(),
        ));
    }
    let assignments = assignments_from_placement(placement.assignments, mtls_configured)?;
    if placement
        .finish_groups
        .as_ref()
        .is_some_and(|id| !assignments.contains_key(id))
    {
        return Err(Error::Invalid(
            "finishing index has no writer assignment".into(),
        ));
    }
    Ok(Snapshot {
        revision: placement.revision,
        assignments,
        finish_groups: placement.finish_groups,
    })
}

#[cfg(test)]
fn parse(document: &str, mtls_configured: bool) -> Result<Snapshot> {
    snapshot_from_placement(PlacementSnapshot::from_json(document)?, mtls_configured)
}

pub struct WriterRoutes {
    snapshot: RwLock<Snapshot>,
    gates: Mutex<BTreeMap<IndexId, Weak<AsyncRwLock<()>>>>,
    changes: watch::Sender<()>,
    group_collection: watch::Sender<Option<IndexId>>,
    paused_requests: tokio::sync::Semaphore,
    mtls_configured: bool,
    client: reqwest::Client,
}

fn build_client(mtls: Option<WriterMtlsConfig>) -> Result<(bool, reqwest::Client)> {
    let mtls_configured = mtls.is_some();
    let mut builder = reqwest::Client::builder()
        .http1_only()
        .tls_version_min(reqwest::tls::Version::TLS_1_3)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .pool_max_idle_per_host(32);
    if let Some(mtls) = mtls {
        let identity = reqwest::Identity::from_pem(&mtls.client_identity_pem)
            .map_err(|_| Error::Invalid("invalid writer mTLS client identity PEM".into()))?;
        let ca_certs = reqwest::Certificate::from_pem_bundle(&mtls.ca_certificates_pem)
            .map_err(|_| Error::Invalid("invalid writer mTLS CA PEM bundle".into()))?;
        if ca_certs.is_empty() {
            return Err(Error::Invalid(
                "writer mTLS requires at least one CA certificate".into(),
            ));
        }
        builder = builder
            .tls_certs_only(ca_certs)
            .identity(identity)
            .tls_info(true);
    }
    let client = builder
        .build()
        .map_err(|_| Error::Dependency("writer route client initialization failed".into()))?;
    Ok((mtls_configured, client))
}

impl WriterRoutes {
    fn from_snapshot_and_mtls(
        snapshot: Snapshot,
        limit: usize,
        mtls_configured: bool,
        client: reqwest::Client,
    ) -> Result<Self> {
        if limit > tokio::sync::Semaphore::MAX_PERMITS {
            return Err(Error::Invalid(
                "writer pause limit exceeds permit capacity".into(),
            ));
        }
        Ok(Self {
            group_collection: watch::channel(snapshot.finish_groups.clone()).0,
            snapshot: RwLock::new(snapshot),
            gates: Mutex::default(),
            changes: watch::channel(()).0,
            paused_requests: tokio::sync::Semaphore::new(limit),
            mtls_configured,
            client,
        })
    }

    pub fn from_json(document: &str) -> Result<Self> {
        Self::from_json_with_wait_limit(document, 4)
    }

    pub fn from_json_with_mtls(document: &str, mtls: WriterMtlsConfig) -> Result<Self> {
        Self::from_json_with_wait_limit_and_mtls(document, 4, Some(mtls))
    }

    /// Bounds authenticated writes waiting for a route change across all indexes.
    pub fn from_json_with_wait_limit(document: &str, limit: usize) -> Result<Self> {
        Self::from_json_with_wait_limit_and_mtls(document, limit, None)
    }

    pub fn from_placement(
        snapshot: PlacementSnapshot,
        limit: usize,
        mtls: Option<WriterMtlsConfig>,
    ) -> Result<Self> {
        let mtls_configured = mtls.is_some();
        let snapshot = snapshot_from_placement(snapshot, mtls_configured)?;
        let (mtls_configured, client) = build_client(mtls)?;
        Self::from_snapshot_and_mtls(snapshot, limit, mtls_configured, client)
    }

    pub fn from_json_with_wait_limit_and_mtls(
        document: &str,
        limit: usize,
        mtls: Option<WriterMtlsConfig>,
    ) -> Result<Self> {
        Self::from_placement(PlacementSnapshot::from_json(document)?, limit, mtls)
    }

    pub fn empty_with_mtls(limit: usize, mtls: Option<WriterMtlsConfig>) -> Result<Self> {
        let (mtls_configured, client) = build_client(mtls)?;
        let snapshot = Snapshot {
            revision: 0,
            assignments: BTreeMap::new(),
            finish_groups: None,
        };
        Self::from_snapshot_and_mtls(snapshot, limit, mtls_configured, client)
    }

    /// Returns the currently published route revision.
    pub fn revision(&self) -> u64 {
        self.snapshot.read().expect("writer routes").revision
    }

    fn publish_snapshot(&self, current: &mut Snapshot, next: Snapshot) -> u64 {
        let revision = next.revision;
        if current.finish_groups != next.finish_groups {
            self.group_collection
                .send_replace(next.finish_groups.clone());
        }
        *current = next;
        self.changes.send_replace(());
        revision
    }

    fn changed_gates(
        &self,
        current: &Snapshot,
        next_assignments: &BTreeMap<IndexId, Assignment>,
    ) -> Vec<Arc<AsyncRwLock<()>>> {
        current
            .assignments
            .iter()
            .filter(|(id, row)| next_assignments.get(id) != Some(row))
            .map(|(id, _)| self.gate(id))
            .collect()
    }

    /// Immediate publication for an uncoordinated change. Planned moves use the draining variant.
    pub fn replace_snapshot(&self, snapshot: PlacementSnapshot) -> Result<u64> {
        let next = snapshot_from_placement(snapshot, self.mtls_configured)?;
        let mut current = self.snapshot.write().expect("writer routes");
        if *current == next {
            return Ok(next.revision);
        }
        if next.revision <= current.revision {
            return Err(Error::GenerationConflict);
        }
        Ok(self.publish_snapshot(&mut current, next))
    }

    /// Immediate publication for an uncoordinated change. File-based planned
    /// moves use the draining variant.
    pub fn replace_json(&self, document: &str) -> Result<()> {
        self.replace_snapshot(PlacementSnapshot::from_json(document)?)?;
        Ok(())
    }

    pub(super) fn group_collection(&self) -> watch::Receiver<Option<IndexId>> {
        self.group_collection.subscribe()
    }

    fn gate(&self, id: &IndexId) -> Arc<AsyncRwLock<()>> {
        let mut gates = self.gates.lock().expect("writer route gates");
        if let Some(gate) = gates.get(id).and_then(Weak::upgrade) {
            return gate;
        }
        if gates.len() >= MAX_ASSIGNMENTS {
            gates.retain(|_, gate| gate.strong_count() > 0);
        }
        let gate = Arc::new(AsyncRwLock::new(()));
        gates.insert(id.clone(), Arc::downgrade(&gate));
        gate
    }

    /// Wait for admitted requests on changed assignments before acknowledging
    /// the revision. Fair gates stop new requests passing a pending drain.
    pub async fn replace_snapshot_draining(&self, snapshot: PlacementSnapshot) -> Result<u64> {
        let next = snapshot_from_placement(snapshot, self.mtls_configured)?;
        let (previous, changed) = {
            let current = self.snapshot.read().expect("writer routes");
            if *current == next {
                return Ok(next.revision);
            }
            if next.revision <= current.revision {
                return Err(Error::GenerationConflict);
            }
            (
                current.revision,
                self.changed_gates(&current, &next.assignments),
            )
        };
        let mut guards = Vec::with_capacity(changed.len());
        for gate in changed {
            guards.push(gate.write_owned().await);
        }
        let mut current = self.snapshot.write().expect("writer routes");
        if current.revision != previous {
            return Err(Error::GenerationConflict);
        }
        Ok(self.publish_snapshot(&mut current, next))
    }

    /// Wait for admitted requests on changed assignments before acknowledging
    /// the revision. Fair gates stop new requests passing a pending drain.
    pub async fn drain_and_replace_json(&self, document: &str) -> Result<u64> {
        self.replace_snapshot_draining(PlacementSnapshot::from_json(document)?)
            .await
    }

    /// Replace active routes from an authoritative assignment set after
    /// draining in-flight writes on changed or expired assignments.
    pub async fn apply_assignments_draining(
        &self,
        assignments: Vec<PlacementAssignment>,
    ) -> Result<u64> {
        let next_assignments = assignments_from_placement(assignments, self.mtls_configured)?;
        loop {
            let (previous, changed) = {
                let current = self.snapshot.read().expect("writer routes");
                if current.assignments == next_assignments {
                    return Ok(current.revision);
                }
                (
                    current.revision,
                    self.changed_gates(&current, &next_assignments),
                )
            };
            let mut guards = Vec::with_capacity(changed.len());
            for gate in changed {
                guards.push(gate.write_owned().await);
            }
            let mut current = self.snapshot.write().expect("writer routes");
            if current.revision != previous {
                continue;
            }
            if current.assignments == next_assignments {
                return Ok(current.revision);
            }
            let revision = current
                .revision
                .checked_add(1)
                .ok_or_else(|| Error::Capacity("writer route revision overflow".into()))?;
            let next_finish = current
                .finish_groups
                .clone()
                .filter(|id| next_assignments.contains_key(id));
            return Ok(self.publish_snapshot(
                &mut current,
                Snapshot {
                    revision,
                    assignments: next_assignments,
                    finish_groups: next_finish,
                },
            ));
        }
    }

    /// Replace active routes from authoritative object-store writer leases after
    /// draining in-flight writes on changed or expired assignments.
    pub async fn apply_lease_assignments(
        &self,
        leases: &BTreeMap<IndexId, s3v_commit::WriterLease>,
    ) -> Result<u64> {
        let assignments = leases
            .iter()
            .map(|(id, lease)| PlacementAssignment::from_lease(id.clone(), lease))
            .collect();
        self.apply_assignments_draining(assignments).await
    }

    /// Applies one [`PlacementUpdate`] while draining in-flight writes on changed assignments.
    pub async fn apply_placement_update(&self, update: PlacementUpdate) -> Result<u64> {
        match update {
            PlacementUpdate::Snapshot(snapshot) => self.replace_snapshot_draining(snapshot).await,
            PlacementUpdate::Assignments(assignments) => {
                self.apply_assignments_draining(assignments).await
            }
        }
    }

    /// Resolves and applies the current state of `source`, draining changed assignments.
    pub async fn sync_from(&self, source: &dyn PlacementSource) -> Result<u64> {
        let update = source.snapshot().await?;
        self.apply_placement_update(update).await
    }

    /// Waits for the next update from `source` and applies it while draining changed assignments.
    pub async fn step_from(&self, source: &dyn PlacementSource) -> Result<Option<u64>> {
        match source.next_update().await? {
            Some(update) => Ok(Some(self.apply_placement_update(update).await?)),
            None => Ok(None),
        }
    }

    async fn admit(&self, id: &IndexId) -> ApiResult<(Assignment, RoutePermit)> {
        let mut changes = self.changes.subscribe();
        let mut waiting = None;
        let reserve = || {
            self.paused_requests.try_acquire().map_err(|_| Failure {
                status: 429,
                code: "TooManyRequestsException",
                message: "Writer handoff wait capacity exhausted",
            })
        };
        loop {
            self.assignment(id)?;
            let gate = self.gate(id);
            let permit = match gate.clone().try_read_owned() {
                Ok(permit) => permit,
                Err(_) => {
                    if waiting.is_none() {
                        waiting = Some(reserve()?);
                    }
                    gate.read_owned().await
                }
            };
            let row = self.assignment(id)?;
            if !row.paused {
                return Ok((row, Arc::new(permit)));
            }
            drop(permit);
            if waiting.is_none() {
                waiting = Some(reserve()?);
            }
            changes.changed().await.map_err(|_| unavailable())?;
        }
    }

    fn assignment(&self, id: &IndexId) -> ApiResult<Assignment> {
        self.snapshot
            .read()
            .expect("writer routes")
            .assignments
            .get(id)
            .cloned()
            .ok_or_else(unavailable)
    }
}

tokio::task_local! {
    /// Immutable identity resolved on entry; catalog recreation cannot redirect an admitted put.
    pub(super) static WRITE_TARGET: (IndexId, RouteAuthority, RoutePermit);
}

pub(super) struct WriteReceipt {
    pub(super) id: String,
    nonce: uuid::Uuid,
}

impl WriteReceipt {
    pub(super) fn new(headers: &HeaderMap) -> Self {
        let nonce = headers
            .get(HOP)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.rsplit_once('#'))
            .and_then(|(_, value)| uuid::Uuid::parse_str(value).ok())
            .unwrap_or_else(uuid::Uuid::new_v4);
        // A nonce alone is never a write ID. Binding it to the SigV4 signature
        // lets both hops report the same receipt on a lost response. A peer
        // must still verify the signature (including operation, body and key)
        // before it can publish under this ID.
        let mut hash = Sha256::new();
        hash.update(b"s3search/signed-write-receipt/v1");
        hash.update(nonce.as_bytes());
        if let Some(auth) = headers.get("authorization") {
            hash.update(auth.as_bytes());
        }
        let digest = hash.finalize();
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&digest[..16]);
        Self {
            nonce,
            id: uuid::Uuid::from_bytes(bytes).to_string(),
        }
    }
}

pub(super) enum Destination {
    Local(IndexId, RouteAuthority, RoutePermit),
    Forward(Assignment, RoutePermit),
}

impl Api {
    pub(super) async fn destination(
        &self,
        principal: &Principal,
        body: &[u8],
        headers: &HeaderMap,
        receipt: &WriteReceipt,
    ) -> ApiResult<Destination> {
        let StrictValue(input) = serde_json::from_slice::<StrictValue>(body)
            .map_err(|_| invalid("Malformed JSON or duplicate object member"))?;
        let (bucket, name) = self.index_selector(&input)?;
        let record = self.write_index(principal.tenant(), &bucket, &name).await?;
        let (assignment, permit) = self
            .writer_routes
            .as_ref()
            .ok_or_else(unavailable)?
            .admit(&record.id)
            .await
            .inspect_err(|failure| {
                if failure.status == 429 {
                    self.engine
                        .metrics()
                        .observe_index_write_rejection("handoff_wait_full");
                }
            })?;
        let hop = headers.get(HOP);
        if hop.is_some_and(|value| {
            value.as_bytes() != format!("{}#{}", assignment.guard(), receipt.nonce).as_bytes()
        }) {
            return Err(unavailable());
        }
        if assignment.owner == self.config.writer_owner {
            Ok(Destination::Local(record.id, assignment.authority, permit))
        } else if hop.is_some() {
            Err(unavailable())
        } else {
            Ok(Destination::Forward(assignment, permit))
        }
    }

    pub(super) fn writer_predecessor(&self, id: &IndexId) -> ApiResult<Option<WriterToken>> {
        let Some(routes) = &self.writer_routes else {
            return Ok(None);
        };
        let row = routes.assignment(id)?;
        if row.owner != self.config.writer_owner
            || WRITE_TARGET
                .try_with(|(bound, authority, _)| bound != id || authority != &row.authority)
                .unwrap_or(false)
        {
            return Err(unavailable());
        }
        match row.authority {
            RouteAuthority::Predecessor(prior) => Ok(Some(prior)),
            RouteAuthority::LeaseEpoch(_) => Ok(None),
        }
    }
}

pub(super) fn has_hop(headers: &HeaderMap) -> bool {
    headers.contains_key(HOP)
}

impl WriterRoutes {
    pub(super) async fn forward(
        &self,
        row: Assignment,
        operation: &str,
        body: Bytes,
        headers: &HeaderMap,
        receipt: &WriteReceipt,
    ) -> ApiResult<Response<Body>> {
        // Forward only SigV4-bound request headers and the authorization value.
        // Hop-by-hop headers cannot be replayed as an end-to-end signature.
        let authorization = headers.get("authorization").ok_or_else(unavailable)?;
        let signed = authorization
            .to_str()
            .ok()
            .and_then(|value| {
                value
                    .strip_prefix("AWS4-HMAC-SHA256 ")?
                    .split(',')
                    .find_map(|field| field.trim().strip_prefix("SignedHeaders="))
            })
            .ok_or_else(unavailable)?;
        let mut request = self
            .client
            .post(row.endpoint.url(operation))
            .header("authorization", authorization.clone())
            .header(HOP, format!("{}#{}", row.guard(), receipt.nonce));
        for name in signed.split(';') {
            if matches!(
                name,
                HOP | "connection"
                    | "keep-alive"
                    | "proxy-connection"
                    | "upgrade"
                    | "transfer-encoding"
                    | "te"
                    | "trailer"
                    | "expect"
            ) {
                return Err(invalid("Unsupported signed header for writer forwarding"));
            }
            request = request.header(name, headers.get(name).ok_or_else(unavailable)?.clone());
        }
        let unknown = || Failure::from(Error::UnknownOutcome);
        let mut upstream = request.body(body).send().await.map_err(|e| {
            if e.is_connect() {
                unavailable()
            } else {
                unknown()
            }
        })?;
        if row.endpoint.is_https() {
            let valid_peer = upstream
                .extensions()
                .get::<reqwest::tls::TlsInfo>()
                .and_then(|info| info.peer_certificate())
                .is_some_and(|der| cert_has_owner_san(der, &row.owner));
            if !valid_peer {
                return Err(unavailable());
            }
        }
        if upstream
            .headers()
            .get("x-amzn-requestid")
            .and_then(|id| id.to_str().ok())
            != Some(receipt.id.as_str())
        {
            return Err(unknown());
        }
        let mut result = Response::builder().status(upstream.status());
        for name in [
            "content-type",
            "x-amzn-requestid",
            "x-amzn-errortype",
            "retry-after",
        ] {
            if let Some(value) = upstream.headers().get(name) {
                result = result.header(name, value);
            }
        }
        let mut data = Vec::new();
        while let Some(chunk) = upstream.chunk().await.map_err(|_| unknown())? {
            if chunk.len() > 16_384 - data.len() {
                return Err(unknown());
            }
            data.extend_from_slice(&chunk);
        }
        result.body(Body::from(data)).map_err(|_| unknown())
    }
}

fn read_der_tlv(mut input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let tag = *input.first()?;
    input = &input[1..];
    let len_byte = *input.first()?;
    input = &input[1..];
    let len = if len_byte & 0x80 == 0 {
        usize::from(len_byte)
    } else {
        let octets = usize::from(len_byte & 0x7f);
        if octets == 0 || octets > std::mem::size_of::<usize>() || input.len() < octets {
            return None;
        }
        let mut n = 0usize;
        for &b in &input[..octets] {
            n = (n << 8) | usize::from(b);
        }
        input = &input[octets..];
        n
    };
    let (value, rest) = input.split_at_checked(len)?;
    Some((tag, value, rest))
}

/// Inspects an X.509 DER certificate for an RFC 5280 SubjectAltName extension
/// (`2.5.29.17`) whose dNSName, URI, or IP address matches `owner`.
fn cert_has_owner_san(der: &[u8], owner: &str) -> bool {
    const OID_SUBJECT_ALT_NAME: [u8; 3] = [0x55, 0x1D, 0x11];
    let Some((0x30, cert_seq, &[])) = read_der_tlv(der) else {
        return false;
    };
    let Some((0x30, mut tbs, _)) = read_der_tlv(cert_seq) else {
        return false;
    };
    while let Some((tag, value, rest)) = read_der_tlv(tbs) {
        tbs = rest;
        if tag != 0xA3 {
            continue;
        }
        let Some((0x30, mut exts, &[])) = read_der_tlv(value) else {
            return false;
        };
        while let Some((0x30, ext, next_exts)) = read_der_tlv(exts) {
            exts = next_exts;
            let Some((0x06, oid, mut after_oid)) = read_der_tlv(ext) else {
                continue;
            };
            if oid != OID_SUBJECT_ALT_NAME {
                continue;
            }
            if let Some((0x01, _, after_critical)) = read_der_tlv(after_oid) {
                after_oid = after_critical;
            }
            let Some((0x04, san_bytes, &[])) = read_der_tlv(after_oid) else {
                return false;
            };
            let Some((0x30, mut names, &[])) = read_der_tlv(san_bytes) else {
                return false;
            };
            while let Some((name_tag, name_val, next_names)) = read_der_tlv(names) {
                names = next_names;
                let matched = match name_tag {
                    0x82 | 0x86 => name_val == owner.as_bytes(),
                    0x87 if name_val.len() == 4 => {
                        let ip = std::net::Ipv4Addr::new(
                            name_val[0],
                            name_val[1],
                            name_val[2],
                            name_val[3],
                        );
                        ip.to_string() == owner
                    }
                    0x87 if name_val.len() == 16 => {
                        let mut octets = [0u8; 16];
                        octets.copy_from_slice(name_val);
                        std::net::Ipv6Addr::from(octets).to_string() == owner
                    }
                    _ => false,
                };
                if matched {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn forwarding_nonce_is_bound_to_the_signed_authorization() {
        let nonce = uuid::Uuid::new_v4();
        let mut headers = HeaderMap::new();
        headers.insert(
            HOP,
            HeaderValue::from_str(&format!("tenant/index/owner/2#{nonce}")).unwrap(),
        );
        headers.insert("authorization", HeaderValue::from_static("signature-a"));
        let original = WriteReceipt::new(&headers);
        assert_eq!(WriteReceipt::new(&headers).id, original.id);
        assert_ne!(original.id, nonce.to_string());
        headers.insert("authorization", HeaderValue::from_static("signature-b"));
        assert_ne!(WriteReceipt::new(&headers).id, original.id);
    }

    #[tokio::test]
    async fn paused_writes_share_one_budget_and_cancellation_releases_capacity() {
        let row = |index, paused| serde_json::json!({"tenant":"tenant","index":index,"owner":"old","endpoint":"127.0.0.1:8411","predecessor":{"owner":"index_initializer","epoch":1},"paused":paused});
        let doc = |revision, paused| {
            serde_json::json!({"revision":revision,"assignments":[row("a",paused),row("b",paused),row("c",false)]}).to_string()
        };
        let routes = WriterRoutes::from_json_with_wait_limit(&doc(1, true), 1).unwrap();
        let id = |index: &str| IndexId {
            tenant: "tenant".into(),
            index: index.into(),
        };
        let (a, b, c) = (id("a"), id("b"), id("c"));
        let mut first = Box::pin(routes.admit(&a));
        assert!(futures::poll!(first.as_mut()).is_pending());
        assert_eq!(routes.admit(&b).await.err().unwrap().status, 429);
        assert!(routes.admit(&c).await.is_ok());
        drop(first);
        let mut second = Box::pin(routes.admit(&b));
        assert!(futures::poll!(second.as_mut()).is_pending());
        routes.drain_and_replace_json(&doc(2, false)).await.unwrap();
        assert!(second.await.is_ok());
    }

    #[test]
    fn route_replacement_rejects_invalid_documents_without_losing_assignments() {
        let row = serde_json::json!({"tenant":"tenant-a","index":"index-a","owner":"writer","endpoint":"127.0.0.1:8411","predecessor":{"owner":"index_initializer","epoch":1}});
        let document = |revision, rows: Vec<serde_json::Value>| {
            serde_json::json!({"revision":revision,"assignments":rows}).to_string()
        };
        let routes = WriterRoutes::from_json(&document(2, vec![row.clone()])).unwrap();
        let id = IndexId {
            tenant: "tenant-a".into(),
            index: "index-a".into(),
        };
        assert!(routes.replace_json(&document(2, vec![row.clone()])).is_ok());
        assert!(routes.replace_json(&document(2, vec![])).is_err());
        assert!(
            routes
                .replace_json(&document(3, vec![row.clone(), row.clone()]))
                .is_err()
        );
        let mut remote = row;
        remote["endpoint"] = serde_json::json!("192.0.2.1:8411");
        assert!(routes.replace_json(&document(3, vec![remote])).is_err());
        assert_eq!(routes.assignment(&id).unwrap().owner, "writer");
        routes.replace_json(&document(3, vec![])).unwrap();
        assert!(routes.assignment(&id).is_err());
    }

    fn der_tlv(tag: u8, value: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        if value.len() < 128 {
            out.push(value.len() as u8);
        } else if value.len() < 256 {
            out.push(0x81);
            out.push(value.len() as u8);
        } else {
            out.push(0x82);
            out.extend_from_slice(&(value.len() as u16).to_be_bytes());
        }
        out.extend_from_slice(value);
        out
    }

    fn synthetic_cert_with_sans(dns_names: &[&str]) -> Vec<u8> {
        let mut san_items = Vec::new();
        for name in dns_names {
            san_items.extend_from_slice(&der_tlv(0x82, name.as_bytes()));
        }
        let san_seq = der_tlv(0x30, &san_items);
        let san_ext_val = der_tlv(0x04, &san_seq);
        let san_oid = der_tlv(0x06, &[0x55, 0x1D, 0x11]);
        let mut ext_inner = san_oid;
        ext_inner.extend_from_slice(&san_ext_val);
        let ext = der_tlv(0x30, &ext_inner);
        let exts_seq = der_tlv(0x30, &ext);
        let exts_tagged = der_tlv(0xA3, &exts_seq);
        let mut tbs_inner = der_tlv(0x02, &[1]); // serial
        tbs_inner.extend_from_slice(&exts_tagged);
        let tbs = der_tlv(0x30, &tbs_inner);
        der_tlv(0x30, &tbs)
    }

    #[test]
    fn endpoint_validation_allows_explicit_https_only_with_mtls_and_rejects_non_loopback_http() {
        let doc = |endpoint: &str| {
            serde_json::json!({
                "revision": 1,
                "assignments": [{
                    "tenant": "tenant-a",
                    "index": "index-a",
                    "owner": "writer-pod-a",
                    "endpoint": endpoint,
                    "predecessor": {"owner": "index_initializer", "epoch": 1}
                }]
            })
            .to_string()
        };

        // Non-loopback plaintext HTTP is always rejected (raw SocketAddr, http://IP, http://DNS).
        for bad in [
            "192.0.2.10:8411",
            "http://192.0.2.10:8411",
            "http://writer-pod-a.internal:8411",
            "https://writer-pod-a.internal",
            "https://writer-pod-a.internal:8443/path",
        ] {
            assert!(
                WriterRoutes::from_json(&doc(bad)).is_err(),
                "expected rejection without mTLS for {bad}"
            );
        }

        // Explicit https://host:port is accepted only when mTLS is configured;
        // non-loopback plaintext HTTP stays forbidden even with mTLS enabled.
        assert!(parse(&doc("https://writer-pod-a.internal:8443"), false).is_err());
        assert!(parse(&doc("https://writer-pod-a.internal:8443"), true).is_ok());
        assert!(parse(&doc("https://[::1]:8443"), true).is_ok());
        assert!(parse(&doc("http://192.0.2.10:8411"), true).is_err());
        assert!(parse(&doc("http://writer-pod-a.internal:8411"), true).is_err());

        // Loopback http://127.0.0.1:8411 works.
        assert!(WriterRoutes::from_json(&doc("http://127.0.0.1:8411")).is_ok());

        // Malformed PEMs are rejected cleanly.
        assert!(
            WriterRoutes::from_json_with_mtls(
                &doc("https://writer-pod-a.internal:8443"),
                WriterMtlsConfig {
                    client_identity_pem: zeroize::Zeroizing::new(b"not-a-pem".to_vec()),
                    ca_certificates_pem: b"not-a-ca".to_vec(),
                },
            )
            .is_err()
        );

        // X.509 DER SAN verification matches exact owner and rejects mismatched/truncated certs.
        let matching = synthetic_cert_with_sans(&["pod-0.writers.svc", "writer-pod-a"]);
        assert!(cert_has_owner_san(&matching, "writer-pod-a"));
        assert!(!cert_has_owner_san(&matching, "writer-pod-b"));
        assert!(!cert_has_owner_san(
            &matching[..matching.len() - 4],
            "writer-pod-a"
        ));
    }

    #[tokio::test]
    async fn lease_routes_support_empty_init_monotonic_updates_fair_drain_expiry_and_security() {
        let routes = WriterRoutes::empty_with_mtls(4, None).unwrap();
        assert!(
            WriterRoutes::empty_with_mtls(tokio::sync::Semaphore::MAX_PERMITS + 1, None).is_err()
        );
        assert!(
            WriterRoutes::empty_with_mtls(
                4,
                Some(WriterMtlsConfig {
                    client_identity_pem: zeroize::Zeroizing::new(b"not-a-pem".to_vec()),
                    ca_certificates_pem: b"not-a-ca".to_vec(),
                })
            )
            .is_err()
        );

        let id = IndexId {
            tenant: "tenant-a".into(),
            index: "index-a".into(),
        };
        let make_lease = |owner: &str, epoch: u64, endpoint: &str| s3v_commit::WriterLease {
            format: 1,
            index: id.clone(),
            owner: owner.into(),
            epoch,
            endpoint: endpoint.into(),
            acquired_at_ms: epoch * 1_000,
            expires_at_ms: epoch * 1_000 + 10_000,
        };

        let mut leases = BTreeMap::new();
        assert_eq!(routes.apply_lease_assignments(&leases).await.unwrap(), 0);

        leases.insert(
            id.clone(),
            make_lease("writer-pod-a", 1, "http://127.0.0.1:8411"),
        );
        assert_eq!(routes.apply_lease_assignments(&leases).await.unwrap(), 1);
        // No-op update with identical leases does not advance revision.
        assert_eq!(routes.apply_lease_assignments(&leases).await.unwrap(), 1);
        let row = routes.assignment(&id).unwrap();
        assert_eq!(row.owner, "writer-pod-a");
        assert_eq!(row.guard(), "tenant-a/index-a/writer-pod-a/lease-1");

        // Hold an in-flight route permit on writer-pod-a, then rotate to writer-pod-b.
        let (_, permit_a) = routes.admit(&id).await.unwrap();
        leases.insert(
            id.clone(),
            make_lease("writer-pod-b", 2, "http://127.0.0.1:8412"),
        );
        let mut rotate = Box::pin(routes.apply_lease_assignments(&leases));
        assert!(futures::poll!(rotate.as_mut()).is_pending());
        // Fair drain stops a second request from overtaking the pending lease rotation.
        let mut queued_reader = Box::pin(routes.admit(&id));
        assert!(futures::poll!(queued_reader.as_mut()).is_pending());
        drop(permit_a);
        assert_eq!(rotate.await.unwrap(), 2);
        let (next_row, permit_b) = queued_reader.await.unwrap();
        assert_eq!(next_row.owner, "writer-pod-b");
        assert_eq!(next_row.guard(), "tenant-a/index-a/writer-pod-b/lease-2");
        drop(permit_b);

        // Non-loopback plaintext HTTP and HTTPS without mTLS are rejected without mutating routes.
        for bad_endpoint in [
            "http://192.0.2.10:8411",
            "http://writer-pod-b.internal:8411",
            "https://writer-pod-b.internal:8443",
        ] {
            let mut bad_leases = BTreeMap::new();
            bad_leases.insert(id.clone(), make_lease("writer-pod-b", 3, bad_endpoint));
            assert!(
                routes.apply_lease_assignments(&bad_leases).await.is_err(),
                "expected rejection for {bad_endpoint}"
            );
        }
        assert_eq!(routes.assignment(&id).unwrap().owner, "writer-pod-b");

        // Removing an expired lease fails closed with 503 unavailable.
        leases.clear();
        assert_eq!(routes.apply_lease_assignments(&leases).await.unwrap(), 3);
        let err = routes.admit(&id).await.err().unwrap();
        assert_eq!(err.status, 503);
    }

    struct InMemoryPlacementSource {
        tx: Mutex<Option<watch::Sender<PlacementUpdate>>>,
        rx: tokio::sync::Mutex<watch::Receiver<PlacementUpdate>>,
    }

    impl InMemoryPlacementSource {
        fn new(initial: PlacementUpdate) -> Self {
            let (tx, rx) = watch::channel(initial);
            Self {
                tx: Mutex::new(Some(tx)),
                rx: tokio::sync::Mutex::new(rx),
            }
        }

        fn publish(&self, update: PlacementUpdate) {
            self.tx
                .lock()
                .expect("placement source lock")
                .as_ref()
                .expect("placement source open")
                .send_replace(update);
        }

        fn close(&self) {
            self.tx.lock().expect("placement source lock").take();
        }
    }

    #[async_trait::async_trait]
    impl PlacementSource for InMemoryPlacementSource {
        async fn snapshot(&self) -> Result<PlacementUpdate> {
            Ok(self.rx.lock().await.borrow().clone())
        }

        async fn next_update(&self) -> Result<Option<PlacementUpdate>> {
            let mut rx = self.rx.lock().await;
            if rx.changed().await.is_err() {
                return Ok(None);
            }
            Ok(Some(rx.borrow_and_update().clone()))
        }
    }

    #[tokio::test]
    async fn placement_source_drives_predecessor_routes_draining_swap_and_rejects_stale_revision() {
        let id_a = IndexId {
            tenant: "tenant-a".into(),
            index: "index-a".into(),
        };
        let id_b = IndexId {
            tenant: "tenant-a".into(),
            index: "index-b".into(),
        };
        let assign = |id: &IndexId, owner: &str, pred_owner: &str, pred_epoch: u64, paused| {
            PlacementAssignment {
                id: id.clone(),
                owner: owner.into(),
                endpoint: "http://127.0.0.1:8411".into(),
                paused,
                authority: RouteAuthority::Predecessor(WriterToken {
                    owner: pred_owner.into(),
                    epoch: pred_epoch,
                }),
            }
        };

        let source = InMemoryPlacementSource::new(PlacementUpdate::Snapshot(PlacementSnapshot {
            revision: 1,
            assignments: vec![
                assign(&id_a, "writer-a", "index_initializer", 1, false),
                assign(&id_b, "writer-a", "index_initializer", 1, false),
            ],
            finish_groups: Some(id_a.clone()),
        }));
        let routes = WriterRoutes::empty_with_mtls(1, None).unwrap();
        let mut finish_rx = routes.group_collection();

        assert_eq!(routes.sync_from(&source).await.unwrap(), 1);
        assert_eq!(routes.revision(), 1);
        assert!(finish_rx.changed().await.is_ok());
        assert_eq!(finish_rx.borrow().as_ref(), Some(&id_a));

        let (row_a, permit_a) = routes.admit(&id_a).await.unwrap();
        assert_eq!(row_a.owner, "writer-a");
        assert_eq!(row_a.guard(), "tenant-a/index-a/writer-a/2");

        // Publish revision 2 swapping id_a -> writer-b and pausing id_b; drain must wait for permit_a.
        source.publish(PlacementUpdate::Snapshot(PlacementSnapshot {
            revision: 2,
            assignments: vec![
                assign(&id_a, "writer-b", "writer-a", 2, false),
                assign(&id_b, "writer-b", "writer-a", 2, true),
            ],
            finish_groups: None,
        }));
        let mut step = Box::pin(routes.step_from(&source));
        assert!(futures::poll!(step.as_mut()).is_pending());

        // Fair gate stops new writes from overtaking the pending drain.
        let mut queued_a = Box::pin(routes.admit(&id_a));
        assert!(futures::poll!(queued_a.as_mut()).is_pending());
        // Wait limit (1 permit) still rejects a second queued waiter with 429 during drain.
        assert_eq!(routes.admit(&id_a).await.err().unwrap().status, 429);

        drop(permit_a);
        assert_eq!(step.await.unwrap(), Some(2));
        let (swapped_a, permit_b) = queued_a.await.unwrap();
        assert_eq!(swapped_a.owner, "writer-b");
        assert_eq!(swapped_a.guard(), "tenant-a/index-a/writer-b/3");
        drop(permit_b);
        assert_eq!(finish_rx.borrow_and_update().as_ref(), None);

        // Stale or non-monotonic snapshot revisions fail with GenerationConflict without losing writer-b.
        source.publish(PlacementUpdate::Snapshot(PlacementSnapshot {
            revision: 2,
            assignments: vec![assign(&id_a, "writer-stale", "writer-b", 3, false)],
            finish_groups: None,
        }));
        assert!(matches!(
            routes.step_from(&source).await,
            Err(Error::GenerationConflict)
        ));
        assert_eq!(routes.assignment(&id_a).unwrap().owner, "writer-b");
        assert_eq!(routes.revision(), 2);

        // Paused index waits until revision 3 unpauses it.
        let mut paused_wait = Box::pin(routes.admit(&id_b));
        assert!(futures::poll!(paused_wait.as_mut()).is_pending());
        source.publish(PlacementUpdate::Snapshot(PlacementSnapshot {
            revision: 3,
            assignments: vec![
                assign(&id_a, "writer-b", "writer-a", 2, false),
                assign(&id_b, "writer-b", "writer-a", 2, false),
            ],
            finish_groups: None,
        }));
        assert_eq!(routes.step_from(&source).await.unwrap(), Some(3));
        let (unpaused_b, _) = paused_wait.await.unwrap();
        assert_eq!(unpaused_b.owner, "writer-b");
    }

    #[tokio::test]
    async fn placement_source_drives_lease_epoch_failover_and_closure() {
        let id = IndexId {
            tenant: "tenant-a".into(),
            index: "index-lease".into(),
        };
        let lease_row = |owner: &str, epoch: u64, port: u16| PlacementAssignment {
            id: id.clone(),
            owner: owner.into(),
            endpoint: format!("http://127.0.0.1:{port}"),
            paused: false,
            authority: RouteAuthority::LeaseEpoch(epoch),
        };
        let source = InMemoryPlacementSource::new(PlacementUpdate::Assignments(vec![lease_row(
            "writer-a", 1, 8411,
        )]));
        let routes = WriterRoutes::empty_with_mtls(4, None).unwrap();

        assert_eq!(routes.sync_from(&source).await.unwrap(), 1);
        let (row_1, permit_1) = routes.admit(&id).await.unwrap();
        assert_eq!(row_1.owner, "writer-a");
        assert_eq!(row_1.guard(), "tenant-a/index-lease/writer-a/lease-1");

        // Fail over to epoch 2 while permit_1 is active.
        source.publish(PlacementUpdate::Assignments(vec![lease_row(
            "writer-b", 2, 8412,
        )]));
        let mut failover = Box::pin(routes.step_from(&source));
        assert!(futures::poll!(failover.as_mut()).is_pending());
        drop(permit_1);
        assert_eq!(failover.await.unwrap(), Some(2));
        let (row_2, permit_2) = routes.admit(&id).await.unwrap();
        assert_eq!(row_2.owner, "writer-b");
        assert_eq!(row_2.guard(), "tenant-a/index-lease/writer-b/lease-2");
        drop(permit_2);

        // Invalid LeaseEpoch(0) fails validation cleanly without dropping epoch 2.
        source.publish(PlacementUpdate::Assignments(vec![lease_row(
            "writer-bad",
            0,
            8413,
        )]));
        assert!(matches!(
            routes.step_from(&source).await,
            Err(Error::Invalid(_))
        ));
        assert_eq!(routes.assignment(&id).unwrap().owner, "writer-b");

        // Empty assignment set drains and fails closed with 503; closed source yields None.
        source.publish(PlacementUpdate::Assignments(Vec::new()));
        assert_eq!(routes.step_from(&source).await.unwrap(), Some(3));
        assert_eq!(routes.admit(&id).await.err().unwrap().status, 503);

        source.close();
        assert_eq!(routes.step_from(&source).await.unwrap(), None);
    }
}
