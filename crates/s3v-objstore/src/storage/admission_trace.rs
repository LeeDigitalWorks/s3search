//! Optional, budget-local samples of immutable I/O owners at pending-admission refusal.
use crate::provider_timing::current_transport_context;
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IoOwner {
    HotQuery,
    QuietQuery,
    PointRead,
    Publication,
    CheckpointBuild,
    IndexingVisit,
    WriteRequest,
    ManifestSelection,
    CompactionSelection,
    Cleanup,
    Unclassified,
}

/// Connect an opt-in signed read trace to budget samples across its awaited work.
pub async fn with_read_io_scope<T>(future: impl Future<Output = T>) -> (T, u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    (
        super::scope_io_context(
            super::IoContext {
                read_scope: Some(id),
                ..Default::default()
            },
            future,
        )
        .await,
        id,
    )
}

pub async fn with_io_owner<T>(owner: IoOwner, future: impl Future<Output = T>) -> T {
    super::scope_io_context(
        super::IoContext {
            owner: Some(owner),
            ..Default::default()
        },
        future,
    )
    .await
}

/// Returns the explicit ambient [`IoOwner`] set via [`with_io_owner`], if any.
pub fn current_io_owner() -> Option<IoOwner> {
    super::with_active_io_context(|ctx| ctx.owner).flatten()
}

fn current_read_io_scope() -> Option<u64> {
    super::with_active_io_context(|ctx| ctx.read_scope).flatten()
}

pub fn cpu_owner_label() -> &'static str {
    match owner() {
        IoOwner::HotQuery => "hot_query",
        IoOwner::QuietQuery => "quiet_query",
        IoOwner::PointRead => "point_read",
        IoOwner::Publication => "publication",
        IoOwner::CheckpointBuild => "checkpoint_build",
        IoOwner::IndexingVisit => "indexing_visit",
        IoOwner::WriteRequest => "write_request",
        IoOwner::ManifestSelection => "manifest_selection",
        IoOwner::CompactionSelection => "compaction_selection",
        IoOwner::Cleanup => "cleanup",
        IoOwner::Unclassified => "unclassified",
    }
}

fn owner() -> IoOwner {
    let context = current_transport_context();
    match context.root_operation {
        Some("manifest_selection") => IoOwner::ManifestSelection,
        Some("compaction_selection" | "compaction_claim_release") => IoOwner::CompactionSelection,
        Some("cleanup") => IoOwner::Cleanup,
        _ if context.publication_scope_id.is_some() => IoOwner::Publication,
        _ => super::with_active_io_context(|ctx| {
            if ctx.checkpoint_build.is_some() {
                IoOwner::CheckpointBuild
            } else {
                ctx.owner.unwrap_or(IoOwner::Unclassified)
            }
        })
        .unwrap_or(IoOwner::Unclassified),
    }
}

#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct Held {
    pub pending: usize,
    pub active: usize,
    pub acquiring_active: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Refusal {
    pub requester: IoOwner,
    pub read_scope: Option<u64>,
    pub root_scope: Option<u64>,
    pub publication_scope: Option<u64>,
    pub holders: BTreeMap<IoOwner, Held>,
    pub pending_used: usize,
    pub active_used: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckpointAdmissionSample {
    pub tenant: String,
    pub operation: &'static str,
    pub build_scope: Option<u64>,
    pub waiter_operation: Option<&'static str>,
    pub waiter_build_scope: Option<u64>,
    pub outcome: &'static str,
    pub pending_used: usize,
    pub active_used: usize,
    pub holders: BTreeMap<IoOwner, Held>,
}

#[derive(Debug, Default)]
pub(super) struct TraceState {
    held: BTreeMap<IoOwner, Held>,
    refusals: Vec<Refusal>,
    dropped: usize,
    checkpoint: Vec<CheckpointAdmissionSample>,
    checkpoint_dropped: usize,
    checkpoint_waiter: Option<(&'static str, Option<u64>)>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct AdmissionTrace(pub(super) Option<Arc<Mutex<TraceState>>>);

impl AdmissionTrace {
    pub(super) fn enabled() -> Self {
        Self(Some(Arc::default()))
    }

    pub(super) fn pending<P>(&self, permit: P) -> Tracked<P> {
        Tracked {
            permit,
            _marker: self.enter(Position::Pending),
        }
    }

    pub(super) fn acquiring_active(&self) -> Option<Marker> {
        self.enter(Position::AcquiringActive)
    }

    pub(super) fn acquired<P>(permit: P, mut acquiring: Option<Marker>) -> Tracked<P> {
        if let Some(marker) = &mut acquiring {
            let mut state = marker.state.lock().unwrap();
            let held = state.held.get_mut(&marker.owner).unwrap();
            held.acquiring_active -= 1;
            held.active += 1;
            marker.position = Position::Active;
        }
        Tracked {
            permit,
            _marker: acquiring,
        }
    }

    fn enter(&self, position: Position) -> Option<Marker> {
        self.0.as_ref().map(|state| {
            let owner = owner();
            let mut locked = state.lock().unwrap();
            *position.count(locked.held.entry(owner).or_default()) += 1;
            Marker {
                state: state.clone(),
                owner,
                position,
            }
        })
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn checkpoint_waiter(&self, operation: &'static str) -> Option<WaiterMarker> {
        let state = self.0.as_ref()?;
        let scope =
            super::with_active_io_context(|ctx| ctx.checkpoint_build.as_ref().map(|(_, s)| *s))
                .flatten();
        state.lock().unwrap().checkpoint_waiter = Some((operation, scope));
        Some(WaiterMarker(state.clone()))
    }

    pub(super) fn checkpoint_pressure(
        &self,
        operation: &'static str,
        outcome: &'static str,
        used: impl FnOnce() -> (usize, usize),
    ) {
        if let Some(state) = &self.0 {
            let mut state = state.lock().unwrap();
            if state.checkpoint.len() >= 512 {
                state.checkpoint_dropped += 1;
                return;
            }
            let (pending_used, active_used) = used();
            let (tenant, build_scope) =
                super::with_active_io_context(|ctx| {
                    let tenant = ctx
                    .wal_retirement
                    .as_ref()
                    .map(|(id, _)| id.tenant.clone())
                    .or_else(|| ctx.checkpoint_build.as_ref().map(|(id, _)| id.tenant.clone()))
                    .expect(
                        "checkpoint pressure requires wal_retirement or checkpoint_build context",
                    );
                    let build_scope = ctx.checkpoint_build.as_ref().map(|(_, s)| *s);
                    (tenant, build_scope)
                })
                .expect("checkpoint pressure requires active ACTIVE_IO_CONTEXT");
            let holders = state.held.clone();
            let waiter = state.checkpoint_waiter;
            state.checkpoint.push(CheckpointAdmissionSample {
                build_scope,
                waiter_operation: waiter.map(|(operation, _)| operation),
                waiter_build_scope: waiter.and_then(|(_, scope)| scope),
                tenant,
                operation,
                outcome,
                pending_used,
                active_used,
                holders,
            });
        }
    }

    pub(super) fn take_checkpoint_samples(&self) -> (Vec<CheckpointAdmissionSample>, usize) {
        let Some(state) = &self.0 else {
            return (Vec::new(), 0);
        };
        let mut state = state.lock().unwrap();
        (
            std::mem::take(&mut state.checkpoint),
            std::mem::take(&mut state.checkpoint_dropped),
        )
    }

    pub(super) fn refused(&self, used: impl FnOnce() -> (usize, usize)) {
        if let Some(state) = &self.0 {
            let mut state = state.lock().unwrap();
            if state.refusals.len() == 256 {
                state.dropped += 1;
                return;
            }
            let context = current_transport_context();
            let (pending_used, active_used) = used();
            let sample = Refusal {
                requester: owner(),
                read_scope: current_read_io_scope(),
                root_scope: context.root_operation.and(context.scope_id),
                publication_scope: context.publication_scope_id,
                holders: state.held.clone(),
                pending_used,
                active_used,
            };
            state.refusals.push(sample);
        }
    }

    pub(super) fn snapshot(&self) -> Option<(Vec<Refusal>, usize)> {
        let locked = self.0.as_ref()?.lock().unwrap();
        Some((locked.refusals.clone(), locked.dropped))
    }
}

#[derive(Debug, Clone, Copy)]
enum Position {
    Active,
    Pending,
    AcquiringActive,
}

impl Position {
    fn count(self, held: &mut Held) -> &mut usize {
        match self {
            Self::Active => &mut held.active,
            Self::Pending => &mut held.pending,
            Self::AcquiringActive => &mut held.acquiring_active,
        }
    }
}

pub(super) struct WaiterMarker(Arc<Mutex<TraceState>>);

impl Drop for WaiterMarker {
    fn drop(&mut self) {
        self.0.lock().unwrap().checkpoint_waiter = None;
    }
}

#[derive(Debug)]
pub(super) struct Marker {
    state: Arc<Mutex<TraceState>>,
    owner: IoOwner,
    position: Position,
}

impl Drop for Marker {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        let held = state.held.get_mut(&self.owner).unwrap();
        *self.position.count(held) -= 1;
    }
}

#[derive(Debug)]
pub(crate) struct Tracked<P> {
    permit: P,
    _marker: Option<Marker>,
}

impl<P> std::ops::Deref for Tracked<P> {
    type Target = P;
    fn deref(&self) -> &P {
        &self.permit
    }
}
