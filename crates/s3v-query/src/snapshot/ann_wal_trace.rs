//! Bounded diagnostics for an explicitly scoped foreground read. Positions are
//! offsets in the selected suffix and contain no index or object identifiers.
use serde::Serialize;
use std::{cell::RefCell, future::Future, time::Instant};

const LIMIT: usize = 96;

#[derive(Default, Serialize)]
pub struct AnnWalGroupTrace {
    pub groups: Vec<Group>,
    pub dropped: usize,
}

#[derive(Serialize)]
pub struct Group {
    pub first_batch: usize,
    pub batches: usize,
    pub role: &'static str,
    pub wait_us: u128,
    pub work_us: u128,
    pub verified_at_us: Option<u128>,
}

tokio::task_local! {
    static TRACE: (Instant, RefCell<AnnWalGroupTrace>);
}

pub async fn with_ann_wal_group_trace<F: Future>(run: F) -> (F::Output, AnnWalGroupTrace) {
    TRACE
        .scope((Instant::now(), RefCell::default()), async {
            let value = run.await;
            (value, TRACE.with(|(_, state)| state.take()))
        })
        .await
}

pub(super) struct GroupTimer {
    first: usize,
    len: usize,
    started: Instant,
    acquired: Option<Instant>,
    role: &'static str,
    verified: bool,
}

impl GroupTimer {
    pub(super) fn start(first: usize, len: usize) -> Option<Self> {
        TRACE
            .try_with(|(_, trace)| {
                if trace.borrow().groups.len() >= LIMIT {
                    trace.borrow_mut().dropped += 1;
                    None
                } else {
                    Some(Self {
                        first,
                        len,
                        started: Instant::now(),
                        acquired: None,
                        role: "waiting",
                        verified: false,
                    })
                }
            })
            .ok()
            .flatten()
    }

    pub(super) fn acquired(&mut self) {
        self.acquired = Some(Instant::now());
    }
    pub(super) fn role(&mut self, role: &'static str) {
        self.role = role;
    }
    pub(super) fn verified(&mut self) {
        self.verified = true;
    }
}

impl Drop for GroupTimer {
    fn drop(&mut self) {
        let end = Instant::now();
        let _ = TRACE.try_with(|(start, state)| {
            let split = self.acquired.unwrap_or(end);
            let mut trace = state.borrow_mut();
            if trace.groups.len() >= LIMIT {
                trace.dropped += 1;
                return;
            }
            trace.groups.push(Group {
                first_batch: self.first,
                batches: self.len,
                role: self.role,
                wait_us: (split - self.started).as_micros(),
                work_us: (end - split).as_micros(),
                verified_at_us: self.verified.then(|| (end - *start).as_micros()),
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ann_group_trace_is_bounded_and_distinguishes_incomplete_delivery() {
        assert!(GroupTimer::start(0, 1).is_none());
        let (_, trace) = with_ann_wal_group_trace(async {
            // A cancelled waiter never verifies anything. The following loader does.
            drop(GroupTimer::start(0, 1).unwrap());
            for i in 1..=LIMIT + 4 {
                if let Some(mut timer) = GroupTimer::start(i, 1) {
                    timer.acquired();
                    timer.role("loader");
                    timer.verified();
                }
            }
        })
        .await;
        assert_eq!((trace.groups.len(), trace.dropped), (LIMIT, 5));
        assert_eq!(trace.groups[0].role, "waiting");
        assert!(trace.groups[0].verified_at_us.is_none());
        assert!(
            trace.groups[1..]
                .iter()
                .all(|g| g.role == "loader" && g.verified_at_us.is_some())
        );
        assert!(
            trace.groups[1..]
                .windows(2)
                .all(|p| p[0].verified_at_us <= p[1].verified_at_us)
        );
        assert!(GroupTimer::start(0, 1).is_none());
    }
}
