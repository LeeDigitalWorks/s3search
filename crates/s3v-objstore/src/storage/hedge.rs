use std::time::Duration;

pub(super) const MIN_IMMUTABLE_HEDGE_DELAY: Duration = Duration::from_millis(20);
const HEDGE_BUCKET_SCALE: u64 = 10;
const HEDGE_INITIAL_BURST_UNITS: u64 = 20;
const HEDGE_MAX_UNITS: u64 = 20;
pub(super) const SLOWDOWN_COOLDOWN: Duration = Duration::from_secs(5);
/// Skip speculative hedges for large objects (>256 KiB) to avoid duplicate tail bandwidth saturation.
pub(super) const MAX_HEDGE_OBJECT_BYTES: u64 = 256 * 1024;
/// Delay slightly longer and require >= 50% active pool headroom for medium objects (>64 KiB).
pub(super) const HEDGE_LARGE_OBJECT_BYTES: u64 = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HedgeOutcome {
    Won,
    Lost,
    SuppressedBudget,
    SuppressedSlowdown,
    SuppressedPermit,
}

impl HedgeOutcome {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Won => "won",
            Self::Lost => "lost",
            Self::SuppressedBudget => "suppressed_budget",
            Self::SuppressedSlowdown => "suppressed_slowdown",
            Self::SuppressedPermit => "suppressed_permit",
        }
    }
}

#[derive(Debug)]
struct HedgeState {
    budget_units: u64,
    cooldown_until: Option<tokio::time::Instant>,
}

#[derive(Debug)]
pub(super) struct ImmutableHedgePolicy {
    state: std::sync::Mutex<HedgeState>,
}

impl Default for ImmutableHedgePolicy {
    fn default() -> Self {
        Self {
            state: std::sync::Mutex::new(HedgeState {
                budget_units: HEDGE_INITIAL_BURST_UNITS,
                cooldown_until: None,
            }),
        }
    }
}

impl ImmutableHedgePolicy {
    pub(super) fn effective_delay(
        &self,
        base_delay: Duration,
        expected_bytes: Option<u64>,
    ) -> Option<Duration> {
        if let Some(bytes) = expected_bytes {
            if bytes > MAX_HEDGE_OBJECT_BYTES {
                return None;
            }
            if bytes > HEDGE_LARGE_OBJECT_BYTES {
                return Some(base_delay.saturating_mul(2));
            }
        }
        Some(base_delay)
    }

    pub(super) fn has_permit_headroom(
        &self,
        available_permits: usize,
        io_capacity: usize,
        expected_bytes: Option<u64>,
    ) -> bool {
        let min_headroom = if io_capacity >= 4 { 2 } else { 1 };
        if available_permits < min_headroom {
            return false;
        }
        if expected_bytes.is_some_and(|bytes| bytes > HEDGE_LARGE_OBJECT_BYTES)
            && available_permits.saturating_mul(2) < io_capacity
        {
            return false;
        }
        true
    }

    pub(super) fn record_eligible(&self) {
        let mut state = self.state.lock().unwrap();
        state.budget_units = (state.budget_units + 1).min(HEDGE_MAX_UNITS);
    }

    pub(super) fn try_consume_hedge(&self) -> std::result::Result<(), HedgeOutcome> {
        let mut state = self.state.lock().unwrap();
        if let Some(until) = state.cooldown_until {
            if tokio::time::Instant::now() < until {
                return Err(HedgeOutcome::SuppressedSlowdown);
            }
            state.cooldown_until = None;
        }
        if state.budget_units < HEDGE_BUCKET_SCALE {
            return Err(HedgeOutcome::SuppressedBudget);
        }
        state.budget_units -= HEDGE_BUCKET_SCALE;
        Ok(())
    }

    pub(super) fn refund_hedge(&self) {
        let mut state = self.state.lock().unwrap();
        state.budget_units = (state.budget_units + HEDGE_BUCKET_SCALE).min(HEDGE_MAX_UNITS);
    }

    pub(super) fn trigger_slowdown(&self, cooldown: Duration) {
        let until = tokio::time::Instant::now() + cooldown;
        let mut state = self.state.lock().unwrap();
        state.cooldown_until = Some(match state.cooldown_until {
            Some(existing) if existing > until => existing,
            _ => until,
        });
    }
}

pub(super) fn is_slowdown_error(error: &object_store::Error) -> bool {
    let text = error.to_string().to_ascii_lowercase();
    text.contains("slowdown")
        || text.contains("slow down")
        || text.contains("503")
        || text.contains("429")
        || text.contains("too many requests")
        || text.contains("throttl")
}
