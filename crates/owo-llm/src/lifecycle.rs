//! Idle thresholds for the 3-state RAM lifecycle (`Active -> Standby -> DeepSleep`). The live app
//! owns the timers (`owo-app` `poll_idle_ram_lifecycle`); each backend's `enter_standby` /
//! `enter_deep_sleep` / `ensure_active` does the reclaiming.

use crate::error::{LlmError, LlmResult};

/// Apple Silicon virtual memory page size (`16,384` bytes = 16 KiB).
///
/// `madvise` works in whole pages; 4 KiB rounding would split Apple Silicon pages.
pub const APPLE_SILICON_PAGE_SIZE: usize = 16_384;

/// Default idle threshold before transitioning `Active -> Standby` (`90` seconds).
///
/// Long enough to span pauses between dictations, so back-to-back turns never reload.
pub const DEFAULT_STANDBY_IDLE_MS: u64 = 90_000;

/// Default idle threshold before transitioning `Standby -> DeepSleep` (`5` minutes).
///
/// After this long idle the weights are dropped entirely and the next turn pays a full reload.
pub const DEFAULT_DEEP_SLEEP_IDLE_MS: u64 = 300_000;

/// Configuration thresholds for 3-state RAM lifecycle transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LifecycleConfig {
    /// Milliseconds of idle time before entering [`crate::RamState::Standby`] (default `90_000`).
    pub standby_after_ms: u64,
    /// Milliseconds of idle time before entering [`crate::RamState::DeepSleep`] (default `300_000`).
    pub deep_sleep_after_ms: u64,
}

impl Default for LifecycleConfig {
    /// [`DEFAULT_STANDBY_IDLE_MS`] and [`DEFAULT_DEEP_SLEEP_IDLE_MS`]; always passes
    /// [`LifecycleConfig::validate`].
    fn default() -> Self {
        Self {
            standby_after_ms: DEFAULT_STANDBY_IDLE_MS,
            deep_sleep_after_ms: DEFAULT_DEEP_SLEEP_IDLE_MS,
        }
    }
}

impl LifecycleConfig {
    /// Validates threshold ordering (`0 < standby_after_ms < deep_sleep_after_ms`).
    ///
    /// Fails with [`LlmError::InvalidConfig`] (`lifecycle_thresholds`) when the order breaks.
    pub fn validate(&self) -> LlmResult<()> {
        if self.standby_after_ms == 0 || self.standby_after_ms >= self.deep_sleep_after_ms {
            return Err(LlmError::InvalidConfig {
                field: "lifecycle_thresholds",
                reason: format!(
                    "expected 0 < standby_after_ms ({}) < deep_sleep_after_ms ({})",
                    self.standby_after_ms, self.deep_sleep_after_ms
                ),
            });
        }
        Ok(())
    }
}
