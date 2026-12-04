//! Silent-zero `kTCCServiceAudioCapture` permission detector (`TapPermissionMonitor`).
//!
//! macOS returns `noErr` (`0`) from `AudioHardwareCreateProcessTap`,
//! `AudioHardwareCreateAggregateDevice`, and `AudioDeviceStart` even when
//! `kTCCServiceAudioCapture` is denied (or `NSAudioCaptureUsageDescription` is missing),
//! silently delivering all-zero buffers to the IOProc.
//!
//! `TapPermissionMonitor` cross-checks `Ch1` RMS energy against whether any tapped
//! process reports `kAudioProcessPropertyIsRunningOutput == 1`. It emits
//! [`PermissionCheckOutcome::Denied`] only after a sustained window (`1.5–2.0 s` default)
//! of all-zero `Ch1` frames while at least one tapped process is actively outputting audio,
//! and resets immediately when output is quiet (`IsRunningOutput == 0`) or non-zero audio arrives.

use owo_audio::rms_vdsp;

use crate::config::PermissionMonitorConfig;
use crate::error::{AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH, MeetingError, MeetingResult};

/// Result of evaluating one `Ch1 (Others)` audio chunk against [`TapPermissionMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionCheckOutcome {
    /// Normal operation: either audio is non-zero, no tapped process is outputting audio,
    /// or the sustained-zero window has not yet elapsed.
    Ok,
    /// Sustained all-zero `Ch1` frames observed while at least one tapped process reports
    /// `kAudioProcessPropertyIsRunningOutput == 1`. Emitted once per denial episode until
    /// non-zero audio recovers.
    Denied {
        /// Cumulative milliseconds of consecutive all-zero `Ch1` frames during active output.
        sustained_zero_ms: u64,
        /// System Settings path for granting `System Audio Recording Only`.
        settings_path: &'static str,
    },
    /// Non-zero `Ch1` audio resumed after a previous `Denied` alert.
    Recovered,
}

/// Stateful detector for the macOS Core Audio Process Tap silent-zero TCC failure mode.
#[derive(Debug, Clone)]
pub struct TapPermissionMonitor {
    config: PermissionMonitorConfig,
    sustained_zero_us: u64,
    denied_emitted: bool,
}

impl TapPermissionMonitor {
    /// Creates a validated [`TapPermissionMonitor`].
    pub fn new(config: PermissionMonitorConfig) -> MeetingResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            sustained_zero_us: 0,
            denied_emitted: false,
        })
    }

    /// Evaluates one `Ch1` mono PCM slice sampled at `sample_rate_hz` alongside whether
    /// any tapped process currently reports `kAudioProcessPropertyIsRunningOutput == 1`.
    pub fn observe(
        &mut self,
        ch1_samples: &[f32],
        sample_rate_hz: u32,
        any_tapped_process_running_output: bool,
    ) -> MeetingResult<PermissionCheckOutcome> {
        if sample_rate_hz == 0 {
            return Err(MeetingError::InvalidConfig {
                field: "sample_rate_hz",
                reason: "sample rate must be non-zero".to_owned(),
            });
        }
        if ch1_samples.is_empty() {
            return Ok(PermissionCheckOutcome::Ok);
        }
        if ch1_samples.iter().any(|s| !s.is_finite()) {
            return Err(MeetingError::NonFiniteSample {
                context: "TapPermissionMonitor::observe",
            });
        }

        let rms = rms_vdsp(ch1_samples);
        let is_silent_zero = rms <= self.config.zero_rms_threshold;

        if !is_silent_zero {
            self.sustained_zero_us = 0;
            if self.denied_emitted {
                self.denied_emitted = false;
                return Ok(PermissionCheckOutcome::Recovered);
            }
            return Ok(PermissionCheckOutcome::Ok);
        }

        if !any_tapped_process_running_output {
            // Quiet meeting: no tapped process is outputting audio, so zeros are legitimate.
            self.sustained_zero_us = 0;
            return Ok(PermissionCheckOutcome::Ok);
        }

        let chunk_us = samples_to_micros(ch1_samples.len(), sample_rate_hz)?;
        self.sustained_zero_us = self.sustained_zero_us.saturating_add(chunk_us);

        let threshold_us = self.config.sustained_zero_window_ms.saturating_mul(1_000);
        if self.sustained_zero_us >= threshold_us && !self.denied_emitted {
            self.denied_emitted = true;
            return Ok(PermissionCheckOutcome::Denied {
                sustained_zero_ms: self.sustained_zero_us / 1_000,
                settings_path: AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH,
            });
        }

        Ok(PermissionCheckOutcome::Ok)
    }

    /// Converts a [`PermissionCheckOutcome::Denied`] into a typed [`MeetingError`].
    pub fn into_error(outcome: PermissionCheckOutcome) -> MeetingResult<()> {
        if let PermissionCheckOutcome::Denied {
            sustained_zero_ms,
            settings_path,
        } = outcome
        {
            return Err(MeetingError::AudioCapturePermissionDenied {
                sustained_zero_ms,
                settings_path,
            });
        }
        Ok(())
    }

    /// Returns cumulative sustained zero duration in milliseconds during active output.
    #[must_use]
    pub fn sustained_zero_ms(&self) -> u64 {
        self.sustained_zero_us / 1_000
    }

    /// Returns `true` if a permission-denied alert is currently latched.
    #[must_use]
    pub fn is_denied(&self) -> bool {
        self.denied_emitted
    }

    /// Resets accumulated zero-window state.
    pub fn reset(&mut self) {
        self.sustained_zero_us = 0;
        self.denied_emitted = false;
    }
}

fn samples_to_micros(sample_count: usize, sample_rate_hz: u32) -> MeetingResult<u64> {
    let us =
        (sample_count as u128)
            .checked_mul(1_000_000)
            .ok_or(MeetingError::ArithmeticOverflow {
                context: "TapPermissionMonitor::samples_to_micros",
            })?
            / u128::from(sample_rate_hz);
    u64::try_from(us).map_err(|_| MeetingError::ArithmeticOverflow {
        context: "TapPermissionMonitor::samples_to_micros u64 conversion",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triggers_after_sustained_zero_window_when_process_is_running_output() -> MeetingResult<()> {
        let cfg = PermissionMonitorConfig {
            sustained_zero_window_ms: 1_500,
            zero_rms_threshold: 1e-6,
        };
        let mut monitor = TapPermissionMonitor::new(cfg)?;
        let zero_chunk_100ms = vec![0.0_f32; 1_600]; // 100 ms @ 16 kHz

        // First 14 chunks (1,400 ms) must not trigger yet.
        for _ in 0..14 {
            assert_eq!(
                monitor.observe(&zero_chunk_100ms, 16_000, true)?,
                PermissionCheckOutcome::Ok
            );
        }
        assert!(!monitor.is_denied());

        // 15th chunk hits 1,500 ms -> emits Denied once.
        let outcome = monitor.observe(&zero_chunk_100ms, 16_000, true)?;
        assert_eq!(
            outcome,
            PermissionCheckOutcome::Denied {
                sustained_zero_ms: 1_500,
                settings_path: AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH,
            }
        );
        assert!(monitor.is_denied());
        assert!(matches!(
            TapPermissionMonitor::into_error(outcome),
            Err(MeetingError::AudioCapturePermissionDenied {
                sustained_zero_ms: 1_500,
                ..
            })
        ));

        // Subsequent zero chunks do not spam duplicate alerts while latched.
        assert_eq!(
            monitor.observe(&zero_chunk_100ms, 16_000, true)?,
            PermissionCheckOutcome::Ok
        );

        // Non-zero audio clears the latch and reports recovery.
        let live_chunk = vec![0.05_f32; 1_600];
        assert_eq!(
            monitor.observe(&live_chunk, 16_000, true)?,
            PermissionCheckOutcome::Recovered
        );
        assert!(!monitor.is_denied());
        assert_eq!(monitor.sustained_zero_ms(), 0);
        Ok(())
    }

    #[test]
    fn never_false_triggers_when_no_tapped_process_is_running_output() -> MeetingResult<()> {
        let cfg = PermissionMonitorConfig {
            sustained_zero_window_ms: 1_500,
            zero_rms_threshold: 1e-6,
        };
        let mut monitor = TapPermissionMonitor::new(cfg)?;
        let zero_chunk_100ms = vec![0.0_f32; 1_600];

        // 5 seconds of silence during a quiet meeting (IsRunningOutput == 0).
        for _ in 0..50 {
            assert_eq!(
                monitor.observe(&zero_chunk_100ms, 16_000, false)?,
                PermissionCheckOutcome::Ok
            );
        }
        assert!(!monitor.is_denied());
        assert_eq!(monitor.sustained_zero_ms(), 0);
        Ok(())
    }

    #[test]
    fn resets_accumulator_on_intermittent_non_zero_audio_or_output_pause() -> MeetingResult<()> {
        let cfg = PermissionMonitorConfig {
            sustained_zero_window_ms: 1_600,
            zero_rms_threshold: 1e-6,
        };
        let mut monitor = TapPermissionMonitor::new(cfg)?;
        let zero_chunk = vec![0.0_f32; 1_600];
        let speech_chunk = vec![0.02_f32; 1_600];

        // 1.2 s of zeros, then 100 ms of real audio -> resets counter.
        for _ in 0..12 {
            assert_eq!(
                monitor.observe(&zero_chunk, 16_000, true)?,
                PermissionCheckOutcome::Ok
            );
        }
        assert_eq!(
            monitor.observe(&speech_chunk, 16_000, true)?,
            PermissionCheckOutcome::Ok
        );
        assert_eq!(monitor.sustained_zero_ms(), 0);

        // 1.2 s of zeros, then output stops -> resets counter.
        for _ in 0..12 {
            assert_eq!(
                monitor.observe(&zero_chunk, 16_000, true)?,
                PermissionCheckOutcome::Ok
            );
        }
        assert_eq!(
            monitor.observe(&zero_chunk, 16_000, false)?,
            PermissionCheckOutcome::Ok
        );
        assert_eq!(monitor.sustained_zero_ms(), 0);
        assert!(!monitor.is_denied());
        Ok(())
    }

    #[test]
    fn rejects_non_finite_samples() -> MeetingResult<()> {
        let mut monitor = TapPermissionMonitor::new(PermissionMonitorConfig::default())?;
        let bad = [0.0_f32, f32::NAN, 0.0];
        assert!(matches!(
            monitor.observe(&bad, 16_000, true),
            Err(MeetingError::NonFiniteSample { .. })
        ));
        Ok(())
    }
}
