//! Audio capture, Bluetooth guard, buffer sizing, and lifecycle configuration.

use crate::error::{AudioError, AudioResult};

/// Canonical downstream sample rate required by OwO Speak VAD and ASR engines (16 kHz).
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;

/// Canonical native Apple Silicon hardware capture rate for the 3:1 FIR fast path (48 kHz).
pub const FAST_PATH_INPUT_RATE_HZ: u32 = 48_000;

/// Minimum supported hardware capture sample rate (8 kHz prevents degenerate resampler ratios).
pub const MIN_INPUT_SAMPLE_RATE_HZ: u32 = 8_000;

/// Maximum supported hardware capture sample rate (192 kHz covers studio USB interfaces).
pub const MAX_INPUT_SAMPLE_RATE_HZ: u32 = 192_000;

/// Default Tier-1 `rtrb` SPSC transfer ring capacity in mono `f32` samples
/// (32768 samples = ~682.7 ms at 48 kHz, comfortably absorbing scheduling jitter and
/// context-extraction overlap without heap growth or drops).
pub const DEFAULT_TRANSFER_RING_CAPACITY: usize = 32_768;

/// Minimum allowed Tier-1 SPSC transfer ring capacity in samples (4096 = ~85 ms at 48 kHz).
pub const MIN_TRANSFER_RING_CAPACITY: usize = 4_096;

/// Maximum allowed Tier-1 SPSC transfer ring capacity in samples (65536 = ~1.36 s at 48 kHz).
pub const MAX_TRANSFER_RING_CAPACITY: usize = 65_536;

/// Default HUD meter ring capacity in frames (64 frames = ~533 ms at 120 Hz).
pub const DEFAULT_METER_RING_CAPACITY: usize = 64;

/// Minimum allowed HUD meter ring capacity in frames.
pub const MIN_METER_RING_CAPACITY: usize = 8;

/// Maximum allowed HUD meter ring capacity in frames.
pub const MAX_METER_RING_CAPACITY: usize = 512;

/// Default maximum frames per AUHAL slice (`4096` guarantees the IOProc scratch buffer
/// never underflows even if CoreAudio transiently grants a larger device slice).
pub const DEFAULT_MAX_FRAMES_PER_SLICE: u32 = 4_096;

/// Requested CoreAudio hardware IO buffer frame size (`kAudioDevicePropertyBufferFrameSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RequestedBufferFrames {
    /// 128 frames (~2.67 ms at 48 kHz): lowest latency for push-to-talk dictation.
    #[default]
    Frames128,
    /// 256 frames (~5.33 ms at 48 kHz): lower interrupt wakeup rate with sub-6 ms latency.
    Frames256,
}

impl RequestedBufferFrames {
    /// Returns the requested frame count as `u32`.
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Frames128 => 128,
            Self::Frames256 => 256,
        }
    }
}

/// CoreAudio capture stream lifecycle mode balancing wake latency against the macOS orange mic dot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureMode {
    /// Keeps AUHAL open continuously for 0 ms wake latency and an active 500 ms Pre-Roll Ring.
    #[default]
    AlwaysWarm,
    /// Privacy mode: starts AUHAL only when a dictation hotkey fires to avoid a persistent
    /// macOS menu bar orange microphone indicator.
    OnDemand,
}

/// Policy controlling Bluetooth/AirPods microphone selection to protect stereo A2DP playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BluetoothPolicy {
    /// When `false` (default), Bluetooth/BluetoothLE input devices are never auto-pinned;
    /// capture falls back to the best built-in or wired USB microphone so AirPods stay on A2DP.
    pub allow_bluetooth_mic: bool,
}

/// Validated configuration for `owo-audio` capture and DSP pipeline startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioConfig {
    /// Requested hardware buffer frame size (`128` or `256`).
    pub buffer_frames: RequestedBufferFrames,
    /// Capture lifecycle mode (`AlwaysWarm` vs `OnDemand` privacy mode).
    pub capture_mode: CaptureMode,
    /// Bluetooth/AirPods A2DP protection policy.
    pub bluetooth_policy: BluetoothPolicy,
    /// Tier-1 `rtrb` SPSC sample ring capacity (4096..=65536 mono `f32` samples).
    pub transfer_ring_capacity: usize,
    /// Lock-free 120 Hz HUD meter ring capacity (8..=512 frames).
    pub meter_ring_capacity: usize,
    /// Maximum frames per AUHAL render slice (`>= buffer_frames`).
    pub max_frames_per_slice: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            buffer_frames: RequestedBufferFrames::default(),
            capture_mode: CaptureMode::default(),
            bluetooth_policy: BluetoothPolicy::default(),
            transfer_ring_capacity: DEFAULT_TRANSFER_RING_CAPACITY,
            meter_ring_capacity: DEFAULT_METER_RING_CAPACITY,
            max_frames_per_slice: DEFAULT_MAX_FRAMES_PER_SLICE,
        }
    }
}

impl AudioConfig {
    /// Validates all fields before any CoreAudio or memory allocation occurs (`PROG-075`).
    pub fn validate(&self) -> AudioResult<()> {
        if !(MIN_TRANSFER_RING_CAPACITY..=MAX_TRANSFER_RING_CAPACITY)
            .contains(&self.transfer_ring_capacity)
        {
            return Err(AudioError::InvalidConfig {
                field: "transfer_ring_capacity",
                reason: format!(
                    "{} must be in {}..={}",
                    self.transfer_ring_capacity,
                    MIN_TRANSFER_RING_CAPACITY,
                    MAX_TRANSFER_RING_CAPACITY
                ),
            });
        }
        if !(MIN_METER_RING_CAPACITY..=MAX_METER_RING_CAPACITY).contains(&self.meter_ring_capacity)
        {
            return Err(AudioError::InvalidConfig {
                field: "meter_ring_capacity",
                reason: format!(
                    "{} must be in {}..={}",
                    self.meter_ring_capacity, MIN_METER_RING_CAPACITY, MAX_METER_RING_CAPACITY
                ),
            });
        }
        if self.max_frames_per_slice < self.buffer_frames.as_u32() {
            return Err(AudioError::InvalidConfig {
                field: "max_frames_per_slice",
                reason: format!(
                    "{} must be >= requested buffer_frames ({})",
                    self.max_frames_per_slice,
                    self.buffer_frames.as_u32()
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid_and_protects_bluetooth_a2dp() -> AudioResult<()> {
        let cfg = AudioConfig::default();
        cfg.validate()?;
        assert_eq!(cfg.buffer_frames.as_u32(), 128);
        assert_eq!(cfg.capture_mode, CaptureMode::AlwaysWarm);
        assert_eq!(cfg.transfer_ring_capacity, 32_768);
        assert!(!cfg.bluetooth_policy.allow_bluetooth_mic);
        Ok(())
    }

    #[test]
    fn config_rejects_out_of_bounds_ring_capacities_and_slice_size() {
        let low_transfer = AudioConfig {
            transfer_ring_capacity: MIN_TRANSFER_RING_CAPACITY - 1,
            ..AudioConfig::default()
        };
        assert!(matches!(
            low_transfer.validate(),
            Err(AudioError::InvalidConfig {
                field: "transfer_ring_capacity",
                ..
            })
        ));

        let high_transfer = AudioConfig {
            transfer_ring_capacity: MAX_TRANSFER_RING_CAPACITY + 1,
            ..AudioConfig::default()
        };
        assert!(matches!(
            high_transfer.validate(),
            Err(AudioError::InvalidConfig {
                field: "transfer_ring_capacity",
                ..
            })
        ));

        let low_meter = AudioConfig {
            meter_ring_capacity: MIN_METER_RING_CAPACITY - 1,
            ..AudioConfig::default()
        };
        assert!(matches!(
            low_meter.validate(),
            Err(AudioError::InvalidConfig {
                field: "meter_ring_capacity",
                ..
            })
        ));

        let small_slice = AudioConfig {
            buffer_frames: RequestedBufferFrames::Frames256,
            max_frames_per_slice: 128,
            ..AudioConfig::default()
        };
        assert!(matches!(
            small_slice.validate(),
            Err(AudioError::InvalidConfig {
                field: "max_frames_per_slice",
                ..
            })
        ));
    }
}
