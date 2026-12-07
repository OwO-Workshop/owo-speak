//! Validated configuration types for dual-channel Meeting Mode (`owo-meeting`).
//!
//! Meeting Mode uses zero LLM weights (`0 MB` LLM RAM), produces raw timestamped
//! `Me` / `Others` transcripts directly from a single shared `AsrBackend`, and never
//! persists raw meeting audio or plaintext transcript files to disk.

use owo_asr::{HotwordHints, MAX_LANGUAGE_TAG_BYTES, MAX_SEGMENT_DURATION_SECS};

use crate::diarizer::DiarizerConfig;
use crate::error::{MeetingError, MeetingResult};

/// Default sustained all-zero window (1.8 s) before [`crate::TapPermissionMonitor`] flags
/// `kTCCServiceAudioCapture` as denied when tapped processes report active audio output.
pub const DEFAULT_PERMISSION_ZERO_WINDOW_MS: u64 = 1_800;

/// Minimum configurable sustained zero window for silent-zero permission detection (500 ms).
pub const MIN_PERMISSION_ZERO_WINDOW_MS: u64 = 500;

/// Maximum configurable sustained zero window for silent-zero permission detection (10 s).
pub const MAX_PERMISSION_ZERO_WINDOW_MS: u64 = 10_000;

/// Default RMS floor below which a `Ch1` tap frame is classified as digital zero.
pub const DEFAULT_ZERO_RMS_THRESHOLD: f32 = 1e-6;

/// Default minimum acoustic speaker-to-mic lag searched by [`crate::SpeakerBleedGate`] (10 ms).
pub const DEFAULT_BLEED_MIN_LAG_MS: u32 = 10;

/// Default maximum acoustic speaker-to-mic lag searched by [`crate::SpeakerBleedGate`] (80 ms).
pub const DEFAULT_BLEED_MAX_LAG_MS: u32 = 80;

/// Hard upper bound on bleed delay-line lag in milliseconds (150 ms).
pub const MAX_BLEED_LAG_MS: u32 = 150;

/// Default normalized cross-correlation threshold for acoustic speaker bleed detection.
pub const DEFAULT_BLEED_CORRELATION_THRESHOLD: f32 = 0.45;

/// Default double-talk energy ratio ceiling (`ch0_rms / predicted_bleed_rms`).
///
/// When near-field `Me` speech overlaps speaker playback, `Ch0` energy rises well above
/// the linear echo component predicted by `Ch1`, bypassing the acoustic gate so real
/// simultaneous speech is preserved.
pub const DEFAULT_BLEED_DOUBLE_TALK_RATIO: f32 = 1.65;

/// Default transcript-level bleed deduplication timestamp window (`±500 ms`).
pub const DEFAULT_TRANSCRIPT_DEDUP_WINDOW_MS: u64 = 500;

/// Maximum configurable transcript-level bleed deduplication window (`2_000 ms`).
pub const MAX_TRANSCRIPT_DEDUP_WINDOW_MS: u64 = 2_000;

/// Default normalized token similarity threshold for attributing duplicated bleed to `Others`.
pub const DEFAULT_TRANSCRIPT_SIMILARITY_THRESHOLD: f32 = 0.72;

/// Default VAD silence pause required to commit a meeting utterance segment (450 ms).
pub const DEFAULT_MEETING_CLAUSE_PAUSE_MS: u64 = 450;

/// Minimum configurable meeting VAD clause pause (100 ms).
pub const MIN_MEETING_CLAUSE_PAUSE_MS: u64 = 100;

/// Maximum configurable meeting VAD clause pause (5_000 ms).
pub const MAX_MEETING_CLAUSE_PAUSE_MS: u64 = 5_000;

/// Default minimum voiced speech duration before dispatching an utterance to ASR (160 ms).
pub const DEFAULT_MIN_UTTERANCE_MS: u64 = 160;

/// Default maximum single utterance length before forced split (25 s, within 30 s ASR limit).
pub const DEFAULT_MAX_UTTERANCE_MS: u64 = 25_000;

/// Default leading pre-roll preserved before VAD speech onset (160 ms).
pub const DEFAULT_MEETING_PRE_ROLL_MS: u64 = 160;

/// Maximum bundle identifiers accepted in a per-app target or exclusion list.
pub const MAX_TAP_BUNDLE_IDS: usize = 64;

/// Maximum characters allowed per macOS bundle identifier.
pub const MAX_BUNDLE_ID_CHARS: usize = 256;

/// Core Audio Process Tap targeting strategy for `Ch1 (Others)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TapMode {
    /// Default recommended mode: mono global system audio tap excluding OwO Speak's own
    /// process (`initMonoGlobalTapButExcludeProcesses:`), plus optional user-excluded apps
    /// (such as music players). Automatically captures Chromium/Electron helper sub-processes.
    GlobalExcludeSelf {
        /// Optional macOS bundle identifiers to exclude in addition to `getpid()`.
        exclude_bundle_ids: Vec<String>,
    },
    /// Explicit per-app capture mode targeting specific meeting app bundle identifiers
    /// via `kAudioHardwarePropertyProcessObjectList` + `kAudioProcessPropertyBundleID`
    /// (and macOS 26 `CATapDescription.bundleIDs` / `processRestoreEnabled` when available).
    PerApp {
        /// Non-empty list of macOS bundle identifiers to tap.
        target_bundle_ids: Vec<String>,
        /// Enable macOS 26 `CATapDescription.processRestoreEnabled` behind runtime checks
        /// so CoreAudio re-attaches tapped apps across restarts.
        enable_macos26_process_restore: bool,
    },
}

impl Default for TapMode {
    fn default() -> Self {
        Self::GlobalExcludeSelf {
            exclude_bundle_ids: Vec::new(),
        }
    }
}

impl TapMode {
    /// Validates bundle ID hygiene and bounds.
    pub fn validate(&self) -> MeetingResult<()> {
        match self {
            Self::GlobalExcludeSelf { exclude_bundle_ids } => {
                validate_bundle_id_list("tap_mode.exclude_bundle_ids", exclude_bundle_ids, false)
            }
            Self::PerApp {
                target_bundle_ids, ..
            } => validate_bundle_id_list("tap_mode.target_bundle_ids", target_bundle_ids, true),
        }
    }
}

/// Configuration for [`crate::TapPermissionMonitor`] (silent-zero TCC detector).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermissionMonitorConfig {
    /// Sustained duration of consecutive all-zero `Ch1` frames while at least one tapped
    /// process reports `kAudioProcessPropertyIsRunningOutput == 1` before raising
    /// `AudioCapturePermissionDenied` (`500..=10_000` ms, default `1_800` ms).
    pub sustained_zero_window_ms: u64,
    /// RMS ceiling at or below which a frame counts as digital zero (default `1e-6`).
    pub zero_rms_threshold: f32,
}

impl Default for PermissionMonitorConfig {
    fn default() -> Self {
        Self {
            sustained_zero_window_ms: DEFAULT_PERMISSION_ZERO_WINDOW_MS,
            zero_rms_threshold: DEFAULT_ZERO_RMS_THRESHOLD,
        }
    }
}

impl PermissionMonitorConfig {
    /// Validates window duration and RMS threshold bounds.
    pub fn validate(&self) -> MeetingResult<()> {
        if !(MIN_PERMISSION_ZERO_WINDOW_MS..=MAX_PERMISSION_ZERO_WINDOW_MS)
            .contains(&self.sustained_zero_window_ms)
        {
            return Err(MeetingError::InvalidConfig {
                field: "permission_monitor.sustained_zero_window_ms",
                reason: format!(
                    "{} ms must be in {MIN_PERMISSION_ZERO_WINDOW_MS}..={MAX_PERMISSION_ZERO_WINDOW_MS}",
                    self.sustained_zero_window_ms
                ),
            });
        }
        if !self.zero_rms_threshold.is_finite()
            || self.zero_rms_threshold < 0.0
            || self.zero_rms_threshold > 0.05
        {
            return Err(MeetingError::InvalidConfig {
                field: "permission_monitor.zero_rms_threshold",
                reason: format!(
                    "{} must be finite and in 0.0..=0.05",
                    self.zero_rms_threshold
                ),
            });
        }
        Ok(())
    }
}

/// Configuration for built-in speaker acoustic echo gating and transcript-level deduplication.
///
/// Automatically engaged only when the active output device transport is
/// `kAudioDeviceTransportTypeBuiltIn`; bypassed with zero overhead on headphones/AirPods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BleedGuardConfig {
    /// Master toggle for built-in speaker bleed suppression (enabled by default).
    pub enabled: bool,
    /// Minimum speaker-to-mic acoustic delay lag in milliseconds (`10 ms` default).
    pub min_lag_ms: u32,
    /// Maximum speaker-to-mic acoustic delay lag in milliseconds (`80 ms` default).
    pub max_lag_ms: u32,
    /// Minimum normalized cross-correlation in `(0.0, 1.0)` required to classify a frame as bleed.
    pub correlation_threshold: f32,
    /// Double-talk guard: when `ch0_rms / predicted_bleed_rms` exceeds this ratio, genuine
    /// near-field `Me` speech is assumed and the acoustic gate passes the frame through.
    pub double_talk_ratio: f32,
    /// Timestamp tolerance window (`±ms`) for transcript-level `Ch0` vs `Ch1` bleed deduplication.
    pub transcript_dedup_window_ms: u64,
    /// Minimum normalized token similarity in `(0.0, 1.0]` to suppress duplicated `Ch0` bleed.
    pub transcript_similarity_threshold: f32,
}

impl Default for BleedGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_lag_ms: DEFAULT_BLEED_MIN_LAG_MS,
            max_lag_ms: DEFAULT_BLEED_MAX_LAG_MS,
            correlation_threshold: DEFAULT_BLEED_CORRELATION_THRESHOLD,
            double_talk_ratio: DEFAULT_BLEED_DOUBLE_TALK_RATIO,
            transcript_dedup_window_ms: DEFAULT_TRANSCRIPT_DEDUP_WINDOW_MS,
            transcript_similarity_threshold: DEFAULT_TRANSCRIPT_SIMILARITY_THRESHOLD,
        }
    }
}

impl BleedGuardConfig {
    /// Validates lag bounds, correlation thresholds, and deduplication window.
    pub fn validate(&self) -> MeetingResult<()> {
        if self.min_lag_ms == 0
            || self.max_lag_ms > MAX_BLEED_LAG_MS
            || self.min_lag_ms > self.max_lag_ms
        {
            return Err(MeetingError::InvalidConfig {
                field: "bleed_guard.lag_ms",
                reason: format!(
                    "lag range {}..={} ms must satisfy 1 <= min <= max <= {MAX_BLEED_LAG_MS}",
                    self.min_lag_ms, self.max_lag_ms
                ),
            });
        }
        if !self.correlation_threshold.is_finite()
            || self.correlation_threshold <= 0.0
            || self.correlation_threshold >= 1.0
        {
            return Err(MeetingError::InvalidConfig {
                field: "bleed_guard.correlation_threshold",
                reason: format!(
                    "{} must be finite and in (0.0, 1.0)",
                    self.correlation_threshold
                ),
            });
        }
        if !self.double_talk_ratio.is_finite() || self.double_talk_ratio <= 1.0 {
            return Err(MeetingError::InvalidConfig {
                field: "bleed_guard.double_talk_ratio",
                reason: format!("{} must be finite and > 1.0", self.double_talk_ratio),
            });
        }
        if self.transcript_dedup_window_ms > MAX_TRANSCRIPT_DEDUP_WINDOW_MS {
            return Err(MeetingError::InvalidConfig {
                field: "bleed_guard.transcript_dedup_window_ms",
                reason: format!(
                    "{} ms exceeds max {MAX_TRANSCRIPT_DEDUP_WINDOW_MS} ms",
                    self.transcript_dedup_window_ms
                ),
            });
        }
        if !self.transcript_similarity_threshold.is_finite()
            || self.transcript_similarity_threshold <= 0.0
            || self.transcript_similarity_threshold > 1.0
        {
            return Err(MeetingError::InvalidConfig {
                field: "bleed_guard.transcript_similarity_threshold",
                reason: format!(
                    "{} must be finite and in (0.0, 1.0]",
                    self.transcript_similarity_threshold
                ),
            });
        }
        Ok(())
    }
}

/// Per-channel VAD segmentation parameters shared across `Ch0 (Me)` and `Ch1 (Others)`.
///
/// Speech probability thresholding is configured directly on the caller-supplied
/// [`owo_audio::VadEngine`] instance (e.g., `EarshotVad::with_threshold`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelVadConfig {
    /// Trailing silence duration before closing an active utterance and submitting to ASR.
    pub clause_pause_ms: u64,
    /// Minimum total voiced speech duration required to submit an utterance (filters transient clicks).
    pub min_utterance_ms: u64,
    /// Maximum utterance duration before forced split (`<= 30_000 ms` ASR segment cap).
    pub max_utterance_ms: u64,
    /// Leading audio pre-roll retained before speech onset (`0..=500 ms`).
    pub pre_roll_ms: u64,
}

impl Default for ChannelVadConfig {
    fn default() -> Self {
        Self {
            clause_pause_ms: DEFAULT_MEETING_CLAUSE_PAUSE_MS,
            min_utterance_ms: DEFAULT_MIN_UTTERANCE_MS,
            max_utterance_ms: DEFAULT_MAX_UTTERANCE_MS,
            pre_roll_ms: DEFAULT_MEETING_PRE_ROLL_MS,
        }
    }
}

impl ChannelVadConfig {
    /// Validates utterance timing windows and ensures `pre_roll_ms + min_utterance_ms <= max_utterance_ms`.
    pub fn validate(&self) -> MeetingResult<()> {
        if !(MIN_MEETING_CLAUSE_PAUSE_MS..=MAX_MEETING_CLAUSE_PAUSE_MS)
            .contains(&self.clause_pause_ms)
        {
            return Err(MeetingError::InvalidConfig {
                field: "vad.clause_pause_ms",
                reason: format!(
                    "{} ms must be in {MIN_MEETING_CLAUSE_PAUSE_MS}..={MAX_MEETING_CLAUSE_PAUSE_MS}",
                    self.clause_pause_ms
                ),
            });
        }
        let max_asr_ms = (MAX_SEGMENT_DURATION_SECS as u64) * 1_000;
        if self.min_utterance_ms == 0
            || self.max_utterance_ms > max_asr_ms
            || self.min_utterance_ms > self.max_utterance_ms
        {
            return Err(MeetingError::InvalidConfig {
                field: "vad.utterance_ms",
                reason: format!(
                    "utterance duration {}..={} ms must satisfy 1 <= min <= max <= {max_asr_ms}",
                    self.min_utterance_ms, self.max_utterance_ms
                ),
            });
        }
        if self.pre_roll_ms > 500 {
            return Err(MeetingError::InvalidConfig {
                field: "vad.pre_roll_ms",
                reason: format!("{} ms exceeds max 500 ms", self.pre_roll_ms),
            });
        }
        if self.pre_roll_ms.saturating_add(self.min_utterance_ms) > self.max_utterance_ms {
            return Err(MeetingError::InvalidConfig {
                field: "vad.pre_roll_ms",
                reason: format!(
                    "pre_roll_ms ({}) + min_utterance_ms ({}) must be <= max_utterance_ms ({})",
                    self.pre_roll_ms, self.min_utterance_ms, self.max_utterance_ms
                ),
            });
        }
        Ok(())
    }
}

/// Top-level validated configuration for a dual-channel Meeting Mode session.
#[derive(Debug, Clone)]
pub struct MeetingConfig {
    /// Stable encrypted transcript record ID persisted in `owo-store` (`<record_id>.owot`).
    pub record_id: String,
    /// Optional user-facing title stored exclusively inside encrypted `<record_id>.owot` & `index.enc`.
    pub title: Option<String>,
    /// Core Audio Process Tap targeting policy for `Ch1 (Others)`.
    pub tap_mode: TapMode,
    /// Silent-zero `kTCCServiceAudioCapture` permission detector settings.
    pub permission_monitor: PermissionMonitorConfig,
    /// Built-in speaker bleed acoustic gate + transcript deduplication settings.
    pub bleed_guard: BleedGuardConfig,
    /// Per-channel VAD utterance segmentation settings.
    pub vad: ChannelVadConfig,
    /// Local multi-speaker diarization settings for `Ch1` remote audio.
    pub diarizer: DiarizerConfig,
    /// Optional custom-vocabulary hotword hints passed to the shared `AsrBackend`.
    pub hotwords: Option<HotwordHints>,
    /// Optional BCP-47 language tag passed to the shared `AsrBackend`.
    pub language_tag: Option<String>,
}

impl MeetingConfig {
    /// Creates a default Meeting Mode configuration for `record_id`.
    pub fn new(record_id: impl Into<String>) -> Self {
        Self {
            record_id: record_id.into(),
            title: None,
            tap_mode: TapMode::default(),
            permission_monitor: PermissionMonitorConfig::default(),
            bleed_guard: BleedGuardConfig::default(),
            vad: ChannelVadConfig::default(),
            diarizer: DiarizerConfig::default(),
            hotwords: None,
            language_tag: None,
        }
    }

    /// Validates all meeting configuration invariants fail-closed.
    pub fn validate(&self) -> MeetingResult<()> {
        owo_store::validate_transcript_id(&self.record_id)?;
        if let Some(title) = &self.title
            && (title.trim().is_empty()
                || title.chars().count() > owo_store::MAX_TITLE_CHARS
                || title.chars().any(char::is_control))
        {
            return Err(MeetingError::InvalidConfig {
                field: "title",
                reason: format!(
                    "title must be non-empty, <= {} chars, and free of control characters",
                    owo_store::MAX_TITLE_CHARS
                ),
            });
        }
        if let Some(tag) = &self.language_tag {
            let trimmed = tag.trim();
            let valid_len = !trimmed.is_empty() && trimmed.len() <= MAX_LANGUAGE_TAG_BYTES;
            let valid_chars = trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
            let valid_edges = !trimmed.starts_with('-')
                && !trimmed.ends_with('-')
                && !trimmed.starts_with('_')
                && !trimmed.ends_with('_');
            if !valid_len || !valid_chars || !valid_edges {
                return Err(MeetingError::InvalidConfig {
                    field: "language_tag",
                    reason: format!(
                        "language tag must be 1..={MAX_LANGUAGE_TAG_BYTES} ASCII letters/digits/'-'/'_' without leading or trailing separators"
                    ),
                });
            }
        }
        self.tap_mode.validate()?;
        self.permission_monitor.validate()?;
        self.bleed_guard.validate()?;
        self.vad.validate()?;
        self.diarizer.validate()?;
        Ok(())
    }
}

/// Validates a tap bundle-ID list for emptiness, max count, trimming, length, and allowed chars.
fn validate_bundle_id_list(
    field: &'static str,
    ids: &[String],
    require_non_empty: bool,
) -> MeetingResult<()> {
    if require_non_empty && ids.is_empty() {
        return Err(MeetingError::InvalidConfig {
            field,
            reason: "per-app tap mode requires at least one target bundle identifier".to_owned(),
        });
    }
    if ids.len() > MAX_TAP_BUNDLE_IDS {
        return Err(MeetingError::InvalidConfig {
            field,
            reason: format!(
                "{} bundle IDs exceeds limit {MAX_TAP_BUNDLE_IDS}",
                ids.len()
            ),
        });
    }
    for id in ids {
        if id.is_empty()
            || id.trim() != id
            || id.chars().count() > MAX_BUNDLE_ID_CHARS
            || id.chars().any(char::is_control)
        {
            return Err(MeetingError::InvalidConfig {
                field,
                reason: "bundle identifier must be non-empty, trimmed, bounded, and free of control chars".to_owned(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_meeting_config_validates_cleanly() -> MeetingResult<()> {
        let cfg = MeetingConfig::new("meeting-2026-sync");
        cfg.validate()?;
        Ok(())
    }

    #[test]
    fn rejects_invalid_record_ids_and_per_app_empty_targets() {
        assert!(MeetingConfig::new("../escape").validate().is_err());
        assert!(MeetingConfig::new("index").validate().is_err());

        let mut cfg = MeetingConfig::new("meeting-ok");
        cfg.tap_mode = TapMode::PerApp {
            target_bundle_ids: Vec::new(),
            enable_macos26_process_restore: true,
        };
        assert!(matches!(
            cfg.validate(),
            Err(MeetingError::InvalidConfig {
                field: "tap_mode.target_bundle_ids",
                ..
            })
        ));
    }

    #[test]
    fn rejects_out_of_range_permission_and_bleed_settings() {
        let mut cfg = MeetingConfig::new("meeting-bounds");
        cfg.permission_monitor.sustained_zero_window_ms = 100;
        assert!(cfg.validate().is_err());

        let mut cfg2 = MeetingConfig::new("meeting-bounds-2");
        cfg2.bleed_guard.min_lag_ms = 90;
        cfg2.bleed_guard.max_lag_ms = 80;
        assert!(cfg2.validate().is_err());

        let mut cfg3 = MeetingConfig::new("meeting-bounds-3");
        cfg3.vad.max_utterance_ms = 35_000;
        assert!(cfg3.validate().is_err());

        let mut cfg4 = MeetingConfig::new("meeting-bounds-4");
        cfg4.vad.min_utterance_ms = 300;
        cfg4.vad.pre_roll_ms = 300;
        cfg4.vad.max_utterance_ms = 500;
        assert!(cfg4.validate().is_err());

        let mut cfg5 = MeetingConfig::new("meeting-bounds-5");
        cfg5.language_tag = Some("-bad tag!".to_owned());
        assert!(cfg5.validate().is_err());
    }
}
