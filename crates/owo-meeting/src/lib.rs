//! Dual-channel Apple Silicon Meeting Mode (`owo-meeting`) for OwO Speak.
//!
//! Captures local microphone audio (`Ch0: Me`) and remote system/app audio (`Ch1: Others`)
//! via native macOS Core Audio Process Taps (`objc2-core-audio`), suppresses built-in speaker
//! bleed without `VoiceProcessingIO`, merges both streams chronologically via Apple Silicon
//! `mHostTime` onto a single shared `AsrBackend` (`0 MB` LLM RAM, zero AI summaries), and
//! streams raw timestamped segments directly into `owo-store`'s encrypted-at-rest AEAD API
//! with zero plaintext transcripts and zero raw audio persisted to disk.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("owo-meeting targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Built-in speaker acoustic echo-gate (`vDSP_conv` + safe reference) and `±500 ms` transcript dedup.
pub mod bleed;
/// Validated Meeting Mode configuration (`TapMode`, permission monitor, bleed guard, VAD).
pub mod config;
/// Pure, clock-injected CoreAudio process-based automatic meeting detector (`MeetingDetector`).
pub mod detector;
/// Local Apple Silicon multi-speaker diarization (`SpeakerDiarizer`, online cosine clustering, bundle probe).
pub mod diarizer;
/// Typed fail-closed errors and System Settings permission guidance for `owo-meeting`.
pub mod error;
/// `mHostTime` chronological merger and single shared serialized `AsrBackend` queue.
pub mod merger;
/// Silent-zero `kTCCServiceAudioCapture` permission detector (`TapPermissionMonitor`).
pub mod permission;
/// End-to-end dual-channel `MeetingSession` orchestrator with incremental `owo-store` persistence.
pub mod session;
/// Native Core Audio Process Tap (`Ch1`), narrow `AudioTapSource`/`MicAudioSource` seams, and `mmap` `ShmemAudioRing`.
pub mod tap;

pub use bleed::{
    AcousticBleedDecision, SpeakerBleedGate, TranscriptBleedDeduplicator,
    cross_correlate_lags_safe, cross_correlate_lags_vdsp, cross_correlate_output_len,
    normalized_token_similarity, requires_speaker_bleed_guard, timestamps_within_window,
};
pub use config::{
    BleedGuardConfig, ChannelVadConfig, DEFAULT_BLEED_CORRELATION_THRESHOLD,
    DEFAULT_BLEED_DOUBLE_TALK_RATIO, DEFAULT_BLEED_MAX_LAG_MS, DEFAULT_BLEED_MIN_LAG_MS,
    DEFAULT_MAX_UTTERANCE_MS, DEFAULT_MEETING_CLAUSE_PAUSE_MS, DEFAULT_MEETING_PRE_ROLL_MS,
    DEFAULT_MIN_UTTERANCE_MS, DEFAULT_PERMISSION_ZERO_WINDOW_MS,
    DEFAULT_TRANSCRIPT_DEDUP_WINDOW_MS, DEFAULT_TRANSCRIPT_SIMILARITY_THRESHOLD,
    DEFAULT_ZERO_RMS_THRESHOLD, MAX_BLEED_LAG_MS, MAX_BUNDLE_ID_CHARS, MAX_MEETING_CLAUSE_PAUSE_MS,
    MAX_PERMISSION_ZERO_WINDOW_MS, MAX_TAP_BUNDLE_IDS, MAX_TRANSCRIPT_DEDUP_WINDOW_MS,
    MIN_MEETING_CLAUSE_PAUSE_MS, MIN_PERMISSION_ZERO_WINDOW_MS, MeetingConfig,
    PermissionMonitorConfig, TapMode,
};
pub use detector::{
    DetectedMeetingApp, DetectorEvent, DetectorState, MeetingDetector, normalize_meeting_bundle_id,
};
pub use diarizer::{
    AcousticSpeakerDiarizer, AcousticSpeakerEmbedder, DEFAULT_CENTROID_UPDATE_WEIGHT,
    DEFAULT_DIARIZER_MAX_SPEAKERS, DEFAULT_DIARIZER_MIN_VOICED_MS, DEFAULT_DIARIZER_MODEL_ID,
    DEFAULT_DIARIZER_SIMILARITY_THRESHOLD, DiarizerConfig, DiarizerProbeStatus,
    EmbeddingSpeakerDiarizer, MAX_DIARIZER_SPEAKERS, MAX_DIARIZER_VOICED_MS,
    MIN_DIARIZER_VOICED_MS, NoopDiarizer, OnlineSpeakerClusterer, SpeakerDiarizer, SpeakerEmbedder,
    new_acoustic_diarizer, probe_diarizer_bundle,
};
pub use error::{AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH, MeetingError, MeetingResult};
pub use merger::{
    ChronologicalMerger, MeetingClock, MeetingSegment, MeetingSpeaker, MergeOutput,
    PendingUtterance, SerialAsrQueue,
};
pub use permission::{PermissionCheckOutcome, TapPermissionMonitor};
pub use session::{MeetingEvent, MeetingSession, MeetingStats};
pub use tap::{
    AudioProcessInfo, AudioTapSource, CoreAudioProcessTap, DEFAULT_SHMEM_RING_SAMPLES,
    FixtureAudioChunk, FixtureMicSource, FixtureTapSource, MAX_SHMEM_RING_SAMPLES, MicAudioSource,
    ShmemAudioRing, TapAggregateDeviceSpec, TapLifecycleGuard, TapTeardownOps, TapTeardownStep,
    any_matching_process_running_output, build_catap_description, list_audio_processes,
    query_default_output_transport, translate_pid_to_process_object,
};
