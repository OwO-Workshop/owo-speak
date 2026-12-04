//! Typed fail-closed errors for `owo-meeting`.

use std::io;

use owo_asr::AsrError;
use owo_audio::AudioError;
use owo_core::OwoError;
use owo_store::StoreError;
use thiserror::Error;

/// Result alias for `owo-meeting` operations.
pub type MeetingResult<T> = Result<T, MeetingError>;

/// Actionable user-facing guidance path in macOS System Settings when `kTCCServiceAudioCapture`
/// is denied or `NSAudioCaptureUsageDescription` is missing.
pub const AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH: &str = "System Settings -> Privacy & Security -> Screen & System Audio Recording -> System Audio Recording Only";

/// Typed error domain for dual-channel Meeting Mode capture, bleed suppression,
/// chronological ASR merging, and encrypted persistence.
#[derive(Debug, Error)]
pub enum MeetingError {
    /// Invalid caller-supplied configuration parameter.
    #[error("invalid meeting configuration for `{field}`: {reason}")]
    InvalidConfig {
        /// Configuration field name.
        field: &'static str,
        /// Validation failure explanation.
        reason: String,
    },

    /// CoreAudio HAL or Process Tap API returned a non-zero `OSStatus`.
    #[error("CoreAudio `{operation}` failed with OSStatus {status}")]
    CoreAudio {
        /// CoreAudio C/ObjC function name.
        operation: &'static str,
        /// Non-zero `OSStatus` code.
        status: i32,
    },

    /// `kTCCServiceAudioCapture` appears denied because `Ch1` delivered sustained all-zero
    /// frames while at least one tapped process reported `kAudioProcessPropertyIsRunningOutput == 1`.
    #[error(
        "system audio capture permission appears denied ({sustained_zero_ms} ms of all-zero Ch1 frames while tapped process audio is running); grant access in {settings_path}"
    )]
    AudioCapturePermissionDenied {
        /// Cumulative duration of consecutive all-zero `Ch1` frames while output was active.
        sustained_zero_ms: u64,
        /// System Settings location where the user can grant `System Audio Recording Only`.
        settings_path: &'static str,
    },

    /// Required CoreAudio Process Tap API or macOS capability is unavailable at runtime.
    #[error("unsupported macOS meeting tap capability `{capability}`: {reason}")]
    UnsupportedCapability {
        /// Capability name (e.g., `CATapDescription`).
        capability: &'static str,
        /// Why it could not be instantiated.
        reason: String,
    },

    /// Non-finite (`NaN` or `±Inf`) PCM sample encountered on an audio stream.
    #[error("non-finite PCM sample rejected in `{context}`")]
    NonFiniteSample {
        /// Stage where non-finite input was detected.
        context: &'static str,
    },

    /// Checked arithmetic overflow in timestamp or buffer index calculation.
    #[error("arithmetic overflow in `{context}`")]
    ArithmeticOverflow {
        /// Calculation context.
        context: &'static str,
    },

    /// Page-aligned shared-memory ring (`mmap` / `xpc_shmem`) syscall or validation error.
    #[error("shared-memory ring `{operation}` failed: {detail}")]
    SharedMemory {
        /// Syscall or invariant name.
        operation: &'static str,
        /// Non-PII error detail.
        detail: String,
    },

    /// Internal mutex poisoned by a prior thread fault.
    #[error("meeting lock poisoned in `{context}`")]
    LockPoisoned {
        /// Lock site name.
        context: &'static str,
    },

    /// Underlying `owo-audio` pipeline error.
    #[error(transparent)]
    Audio(#[from] AudioError),

    /// Underlying `owo-asr` backend error.
    #[error(transparent)]
    Asr(#[from] AsrError),

    /// Underlying `owo-store` encrypted persistence error.
    #[error(transparent)]
    Store(#[from] StoreError),

    /// Underlying `owo-core` domain or security error.
    #[error(transparent)]
    Core(#[from] OwoError),

    /// Filesystem or OS I/O error.
    #[error("meeting I/O error during `{context}`: {source}")]
    Io {
        /// Operation description.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: io::Error,
    },
}
