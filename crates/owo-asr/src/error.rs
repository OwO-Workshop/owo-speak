//! Typed domain errors for `owo-asr`.

use std::path::PathBuf;

/// Result alias using [`AsrError`].
pub type AsrResult<T> = Result<T, AsrError>;

/// Typed domain error covering audio validation, model bundle verification,
/// inference execution, progressive session orchestration, and backend availability.
#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    /// Input PCM audio failed validation (empty, non-finite sample, or oversized).
    #[error("invalid audio input: {reason}")]
    InvalidAudio {
        /// Reason the audio buffer was rejected.
        reason: String,
    },

    /// Configuration parameter fell outside its allowed range or format.
    #[error("invalid ASR config field `{field}`: {reason}")]
    InvalidConfig {
        /// Configuration field name.
        field: &'static str,
        /// Explanation of the constraint violation.
        reason: String,
    },

    /// Precompiled model bundle or vocabulary asset was not found on disk.
    #[error("ASR model asset not found: {path}")]
    ModelNotFound {
        /// Path that could not be located.
        path: PathBuf,
    },

    /// Model path failed App Sandbox `com.apple.aned.read-only`, traversal, symlink,
    /// or safe-bundle validation.
    #[error("invalid ASR model path: {reason}")]
    InvalidModelPath {
        /// Reason the path or bundle was rejected.
        reason: String,
    },

    /// Backend inference failed during execution or decoding.
    #[error("ASR inference failed in backend `{backend}`: {detail}")]
    InferenceFailed {
        /// Name of the backend reporting the failure.
        backend: &'static str,
        /// Structured diagnostic detail (never contains raw transcript text).
        detail: String,
    },

    /// Requested backend is unavailable on this OS version or lacks local assets.
    #[error("ASR backend `{backend}` unavailable: {reason}")]
    BackendUnavailable {
        /// Name of the unavailable backend.
        backend: &'static str,
        /// Non-PII reason for unavailability.
        reason: String,
    },

    /// Active dictation session was cancelled before completion.
    #[error("ASR session cancelled")]
    Cancelled,

    /// Checked integer arithmetic overflowed.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Operation whose integer calculation overflowed.
        context: &'static str,
    },

    /// Background ASR worker channel disconnected unexpectedly.
    #[error("ASR worker disconnected unexpectedly")]
    WorkerDisconnected,
}
