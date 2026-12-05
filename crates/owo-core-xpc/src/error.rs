//! Typed errors for `owo-core-xpc` (`RULE-025`: zero panics on IPC, shmem, or I/O).

use thiserror::Error;

/// Result alias for `owo-core-xpc` operations.
pub type XpcCoreResult<T> = Result<T, XpcCoreError>;

/// Errors surfaced by the App-Sandboxed zero-network XPC core engine and transport.
#[derive(Debug, Error)]
pub enum XpcCoreError {
    /// Invalid configuration, identifier, or argument rejected fail-closed.
    #[error("invalid {field}: {reason}")]
    InvalidArgument {
        /// Name of the invalid parameter or field.
        field: &'static str,
        /// Human-readable validation reason.
        reason: String,
    },
    /// Shared-memory `mmap` / `xpc_shmem` allocation, mapping, or validation failure.
    #[error("shared-memory error during {operation}: {detail}")]
    SharedMemory {
        /// Operation that failed.
        operation: &'static str,
        /// Failure detail.
        detail: String,
    },
    /// Peer authentication or `libxpc` connection/framing failure.
    #[error("xpc transport error during {operation}: {detail}")]
    Transport {
        /// XPC operation name.
        operation: &'static str,
        /// Failure detail.
        detail: String,
    },
    /// IPC frame exceeded the strict maximum size cap.
    #[error("xpc frame too large ({actual} bytes > max {max} bytes)")]
    FrameTooLarge {
        /// Observed frame size in bytes.
        actual: usize,
        /// Configured upper bound in bytes.
        max: usize,
    },
    /// Serialization or deserialization error on an IPC frame.
    #[error("xpc codec error ({context}): {message}")]
    Codec {
        /// Codec context.
        context: &'static str,
        /// Non-sensitive error detail.
        message: String,
    },
    /// The operation is not supported by this engine (e.g. `Configure` without a reconfigure hook).
    #[error("unsupported operation: {operation}")]
    Unsupported {
        /// Operation name.
        operation: &'static str,
    },
    /// The XPC engine has not received a `Configure` since it (re)launched.
    #[error("owo-core.xpc is not configured yet")]
    NotConfigured,
    /// `owo-core.xpc` answered with a typed error reply.
    #[error("owo-core.xpc error ({code}): {message}")]
    Remote {
        /// Stable machine-readable error code from the reply.
        code: String,
        /// Non-sensitive diagnostic message from the reply.
        message: String,
    },
    /// Checked arithmetic overflow guard (`PROG-072`).
    #[error("arithmetic overflow in {context}")]
    ArithmeticOverflow {
        /// Computation that overflowed.
        context: &'static str,
    },
    /// Core domain/security/crypto error.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),
    /// Audio DSP/VAD error.
    #[error(transparent)]
    Audio(#[from] owo_audio::AudioError),
    /// ASR engine error.
    #[error(transparent)]
    Asr(#[from] owo_asr::AsrError),
    /// Dictation pipeline / guard error.
    #[error(transparent)]
    Dictation(#[from] owo_dictation::DictationError),
    /// Cleanup LLM backend error.
    #[error(transparent)]
    Llm(#[from] owo_llm::LlmError),
    /// Meeting mode error.
    #[error(transparent)]
    Meeting(#[from] owo_meeting::MeetingError),
    /// Encrypted transcript store error.
    #[error(transparent)]
    Store(#[from] owo_store::StoreError),
}
