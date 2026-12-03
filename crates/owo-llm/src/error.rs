//! Typed domain errors for `owo-llm`.

use std::path::PathBuf;

/// Result alias using [`LlmError`].
pub type LlmResult<T> = Result<T, LlmError>;

/// Typed error covering model validation, tokenization, KV cache bounds,
/// Prompt Lookup Decoding, memory lifecycle management, and backend inference.
#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    /// Propagated error from `owo-core`.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),

    /// Propagated error from `owo-dictation`.
    #[error(transparent)]
    Dictation(#[from] owo_dictation::DictationError),

    /// A configuration parameter failed validation before use.
    #[error("invalid LLM configuration field `{field}`: {reason}")]
    InvalidConfig {
        /// Name of the invalid configuration field.
        field: &'static str,
        /// Explanation of why the value was rejected.
        reason: String,
    },

    /// Checked integer arithmetic overflowed.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Static description of the overflowing operation.
        context: &'static str,
    },

    /// A Python pickle model format was rejected under the hard pickle ban.
    #[error("banned Python pickle model format `.{extension}` rejected: {path}")]
    PickleFormatBanned {
        /// Path of the rejected artifact.
        path: PathBuf,
        /// Rejected lowercase extension without leading dot.
        extension: String,
    },

    /// A GGUF file did not begin with the canonical `GGUF` (`0x46554747`) magic bytes.
    #[error("invalid GGUF magic {found:#010x} (expected 0x46554747)")]
    InvalidGgufMagic {
        /// Little-endian magic word read from offset 0.
        found: u32,
    },

    /// A GGUF header declared an unsupported format version.
    #[error("unsupported GGUF version {found} (supported: 2..=3)")]
    UnsupportedGgufVersion {
        /// Format version read from the GGUF header.
        found: u32,
    },

    /// A GGUF header field exceeded its configured safety ceiling.
    #[error("GGUF limit exceeded for `{field}`: {actual} > {max}")]
    GgufLimitExceeded {
        /// Name of the bounded GGUF field.
        field: &'static str,
        /// Value observed in the header.
        actual: u64,
        /// Configured upper bound.
        max: u64,
    },

    /// A GGUF metadata entry carried an unknown value type tag.
    #[error("unknown GGUF metadata value type tag {raw_type}")]
    InvalidGgufMetadataType {
        /// Unrecognized raw `u32` type tag.
        raw_type: u32,
    },

    /// A GGUF tensor entry carried an unknown `ggml_type` tag.
    #[error("unknown GGML tensor type {raw_type} on tensor #{tensor_index}")]
    InvalidGgufTensorType {
        /// Zero-based tensor index in the GGUF header.
        tensor_index: u64,
        /// Unrecognized raw `ggml_type` discriminant.
        raw_type: u32,
    },

    /// The GGUF `general.alignment` metadata value was zero, non-power-of-two, or oversized.
    #[error("invalid GGUF alignment {alignment} (must be power of two within bounds)")]
    InvalidGgufAlignment {
        /// Observed alignment value.
        alignment: u64,
    },

    /// A GGUF tensor's computed byte range extended past the end of the file.
    #[error(
        "GGUF tensor `{tensor_name}` ends at byte {end_offset}, exceeding file length {file_len}"
    )]
    GgufTensorOutOfBounds {
        /// Name of the out-of-bounds tensor.
        tensor_name: String,
        /// Computed exclusive end byte offset inside the file.
        end_offset: u64,
        /// Actual length of the GGUF file in bytes.
        file_len: u64,
    },

    /// The GGUF file ended prematurely while parsing the header or tensor table.
    #[error("unexpected EOF while parsing GGUF {context}")]
    GgufUnexpectedEof {
        /// Static description of the truncated GGUF section.
        context: &'static str,
    },

    /// A GGUF string field was not valid UTF-8.
    #[error("invalid UTF-8 in GGUF {context}")]
    GgufInvalidUtf8 {
        /// Static description of the malformed string field.
        context: &'static str,
    },

    /// A pinned model file's byte size did not match its manifest expectation.
    #[error("model file size mismatch: expected {expected} bytes, found {actual} bytes")]
    ModelSizeMismatch {
        /// Pinned byte length from the manifest.
        expected: u64,
        /// Observed byte length on disk.
        actual: u64,
    },

    /// A pinned model file's SHA-256 digest did not match its manifest expectation.
    #[error("model SHA-256 mismatch: expected {expected}, computed {actual}")]
    ModelSha256Mismatch {
        /// Expected lowercase hex SHA-256 digest.
        expected: String,
        /// Computed lowercase hex SHA-256 digest.
        actual: String,
    },

    /// Requested KV-cache truncation position exceeded the active KV length.
    #[error("KV cache rollback position {requested} exceeds current length {current_pos}")]
    KvCacheOutOfBounds {
        /// Requested target KV token length.
        requested: usize,
        /// Current populated KV token length.
        current_pos: usize,
    },

    /// Prompt or generation exceeded the backend's configured context window.
    #[error("context window exceeded: requested {requested} tokens, max {max_ctx}")]
    ContextCapacityExceeded {
        /// Total tokens needed.
        requested: usize,
        /// Configured context capacity (`n_ctx`).
        max_ctx: usize,
    },

    /// The requested local backend or native library is unavailable.
    #[error("LLM backend unavailable: {reason}")]
    BackendUnavailable {
        /// Human-readable explanation of why the backend could not initialize or run.
        reason: String,
    },

    /// Backend inference or tokenization failed during execution.
    #[error("LLM inference failed during {context}: {detail}")]
    InferenceFailed {
        /// Static stage name.
        context: &'static str,
        /// Diagnostic detail (never containing raw user transcripts).
        detail: String,
    },

    /// OS virtual-memory advice (`madvise`) failed.
    #[error("memory advice failed during {context}: {source}")]
    MemoryAdviceFailed {
        /// Static description of the syscall.
        context: &'static str,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// An internal synchronization mutex was poisoned by a panicked thread.
    #[error("synchronization lock poisoned during {context}")]
    LockPoisoned {
        /// Static description of the protected resource.
        context: &'static str,
    },

    /// Underlying filesystem I/O error with static operation context.
    #[error("I/O failure during {context}: {source}")]
    Io {
        /// Static description of the failing I/O step.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}
