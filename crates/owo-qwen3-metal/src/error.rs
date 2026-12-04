//! Typed domain errors for `owo-qwen3-metal`.

use std::path::PathBuf;

use owo_llm::LlmError;

/// Exact remediation message emitted when Xcode 26's downloadable Metal Toolchain is absent.
pub const METAL_TOOLCHAIN_REMEDIATION: &str = "xcodebuild -downloadComponent MetalToolchain";

/// Result alias for `owo-qwen3-metal`.
pub type MetalResult<T> = Result<T, MetalEngineError>;

/// Typed errors covering Metal device/shader initialization, safe weight/LoRA loading,
/// 16 KB `mmap` ownership, KV bounds, and GPU compute execution.
#[derive(Debug, thiserror::Error)]
pub enum MetalEngineError {
    /// Propagated error from `owo-core`.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),

    /// Propagated error from `owo-llm`.
    #[error(transparent)]
    Llm(#[from] LlmError),

    /// No Apple Silicon Metal GPU device is available in the current environment.
    #[error("no Metal GPU device available: {reason}")]
    DeviceUnavailable {
        /// Explanation of why Metal could not initialize.
        reason: String,
    },

    /// The Xcode 26 Metal compiler toolchain is missing when precompilation is required.
    #[error(
        "missing Metal Toolchain; run `{METAL_TOOLCHAIN_REMEDIATION}` to install it ({detail})"
    )]
    MissingMetalToolchain {
        /// Raw diagnostic from `xcrun metal` / Metal compiler.
        detail: String,
    },

    /// Compiling or loading the Metal shader library or compute pipeline failed.
    #[error("Metal shader/pipeline failure during {context}: {detail}")]
    ShaderError {
        /// Stage where compilation or lookup failed.
        context: &'static str,
        /// Non-sensitive error detail from Metal.
        detail: String,
    },

    /// A Metal GPU buffer allocation or no-copy wrap failed.
    #[error("Metal buffer allocation failed during {context} ({bytes} bytes)")]
    BufferAllocationFailed {
        /// Static description of the buffer being created.
        context: &'static str,
        /// Requested byte length.
        bytes: usize,
    },

    /// A Metal command buffer or compute encoder failed to create or complete cleanly.
    #[error("Metal GPU execution failed during {context}: {detail}")]
    ExecutionFailed {
        /// Static stage name.
        context: &'static str,
        /// Error description from `MTLCommandBuffer::error` or status check.
        detail: String,
    },

    /// Configuration validation failed (`Qwen3Config`, LoRA rank, context length, etc.).
    #[error("invalid Qwen3 Metal config field `{field}`: {reason}")]
    InvalidConfig {
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of why the field was rejected.
        reason: String,
    },

    /// Banned Python pickle weight format rejected.
    #[error("banned Python pickle format `.{extension}` rejected: {path}")]
    PickleFormatBanned {
        /// Rejected path.
        path: PathBuf,
        /// Rejected lowercase extension.
        extension: String,
    },

    /// `safetensors` header or tensor schema validation failed.
    #[error("invalid safetensors weight artifact during {context}: {detail}")]
    InvalidWeights {
        /// Static validation context.
        context: &'static str,
        /// Detailed schema/bounds mismatch.
        detail: String,
    },

    /// Tensor byte alignment violated Metal buffer alignment requirements.
    #[error(
        "misaligned tensor `{tensor}` at offset {offset} (required {required_align}-byte alignment)"
    )]
    MisalignedTensor {
        /// Tensor name.
        tensor: String,
        /// Byte offset from the start of the mapped file.
        offset: usize,
        /// Required alignment in bytes.
        required_align: usize,
    },

    /// Checked arithmetic overflowed.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Static description of the overflowing operation.
        context: &'static str,
    },

    /// Token ID exceeded the model's `vocab_size`.
    #[error("token ID {token_id} out of vocabulary bounds (vocab_size = {vocab_size})")]
    TokenOutOfBounds {
        /// Offending token ID.
        token_id: u32,
        /// Configured vocabulary size.
        vocab_size: usize,
    },

    /// Requested token sequence exceeded configured context capacity.
    #[error("context capacity exceeded: requested {requested}, max_ctx = {max_ctx}")]
    ContextCapacityExceeded {
        /// Needed KV slots.
        requested: usize,
        /// Allocated KV capacity.
        max_ctx: usize,
    },

    /// Requested KV truncation position exceeded active KV cursor.
    #[error("KV rollback position {requested} exceeds current KV length {current}")]
    KvOutOfBounds {
        /// Requested target KV length.
        requested: usize,
        /// Current populated KV length.
        current: usize,
    },

    /// Engine is not in `Active` RAM state when inference was requested.
    #[error("engine is not active (current state: {state:?}); call ensure_active() first")]
    EngineNotActive {
        /// Current RAM residency state.
        state: owo_llm::RamState,
    },

    /// Internal mutex was poisoned by a panicking thread.
    #[error("synchronization lock poisoned during {context}")]
    LockPoisoned {
        /// Static lock identifier.
        context: &'static str,
    },

    /// Underlying filesystem or `mmap`/`madvise` OS error.
    #[error("OS I/O failure during {context}: {source}")]
    Io {
        /// Static syscall/file operation name.
        context: &'static str,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
}

/// Inspects `xcrun metal` stderr and returns [`MetalEngineError::MissingMetalToolchain`] with
/// actionable `xcodebuild -downloadComponent MetalToolchain` remediation when Xcode 26's
/// downloadable Metal Toolchain is absent.
pub fn classify_metal_toolchain_stderr(stderr: &str) -> MetalEngineError {
    if stderr.contains("missing Metal Toolchain") {
        MetalEngineError::MissingMetalToolchain {
            detail: stderr.trim().to_owned(),
        }
    } else {
        MetalEngineError::ShaderError {
            context: "xcrun metal compilation",
            detail: stderr.trim().to_owned(),
        }
    }
}

impl From<MetalEngineError> for LlmError {
    fn from(err: MetalEngineError) -> Self {
        match err {
            MetalEngineError::Core(e) => LlmError::Core(e),
            MetalEngineError::Llm(e) => e,
            MetalEngineError::DeviceUnavailable { reason } => {
                LlmError::BackendUnavailable { reason }
            }
            MetalEngineError::MissingMetalToolchain { detail } => LlmError::BackendUnavailable {
                reason: format!(
                    "missing Metal Toolchain (run `{METAL_TOOLCHAIN_REMEDIATION}`): {detail}"
                ),
            },
            MetalEngineError::InvalidConfig { field, reason } => {
                LlmError::InvalidConfig { field, reason }
            }
            MetalEngineError::PickleFormatBanned { path, extension } => {
                LlmError::PickleFormatBanned { path, extension }
            }
            MetalEngineError::ArithmeticOverflow { context } => {
                LlmError::ArithmeticOverflow { context }
            }
            MetalEngineError::ContextCapacityExceeded { requested, max_ctx } => {
                LlmError::ContextCapacityExceeded { requested, max_ctx }
            }
            MetalEngineError::KvOutOfBounds { requested, current } => {
                LlmError::KvCacheOutOfBounds {
                    requested,
                    current_pos: current,
                }
            }
            MetalEngineError::LockPoisoned { context } => LlmError::LockPoisoned { context },
            MetalEngineError::Io { context, source } => LlmError::Io { context, source },
            other => LlmError::InferenceFailed {
                context: "owo-qwen3-metal",
                detail: other.to_string(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_missing_metal_toolchain_with_remediation() {
        let stderr = "error: cannot execute tool 'metal' due to missing Metal Toolchain; \
                      use: xcodebuild -downloadComponent MetalToolchain";
        let err = classify_metal_toolchain_stderr(stderr);
        assert!(matches!(
            err,
            MetalEngineError::MissingMetalToolchain { .. }
        ));
        let msg = err.to_string();
        assert!(msg.contains("xcodebuild -downloadComponent MetalToolchain"));
    }
}
