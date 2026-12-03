//! Typed domain errors for `owo-dictation`.

use thiserror::Error;

/// Convenience result alias returning [`DictationError`].
pub type DictationResult<T> = Result<T, DictationError>;

/// Typed failure modes across snippet compilation, phonetic indexing, prompt assembly,
/// and pipeline verification.
#[derive(Debug, Error)]
pub enum DictationError {
    /// Underlying core domain or configuration validation error.
    #[error("core domain error: {0}")]
    Core(#[from] owo_core::OwoError),

    /// Caller-supplied text or collection exceeded its security bound before allocation.
    #[error("input `{field}` exceeds maximum bound: actual {actual}, max {max}")]
    InputTooLarge {
        /// Name of the bounded field or collection.
        field: &'static str,
        /// Actual observed count or byte length.
        actual: usize,
        /// Configured upper bound.
        max: usize,
    },

    /// Caller-supplied configuration or payload violated a structural invariant.
    #[error("invalid `{field}`: {reason}")]
    InvalidInput {
        /// Name of the invalid field.
        field: &'static str,
        /// Diagnostic description of the violation.
        reason: String,
    },

    /// Parsing a TOML dictionary or snippet configuration failed.
    #[error("failed to parse {kind} TOML: {message}")]
    ConfigParse {
        /// Configuration file kind (`snippets` or `dictionary`).
        kind: &'static str,
        /// Underlying parser error message.
        message: String,
    },

    /// Building the Aho-Corasick snippet automaton failed.
    #[error("failed to build snippet automaton: {message}")]
    AutomatonBuild {
        /// Error returned by `aho-corasick`.
        message: String,
    },

    /// Compiling an internal regular expression failed.
    #[error("failed to compile regex `{name}`: {message}")]
    RegexCompile {
        /// Static identifier of the regex.
        name: &'static str,
        /// Underlying regex error message.
        message: String,
    },

    /// OS CSPRNG (`getrandom`) failed while generating per-request spotlighting delimiters.
    #[error("random delimiter generation failed (os_error: {os_error:?})")]
    RandomnessFailed {
        /// Optional platform OS error code.
        os_error: Option<i32>,
    },

    /// Checked integer arithmetic overflowed.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Static description of the overflowing calculation.
        context: &'static str,
    },
}
