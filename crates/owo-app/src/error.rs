//! Typed domain and CLI errors for `owo-app` (`RULE-025`: zero panics on user input or I/O).

use std::path::PathBuf;

use thiserror::Error;

/// Result alias for `owo-app` operations.
pub type AppResult<T> = Result<T, AppError>;

/// Errors returned by `owo-speak` CLI and `owo-ui` host operations.
#[derive(Debug, Error)]
pub enum AppError {
    /// Invalid CLI arguments or subcommand usage.
    #[error("cli usage error: {message}")]
    CliUsage {
        /// Human-readable usage diagnostic.
        message: String,
    },
    /// Invalid WAV input file or unsupported format.
    #[error("invalid wav file `{path}`: {reason}")]
    InvalidWav {
        /// Path of the WAV file.
        path: PathBuf,
        /// Specific validation failure reason.
        reason: String,
    },
    /// One or more zero-tolerance evaluation gates failed.
    #[error("evaluation gate failed: {summary}")]
    EvalGateFailed {
        /// Concise failure summary citing failed gates.
        summary: String,
        /// The `--json` report, which `owo-speak` prints to stdout before the error; `None` without
        /// `--json` or when the run stopped before a report existed.
        report_json: Option<String>,
    },
    /// Filesystem or OS I/O error with operation context.
    #[error("i/o error during {context}: {source}")]
    Io {
        /// Operation description.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
    /// Configuration serialization/deserialization error.
    #[error("config error ({context}): {message}")]
    Config {
        /// Config file or section context.
        context: &'static str,
        /// Diagnostic message.
        message: String,
    },
    /// Core domain/security error.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),
    /// XPC core engine error.
    #[error(transparent)]
    Xpc(#[from] owo_core_xpc::XpcCoreError),
    /// Audio DSP/VAD error.
    #[error(transparent)]
    Audio(#[from] owo_audio::AudioError),
    /// ASR backend error.
    #[error(transparent)]
    Asr(#[from] owo_asr::AsrError),
    /// Dictation pipeline error.
    #[error(transparent)]
    Dictation(#[from] owo_dictation::DictationError),
    /// Cleanup LLM backend error.
    #[error(transparent)]
    Llm(#[from] owo_llm::LlmError),
    /// macOS system integration error.
    #[error(transparent)]
    MacOs(#[from] owo_macos::MacOsError),
    /// Meeting mode error.
    #[error(transparent)]
    Meeting(#[from] owo_meeting::MeetingError),
    /// Encrypted transcript store error.
    #[error(transparent)]
    Store(#[from] owo_store::StoreError),
    /// Evaluation harness error.
    #[error(transparent)]
    Eval(#[from] owo_eval::error::EvalError),
}
