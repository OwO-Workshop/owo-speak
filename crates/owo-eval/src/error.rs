//! Typed domain errors for the `owo-eval` offline evaluation harness.

use std::path::PathBuf;

/// Result alias using [`EvalError`].
pub type EvalResult<T> = Result<T, EvalError>;

/// Typed error covering bounded JSONL loading, dataset validation, scoring,
/// latency histograms, report generation, and CLI argument handling.
#[derive(Debug, thiserror::Error)]
pub enum EvalError {
    /// Error propagated from `owo-core` domain or filesystem primitives.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),

    /// Filesystem I/O error with static operation context.
    #[error("I/O failure during {context}: {source}")]
    Io {
        /// Static description of the failing I/O step.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Input file exceeded the bounded byte ceiling before parsing.
    #[error("file `{path}` is {actual_bytes} bytes, exceeding limit of {max_bytes} bytes")]
    FileTooLarge {
        /// Path of the oversized file.
        path: PathBuf,
        /// Observed byte length.
        actual_bytes: u64,
        /// Configured ceiling in bytes.
        max_bytes: u64,
    },

    /// A single JSONL line exceeded the bounded per-line byte ceiling.
    #[error(
        "line {line} in `{path}` is {actual_bytes} bytes, exceeding limit of {max_bytes} bytes"
    )]
    LineTooLarge {
        /// Path of the JSONL file.
        path: PathBuf,
        /// 1-based line number.
        line: usize,
        /// Observed line byte length.
        actual_bytes: usize,
        /// Configured per-line ceiling in bytes.
        max_bytes: usize,
    },

    /// A JSONL file contained more records than the configured upper bound.
    #[error("file `{path}` exceeds maximum record count of {max_records}")]
    TooManyRecords {
        /// Path of the JSONL file.
        path: PathBuf,
        /// Maximum allowed records per file.
        max_records: usize,
    },

    /// A JSONL line failed UTF-8 or JSON deserialization.
    #[error("failed to parse JSON at `{path}`:{line}: {message}")]
    JsonParse {
        /// Path of the JSONL file.
        path: PathBuf,
        /// 1-based line number.
        line: usize,
        /// Underlying parser diagnostic.
        message: String,
    },

    /// Failed to serialize a report or structure to JSON.
    #[error("failed to serialize JSON: {message}")]
    JsonSerialize {
        /// Underlying serializer diagnostic.
        message: String,
    },

    /// An evaluation case failed schema or domain validation.
    #[error("invalid evaluation case `{id}` field `{field}`: {reason}")]
    InvalidCase {
        /// Case identifier (or `<line N>` if the ID itself is invalid).
        id: String,
        /// Field that violated its invariant.
        field: &'static str,
        /// Explanation of the invariant failure.
        reason: String,
    },

    /// Two evaluation cases shared the same `id` within a dataset.
    #[error("duplicate dataset case id `{id}` at line {line}")]
    DuplicateId {
        /// Duplicated case identifier.
        id: String,
        /// 1-based line number of the duplicate.
        line: usize,
    },

    /// Dataset file contained zero evaluation cases.
    #[error("dataset `{path}` contains zero cases")]
    EmptyDataset {
        /// Path of the empty dataset file.
        path: PathBuf,
    },

    /// Predictions file did not include an entry for a required dataset case ID.
    #[error("missing prediction for case id `{id}`")]
    MissingPrediction {
        /// Missing case identifier.
        id: String,
    },

    /// Two prediction records shared the same `id`.
    #[error("duplicate prediction id `{id}` at line {line}")]
    DuplicatePrediction {
        /// Duplicated prediction identifier.
        id: String,
        /// 1-based line number of the duplicate.
        line: usize,
    },

    /// Input or output path violated fail-closed path hygiene (symlink, FIFO, `/tmp`, traversal).
    #[error("unsafe path rejected: {reason}")]
    UnsafePath {
        /// Reason the path was rejected.
        reason: String,
    },

    /// Gate threshold configuration fell outside valid bounds.
    #[error("invalid threshold `{field}`: {reason}")]
    InvalidThreshold {
        /// Name of the invalid threshold field.
        field: &'static str,
        /// Explanation of the invalid value.
        reason: String,
    },

    /// Latency sample had invalid timestamps or exceeded histogram bounds.
    #[error("invalid latency sample: {reason}")]
    InvalidLatencySample {
        /// Explanation of why the sample was rejected.
        reason: String,
    },

    /// Underlying `hdrhistogram` construction or recording error.
    #[error("latency histogram error: {reason}")]
    HistogramBuild {
        /// Diagnostic returned by `hdrhistogram`.
        reason: String,
    },

    /// Static regex pattern failed to compile.
    #[error("failed to compile regex `{pattern}`: {message}")]
    RegexCompile {
        /// Pattern name or source.
        pattern: &'static str,
        /// Underlying regex error message.
        message: String,
    },

    /// CLI arguments were missing, unknown, or mutually incompatible.
    #[error("CLI usage error: {message}")]
    CliUsage {
        /// Human-readable usage diagnostic.
        message: String,
    },
}
