//! Typed domain error definitions for `owo-fetch`.

use std::path::PathBuf;

/// Result alias using [`FetchError`].
pub type FetchResult<T> = Result<T, FetchError>;

/// Typed error covering manifest validation, security policy enforcement,
/// TLS 1.3 transport, streaming verification, archive extraction, and CLI usage.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    /// Embedded or supplied `models.toml` failed TOML deserialization.
    #[error("failed to parse model manifest TOML: {message}")]
    ManifestParse {
        /// Underlying parser diagnostic.
        message: String,
    },

    /// A model manifest entry violated a required schema or security invariant.
    #[error("invalid manifest entry `{model_id}` field `{field}`: {reason}")]
    ManifestValidation {
        /// Model identifier (or `<manifest>` for top-level errors).
        model_id: String,
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of the invariant failure.
        reason: String,
    },

    /// Requested model identifier does not exist in the manifest.
    #[error("unknown model id `{id}`")]
    UnknownModelId {
        /// Unrecognized model identifier.
        id: String,
    },

    /// Executable Python pickle artifact was unconditionally rejected.
    #[error("banned pickle weight format `{extension}` rejected at `{path}`")]
    BannedPickleArtifact {
        /// Offending path or entry name.
        path: PathBuf,
        /// Matched banned extension (lowercase).
        extension: String,
    },

    /// A URL violated HTTPS-only or allowlisted-host requirements.
    #[error("disallowed URL `{url}`: {reason}")]
    DisallowedUrl {
        /// Rejected URL string.
        url: String,
        /// Explanation of why the URL was refused.
        reason: String,
    },

    /// Redirect chain exceeded the maximum allowed hop count.
    #[error("redirect limit exceeded (max {max_redirects} hops)")]
    TooManyRedirects {
        /// Configured maximum redirect count.
        max_redirects: usize,
    },

    /// Upstream HTTPS server returned a non-200 status code.
    #[error("unexpected HTTP status {status} for `{url}`")]
    HttpStatus {
        /// Request URL that failed.
        url: String,
        /// HTTP status code.
        status: u16,
    },

    /// TLS 1.3 or network transport failed.
    #[error("HTTPS transport failed for `{url}`: {message}")]
    Transport {
        /// Request URL that failed.
        url: String,
        /// Diagnostic error text.
        message: String,
    },

    /// Stream exceeded the pinned byte ceiling and was aborted immediately.
    #[error(
        "stream for `{model_id}` exceeded pinned size: observed {observed_bytes} bytes > expected {expected_bytes} bytes"
    )]
    StreamOversized {
        /// Target model identifier.
        model_id: String,
        /// Exact pinned byte size.
        expected_bytes: u64,
        /// Byte count at abort.
        observed_bytes: u64,
    },

    /// Stream ended before delivering the pinned byte count.
    #[error(
        "stream for `{model_id}` truncated: observed {observed_bytes} bytes < expected {expected_bytes} bytes"
    )]
    StreamTruncated {
        /// Target model identifier.
        model_id: String,
        /// Exact pinned byte size.
        expected_bytes: u64,
        /// Total bytes read before EOF.
        observed_bytes: u64,
    },

    /// Computed SHA-256 digest did not match the pinned manifest digest.
    #[error(
        "SHA-256 mismatch for `{model_id}`: expected {expected_sha256}, actual {actual_sha256}"
    )]
    ChecksumMismatch {
        /// Target model identifier.
        model_id: String,
        /// Pinned lowercase hex SHA-256 digest.
        expected_sha256: String,
        /// Computed lowercase hex SHA-256 digest.
        actual_sha256: String,
    },

    /// An archive entry violated path, link, or file-type safety rules.
    #[error("unsafe archive entry `{entry}`: {reason}")]
    UnsafeArchiveEntry {
        /// Offending entry path inside the archive.
        entry: String,
        /// Reason the entry was rejected.
        reason: String,
    },

    /// Archive extraction exceeded the total uncompressed byte ceiling.
    #[error("archive extraction exceeded maximum allowed size of {limit_bytes} bytes")]
    ArchiveExtractionLimitExceeded {
        /// Configured uncompressed byte ceiling.
        limit_bytes: u64,
    },

    /// Archive extraction exceeded the maximum allowed file/entry count.
    #[error("archive extraction exceeded maximum allowed entry count of {max_files}")]
    ArchiveFileCountExceeded {
        /// Configured entry ceiling.
        max_files: usize,
    },

    /// Directory verification failed one or more integrity or security checks.
    #[error("model verification failed ({} issue(s)): {}", failures.len(), failures.join("; "))]
    VerificationFailed {
        /// Concrete list of verification failures.
        failures: Vec<String>,
    },

    /// Destination path resolution failed due to missing home or unsafe path.
    #[error("invalid destination directory: {reason}")]
    InvalidDestination {
        /// Explanation of why destination resolution failed.
        reason: String,
    },

    /// CLI invocation arguments were invalid or incomplete.
    #[error("invalid CLI arguments: {message}")]
    CliUsage {
        /// Diagnostic message describing the invalid usage.
        message: String,
    },

    /// Core filesystem or hardening error propagated from `owo-core`.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),

    /// Filesystem or OS I/O error with operation context.
    #[error("I/O failure during {context}: {source}")]
    Io {
        /// Static operation context.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}
