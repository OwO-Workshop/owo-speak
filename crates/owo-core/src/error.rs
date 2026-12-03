//! Typed domain error definitions for `owo-core`.

use std::path::PathBuf;

/// Result alias using [`OwoError`].
pub type OwoResult<T> = Result<T, OwoError>;

/// Typed error covering config parsing, domain validation, filesystem security,
/// memory capacity, cryptographic operations, and key-provider failures.
#[derive(Debug, thiserror::Error)]
pub enum OwoError {
    /// Configuration input exceeded the allowed byte ceiling before parsing.
    #[error("config payload too large: {actual_bytes} bytes exceeds limit of {max_bytes} bytes")]
    ConfigTooLarge {
        /// Actual byte length of the config input.
        actual_bytes: usize,
        /// Configured maximum byte length.
        max_bytes: usize,
    },

    /// Configuration TOML could not be decoded or contained unknown fields.
    #[error("failed to parse config TOML: {message}")]
    ConfigParse {
        /// Underlying parser diagnostic.
        message: String,
    },

    /// A parsed configuration field fell outside its allowed range or format.
    #[error("invalid config field `{field}`: {reason}")]
    ConfigValidation {
        /// Name of the invalid configuration field.
        field: &'static str,
        /// Explanation of why the value was rejected.
        reason: String,
    },

    /// A domain object field violated its structural or length invariant.
    #[error("invalid domain field `{field}`: {reason}")]
    InvalidDomainValue {
        /// Name of the invalid domain field.
        field: &'static str,
        /// Explanation of the invariant failure.
        reason: String,
    },

    /// A path failed lexical or type validation (e.g. NUL, control char, traversal, non-dir).
    #[error("unsafe path rejected: {reason}")]
    UnsafePath {
        /// Explanation of why the path is unsafe.
        reason: String,
    },

    /// A symlink was encountered at a security-sensitive location.
    #[error("symlink rejected at private path: {path}")]
    SymlinkRejected {
        /// Path that resolved to a symlink.
        path: PathBuf,
    },

    /// A resolved path escaped its expected root directory.
    #[error("path `{path}` escapes root directory `{root}`")]
    PathEscapesRoot {
        /// Resolved target path.
        path: PathBuf,
        /// Expected containing root directory.
        root: PathBuf,
    },

    /// A private directory or file had unsafe POSIX permissions or foreign ownership.
    #[error("insecure permissions {mode:#o} on private path `{path}`")]
    InsecurePermissions {
        /// Path with insecure permissions.
        path: PathBuf,
        /// Observed POSIX mode bits.
        mode: u32,
    },

    /// A file or payload exceeded the caller-provided maximum byte limit.
    #[error("payload size {actual_bytes} bytes exceeds limit of {max_bytes} bytes")]
    PayloadTooLarge {
        /// Observed byte size.
        actual_bytes: u64,
        /// Maximum allowed byte size.
        max_bytes: u64,
    },

    /// Underlying filesystem or OS I/O error with operation context.
    #[error("I/O failure during {context}: {source}")]
    Io {
        /// Static operation context describing the failing step.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// OS CSPRNG failed to supply random bytes.
    #[error("CSPRNG failure (os_error {os_error:?})")]
    RandomGenerationFailed {
        /// Optional platform OS error code returned by `getrandom`.
        os_error: Option<i32>,
    },

    /// Encrypted envelope failed structural validation before decryption.
    #[error("invalid encrypted envelope: {reason}")]
    InvalidEnvelope {
        /// Static description of the structural violation.
        reason: &'static str,
    },

    /// Encrypted envelope declared an unsupported format version.
    #[error("unsupported envelope format version {found} (expected {expected})")]
    UnsupportedFormatVersion {
        /// Version encoded in the envelope header.
        found: u16,
        /// Version supported by this build.
        expected: u16,
    },

    /// Authenticated encryption failed.
    #[error("AEAD encryption failed")]
    EncryptionFailed,

    /// Authenticated decryption or AAD/tag verification failed.
    #[error("AEAD decryption or authentication failed")]
    DecryptionFailed,

    /// Master key bytes did not match the required 256-bit length.
    #[error("invalid master key length {actual} bytes (expected {expected})")]
    InvalidKeyLength {
        /// Supplied key byte length.
        actual: usize,
        /// Required key byte length.
        expected: usize,
    },

    /// Key provider is unavailable in the current runtime context (e.g. locked or unentitled).
    #[error("key provider unavailable (OSStatus {status}): {reason}")]
    KeyProviderUnavailable {
        /// macOS Security.framework `OSStatus` code.
        status: i32,
        /// Human-readable reason for unavailability.
        reason: String,
    },

    /// Key provider returned an unexpected failure status.
    #[error("key provider failed during {operation} (status {status:?})")]
    KeyProviderFailed {
        /// Keychain or store operation that failed.
        operation: &'static str,
        /// Optional platform `OSStatus` code (`None` for internal/lock failures).
        status: Option<i32>,
    },

    /// Fixed-capacity buffer could not accommodate additional elements.
    #[error("fixed buffer capacity exceeded: requested {requested}, capacity {capacity}")]
    CapacityExceeded {
        /// Total elements needed after the write.
        requested: usize,
        /// Fixed buffer capacity.
        capacity: usize,
    },

    /// Checked integer arithmetic overflowed.
    #[error("arithmetic overflow during {context}")]
    ArithmeticOverflow {
        /// Static description of the overflowing calculation.
        context: &'static str,
    },

    /// Process hardening syscall (such as `setrlimit`) failed.
    #[error("process hardening failed during {context}: {source}")]
    ProcessHardeningFailed {
        /// Hardening operation that failed.
        context: &'static str,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
}
