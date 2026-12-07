//! Typed domain and security errors for `owo-store`.

/// Result alias using [`StoreError`].
pub type StoreResult<T> = Result<T, StoreError>;

/// Typed error covering encrypted store persistence, vocabulary loaders, and control socket IPC.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// Underlying `owo-core` domain, filesystem, or cryptographic failure.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),

    /// Transcript identifier failed strict filename/AAD slug validation or used a reserved name.
    #[error("invalid transcript identifier: {reason}")]
    InvalidTranscriptId {
        /// Explanation of why the transcript identifier was rejected.
        reason: String,
    },

    /// Requested transcript record does not exist in the store.
    #[error("transcript `{id}` not found")]
    TranscriptNotFound {
        /// Validated transcript identifier that was not found.
        id: String,
    },

    /// Decrypted transcript payload contained a different `record_id` than the requested file/AAD.
    #[error("decrypted record_id `{actual}` does not match expected `{expected}`")]
    RecordIdMismatch {
        /// Record ID requested by the caller and bound into AEAD AAD.
        expected: String,
        /// Record ID decoded from the decrypted payload.
        actual: String,
    },

    /// Encrypted data exists on disk, but the configured `KeyProvider` returned no master key.
    #[error("master encryption key is missing from the key provider")]
    MissingMasterKey,

    /// Serializing a store record, index, config file, or IPC payload failed.
    #[error("failed to serialize {context}: {message}")]
    Serialization {
        /// Static context naming the payload being serialized.
        context: &'static str,
        /// Underlying serializer diagnostic.
        message: String,
    },

    /// Deserializing a store record, index, config file, or IPC payload failed.
    #[error("failed to deserialize {context}: {message}")]
    Deserialization {
        /// Static context naming the payload being deserialized.
        context: &'static str,
        /// Underlying deserializer diagnostic.
        message: String,
    },

    /// Collection or text size exceeded an enforced security bound.
    #[error("limit exceeded for `{field}`: {actual} exceeds maximum {max}")]
    LimitExceeded {
        /// Field or collection name that exceeded its cap.
        field: &'static str,
        /// Observed size or count.
        actual: usize,
        /// Enforced maximum bound.
        max: usize,
    },

    /// Pagination arguments (`offset` / `limit`) violated protocol bounds.
    #[error("invalid pagination parameters: {reason}")]
    InvalidPagination {
        /// Explanation of why pagination arguments were rejected.
        reason: String,
    },

    /// Internal synchronization lock was poisoned by a panic in another thread.
    #[error("internal lock poisoned during {context}")]
    LockPoisoned {
        /// Static context describing the lock.
        context: &'static str,
    },

    /// OS peer-credential lookup (`getpeereid` / `LOCAL_PEERTOKEN`) failed on a Unix domain socket connection.
    #[error("peer credential verification failed: {reason}")]
    PeerAuthFailed {
        /// Reason peer verification failed.
        reason: String,
    },

    /// Connecting Unix socket peer effective UID did not match this process's `geteuid()`.
    #[error("peer effective UID {peer_euid} does not match expected UID {expected_euid}")]
    PeerUidMismatch {
        /// Effective UID reported by `getpeereid()` or `LOCAL_PEERTOKEN`.
        peer_euid: u32,
        /// Expected effective UID of the server process.
        expected_euid: u32,
    },

    /// Control socket request exceeded the maximum allowed frame size.
    #[error("control socket request size {actual_bytes} bytes exceeds limit of {max_bytes} bytes")]
    RequestTooLarge {
        /// Observed frame size in bytes.
        actual_bytes: usize,
        /// Maximum allowed frame size in bytes.
        max_bytes: usize,
    },

    /// Required environment variable (such as `HOME`) was unset or invalid.
    #[error("invalid environment variable `{var}`: {reason}")]
    EnvironmentError {
        /// Name of the environment variable.
        var: &'static str,
        /// Why the value could not be used.
        reason: String,
    },

    /// Underlying OS I/O error with operation context.
    #[error("I/O failure during {context}: {source}")]
    Io {
        /// Static description of the failing operation.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}
