//! Core domain types, fail-closed filesystem helpers, memory hygiene wrappers,
//! and AEAD encryption-at-rest primitives for OwO Speak.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// AEAD encryption-at-rest and macOS Data Protection Keychain key providers.
pub mod crypto;
/// Canonical domain types shared across OwO Speak crates.
pub mod domain;
/// Typed domain errors for OwO Speak core operations.
pub mod error;
/// Fail-closed filesystem helpers enforcing `0700`/`0600` permissions and atomic writes.
pub mod fs;
/// In-memory hygiene wrappers, fixed-capacity buffers, and core-dump suppression.
pub mod memory;

pub use crypto::{
    DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT, DEFAULT_KEYCHAIN_ACCOUNT, DEFAULT_KEYCHAIN_SERVICE,
    ENVELOPE_ALG_AES_256_GCM, ENVELOPE_FORMAT_VERSION, ENVELOPE_HEADER_LEN,
    ENVELOPE_KEY_ID_DEFAULT, ENVELOPE_MAGIC, InMemoryKeyProvider, KeyProvider, KeychainKeyProvider,
    MASTER_KEY_LEN, MIN_ENVELOPE_LEN, MasterKey, NONCE_LEN, TAG_LEN, decrypt_record,
    encrypt_record,
};
pub use domain::{
    AppContext, CleanupLevel, CleanupProvider, CommandSettings,
    DEFAULT_FEEDBACK_DICT_PROMOTE_THRESHOLD, DEFAULT_FEEDBACK_MAX_DISK_MB,
    DEFAULT_FEEDBACK_MAX_TRACES, DEFAULT_FEEDBACK_RETENTION_DAYS, DEFAULT_PRE_ROLL_MS,
    DEFAULT_VAD_PAUSE_MS, DictLearningMode, DictationSettings, DictionaryEntry, FeedbackSettings,
    HotkeyBinding, HotkeyMode, HudSettings, MAX_APP_IDENTIFIER_CHARS, MAX_CONFIG_BYTES,
    MAX_CONTEXT_CHARS, MAX_DICTIONARY_ALIASES, MAX_DICTIONARY_TERM_CHARS,
    MAX_FEEDBACK_DICT_PROMOTE_THRESHOLD, MAX_FEEDBACK_EXCLUDED_BUNDLES, MAX_FEEDBACK_MAX_DISK_MB,
    MAX_FEEDBACK_MAX_TRACES, MAX_FEEDBACK_RETENTION_DAYS, MAX_FEEDBACK_SAMPLE_DELAY_SECS,
    MAX_FEEDBACK_SAMPLE_DELAYS, MAX_MODEL_ID_CHARS, MAX_PRE_ROLL_MS, MAX_RECORD_ID_CHARS,
    MAX_SHORTCUT_CHARS, MAX_SNIPPET_PAYLOAD_CHARS, MAX_SNIPPET_TRIGGER_CHARS, MAX_STYLE_OVERRIDES,
    MAX_VAD_PAUSE_MS, MIN_FEEDBACK_DICT_PROMOTE_THRESHOLD, MIN_FEEDBACK_MAX_DISK_MB,
    MIN_FEEDBACK_MAX_TRACES, MIN_FEEDBACK_RETENTION_DAYS, MIN_FEEDBACK_SAMPLE_DELAY_SECS,
    MIN_PRE_ROLL_MS, MIN_VAD_PAUSE_MS, MeetingSettings, ModelSelection, SessionMode, SnippetEntry,
    SpeakConfig, SpeakerLabel, StylePreset, StyleSettings, ToneProfile, TranscriptRecord,
    TranscriptSegment,
};
pub use error::{OwoError, OwoResult};
pub use fs::{
    DEFAULT_XPC_MODELS_REL, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, StagedPrivateFile,
    atomic_write_private, ensure_private_dir, read_bounded_private, validate_safe_subpath,
};
pub use memory::{FixedBuffer, SensitiveBytes, SensitivePcm, SensitiveText, disable_core_dumps};
