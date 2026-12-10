//! Encrypted local Transcript Store, validated personal dictionary/snippets loaders,
//! and default-ON (opt-out) `getpeereid()` + `LOCAL_PEERTOKEN`-authenticated local query & Service RPC `control.sock` server for OwO Speak.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Default-ON (opt-out), `getpeereid()` + `LOCAL_PEERTOKEN`-authenticated Unix domain control socket for local queries and Service RPC.
pub mod control_socket;
/// Typed Service RPC request/response models and lifecycle parameter validators for `control.sock`.
mod control_socket_rpc;
/// Typed domain and security errors for `owo-store`.
pub mod error;
/// AEAD-encrypted opt-in dogfood Feedback Vault (`FeedbackStore<K>`).
pub mod feedback;
/// Structured `owo_ctl::logging` helper for `owo-store`.
mod logging;
/// Pure data models, validation rules, pagination helpers, and Markdown rendering.
pub mod model;
/// Encrypted-at-rest local Transcript Store (`*.owoe` + `index.enc`) and explicit manual export.
pub mod store;
/// Validated bounded loaders and writers for AEAD-encrypted `dictionary.owoe` / `snippets.owoe`.
pub mod vocab;

pub use control_socket::{
    CONTROL_PROTOCOL_SEMVER, CONTROL_PROTOCOL_VERSION, CONTROL_SOCKET_IO_TIMEOUT,
    ConfigReloadResponse, ControlCommandInvokeHandler, ControlErrorBody, ControlEvent,
    ControlLiveState, ControlPipeMessage, ControlPipeRpcRequest, ControlRequest, ControlResponse,
    ControlSocketClient, ControlSocketHandle, ControlSocketServer, DictationActionResponse,
    DictionaryResponse, FeedbackSummaryProvider, FeedbackSummaryResponse, LatestDictationResponse,
    LifecycleCloseWindowsRpcResponse, LifecycleQuitRpcResponse, LiveSessionMode,
    LiveSnapshotProvider, LiveSnapshotResponse, LiveTranscriptBuffer, LiveTranscriptEntry,
    MAX_CONTROL_REQUEST_BYTES, MAX_CONTROL_RESPONSE_BYTES, MAX_LIVE_ENTRY_TEXT_BYTES,
    MAX_LIVE_TRANSCRIPT_ENTRIES, MAX_WATCH_EVENT_CLIENTS, MAX_WATCH_EVENT_QUEUE,
    MeetingActionResponse, OwodStatusResponse, PeerCredentials, PermissionOpenSettingsResponse,
    PermissionRequestAction, PermissionRequestResponse, PermissionsStatusResponse, RpcResponseSink,
    ServicePermissionKind, ServiceRpcHandler, ServiceRpcRequest, ServiceRpcResponse,
    ServiceSettingsPane, SettingsResponse, SnippetsResponse, StatusResponse, ThemeSetResponse,
    TranscriptCopyResponse, TranscriptFlagResponse, TranscriptViewResponse, UpdateDrainRpcResponse,
    build_feedback_summary, check_peer_audit_token, check_peer_euid, format_speaker_label,
    handle_raw_request, handle_raw_request_with_context, truncate_live_text,
    verify_peer_credentials,
};
pub use error::{StoreError, StoreResult};
pub use feedback::{
    DICT_CANDIDATES_FILENAME, EVAL_HISTORY_FILENAME, EvalHistoryEntry, EvalHistoryStore,
    FEEDBACK_AUDIO_DIR, FEEDBACK_AUDIO_EXTENSION, FEEDBACK_AUDIO_SAMPLE_RATE_HZ,
    FEEDBACK_INDEX_FILENAME, FEEDBACK_SCHEMA_VERSION, FEEDBACK_TELEMETRY_FILENAME,
    FEEDBACK_TRACE_EXTENSION, FEEDBACK_TRACES_DIR, FeedbackExclusionReason, FeedbackIndex,
    FeedbackSecurityContext, FeedbackStore, FeedbackTelemetry, FeedbackTrace, FeedbackTraceSummary,
    InjectionOutcomeKind, MAX_EVAL_HISTORY_ENTRIES, MAX_FEEDBACK_AUDIO_FILE_BYTES,
    MAX_FEEDBACK_AUDIO_SAMPLES, MAX_FEEDBACK_AUDIO_SECS, MAX_FEEDBACK_META_FILE_BYTES,
    MAX_FEEDBACK_TRACE_FILE_BYTES, PostPasteEditRecord, PostPasteOutcomeKind,
    ProgressiveClauseTrace, PruneReport, SaveTraceOutcome, StageLatenciesMs,
    default_feedback_store_dir, should_exclude_from_feedback,
};
pub use model::{
    DEFAULT_PAGE_LIMIT, INDEX_AAD_ID, INDEX_FILENAME, INDEX_SCHEMA_VERSION, MAX_CLEAN_TEXT_BYTES,
    MAX_INDEX_ENTRIES, MAX_INDEX_FILE_BYTES, MAX_PAGE_LIMIT, MAX_SEGMENTS_PER_TRANSCRIPT,
    MAX_TITLE_CHARS, MAX_TRANSCRIPT_FILE_BYTES, StoreIndex, StoredTranscript,
    TRANSCRIPT_FILE_EXTENSION, TRANSCRIPT_PAYLOAD_VERSION, TranscriptAppContext, TranscriptPage,
    TranscriptSummary, format_timestamp_ms, render_transcript_markdown, transcript_filename,
    validate_non_tmp_dir, validate_transcript_id,
};
pub use store::{
    TranscriptStore, default_app_support_dir, default_config_dir, default_control_socket_path,
    default_transcript_store_dir, default_vault_dir,
};
pub use vocab::{
    DICTIONARY_AAD_ID, DICTIONARY_ENCRYPTED_FILENAME, MAX_DICTIONARY_ENTRIES,
    MAX_DICTIONARY_FILE_BYTES, MAX_SNIPPET_ENTRIES, MAX_SNIPPETS_FILE_BYTES, SNIPPETS_AAD_ID,
    SNIPPETS_ENCRYPTED_FILENAME, VOCAB_ENCRYPTED_SCHEMA_VERSION, load_dictionary,
    load_dictionary_encrypted, load_snippets, load_snippets_encrypted, save_dictionary_encrypted,
    save_snippets_encrypted,
};
