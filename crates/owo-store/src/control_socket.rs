//! Opt-in, `getpeereid()`-authenticated read-only Unix domain control socket for OwO Mux.

use std::fmt;
use std::fs::{self, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use owo_core::{
    DictionaryEntry, KeyProvider, MAX_CONFIG_BYTES, OwoError, PRIVATE_FILE_MODE, SessionMode,
    SnippetEntry, SpeakConfig, TranscriptRecord, ensure_private_dir, read_bounded_private,
    validate_safe_subpath,
};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{StoreError, StoreResult};
use crate::feedback::FeedbackStore;
use crate::model::{
    DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT, TranscriptAppContext, render_transcript_markdown,
    validate_non_tmp_dir, validate_transcript_id,
};
use crate::store::TranscriptStore;
use crate::vocab::{VocabLoadMode, load_dictionary, load_snippets};

/// Protocol schema version advertised by the `status` operation (`v2` backwards-compatible).
pub const CONTROL_PROTOCOL_VERSION: u16 = 2;
/// Maximum concurrent `getpeereid()`-authenticated `watch_events` NDJSON streaming clients.
pub const MAX_WATCH_EVENT_CLIENTS: usize = 4;
/// Bounded per-client event queue depth for `watch_events` subscribers.
pub const MAX_WATCH_EVENT_QUEUE: usize = 64;
/// Strict maximum byte size for a single incoming JSON request frame (16 KiB).
pub const MAX_CONTROL_REQUEST_BYTES: usize = 16 * 1024;
/// Maximum byte size accepted by the thin client when reading a JSON response (16 MiB).
pub const MAX_CONTROL_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Per-connection read and write socket timeout (2 seconds).
pub const CONTROL_SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(2);

/// Redaction sentinel emitted by `Debug` on sensitive response text fields.
const REDACTED: &str = "[REDACTED]";
/// Stack chunk size used for bounded socket reads before zeroization (1 KiB).
const READ_CHUNK_BYTES: usize = 1024;
/// Full 12-bit POSIX permission mask used to verify exact `0600` socket permissions.
const POSIX_MODE_MASK: u32 = 0o7777;
/// Process-wide umask mutex serializing temporary `umask(0o077)` transitions around `bind()`.
static UMASK_LOCK: Mutex<()> = Mutex::new(());

fn default_page_limit() -> usize {
    DEFAULT_PAGE_LIMIT
}

/// Read-only query verbs accepted over `control.sock` (zero mutation or shell verbs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlRequest {
    /// Returns standalone health, encryption flag, and transcript count.
    Status,
    /// Returns a bounded page of decrypted transcript summaries from `index.enc`.
    ListTranscripts {
        /// Zero-based index offset (defaults to `0`).
        #[serde(default)]
        offset: usize,
        /// Page size (`1..=MAX_PAGE_LIMIT`, defaults to [`DEFAULT_PAGE_LIMIT`]).
        #[serde(default = "default_page_limit")]
        limit: usize,
    },
    /// Returns a single decrypted transcript with structured segments and Markdown view.
    GetTranscript {
        /// Validated transcript identifier.
        id: String,
    },
    /// Returns validated Sentinel Snippet entries for OwO Mux display/copy.
    ListSnippets,
    /// Returns the most recently persisted dictation transcript (if any).
    GetLatestDictation,
    /// Returns validated personal dictionary entries for OwO Mux display.
    ListDictionary,
    /// Returns non-secret validated `speak.toml` settings for `owo ui speak` local WebView rendering.
    GetSettings,
    /// Returns local feedback vault counts & metrics ONLY (zero raw transcript text).
    GetFeedbackSummary,
    /// Subscribes to a bounded real-time NDJSON event stream (max 4 `getpeereid()` clients).
    WatchEvents,
}

/// Optional live desktop runtime metadata pushed over the `owo-ui -> owo-speak` stdin JSONL pipe.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ControlLiveState {
    /// Current live dictation/meeting state (`idle`, `listening`, `processing`, `command_mode`, `meeting`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_state: Option<String>,
    /// Active application profile label (e.g. `chat`, `ide_code`, `email`, `terminal`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_profile: Option<String>,
    /// Active local ASR runtime flavor (`coreml-parakeet-ane` or `apple-on-device-speech`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_flavor: Option<String>,
    /// Active local cleanup backend (`qwen3-metal` or `deterministic`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_backend: Option<String>,
    /// Active git repository name (basename only, never full local filesystem path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_repo: Option<String>,
}

/// Read-only real-time event frame streamed as NDJSON to `watch_events` subscribers.
///
/// Carries only state/metadata identifiers — never raw dictated text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlEvent {
    /// Live runtime state snapshot updated (emitted immediately on subscribe and on transitions).
    StateChanged {
        /// Wall-clock timestamp in Unix epoch milliseconds (`0` for initial snapshot if unknown).
        timestamp_unix_ms: u64,
        /// Current live runtime state fields.
        state: ControlLiveState,
    },
    /// A dictation completed and persisted (clients may query `get_latest_dictation` if needed).
    DictationCommitted {
        /// Wall-clock timestamp in Unix epoch milliseconds.
        timestamp_unix_ms: u64,
        /// Encrypted transcript record ID if persisted.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        record_id: Option<String>,
        /// Classified application profile label.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_profile: Option<String>,
    },
    /// Dual-channel Meeting Mode started or stopped.
    MeetingStateChanged {
        /// Wall-clock timestamp in Unix epoch milliseconds.
        timestamp_unix_ms: u64,
        /// Whether a meeting recording is currently active.
        active: bool,
        /// Associated encrypted transcript record ID, if any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        record_id: Option<String>,
    },
    /// User flagged the latest dictation in the local encrypted feedback vault.
    FeedbackFlagged {
        /// Wall-clock timestamp in Unix epoch milliseconds.
        timestamp_unix_ms: u64,
        /// Flagged feedback trace ID, if present.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trace_id: Option<String>,
    },
}

/// JSONL message written by `owo-ui` into `owo-speak control-socket serve` stdin pipe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "pipe_op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlPipeMessage {
    /// Replaces the live runtime state snapshot and broadcasts a `StateChanged` event.
    StateUpdate {
        /// Wall-clock timestamp in Unix epoch milliseconds.
        #[serde(default)]
        timestamp_unix_ms: u64,
        /// Updated live state fields.
        state: ControlLiveState,
    },
    /// Broadcasts a typed [`ControlEvent`] to all active `watch_events` subscribers.
    Event {
        /// Event payload to fan out.
        event: ControlEvent,
    },
}

/// Structured error body returned inside `{ "ok": false, "error": ... }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlErrorBody {
    /// Stable machine-readable error code.
    pub code: String,
    /// Human-readable error diagnostic (never contains secret key material).
    pub message: String,
}

/// Wire envelope returned for every `control.sock` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ControlResponse<T> {
    /// Successful response carrying `data`.
    Ok {
        /// Always `true` for success envelopes.
        ok: bool,
        /// Operation-specific payload.
        data: T,
    },
    /// Structured error response carrying `error`.
    Err {
        /// Always `false` for error envelopes.
        ok: bool,
        /// Machine-readable error details.
        error: ControlErrorBody,
    },
}

/// Response payload for `{ "op": "status" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusResponse {
    /// Crate version string.
    pub version: String,
    /// Wire protocol version integer.
    pub protocol_version: u16,
    /// Always `true`: OwO Speak operates 100% standalone.
    pub standalone: bool,
    /// Number of transcripts currently indexed in `index.enc`.
    pub transcript_count: usize,
    /// Always `true`: transcripts and index metadata are AEAD-encrypted at rest.
    pub encrypted: bool,
    /// Maximum `updated_at_unix_ms` across `index.enc` (`0` when store is empty).
    #[serde(default)]
    pub latest_updated_at_unix_ms: u64,
    /// Optional live dictation/meeting state fed over the `owo-ui` stdin pipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_state: Option<String>,
    /// Optional active app profile label fed over the `owo-ui` stdin pipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_profile: Option<String>,
    /// Optional active local ASR flavor fed over the `owo-ui` stdin pipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_flavor: Option<String>,
    /// Optional active local cleanup backend fed over the `owo-ui` stdin pipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_backend: Option<String>,
    /// Optional active repository basename fed over the `owo-ui` stdin pipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_repo: Option<String>,
}

/// Response payload for `{ "op": "get_transcript", "id": ... }`.
///
/// Redacts sensitive text fields in `Debug` and zeroizes them on drop.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptViewResponse {
    /// Core transcript record with speaker-labeled segments.
    pub record: TranscriptRecord,
    /// Last-updated timestamp in Unix epoch milliseconds.
    pub updated_at_unix_ms: u64,
    /// Optional transcript title.
    pub title: Option<String>,
    /// Optional frontmost app metadata.
    pub app_context: Option<TranscriptAppContext>,
    /// Clean rendered transcript text.
    pub clean_text: String,
    /// Formatted timestamped Markdown rendering.
    pub markdown: String,
}

impl fmt::Debug for TranscriptViewResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptViewResponse")
            .field("record", &self.record)
            .field("updated_at_unix_ms", &self.updated_at_unix_ms)
            .field("title", &self.title.as_ref().map(|_| REDACTED))
            .field("app_context", &self.app_context)
            .field("clean_text", &REDACTED)
            .field("markdown", &REDACTED)
            .finish()
    }
}

impl Drop for TranscriptViewResponse {
    fn drop(&mut self) {
        if let Some(title) = &mut self.title {
            title.zeroize();
        }
        self.clean_text.zeroize();
        self.markdown.zeroize();
    }
}

impl ZeroizeOnDrop for TranscriptViewResponse {}

/// Response payload for `{ "op": "list_snippets" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnippetsResponse {
    /// Validated Sentinel Snippet entries.
    pub snippets: Vec<SnippetEntry>,
}

/// Response payload for `{ "op": "get_latest_dictation" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatestDictationResponse {
    /// Most recent persisted dictation transcript, or `None` when none exist.
    pub dictation: Option<TranscriptViewResponse>,
}

/// Response payload for `{ "op": "list_dictionary" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictionaryResponse {
    /// Validated personal dictionary entries.
    pub entries: Vec<DictionaryEntry>,
}

/// Response payload for `{ "op": "get_settings" }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingsResponse {
    /// Non-secret validated OwO Speak configuration (`speak.toml`).
    pub config: SpeakConfig,
}

/// Response payload for `{ "op": "get_feedback_summary" }` (counts & metrics ONLY — zero raw text).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct FeedbackSummaryResponse {
    /// Whether the opt-in encrypted feedback vault is enabled in `speak.toml`.
    pub enabled: bool,
    /// Number of traces currently indexed in `feedback/index.enc`.
    pub trace_count: usize,
    /// Number of indexed traces with encrypted `.owoa` audio.
    pub audio_count: usize,
    /// Total user-flagged dictations.
    pub flagged_count: u64,
    /// Total real paste/injection delivery attempts.
    pub delivery_attempts: u64,
    /// Total automatic cursor delivery successes.
    pub auto_paste_successes: u64,
    /// Auto-Paste Success Rate in `0.0..=1.0` (`None` when zero attempts).
    pub auto_paste_success_rate: Option<f64>,
    /// Total 7-layer guard fallback turns.
    pub guard_fallbacks: u64,
    /// Total post-paste `Accepted` outcomes.
    pub post_paste_accepted: u64,
    /// Total post-paste `Reverted` (`Cmd+Z`) outcomes.
    pub post_paste_reverted: u64,
    /// Total post-paste `Edited` outcomes.
    pub post_paste_edited: u64,
    /// Total post-paste `MajorRewrite` outcomes.
    pub post_paste_major_rewrites: u64,
    /// Count of non-promoted, non-dismissed dictionary candidates awaiting review.
    pub pending_dict_suggestions: usize,
    /// Number of stored evaluation snapshots in encrypted `eval_history.enc`.
    pub eval_history_count: usize,
}

/// Callback supplying non-text aggregate feedback metrics to `control.sock`.
pub type FeedbackSummaryProvider =
    Arc<dyn Fn() -> StoreResult<FeedbackSummaryResponse> + Send + Sync>;

/// Computes a zero-raw-text [`FeedbackSummaryResponse`] from an encrypted [`FeedbackStore`].
pub fn build_feedback_summary<K: KeyProvider>(
    store: &FeedbackStore<K>,
    enabled: bool,
) -> StoreResult<FeedbackSummaryResponse> {
    let traces = store.list_traces()?;
    let telemetry = store.load_telemetry()?;
    let ledger = store.load_dict_candidates()?;
    let history = store.load_eval_history()?;
    let audio_count = traces.iter().filter(|t| t.has_audio).count();
    let pending_dict_suggestions = ledger
        .candidates
        .iter()
        .filter(|c| !c.promoted && !c.dismissed)
        .count();
    Ok(FeedbackSummaryResponse {
        enabled,
        trace_count: traces.len(),
        audio_count,
        flagged_count: telemetry.flagged_count,
        delivery_attempts: telemetry.delivery_attempts,
        auto_paste_successes: telemetry.auto_paste_successes,
        auto_paste_success_rate: telemetry.auto_paste_success_rate(),
        guard_fallbacks: telemetry.guard_fallbacks,
        post_paste_accepted: telemetry.post_paste_accepted,
        post_paste_reverted: telemetry.post_paste_reverted,
        post_paste_edited: telemetry.post_paste_edited,
        post_paste_major_rewrites: telemetry.post_paste_major_rewrites,
        pending_dict_suggestions,
        eval_history_count: history.entries.len(),
    })
}

/// Pure effective-UID match check used by [`verify_peer_credentials`].
pub fn check_peer_euid(peer_euid: u32, expected_euid: u32) -> StoreResult<()> {
    if peer_euid != expected_euid {
        return Err(StoreError::PeerUidMismatch {
            peer_euid,
            expected_euid,
        });
    }
    Ok(())
}

/// Verifies via macOS `getpeereid(2)` that the connected Unix socket peer matches `geteuid()`.
pub fn verify_peer_credentials(stream: &UnixStream) -> StoreResult<u32> {
    let mut peer_euid: libc::uid_t = 0;
    let mut peer_egid: libc::gid_t = 0;
    let fd = stream.as_raw_fd();
    // SAFETY: `fd` is a valid open Unix domain socket owned by `stream`; `peer_euid` and
    // `peer_egid` are valid writable stack pointers for `getpeereid(2)`.
    let rc = unsafe { libc::getpeereid(fd, &raw mut peer_euid, &raw mut peer_egid) };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        return Err(StoreError::PeerAuthFailed {
            reason: format!("getpeereid failed: {os_err}"),
        });
    }
    let expected_euid = current_euid();
    check_peer_euid(peer_euid, expected_euid)?;
    Ok(peer_euid)
}

/// Dispatches a single raw JSON request frame against `store` and `config_dir`, returning
/// a newline-terminated JSON response inside a zeroizing buffer.
pub fn handle_raw_request<K: KeyProvider>(
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
    raw: &[u8],
) -> Zeroizing<Vec<u8>> {
    handle_raw_request_with_context(
        store,
        config_dir,
        vocab_mode,
        raw,
        &ControlLiveState::default(),
        None,
    )
}

/// Dispatches a single raw JSON request frame with optional live state and feedback metrics provider.
pub fn handle_raw_request_with_context<K: KeyProvider>(
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
    raw: &[u8],
    live_state: &ControlLiveState,
    feedback_provider: Option<&FeedbackSummaryProvider>,
) -> Zeroizing<Vec<u8>> {
    if raw.len() > MAX_CONTROL_REQUEST_BYTES {
        return encode_error_line(
            "request_too_large",
            format!(
                "request frame size {} exceeds maximum {} bytes",
                raw.len(),
                MAX_CONTROL_REQUEST_BYTES
            ),
        );
    }

    let trimmed = trim_frame_line_endings(raw);
    if trimmed.is_empty() {
        return encode_error_line("invalid_request", "empty request frame".to_owned());
    }

    let request: ControlRequest = match serde_json::from_slice(trimmed) {
        Ok(req) => req,
        Err(err) => {
            return encode_error_line("invalid_request", format!("malformed request: {err}"));
        }
    };

    dispatch_parsed_request(
        store,
        config_dir,
        vocab_mode,
        request,
        live_state,
        feedback_provider,
    )
}

fn dispatch_parsed_request<K: KeyProvider>(
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
    request: ControlRequest,
    live_state: &ControlLiveState,
    feedback_provider: Option<&FeedbackSummaryProvider>,
) -> Zeroizing<Vec<u8>> {
    match request {
        ControlRequest::Status => match store.status_stats() {
            Ok((transcript_count, latest_updated_at_unix_ms)) => encode_ok_line(&StatusResponse {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                protocol_version: CONTROL_PROTOCOL_VERSION,
                standalone: true,
                transcript_count,
                encrypted: true,
                latest_updated_at_unix_ms,
                live_state: live_state.live_state.clone(),
                active_profile: live_state.active_profile.clone(),
                asr_flavor: live_state.asr_flavor.clone(),
                cleanup_backend: live_state.cleanup_backend.clone(),
                active_repo: live_state.active_repo.clone(),
            }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::ListTranscripts { offset, limit } => match store.list(offset, limit) {
            Ok(page) => encode_ok_line(&page),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::GetTranscript { id } => {
            if let Err(err) = validate_transcript_id(&id) {
                return encode_store_error_line(&err);
            }
            match store.load(&id) {
                Ok(Some(transcript)) => encode_ok_line(&transcript_to_view(&transcript)),
                Ok(None) => encode_error_line("not_found", format!("transcript `{id}` not found")),
                Err(err) => encode_store_error_line(&err),
            }
        }
        ControlRequest::ListSnippets => {
            match load_snippets(config_dir, Some(store.key_provider()), vocab_mode) {
                Ok(snippets) => encode_ok_line(&SnippetsResponse { snippets }),
                Err(err) => encode_store_error_line(&err),
            }
        }
        ControlRequest::GetLatestDictation => match find_latest_dictation(store) {
            Ok(dictation) => encode_ok_line(&LatestDictationResponse { dictation }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::ListDictionary => {
            match load_dictionary(config_dir, Some(store.key_provider()), vocab_mode) {
                Ok(entries) => encode_ok_line(&DictionaryResponse { entries }),
                Err(err) => encode_store_error_line(&err),
            }
        }
        ControlRequest::GetSettings => match load_readonly_speak_config(config_dir) {
            Ok(config) => encode_ok_line(&SettingsResponse { config }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::GetFeedbackSummary => match feedback_provider {
            Some(provider) => match provider() {
                Ok(summary) => encode_ok_line(&summary),
                Err(err) => encode_store_error_line(&err),
            },
            None => encode_ok_line(&FeedbackSummaryResponse::default()),
        },
        ControlRequest::WatchEvents => encode_error_line(
            "stream_required",
            "watch_events requires an active streaming control socket connection".to_owned(),
        ),
    }
}

fn load_readonly_speak_config(vocab_dir: &Path) -> StoreResult<SpeakConfig> {
    let Some(parent) = vocab_dir.parent() else {
        return Ok(SpeakConfig::default());
    };
    let speak_toml = parent.join("speak.toml");
    match fs::symlink_metadata(&speak_toml) {
        Ok(_) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(SpeakConfig::default()),
        Err(source) => {
            return Err(StoreError::Io {
                context: "inspect speak.toml",
                source,
            });
        }
    }
    validate_non_tmp_dir(parent)?;
    let raw = read_bounded_private(parent, Path::new("speak.toml"), MAX_CONFIG_BYTES as u64)?;
    let cfg = SpeakConfig::from_toml_bytes(&raw)?;
    Ok(cfg)
}

fn transcript_to_view(transcript: &crate::model::StoredTranscript) -> TranscriptViewResponse {
    let markdown = render_transcript_markdown(transcript);
    TranscriptViewResponse {
        record: transcript.record.clone(),
        updated_at_unix_ms: transcript.updated_at_unix_ms,
        title: transcript.title.clone(),
        app_context: transcript.app_context.clone(),
        clean_text: transcript.clean_text.clone(),
        markdown: (*markdown).clone(),
    }
}

fn find_latest_dictation<K: KeyProvider>(
    store: &TranscriptStore<K>,
) -> StoreResult<Option<TranscriptViewResponse>> {
    let mut offset = 0_usize;
    loop {
        let page = store.list(offset, MAX_PAGE_LIMIT)?;
        for summary in &page.transcripts {
            if summary.mode == SessionMode::Dictation
                && let Some(transcript) = store.load(&summary.id)?
            {
                return Ok(Some(transcript_to_view(&transcript)));
            }
        }
        offset = offset.saturating_add(page.transcripts.len());
        if page.transcripts.is_empty() || offset >= page.total {
            return Ok(None);
        }
    }
}

struct WatcherSlot {
    id: u64,
    tx: mpsc::SyncSender<ControlEvent>,
}

struct ControlRuntimeState {
    live_state: Mutex<ControlLiveState>,
    feedback_provider: Option<FeedbackSummaryProvider>,
    watchers: Mutex<Vec<WatcherSlot>>,
    watcher_threads: Mutex<Vec<JoinHandle<()>>>,
    next_watcher_id: AtomicU64,
}

impl ControlRuntimeState {
    fn new(feedback_provider: Option<FeedbackSummaryProvider>) -> Self {
        Self {
            live_state: Mutex::new(ControlLiveState::default()),
            feedback_provider,
            watchers: Mutex::new(Vec::new()),
            watcher_threads: Mutex::new(Vec::new()),
            next_watcher_id: AtomicU64::new(1),
        }
    }

    fn snapshot_live_state(&self) -> ControlLiveState {
        self.live_state
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    fn update_live_state(&self, state: ControlLiveState, timestamp_unix_ms: u64) {
        if let Ok(mut guard) = self.live_state.lock() {
            *guard = state.clone();
        }
        self.publish_event(ControlEvent::StateChanged {
            timestamp_unix_ms,
            state,
        });
    }

    fn publish_event(&self, event: ControlEvent) {
        if let Ok(mut slots) = self.watchers.lock() {
            slots.retain(|slot| match slot.tx.try_send(event.clone()) {
                Ok(()) | Err(mpsc::TrySendError::Full(_)) => true,
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            });
        }
    }

    fn register_watcher(&self) -> Option<(u64, mpsc::Receiver<ControlEvent>)> {
        let mut slots = self.watchers.lock().ok()?;
        if slots.len() >= MAX_WATCH_EVENT_CLIENTS {
            return None;
        }
        let id = self.next_watcher_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(MAX_WATCH_EVENT_QUEUE);
        slots.push(WatcherSlot { id, tx });
        Some((id, rx))
    }

    fn unregister_watcher(&self, id: u64) {
        if let Ok(mut slots) = self.watchers.lock() {
            slots.retain(|slot| slot.id != id);
        }
    }

    fn clear_watchers_and_join(&self) {
        if let Ok(mut slots) = self.watchers.lock() {
            slots.clear();
        }
        if let Ok(mut handles) = self.watcher_threads.lock() {
            for handle in handles.drain(..) {
                if handle.join().is_err() {
                    eprintln!("owo-store: control socket watcher thread panicked");
                }
            }
        }
    }
}

/// Hardened opt-in Unix domain socket server exposing read-only transcript/snippet/feedback queries
/// and bounded `watch_events` NDJSON streaming.
pub struct ControlSocketServer<K: KeyProvider> {
    listener: Option<UnixListener>,
    socket_path: PathBuf,
    store: Arc<TranscriptStore<K>>,
    config_dir: PathBuf,
    vocab_mode: VocabLoadMode,
    feedback_provider: Option<FeedbackSummaryProvider>,
    owns_socket_file: bool,
}

impl<K: KeyProvider + 'static> ControlSocketServer<K> {
    /// Binds `control.sock` ONLY when `config.mux_control_socket_enabled == true`.
    ///
    /// Returns `Ok(None)` without touching the filesystem when disabled (default).
    pub fn bind_if_enabled(
        config: &SpeakConfig,
        socket_path: impl AsRef<Path>,
        store: Arc<TranscriptStore<K>>,
        config_dir: PathBuf,
        vocab_mode: VocabLoadMode,
    ) -> StoreResult<Option<Self>> {
        if !config.mux_control_socket_enabled {
            return Ok(None);
        }

        let socket_ref = socket_path.as_ref();
        validate_non_tmp_dir(socket_ref)?;

        let parent = socket_ref.parent().ok_or_else(|| {
            StoreError::Core(OwoError::UnsafePath {
                reason: "control socket path must have a parent directory".to_owned(),
            })
        })?;
        let filename = socket_ref.file_name().ok_or_else(|| {
            StoreError::Core(OwoError::UnsafePath {
                reason: "control socket path must end in a filename".to_owned(),
            })
        })?;

        validate_non_tmp_dir(parent)?;
        let canonical_parent = ensure_private_dir(parent)?;
        validate_non_tmp_dir(&canonical_parent)?;

        let canonical_socket_path = validate_safe_subpath(&canonical_parent, Path::new(filename))?;
        remove_stale_socket_if_present(&canonical_socket_path)?;

        let listener = bind_private_unix_listener(&canonical_socket_path)?;

        Ok(Some(Self {
            listener: Some(listener),
            socket_path: canonical_socket_path,
            store,
            config_dir,
            vocab_mode,
            feedback_provider: None,
            owns_socket_file: true,
        }))
    }

    /// Attaches a custom zero-raw-text [`FeedbackSummaryProvider`] for `get_feedback_summary`.
    #[must_use]
    pub fn with_feedback_summary_provider(mut self, provider: FeedbackSummaryProvider) -> Self {
        self.feedback_provider = Some(provider);
        self
    }

    /// Attaches an encrypted [`FeedbackStore`] for `get_feedback_summary` (counts/metrics only).
    #[must_use]
    pub fn with_feedback_store<FK: KeyProvider + Send + Sync + 'static>(
        self,
        feedback_store: Arc<FeedbackStore<FK>>,
        enabled: bool,
    ) -> Self {
        self.with_feedback_summary_provider(Arc::new(move || {
            build_feedback_summary(&feedback_store, enabled)
        }))
    }

    /// Returns the canonical path of the bound Unix domain socket.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Accepts, authenticates (`getpeereid()`), and serves one connection synchronously.
    pub fn accept_once(&self) -> StoreResult<()> {
        let listener = self.listener.as_ref().ok_or_else(|| StoreError::Io {
            context: "control socket listener unavailable",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        let (stream, _) = listener.accept().map_err(|source| StoreError::Io {
            context: "accept control socket connection",
            source,
        })?;
        let runtime = Arc::new(ControlRuntimeState::new(self.feedback_provider.clone()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        serve_connection(
            stream,
            &self.store,
            &self.config_dir,
            self.vocab_mode,
            &runtime,
            &stop_flag,
        )
    }

    /// Spawns a background accept loop until [`ControlSocketHandle::shutdown`] is called.
    pub fn spawn(mut self) -> StoreResult<ControlSocketHandle> {
        let listener = self.listener.take().ok_or_else(|| StoreError::Io {
            context: "spawn control socket server",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        self.owns_socket_file = false;

        let socket_path = self.socket_path.clone();
        let store = Arc::clone(&self.store);
        let config_dir = self.config_dir.clone();
        let vocab_mode = self.vocab_mode;
        let runtime = Arc::new(ControlRuntimeState::new(self.feedback_provider.take()));
        let worker_runtime = Arc::clone(&runtime);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("owo-control-sock".to_owned())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if worker_stop.load(Ordering::Acquire) {
                        break;
                    }
                    match incoming {
                        Ok(stream) => {
                            if let Err(err) = serve_connection(
                                stream,
                                &store,
                                &config_dir,
                                vocab_mode,
                                &worker_runtime,
                                &worker_stop,
                            ) {
                                eprintln!("owo-store: control socket connection failed: {err}");
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => {
                            if worker_stop.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|source| StoreError::Io {
                context: "spawn control socket accept thread",
                source,
            })?;

        Ok(ControlSocketHandle {
            socket_path,
            stop_flag,
            runtime,
            worker: Some(worker),
        })
    }
}

impl<K: KeyProvider> Drop for ControlSocketServer<K> {
    fn drop(&mut self) {
        self.listener = None;
        if self.owns_socket_file {
            remove_socket_file_best_effort(&self.socket_path);
        }
    }
}

/// Handle to a running background [`ControlSocketServer`] thread.
pub struct ControlSocketHandle {
    socket_path: PathBuf,
    stop_flag: Arc<AtomicBool>,
    runtime: Arc<ControlRuntimeState>,
    worker: Option<JoinHandle<()>>,
}

impl ControlSocketHandle {
    /// Returns the bound Unix domain socket path.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Updates the live desktop state snapshot surfaced in `status` and broadcasts `StateChanged`.
    pub fn update_live_state(&self, state: ControlLiveState, timestamp_unix_ms: u64) {
        self.runtime.update_live_state(state, timestamp_unix_ms);
    }

    /// Publishes a typed [`ControlEvent`] to all connected `watch_events` NDJSON clients.
    pub fn publish_event(&self, event: ControlEvent) {
        self.runtime.publish_event(event);
    }

    /// Parses one JSONL line from the `owo-ui -> owo-speak control-socket serve` stdin pipe
    /// and applies it to the live state snapshot and event subscribers.
    ///
    /// Returns `Ok(true)` when a valid message was applied, `Ok(false)` for blank lines,
    /// and `Err` for malformed or oversized frames.
    pub fn apply_pipe_line(&self, line: &str) -> StoreResult<bool> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        if trimmed.len() > MAX_CONTROL_REQUEST_BYTES {
            return Err(StoreError::RequestTooLarge {
                actual_bytes: trimmed.len(),
                max_bytes: MAX_CONTROL_REQUEST_BYTES,
            });
        }
        let msg: ControlPipeMessage =
            serde_json::from_str(trimmed).map_err(|err| StoreError::Deserialization {
                context: "control.sock stdin pipe JSONL",
                message: err.to_string(),
            })?;
        match msg {
            ControlPipeMessage::StateUpdate {
                timestamp_unix_ms,
                state,
            } => self.update_live_state(state, timestamp_unix_ms),
            ControlPipeMessage::Event { event } => {
                if let ControlEvent::StateChanged { ref state, .. } = event
                    && let Ok(mut guard) = self.runtime.live_state.lock()
                {
                    *guard = state.clone();
                }
                self.publish_event(event);
            }
        }
        Ok(true)
    }

    /// Signals the accept loop and all `watch_events` streams to stop, joins threads, and unlinks `control.sock`.
    pub fn shutdown(mut self) -> StoreResult<()> {
        self.stop_worker()?;
        remove_socket_file_best_effort(&self.socket_path);
        Ok(())
    }

    fn stop_worker(&mut self) -> StoreResult<()> {
        self.stop_flag.store(true, Ordering::Release);
        // Best-effort self-connect unblocks the blocking `accept()` syscall immediately.
        #[expect(
            clippy::let_underscore_must_use,
            reason = "wake-up only; if the listener is already gone there is nothing to unblock"
        )]
        let _ = UnixStream::connect(&self.socket_path);
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| StoreError::LockPoisoned {
                context: "ControlSocketHandle::shutdown join",
            })?;
        }
        self.runtime.clear_watchers_and_join();
        Ok(())
    }
}

impl Drop for ControlSocketHandle {
    fn drop(&mut self) {
        if let Err(err) = self.stop_worker() {
            eprintln!("owo-store: control socket worker stop failed on drop: {err}");
        }
        remove_socket_file_best_effort(&self.socket_path);
    }
}

/// Thin local Unix domain socket client for sending bounded queries to `control.sock`.
pub struct ControlSocketClient;

impl ControlSocketClient {
    /// Sends raw request bytes to `socket_path` and reads a bounded zeroizing response.
    pub fn send_raw(socket_path: &Path, payload: &[u8]) -> StoreResult<Zeroizing<Vec<u8>>> {
        validate_non_tmp_dir(socket_path)?;
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            validate_non_tmp_dir(parent)?;
            if let Ok(canonical_parent) = fs::canonicalize(parent) {
                validate_non_tmp_dir(&canonical_parent)?;
            }
        }
        let meta = fs::symlink_metadata(socket_path).map_err(|source| StoreError::Io {
            context: "inspect control socket path before connect",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(StoreError::Core(OwoError::SymlinkRejected {
                path: socket_path.to_path_buf(),
            }));
        }
        if !meta.file_type().is_socket() {
            return Err(StoreError::Core(OwoError::UnsafePath {
                reason: format!("expected Unix socket at `{}`", socket_path.display()),
            }));
        }

        let mut stream = UnixStream::connect(socket_path).map_err(|source| StoreError::Io {
            context: "connect to control socket",
            source,
        })?;
        stream
            .set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control client read timeout",
                source,
            })?;
        stream
            .set_write_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control client write timeout",
                source,
            })?;

        stream.write_all(payload).map_err(|source| StoreError::Io {
            context: "write control socket request",
            source,
        })?;
        stream.flush().map_err(|source| StoreError::Io {
            context: "flush control socket request",
            source,
        })?;
        #[expect(
            clippy::let_underscore_must_use,
            reason = "half-close is a hint; a dead socket fails the response read below"
        )]
        let _ = stream.shutdown(Shutdown::Write);

        let mut response = Zeroizing::new(Vec::new());
        let mut chunk = Zeroizing::new([0_u8; READ_CHUNK_BYTES]);
        loop {
            match stream.read(&mut *chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let next_len = response.len().checked_add(n).ok_or(StoreError::Core(
                        OwoError::ArithmeticOverflow {
                            context: "control socket response length",
                        },
                    ))?;
                    if next_len > MAX_CONTROL_RESPONSE_BYTES {
                        return Err(StoreError::LimitExceeded {
                            field: "control_response",
                            actual: next_len,
                            max: MAX_CONTROL_RESPONSE_BYTES,
                        });
                    }
                    response.extend_from_slice(&chunk[..n]);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(source) => {
                    return Err(StoreError::Io {
                        context: "read control socket response",
                        source,
                    });
                }
            }
        }
        Ok(response)
    }

    /// Serializes `request` as JSON and returns the raw zeroizing JSON response bytes.
    pub fn request(
        socket_path: &Path,
        request: &ControlRequest,
    ) -> StoreResult<Zeroizing<Vec<u8>>> {
        let mut payload = Zeroizing::new(Vec::with_capacity(256));
        serde_json::to_writer(&mut *payload, request).map_err(|err| StoreError::Serialization {
            context: "control socket request",
            message: err.to_string(),
        })?;
        payload.push(b'\n');
        Self::send_raw(socket_path, &payload)
    }

    /// Opens a streaming `watch_events` NDJSON connection to `socket_path` (validated non-`/tmp`,
    /// non-symlink Unix socket) and sends the `{"op":"watch_events"}\n` subscribe frame.
    pub fn subscribe_events(socket_path: &Path) -> StoreResult<UnixStream> {
        validate_non_tmp_dir(socket_path)?;
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            validate_non_tmp_dir(parent)?;
            if let Ok(canonical_parent) = fs::canonicalize(parent) {
                validate_non_tmp_dir(&canonical_parent)?;
            }
        }
        let meta = fs::symlink_metadata(socket_path).map_err(|source| StoreError::Io {
            context: "inspect control socket path before subscribe",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(StoreError::Core(OwoError::SymlinkRejected {
                path: socket_path.to_path_buf(),
            }));
        }
        if !meta.file_type().is_socket() {
            return Err(StoreError::Core(OwoError::UnsafePath {
                reason: format!("expected Unix socket at `{}`", socket_path.display()),
            }));
        }
        let mut stream = UnixStream::connect(socket_path).map_err(|source| StoreError::Io {
            context: "connect to control socket for watch_events",
            source,
        })?;
        stream
            .set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control watch_events read timeout",
                source,
            })?;
        stream
            .set_write_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
            .map_err(|source| StoreError::Io {
                context: "set control watch_events write timeout",
                source,
            })?;
        stream
            .write_all(b"{\"op\":\"watch_events\"}\n")
            .map_err(|source| StoreError::Io {
                context: "write watch_events subscribe frame",
                source,
            })?;
        stream.flush().map_err(|source| StoreError::Io {
            context: "flush watch_events subscribe frame",
            source,
        })?;
        Ok(stream)
    }
}

/// RAII guard restoring the previous process umask on drop.
struct UmaskGuard {
    previous: libc::mode_t,
}

impl UmaskGuard {
    fn apply(mask: libc::mode_t) -> Self {
        // SAFETY: `libc::umask` is always safe to call; callers hold `UMASK_LOCK` to serialize
        // process-wide umask updates and restore the prior value deterministically on drop.
        let previous = unsafe { libc::umask(mask) };
        Self { previous }
    }
}

impl Drop for UmaskGuard {
    fn drop(&mut self) {
        // SAFETY: Restores the exact `mode_t` previously returned by `libc::umask`.
        unsafe {
            let _ = libc::umask(self.previous);
        }
    }
}

/// Binds a `0600` Unix domain socket under a serialized `umask(0o077)` and verifies its metadata.
fn bind_private_unix_listener(socket_path: &Path) -> StoreResult<UnixListener> {
    let _umask_lock = UMASK_LOCK.lock().map_err(|_| StoreError::LockPoisoned {
        context: "control socket umask guard",
    })?;
    let _umask_guard = UmaskGuard::apply(0o077);

    let listener = UnixListener::bind(socket_path).map_err(|source| StoreError::Io {
        context: "bind control Unix domain socket",
        source,
    })?;

    if let Err(source) = fs::set_permissions(socket_path, Permissions::from_mode(PRIVATE_FILE_MODE))
    {
        drop(listener);
        remove_socket_file_best_effort(socket_path);
        return Err(StoreError::Io {
            context: "set 0600 permissions on control socket",
            source,
        });
    }

    let meta = fs::symlink_metadata(socket_path).map_err(|source| {
        remove_socket_file_best_effort(socket_path);
        StoreError::Io {
            context: "verify bound control socket metadata",
            source,
        }
    })?;
    let mode = meta.permissions().mode() & POSIX_MODE_MASK;
    if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
        drop(listener);
        return Err(StoreError::Core(OwoError::UnsafePath {
            reason: format!(
                "bound path `{}` is not a non-symlink Unix socket",
                socket_path.display()
            ),
        }));
    }
    if meta.uid() != current_euid() || mode != PRIVATE_FILE_MODE {
        drop(listener);
        remove_socket_file_best_effort(socket_path);
        return Err(StoreError::Core(OwoError::InsecurePermissions {
            path: socket_path.to_path_buf(),
            mode,
        }));
    }

    Ok(listener)
}

/// Removes an existing owned stale socket at `socket_path`, failing closed on symlinks or regular files.
fn remove_stale_socket_if_present(socket_path: &Path) -> StoreResult<()> {
    match fs::symlink_metadata(socket_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StoreError::Core(OwoError::SymlinkRejected {
                    path: socket_path.to_path_buf(),
                }));
            }
            if !meta.file_type().is_socket() {
                return Err(StoreError::Core(OwoError::UnsafePath {
                    reason: format!(
                        "refusing to overwrite non-socket file at `{}`",
                        socket_path.display()
                    ),
                }));
            }
            if meta.uid() != current_euid() {
                return Err(StoreError::Core(OwoError::InsecurePermissions {
                    path: socket_path.to_path_buf(),
                    mode: meta.permissions().mode() & POSIX_MODE_MASK,
                }));
            }
            fs::remove_file(socket_path).map_err(|source| StoreError::Io {
                context: "remove stale control socket",
                source,
            })?;
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(source) => Err(StoreError::Io {
            context: "inspect existing control socket path",
            source,
        }),
    }
}

/// Best-effort cleanup removing `socket_path` only when it is a non-symlink Unix socket.
fn remove_socket_file_best_effort(socket_path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(socket_path)
        && !meta.file_type().is_symlink()
        && meta.file_type().is_socket()
        && let Err(err) = fs::remove_file(socket_path)
        && err.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "owo-store: failed to remove control socket {}: {err}",
            socket_path.display()
        );
    }
}

/// Authenticates an accepted peer via `getpeereid()` BEFORE reading payload bytes,
/// reads one bounded request frame, and either writes a structured JSON response or
/// upgrades the connection into a bounded `watch_events` NDJSON stream (max 4 clients).
fn serve_connection<K: KeyProvider>(
    mut stream: UnixStream,
    store: &TranscriptStore<K>,
    config_dir: &Path,
    vocab_mode: VocabLoadMode,
    runtime: &Arc<ControlRuntimeState>,
    stop_flag: &Arc<AtomicBool>,
) -> StoreResult<()> {
    stream
        .set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
        .map_err(|source| StoreError::Io {
            context: "set control server read timeout",
            source,
        })?;
    stream
        .set_write_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))
        .map_err(|source| StoreError::Io {
            context: "set control server write timeout",
            source,
        })?;

    // Mandatory peer authentication BEFORE reading any payload bytes.
    verify_peer_credentials(&stream)?;

    let frame = match read_bounded_request_frame(&mut stream) {
        Ok(frame) => frame,
        Err(StoreError::RequestTooLarge {
            actual_bytes,
            max_bytes,
        }) => {
            let response = encode_error_line(
                "request_too_large",
                format!("request frame size {actual_bytes} exceeds maximum {max_bytes} bytes"),
            );
            write_and_close(stream, &response)?;
            return Ok(());
        }
        Err(err) => return Err(err),
    };

    let trimmed = trim_frame_line_endings(&frame);
    if !trimmed.is_empty()
        && let Ok(ControlRequest::WatchEvents) = serde_json::from_slice::<ControlRequest>(trimmed)
    {
        return attach_watch_events_client(stream, runtime, stop_flag);
    }

    let live_snapshot = runtime.snapshot_live_state();
    let response = handle_raw_request_with_context(
        store,
        config_dir,
        vocab_mode,
        &frame,
        &live_snapshot,
        runtime.feedback_provider.as_ref(),
    );
    write_and_close(stream, &response)
}

fn write_and_close(mut stream: UnixStream, response: &[u8]) -> StoreResult<()> {
    stream
        .write_all(response)
        .map_err(|source| StoreError::Io {
            context: "write control socket response",
            source,
        })?;
    stream.flush().map_err(|source| StoreError::Io {
        context: "flush control socket response",
        source,
    })?;
    #[expect(
        clippy::let_underscore_must_use,
        reason = "response already flushed; a failed shutdown leaves nothing to clean up"
    )]
    let _ = stream.shutdown(Shutdown::Both);
    Ok(())
}

fn attach_watch_events_client(
    mut stream: UnixStream,
    runtime: &Arc<ControlRuntimeState>,
    stop_flag: &Arc<AtomicBool>,
) -> StoreResult<()> {
    let Some((watcher_id, rx)) = runtime.register_watcher() else {
        let err = encode_error_line(
            "too_many_clients",
            format!("maximum {MAX_WATCH_EVENT_CLIENTS} concurrent watch_events clients reached"),
        );
        return write_and_close(stream, &err);
    };

    let initial_snapshot = ControlEvent::StateChanged {
        timestamp_unix_ms: 0,
        state: runtime.snapshot_live_state(),
    };
    let initial_frame = encode_ok_line(&initial_snapshot);
    if stream.write_all(&initial_frame).is_err() || stream.flush().is_err() {
        runtime.unregister_watcher(watcher_id);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "closing the socket anyway; a failed shutdown leaves nothing to clean up"
        )]
        let _ = stream.shutdown(Shutdown::Both);
        return Ok(());
    }

    let rt = Arc::clone(runtime);
    let stop = Arc::clone(stop_flag);
    let spawned = thread::Builder::new()
        .name(format!("owo-ctrl-watch-{watcher_id}"))
        .spawn(move || {
            loop {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(event) => {
                        let line = encode_ok_line(&event);
                        if stream.write_all(&line).is_err() || stream.flush().is_err() {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if peer_closed_nonblocking(&stream) {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            rt.unregister_watcher(watcher_id);
            #[expect(
                clippy::let_underscore_must_use,
                reason = "watcher is exiting; a failed shutdown leaves nothing to clean up"
            )]
            let _ = stream.shutdown(Shutdown::Both);
        });

    match spawned {
        Ok(handle) => {
            if let Ok(mut threads) = runtime.watcher_threads.lock() {
                threads.retain(|h| !h.is_finished());
                threads.push(handle);
            }
        }
        Err(_) => {
            runtime.unregister_watcher(watcher_id);
        }
    }
    Ok(())
}

/// Non-blocking 1-byte `MSG_PEEK` probe detecting closed `watch_events` peers promptly so
/// bounded client slots (`MAX_WATCH_EVENT_CLIENTS = 4`) are reclaimed without waiting for writes.
fn peer_closed_nonblocking(stream: &UnixStream) -> bool {
    let mut byte: u8 = 0;
    // SAFETY: `stream.as_raw_fd()` is a live Unix domain socket and `&mut byte` is a valid 1-byte buffer.
    let rc = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&raw mut byte).cast::<libc::c_void>(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if rc == 0 {
        return true;
    }
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        return !matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted);
    }
    false
}

/// Reads at most `MAX_CONTROL_REQUEST_BYTES` bytes (stopping at `\n` or EOF) into a zeroizing buffer.
fn read_bounded_request_frame(stream: &mut UnixStream) -> StoreResult<Zeroizing<Vec<u8>>> {
    let mut frame = Zeroizing::new(Vec::new());
    let mut chunk = Zeroizing::new([0_u8; READ_CHUNK_BYTES]);

    loop {
        match stream.read(&mut *chunk) {
            Ok(0) => break,
            Ok(n) => {
                let slice = &chunk[..n];
                if let Some(nl_pos) = slice.iter().position(|&b| b == b'\n') {
                    let next_len = frame.len().checked_add(nl_pos).ok_or(StoreError::Core(
                        OwoError::ArithmeticOverflow {
                            context: "control request frame length",
                        },
                    ))?;
                    if next_len > MAX_CONTROL_REQUEST_BYTES {
                        return Err(StoreError::RequestTooLarge {
                            actual_bytes: next_len,
                            max_bytes: MAX_CONTROL_REQUEST_BYTES,
                        });
                    }
                    frame.extend_from_slice(&slice[..nl_pos]);
                    break;
                }
                let next_len = frame.len().checked_add(n).ok_or(StoreError::Core(
                    OwoError::ArithmeticOverflow {
                        context: "control request frame length",
                    },
                ))?;
                if next_len > MAX_CONTROL_REQUEST_BYTES {
                    return Err(StoreError::RequestTooLarge {
                        actual_bytes: next_len,
                        max_bytes: MAX_CONTROL_REQUEST_BYTES,
                    });
                }
                frame.extend_from_slice(slice);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(source) => {
                return Err(StoreError::Io {
                    context: "read control socket request frame",
                    source,
                });
            }
        }
    }

    Ok(frame)
}

fn trim_frame_line_endings(mut raw: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = raw.split_last() {
        if last == b'\n' || last == b'\r' {
            raw = rest;
        } else {
            break;
        }
    }
    raw
}

fn encode_ok_line<T: Serialize>(data: &T) -> Zeroizing<Vec<u8>> {
    let envelope = ControlResponse::Ok { ok: true, data };
    let mut bytes = Zeroizing::new(Vec::with_capacity(1024));
    match serde_json::to_writer(&mut *bytes, &envelope) {
        Ok(()) => {
            bytes.push(b'\n');
            bytes
        }
        Err(err) => encode_error_line("serialization_error", err.to_string()),
    }
}

fn encode_error_line(code: &str, message: String) -> Zeroizing<Vec<u8>> {
    let envelope: ControlResponse<()> = ControlResponse::Err {
        ok: false,
        error: ControlErrorBody {
            code: code.to_owned(),
            message,
        },
    };
    let mut bytes = serde_json::to_vec(&envelope).unwrap_or_else(|_| {
        b"{\"ok\":false,\"error\":{\"code\":\"internal_error\",\"message\":\"failed to encode error\"}}"
            .to_vec()
    });
    bytes.push(b'\n');
    Zeroizing::new(bytes)
}

fn encode_store_error_line(err: &StoreError) -> Zeroizing<Vec<u8>> {
    let code = match err {
        StoreError::InvalidTranscriptId { .. } => "invalid_transcript_id",
        StoreError::TranscriptNotFound { .. } => "not_found",
        StoreError::InvalidPagination { .. } => "invalid_pagination",
        StoreError::RequestTooLarge { .. } => "request_too_large",
        StoreError::MissingMasterKey => "missing_master_key",
        StoreError::RecordIdMismatch { .. } => "record_id_mismatch",
        StoreError::LimitExceeded { .. } => "limit_exceeded",
        StoreError::Core(
            OwoError::DecryptionFailed
            | OwoError::InvalidEnvelope { .. }
            | OwoError::UnsupportedFormatVersion { .. },
        ) => "crypto_error",
        StoreError::Core(
            OwoError::SymlinkRejected { .. }
            | OwoError::InsecurePermissions { .. }
            | OwoError::UnsafePath { .. }
            | OwoError::PathEscapesRoot { .. },
        ) => "security_error",
        _ => "store_error",
    };
    encode_error_line(code, err.to_string())
}

fn current_euid() -> u32 {
    // SAFETY: `geteuid(2)` takes no arguments, has no preconditions, and never fails.
    unsafe { libc::geteuid() }
}
