//! Default-ON (opt-out), `getpeereid()` + `LOCAL_PEERTOKEN`-authenticated Unix domain control socket for local queries and Service RPC.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, Permissions};
use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use owo_core::{
    DictionaryEntry, KeyProvider, MAX_CONFIG_BYTES, OwoError, PRIVATE_FILE_MODE, SessionMode,
    SnippetEntry, SpeakConfig, SpeakerLabel, TranscriptRecord, ensure_private_dir,
    read_bounded_private, validate_safe_subpath,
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
use crate::vocab::{load_dictionary, load_snippets};

/// Protocol schema version advertised by the `status` operation (`v2` backwards-compatible).
pub const CONTROL_PROTOCOL_VERSION: u16 = 2;
/// Strict SemVer 2.0.0 protocol version advertised by the `status` operation.
pub const CONTROL_PROTOCOL_SEMVER: &str = "2.0.0";
/// Maximum concurrent `getpeereid()` + `LOCAL_PEERTOKEN`-authenticated `watch_events` NDJSON streaming clients.
pub const MAX_WATCH_EVENT_CLIENTS: usize = 4;
/// Bounded per-client event queue depth for `watch_events` subscribers.
pub const MAX_WATCH_EVENT_QUEUE: usize = 64;
/// Maximum number of live transcript entries retained in RAM for `live.snapshot` polling.
pub const MAX_LIVE_TRANSCRIPT_ENTRIES: usize = 256;
/// Maximum UTF-8 byte length of a single live transcript entry's `text` payload.
///
/// Kept at 2048 bytes so even worst-case 6x JSON `\u00XX` escaping stays strictly below
/// [`MAX_CONTROL_REQUEST_BYTES`] (16 KiB) on the `owo-ui -> owo-speak` stdin pipe.
pub const MAX_LIVE_ENTRY_TEXT_BYTES: usize = 2048;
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
/// Pause after a failed `accept()` so a persistent error (e.g. `EMFILE`) cannot spin the thread.
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(100);
/// macOS Unix-domain socket option level (`SOL_LOCAL` from `<sys/un.h>`).
const SOL_LOCAL: libc::c_int = 0;
/// macOS socket option retrieving the peer's kernel `audit_token_t` (`LOCAL_PEERTOKEN` from `<sys/un.h>`).
const LOCAL_PEERTOKEN: libc::c_int = 0x006;
/// Kernel sentinel for an unset `audit_token_t` (`INVALID_AUDIT_TOKEN_VALUE` from `<mach/message.h>`).
const INVALID_AUDIT_TOKEN: [u32; 8] = [u32::MAX; 8];
/// Process-wide umask mutex serializing temporary `umask(0o077)` transitions around `bind()`.
static UMASK_LOCK: Mutex<()> = Mutex::new(());

/// C ABI layout of macOS `audit_token_t` (`unsigned int val[8]` from `<mach/message.h>`).
#[repr(C)]
#[derive(Clone, Copy)]
struct RawAuditToken {
    /// Eight 32-bit audit token words populated by the kernel.
    val: [u32; 8],
}

#[link(name = "bsm")]
unsafe extern "C" {
    fn audit_token_to_euid(atoken: RawAuditToken) -> libc::uid_t;
    fn audit_token_to_egid(atoken: RawAuditToken) -> libc::gid_t;
    fn audit_token_to_pid(atoken: RawAuditToken) -> libc::pid_t;
    fn audit_token_to_pidversion(atoken: RawAuditToken) -> libc::c_int;
}

/// Verified peer identity extracted from `getpeereid(2)` and macOS `LOCAL_PEERTOKEN`.
///
/// `audit_token` preserves the kernel's 32-byte `audit_token_t` words so callers can pass it
/// directly to Security.framework (`SecCodeCopyGuestWithAttributes` / `kSecGuestAttributeAudit`)
/// or policy/audit logging without PID-reuse races.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerCredentials {
    /// Verified peer effective UID (matches `geteuid()`, `getpeereid(2)`, and `LOCAL_PEERTOKEN`).
    pub euid: u32,
    /// Verified peer effective GID (matches both `getpeereid(2)` and `LOCAL_PEERTOKEN`).
    pub egid: u32,
    /// Peer process ID extracted from `LOCAL_PEERTOKEN`.
    pub pid: i32,
    /// Peer process ID version extracted from `LOCAL_PEERTOKEN` (prevents PID-reuse races).
    pub pidversion: i32,
    /// Raw kernel `audit_token_t` words (`val[8]`) for code-signing and policy checks.
    pub audit_token: [u32; 8],
}

/// Serde default for `list_transcripts.limit`: [`DEFAULT_PAGE_LIMIT`].
fn default_page_limit() -> usize {
    DEFAULT_PAGE_LIMIT
}

/// macOS TCC permission kinds controllable via `permissions.request` on `control.sock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServicePermissionKind {
    /// Microphone (`kTCCServiceMicrophone`).
    Microphone,
    /// Accessibility (`kTCCServiceAccessibility`).
    Accessibility,
    /// System Audio Recording Only (`kTCCServiceAudioCapture`).
    #[serde(alias = "system_audio")]
    AudioCapture,
}

/// System Settings privacy/keyboard panes reachable via `permissions.open_settings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceSettingsPane {
    /// Privacy & Security -> Microphone.
    Microphone,
    /// Privacy & Security -> Accessibility.
    Accessibility,
    /// Privacy & Security -> System Audio Recording Only.
    #[serde(alias = "system_audio")]
    AudioCapture,
    /// Keyboard settings (`AppleFnUsageType` / Globe key).
    Keyboard,
}

/// Action taken by `permissions.request` inside the OwO Speak process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionRequestAction {
    /// macOS native TCC prompt was raised in-process by OwO Speak.
    Prompted,
    /// Prompt could not be re-raised; opened the matching System Settings pane instead.
    OpenedSettings,
    /// Permission was already granted.
    AlreadyGranted,
}

/// Service RPC action verbs dispatched to the live OwO Speak desktop runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", deny_unknown_fields)]
pub enum ServiceRpcRequest {
    /// Start hands-free dictation capture (or Command Mode when `command_mode` is `true`).
    #[serde(rename = "dictation.start")]
    DictationStart {
        /// When `true`, start or upgrade directly into Command Mode.
        #[serde(default)]
        command_mode: bool,
    },
    /// Stop/commit active dictation capture.
    #[serde(rename = "dictation.stop")]
    DictationStop,
    /// Cancel active dictation capture without pasting and zeroize audio/transcript buffers.
    #[serde(rename = "dictation.cancel")]
    DictationCancel,
    /// Start dual-channel Meeting Mode capture.
    #[serde(rename = "meeting.start")]
    MeetingStart,
    /// Stop active Meeting Mode capture.
    #[serde(rename = "meeting.stop")]
    MeetingStop,
    /// Dismiss and snooze an active automatic meeting detection prompt.
    #[serde(rename = "meeting.dismiss_prompt")]
    MeetingDismissPrompt,
    /// Copy the most recent transcript to the macOS pasteboard.
    #[serde(rename = "transcript.copy_last")]
    TranscriptCopyLast,
    /// Flag the most recent dictation in the encrypted feedback vault.
    #[serde(rename = "transcript.flag_last")]
    TranscriptFlagLast,
    /// Return current Microphone, Accessibility, and System Audio permission states.
    #[serde(rename = "permissions.status")]
    PermissionsStatus,
    /// Raise the native macOS TCC prompt in-process, or open System Settings if non-re-raisable.
    #[serde(rename = "permissions.request")]
    PermissionsRequest {
        /// Which TCC permission to request.
        permission: ServicePermissionKind,
    },
    /// Open the matching macOS System Settings pane.
    #[serde(rename = "permissions.open_settings")]
    PermissionsOpenSettings {
        /// Which System Settings pane to open.
        permission: ServiceSettingsPane,
    },
    /// Immediately switch the live HUD pill and waveform theme to `preset`.
    #[serde(rename = "theme.set")]
    ThemeSet {
        /// Canonical OwO Line theme preset identifier (e.g. `"owo_brass"`, `"nord"`).
        preset: String,
    },
    /// Reload a changed OwO config file after `owod` `config.changed` notification.
    #[serde(rename = "config.reload")]
    ConfigReload {
        /// Canonical config filename (`"speak.toml"` or `"owo.toml"`).
        file: String,
        /// Content BLAKE3 hex digest from `owod` for deduplication diagnostics.
        blake3: String,
    },
    /// Flush any active utterance/meeting and initiate a clean exit for centralized update.
    #[serde(rename = "update.drain")]
    UpdateDrain {
        /// Target OwO Speak version being installed.
        target_version: String,
        /// Drain deadline in milliseconds.
        deadline_ms: u64,
        /// Whether `owod` forced the drain even while busy.
        #[serde(default)]
        force: bool,
    },
    /// Notify `owo-ui` whether `owod.sock` is currently connected so standalone `mtime` polling
    /// suspends while `owod` pushes `theme.set` and `config.speak.changed` directly.
    #[serde(rename = "owod.status")]
    OwodStatus {
        /// `true` when handshaken and registered with `owod.sock`; `false` when disconnected.
        connected: bool,
    },
}

/// Response payload for `dictation.start` and `dictation.stop`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictationActionResponse {
    /// Whether dictation is currently active after handling the request.
    pub active: bool,
    /// Current live dictation state label (`idle`, `listening`, `transcribing`, `command_mode`).
    pub state: String,
}

/// Response payload for `meeting.start` and `meeting.stop`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeetingActionResponse {
    /// Whether Meeting Mode is currently active after handling the request.
    pub active: bool,
    /// Elapsed meeting seconds (`0` when stopped or just started).
    pub elapsed_secs: u64,
}

/// Response payload for `transcript.copy_last`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptCopyResponse {
    /// Always `true` on success.
    pub copied: bool,
    /// Associated encrypted transcript record ID, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_id: Option<String>,
}

/// Response payload for `transcript.flag_last`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptFlagResponse {
    /// Always `true` on success.
    pub flagged: bool,
    /// Flagged feedback trace or transcript record ID, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
}

/// Response payload for `permissions.status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionsStatusResponse {
    /// Microphone TCC status (`not_determined`, `granted`, `denied`).
    pub microphone: String,
    /// Accessibility TCC status (`trusted`, `not_trusted`, `tap_unavailable`).
    pub accessibility: String,
    /// System Audio Capture status (`unverified_until_capture`, `active_audio_detected`, `silent_zero_detected`).
    pub audio_capture: String,
}

/// Response payload for `permissions.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionRequestResponse {
    /// Requested TCC permission kind.
    pub permission: ServicePermissionKind,
    /// Action taken by the OwO Speak process.
    pub action: PermissionRequestAction,
    /// Current status label after the request attempt.
    pub status: String,
}

/// Response payload for `permissions.open_settings`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionOpenSettingsResponse {
    /// Target System Settings pane.
    pub permission: ServiceSettingsPane,
    /// Always `true` when `NSWorkspace::openURL` accepted the deep link.
    pub opened: bool,
}

/// Response payload for `theme.set`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThemeSetResponse {
    /// Canonical applied theme preset identifier (e.g. `"owo_brass"`, `"nord"`).
    pub preset: String,
    /// Always `true` when the theme was applied immediately.
    pub applied: bool,
}

/// Response payload for `config.reload`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigReloadResponse {
    /// Canonical config filename (`"speak.toml"` or `"owo.toml"`).
    pub file: String,
    /// `true` when a reload was scheduled or applied.
    pub reloaded: bool,
}

/// Response payload for `update.drain`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateDrainRpcResponse {
    /// `true` when the desktop runtime accepted the drain request.
    pub ready: bool,
    /// `true` when any active dictation or meeting was flushed/stopped.
    pub flushed: bool,
    /// `true` when the desktop runtime initiated clean termination.
    pub exiting: bool,
    /// Optional busy reason when `ready` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busy_reason: Option<String>,
}

/// Response payload for `owod.status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwodStatusResponse {
    /// Whether `owo-ui` now considers `owod.sock` connected.
    pub connected: bool,
}

/// Typed response union for all Service RPC actions on `control.sock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ServiceRpcResponse {
    /// Response for `dictation.start` / `dictation.stop`.
    Dictation(DictationActionResponse),
    /// Response for `meeting.start` / `meeting.stop`.
    Meeting(MeetingActionResponse),
    /// Response for `transcript.copy_last`.
    TranscriptCopy(TranscriptCopyResponse),
    /// Response for `transcript.flag_last`.
    TranscriptFlag(TranscriptFlagResponse),
    /// Response for `permissions.status`.
    PermissionsStatus(PermissionsStatusResponse),
    /// Response for `permissions.request`.
    PermissionRequest(PermissionRequestResponse),
    /// Response for `permissions.open_settings`.
    PermissionOpenSettings(PermissionOpenSettingsResponse),
    /// Response for `theme.set`.
    ThemeSet(ThemeSetResponse),
    /// Response for `config.reload`.
    ConfigReload(ConfigReloadResponse),
    /// Response for `update.drain`.
    UpdateDrain(UpdateDrainRpcResponse),
    /// Response for `owod.status`.
    OwodStatus(OwodStatusResponse),
}

/// Callback executing live Service RPC actions inside the OwO Speak desktop runtime.
pub type ServiceRpcHandler =
    Arc<dyn Fn(ServiceRpcRequest) -> Result<ServiceRpcResponse, ControlErrorBody> + Send + Sync>;

/// Callback executing unified `command.invoke` actions over standalone `control.sock`.
pub type ControlCommandInvokeHandler = Arc<
    dyn Fn(
            &str,
            &serde_json::Map<String, serde_json::Value>,
            Option<&str>,
            &ControlLiveState,
        ) -> Result<serde_json::Map<String, serde_json::Value>, ControlErrorBody>
        + Send
        + Sync,
>;

/// Callback delivering an `RpcResponse` frame received over the `owo-ui -> owo-speak` stdin pipe.
pub type RpcResponseSink = Arc<dyn Fn(u64, ControlResponse<ServiceRpcResponse>) + Send + Sync>;

/// Callback returning the bounded in-memory live transcript snapshot after `after_seq`.
pub type LiveSnapshotProvider = Arc<dyn Fn(u64) -> StoreResult<LiveSnapshotResponse> + Send + Sync>;

/// JSONL message written by `owo-speak control-socket serve` to stdout for `owo-ui` to execute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlPipeRpcRequest {
    /// Monotonic correlation ID echoed back in [`ControlPipeMessage::RpcResponse`].
    pub id: u64,
    /// Service RPC action to execute inside the live OwO Speak desktop process.
    pub request: ServiceRpcRequest,
}

/// Query and Service RPC verbs accepted over `control.sock`.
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
    /// Subscribes to a bounded real-time NDJSON event stream (max 4 `getpeereid()` + `LOCAL_PEERTOKEN` clients).
    WatchEvents,
    /// Returns the bounded in-memory live transcript snapshot after monotonic `after_seq`.
    #[serde(rename = "live.snapshot", alias = "live_snapshot", alias = "live.poll")]
    LiveSnapshot {
        /// Exclusive monotonic sequence cursor (`0` returns all buffered entries).
        #[serde(default)]
        after_seq: u64,
    },
    /// Service RPC: start dictation capture (or Command Mode when `command_mode` is `true`).
    #[serde(rename = "dictation.start")]
    DictationStart {
        /// When `true`, start or upgrade directly into Command Mode.
        #[serde(default)]
        command_mode: bool,
    },
    /// Service RPC: stop/commit active dictation capture.
    #[serde(rename = "dictation.stop")]
    DictationStop,
    /// Service RPC: cancel active dictation capture without pasting.
    #[serde(rename = "dictation.cancel")]
    DictationCancel,
    /// Service RPC: start Meeting Mode capture.
    #[serde(rename = "meeting.start")]
    MeetingStart,
    /// Service RPC: stop active Meeting Mode capture.
    #[serde(rename = "meeting.stop")]
    MeetingStop,
    /// Service RPC: dismiss and snooze an active automatic meeting detection prompt.
    #[serde(rename = "meeting.dismiss_prompt")]
    MeetingDismissPrompt,
    /// Service RPC: copy the last transcript to the macOS pasteboard.
    #[serde(rename = "transcript.copy_last")]
    TranscriptCopyLast,
    /// Service RPC: flag the last dictation in the encrypted feedback vault.
    #[serde(rename = "transcript.flag_last")]
    TranscriptFlagLast,
    /// Service RPC: query Microphone, Accessibility, and System Audio TCC states.
    #[serde(rename = "permissions.status")]
    PermissionsStatus,
    /// Service RPC: raise a native TCC prompt in-process or open System Settings.
    #[serde(rename = "permissions.request")]
    PermissionsRequest {
        /// Which TCC permission to request.
        permission: ServicePermissionKind,
    },
    /// Service RPC: open a macOS System Settings privacy/keyboard pane.
    #[serde(rename = "permissions.open_settings")]
    PermissionsOpenSettings {
        /// Which System Settings pane to open.
        permission: ServiceSettingsPane,
    },
    /// Service RPC: immediately switch the live HUD pill and waveform theme to `preset`.
    #[serde(rename = "theme.set")]
    ThemeSet {
        /// Canonical OwO Line theme preset identifier (e.g. `"owo_brass"`, `"nord"`).
        preset: String,
    },
    /// Unified standalone `command.invoke` fallback (`owo-ctl/v1` parity when `owod` is absent).
    #[serde(rename = "command.invoke")]
    CommandInvoke {
        /// Namespaced target command (`speak.<action>`).
        command: String,
        /// Command arguments object matching the target command's input schema.
        #[serde(default)]
        arguments: serde_json::Map<String, serde_json::Value>,
        /// Optional Pillar 5 single-use approval token (`apr_<hex>`).
        #[serde(default)]
        approval_token: Option<String>,
    },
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
    /// Whether local ASR/cleanup backends have finished initializing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_loaded: Option<bool>,
    /// Whether a required TCC permission (Microphone/Accessibility) is missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_alert: Option<bool>,
    /// Whether a fatal runtime/model error alert is currently active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_error: Option<bool>,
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
    /// Automatic meeting detection prompt shown or cleared (non-PII metadata only).
    MeetingDetected {
        /// Wall-clock timestamp in Unix epoch milliseconds.
        timestamp_unix_ms: u64,
        /// Normalized macOS bundle identifier of the detected conferencing/browser app.
        bundle_id: String,
        /// Human-readable application display name (never window titles or calendar data).
        app_name: String,
        /// `true` when the prompt is active; `false` when dismissed, expired, or accepted.
        active: bool,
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
///
/// Redacts `LiveTranscript::text` in `Debug` output and zeroizes it on `Drop`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Delivers the result of a [`ControlPipeRpcRequest`] executed in `owo-ui`.
    RpcResponse {
        /// Correlation ID matching the [`ControlPipeRpcRequest::id`].
        id: u64,
        /// Structured success or error envelope for the socket caller.
        response: ControlResponse<ServiceRpcResponse>,
    },
    /// Updates the active live transcript session mode and record ID (in-memory only).
    LiveSession {
        /// Active capture mode (`idle`, `dictation`, or `meeting`).
        mode: LiveSessionMode,
        /// Associated encrypted transcript record ID, if known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        record_id: Option<String>,
        /// When `true`, clears previous session entries while preserving monotonic `seq`.
        #[serde(default)]
        clear_entries: bool,
    },
    /// Appends one live partial or finalized transcript turn to the bounded in-memory ring buffer.
    LiveTranscript {
        /// Timestamp in milliseconds (session-relative for meetings or Unix epoch ms for dictation).
        timestamp_ms: u64,
        /// Speaker attribution label (`Me`, `Others`, or `Speaker(n)`).
        speaker: SpeakerLabel,
        /// Live partial or finalized transcript text (bounded to [`MAX_LIVE_ENTRY_TEXT_BYTES`]).
        text: String,
        /// `true` for finalized utterances, `false` for in-flight partial previews.
        is_final: bool,
    },
}

impl fmt::Debug for ControlPipeMessage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateUpdate {
                timestamp_unix_ms,
                state,
            } => f
                .debug_struct("StateUpdate")
                .field("timestamp_unix_ms", timestamp_unix_ms)
                .field("state", state)
                .finish(),
            Self::Event { event } => f.debug_struct("Event").field("event", event).finish(),
            Self::RpcResponse { id, response } => f
                .debug_struct("RpcResponse")
                .field("id", id)
                .field("response", response)
                .finish(),
            Self::LiveSession {
                mode,
                record_id,
                clear_entries,
            } => f
                .debug_struct("LiveSession")
                .field("mode", mode)
                .field("record_id", record_id)
                .field("clear_entries", clear_entries)
                .finish(),
            Self::LiveTranscript {
                timestamp_ms,
                speaker,
                text: _,
                is_final,
            } => f
                .debug_struct("LiveTranscript")
                .field("timestamp_ms", timestamp_ms)
                .field("speaker", speaker)
                .field("text", &REDACTED)
                .field("is_final", is_final)
                .finish(),
        }
    }
}

impl Drop for ControlPipeMessage {
    fn drop(&mut self) {
        if let Self::LiveTranscript { text, .. } = self {
            text.zeroize();
        }
    }
}

impl ZeroizeOnDrop for ControlPipeMessage {}

/// Active capture mode advertised by `live.snapshot` on `control.sock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveSessionMode {
    /// No capture currently running.
    #[default]
    Idle,
    /// Short-form voice dictation in progress.
    Dictation,
    /// Dual-channel Meeting Mode in progress.
    Meeting,
}

/// Formats a [`SpeakerLabel`] for display in `live.snapshot` (`"Me"`, `"Others"`, or `"Speaker {n}"`).
#[must_use]
pub fn format_speaker_label(speaker: SpeakerLabel) -> String {
    match speaker {
        SpeakerLabel::Me => "Me".to_owned(),
        SpeakerLabel::Others => "Others".to_owned(),
        SpeakerLabel::Speaker(num) => format!("Speaker {num}"),
    }
}

/// Truncates `text` to at most `max_bytes` UTF-8 bytes on a valid character boundary.
#[must_use]
pub fn truncate_live_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

/// Single in-memory live transcript entry returned by `live.snapshot`.
///
/// Redacts `text` in `Debug` output and zeroizes it on `Drop`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveTranscriptEntry {
    /// Monotonic sequence number assigned by [`LiveTranscriptBuffer`].
    pub seq: u64,
    /// Timestamp in milliseconds (session-relative for meetings or Unix epoch ms for dictation).
    pub timestamp_ms: u64,
    /// Formatted speaker label (`"Me"`, `"Others"`, or `"Speaker {n}"`).
    pub speaker: String,
    /// Live partial or finalized transcript text.
    pub text: String,
    /// `true` for finalized utterances, `false` for in-flight partial previews.
    pub is_final: bool,
}

impl fmt::Debug for LiveTranscriptEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveTranscriptEntry")
            .field("seq", &self.seq)
            .field("timestamp_ms", &self.timestamp_ms)
            .field("speaker", &self.speaker)
            .field("text", &REDACTED)
            .field("is_final", &self.is_final)
            .finish()
    }
}

impl Drop for LiveTranscriptEntry {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

impl ZeroizeOnDrop for LiveTranscriptEntry {}

/// Response payload for `{ "op": "live.snapshot", "after_seq": <u64> }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveSnapshotResponse {
    /// Active capture mode (`idle`, `dictation`, or `meeting`).
    pub mode: LiveSessionMode,
    /// Associated encrypted transcript record ID, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_id: Option<String>,
    /// Highest monotonic `seq` assigned so far (`0` when no entries have been published yet).
    pub latest_seq: u64,
    /// Ordered live entries with `seq > after_seq`.
    pub entries: Vec<LiveTranscriptEntry>,
}

/// Bounded in-memory ring buffer storing live partial and finalized transcript turns.
///
/// Never touches disk. Evicted entries are dropped and zeroized immediately; `seq` remains
/// strictly monotonic across session resets so cursor-polling clients never miss turns.
#[derive(Debug)]
pub struct LiveTranscriptBuffer {
    mode: LiveSessionMode,
    record_id: Option<String>,
    next_seq: u64,
    entries: VecDeque<LiveTranscriptEntry>,
    max_entries: usize,
}

impl LiveTranscriptBuffer {
    /// Creates an empty ring buffer retaining at most `max_entries` (clamped to `>= 1`).
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            mode: LiveSessionMode::Idle,
            record_id: None,
            next_seq: 1,
            entries: VecDeque::with_capacity(cap.min(MAX_LIVE_TRANSCRIPT_ENTRIES)),
            max_entries: cap,
        }
    }

    /// Updates active session metadata; when `clear_entries` is `true`, clears prior entries
    /// while preserving the monotonic `next_seq` counter.
    pub fn set_session(
        &mut self,
        mode: LiveSessionMode,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        self.mode = mode;
        self.record_id = record_id;
        if clear_entries {
            self.entries.clear();
        }
    }

    /// Appends one bounded live transcript entry, evicting the oldest if at capacity, and returns
    /// its assigned monotonic `seq`.
    pub fn push(
        &mut self,
        timestamp_ms: u64,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
    ) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(LiveTranscriptEntry {
            seq,
            timestamp_ms,
            speaker: format_speaker_label(speaker),
            text: truncate_live_text(text, MAX_LIVE_ENTRY_TEXT_BYTES),
            is_final,
        });
        seq
    }

    /// Returns a snapshot containing all buffered entries with `seq > after_seq`.
    #[must_use]
    pub fn snapshot(&self, after_seq: u64) -> LiveSnapshotResponse {
        let entries = self
            .entries
            .iter()
            .filter(|entry| entry.seq > after_seq)
            .cloned()
            .collect();
        LiveSnapshotResponse {
            mode: self.mode,
            record_id: self.record_id.clone(),
            latest_seq: self.next_seq.saturating_sub(1),
            entries,
        }
    }
}

impl Default for LiveTranscriptBuffer {
    fn default() -> Self {
        Self::new(MAX_LIVE_TRANSCRIPT_ENTRIES)
    }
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
    /// Optional strict SemVer 2.0.0 protocol version string (`"2.0.0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_semver: Option<String>,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
///
/// Fails with [`StoreError::PeerUidMismatch`] when `peer_euid != expected_euid`.
pub fn check_peer_euid(peer_euid: u32, expected_euid: u32) -> StoreResult<()> {
    if peer_euid != expected_euid {
        return Err(StoreError::PeerUidMismatch {
            peer_euid,
            expected_euid,
        });
    }
    Ok(())
}

/// Validates a raw macOS `audit_token_t` against `expected_euid` using `libbsm`.
///
/// Fails closed with [`StoreError::PeerAuthFailed`] on an unset (`[u32::MAX; 8]`), all-zero,
/// or non-positive-PID token, and with [`StoreError::PeerUidMismatch`] when the token's EUID
/// does not match `expected_euid`.
pub fn check_peer_audit_token(
    audit_token: [u32; 8],
    expected_euid: u32,
) -> StoreResult<PeerCredentials> {
    if audit_token == INVALID_AUDIT_TOKEN || audit_token == [0; 8] {
        return Err(StoreError::PeerAuthFailed {
            reason: "LOCAL_PEERTOKEN returned an unset audit token".to_owned(),
        });
    }
    let raw = RawAuditToken { val: audit_token };
    // SAFETY: `RawAuditToken` matches `audit_token_t` (`unsigned int val[8]`); `libbsm` accessors are pure.
    let (euid, egid, pid, pidversion) = unsafe {
        (
            audit_token_to_euid(raw),
            audit_token_to_egid(raw),
            audit_token_to_pid(raw),
            audit_token_to_pidversion(raw),
        )
    };
    check_peer_euid(euid, expected_euid)?;
    if pid <= 0 {
        return Err(StoreError::PeerAuthFailed {
            reason: format!("LOCAL_PEERTOKEN returned non-positive peer pid {pid}"),
        });
    }
    Ok(PeerCredentials {
        euid,
        egid,
        pid,
        pidversion,
        audit_token,
    })
}

/// Reads the kernel `audit_token_t` for `fd` via `getsockopt(fd, SOL_LOCAL, LOCAL_PEERTOKEN, ...)`.
///
/// Fails closed with [`StoreError::PeerAuthFailed`] if the syscall fails or returns fewer/more
/// bytes than `size_of::<RawAuditToken>()`.
fn read_peer_audit_token_fd(fd: libc::c_int) -> StoreResult<[u32; 8]> {
    let mut raw = RawAuditToken {
        val: INVALID_AUDIT_TOKEN,
    };
    let expected_len = std::mem::size_of::<RawAuditToken>() as libc::socklen_t;
    let mut len = expected_len;
    // SAFETY: `raw` is a writable `expected_len`-byte `audit_token_t` and `len` is initialized to `expected_len`.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            SOL_LOCAL,
            LOCAL_PEERTOKEN,
            (&raw mut raw).cast::<libc::c_void>(),
            &raw mut len,
        )
    };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        return Err(StoreError::PeerAuthFailed {
            reason: format!("getsockopt(LOCAL_PEERTOKEN) failed: {os_err}"),
        });
    }
    if len != expected_len {
        return Err(StoreError::PeerAuthFailed {
            reason: format!(
                "getsockopt(LOCAL_PEERTOKEN) returned {len} bytes, expected {expected_len}"
            ),
        });
    }
    Ok(raw.val)
}

/// Verifies via macOS `getpeereid(2)` and `LOCAL_PEERTOKEN` (`getsockopt`) that the connected
/// Unix socket peer matches `geteuid()`, returning its verified [`PeerCredentials`].
///
/// Fails closed with [`StoreError::PeerAuthFailed`] when `getpeereid`, `LOCAL_PEERTOKEN`, or
/// cross-checks fail, or [`StoreError::PeerUidMismatch`] for another user's process.
pub fn verify_peer_credentials(stream: &UnixStream) -> StoreResult<PeerCredentials> {
    let mut peer_euid: libc::uid_t = 0;
    let mut peer_egid: libc::gid_t = 0;
    let fd = stream.as_raw_fd();
    // SAFETY: `fd` is a valid open Unix socket owned by `stream`; `peer_euid`/`peer_egid` are writable stack pointers.
    let rc = unsafe { libc::getpeereid(fd, &raw mut peer_euid, &raw mut peer_egid) };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        return Err(StoreError::PeerAuthFailed {
            reason: format!("getpeereid failed: {os_err}"),
        });
    }
    let expected_euid = current_euid();
    check_peer_euid(peer_euid, expected_euid)?;

    let raw_token = read_peer_audit_token_fd(fd)?;
    let creds = check_peer_audit_token(raw_token, expected_euid)?;
    if creds.egid != peer_egid {
        return Err(StoreError::PeerAuthFailed {
            reason: format!(
                "LOCAL_PEERTOKEN egid {} does not match getpeereid egid {peer_egid}",
                creds.egid
            ),
        });
    }
    Ok(creds)
}

/// Dispatches a single raw JSON request frame against `store` and `config_dir`, returning
/// a newline-terminated JSON response inside a zeroizing buffer.
///
/// Uses an empty live state and no feedback provider. Never fails: every error, including a
/// malformed or oversized frame, comes back as an `{"ok":false,...}` line.
pub fn handle_raw_request<K: KeyProvider>(
    store: &TranscriptStore<K>,
    vault_dir: &Path,
    config_dir: &Path,
    raw: &[u8],
) -> Zeroizing<Vec<u8>> {
    handle_raw_request_with_context(
        store,
        vault_dir,
        config_dir,
        raw,
        &ControlLiveState::default(),
        None,
    )
}

/// Dispatches a single raw JSON request frame with optional live state and feedback metrics provider.
///
/// Frames over [`MAX_CONTROL_REQUEST_BYTES`] answer `request_too_large`; empty or unparsable
/// frames answer `invalid_request`. Trailing `\r`/`\n` are ignored. Never fails.
pub fn handle_raw_request_with_context<K: KeyProvider>(
    store: &TranscriptStore<K>,
    vault_dir: &Path,
    config_dir: &Path,
    raw: &[u8],
    live_state: &ControlLiveState,
    feedback_provider: Option<&FeedbackSummaryProvider>,
) -> Zeroizing<Vec<u8>> {
    handle_raw_request_with_service_rpc(
        store,
        vault_dir,
        config_dir,
        raw,
        live_state,
        feedback_provider,
        None,
        None,
        None,
    )
}

/// Dispatches a single raw JSON request frame with optional live state, live transcript ring,
/// feedback provider, Service RPC handler, and standalone `command.invoke` handler.
#[allow(clippy::too_many_arguments)]
fn handle_raw_request_with_service_rpc<K: KeyProvider>(
    store: &TranscriptStore<K>,
    vault_dir: &Path,
    config_dir: &Path,
    raw: &[u8],
    live_state: &ControlLiveState,
    feedback_provider: Option<&FeedbackSummaryProvider>,
    service_rpc_handler: Option<&ServiceRpcHandler>,
    command_invoke_handler: Option<&ControlCommandInvokeHandler>,
    live_transcript: Option<&Mutex<LiveTranscriptBuffer>>,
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
        vault_dir,
        config_dir,
        request,
        live_state,
        feedback_provider,
        service_rpc_handler,
        command_invoke_handler,
        live_transcript,
    )
}

/// Runs one parsed `request` and encodes its response line.
///
/// `get_feedback_summary` with no provider answers an all-zero summary; `watch_events` answers
/// `stream_required`, as only a live socket connection can stream. Service RPC verbs without a
/// registered handler answer `service_unavailable`. Store errors map to stable codes via
/// [`encode_store_error_line`].
#[allow(clippy::too_many_arguments)]
fn dispatch_parsed_request<K: KeyProvider>(
    store: &TranscriptStore<K>,
    vault_dir: &Path,
    config_dir: &Path,
    request: ControlRequest,
    live_state: &ControlLiveState,
    feedback_provider: Option<&FeedbackSummaryProvider>,
    service_rpc_handler: Option<&ServiceRpcHandler>,
    command_invoke_handler: Option<&ControlCommandInvokeHandler>,
    live_transcript: Option<&Mutex<LiveTranscriptBuffer>>,
) -> Zeroizing<Vec<u8>> {
    match request {
        ControlRequest::Status => match store.status_stats() {
            Ok((transcript_count, latest_updated_at_unix_ms)) => encode_ok_line(&StatusResponse {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                protocol_version: CONTROL_PROTOCOL_VERSION,
                protocol_semver: Some(CONTROL_PROTOCOL_SEMVER.to_owned()),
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
        ControlRequest::ListSnippets => match load_snippets(vault_dir, store.key_provider()) {
            Ok(snippets) => encode_ok_line(&SnippetsResponse { snippets }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::GetLatestDictation => match find_latest_dictation(store) {
            Ok(dictation) => encode_ok_line(&LatestDictationResponse { dictation }),
            Err(err) => encode_store_error_line(&err),
        },
        ControlRequest::ListDictionary => match load_dictionary(vault_dir, store.key_provider()) {
            Ok(entries) => encode_ok_line(&DictionaryResponse { entries }),
            Err(err) => encode_store_error_line(&err),
        },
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
        ControlRequest::LiveSnapshot { after_seq } => match live_transcript {
            Some(ring) => match ring.lock() {
                Ok(guard) => encode_ok_line(&guard.snapshot(after_seq)),
                Err(_) => encode_store_error_line(&StoreError::LockPoisoned {
                    context: "control socket live transcript buffer",
                }),
            },
            None => encode_ok_line(&LiveSnapshotResponse {
                mode: LiveSessionMode::Idle,
                record_id: None,
                latest_seq: 0,
                entries: Vec::new(),
            }),
        },
        ControlRequest::DictationStart { command_mode } => dispatch_service_rpc(
            ServiceRpcRequest::DictationStart { command_mode },
            service_rpc_handler,
        ),
        ControlRequest::DictationStop => {
            dispatch_service_rpc(ServiceRpcRequest::DictationStop, service_rpc_handler)
        }
        ControlRequest::DictationCancel => {
            dispatch_service_rpc(ServiceRpcRequest::DictationCancel, service_rpc_handler)
        }
        ControlRequest::MeetingStart => {
            dispatch_service_rpc(ServiceRpcRequest::MeetingStart, service_rpc_handler)
        }
        ControlRequest::MeetingStop => {
            dispatch_service_rpc(ServiceRpcRequest::MeetingStop, service_rpc_handler)
        }
        ControlRequest::MeetingDismissPrompt => {
            dispatch_service_rpc(ServiceRpcRequest::MeetingDismissPrompt, service_rpc_handler)
        }
        ControlRequest::TranscriptCopyLast => {
            dispatch_service_rpc(ServiceRpcRequest::TranscriptCopyLast, service_rpc_handler)
        }
        ControlRequest::TranscriptFlagLast => {
            dispatch_service_rpc(ServiceRpcRequest::TranscriptFlagLast, service_rpc_handler)
        }
        ControlRequest::PermissionsStatus => {
            dispatch_service_rpc(ServiceRpcRequest::PermissionsStatus, service_rpc_handler)
        }
        ControlRequest::PermissionsRequest { permission } => dispatch_service_rpc(
            ServiceRpcRequest::PermissionsRequest { permission },
            service_rpc_handler,
        ),
        ControlRequest::PermissionsOpenSettings { permission } => dispatch_service_rpc(
            ServiceRpcRequest::PermissionsOpenSettings { permission },
            service_rpc_handler,
        ),
        ControlRequest::ThemeSet { preset } => {
            dispatch_service_rpc(ServiceRpcRequest::ThemeSet { preset }, service_rpc_handler)
        }
        ControlRequest::CommandInvoke {
            command,
            arguments,
            approval_token,
        } => {
            let Some(handler) = command_invoke_handler else {
                return encode_error_line(
                    "service_unavailable",
                    "command.invoke handler is not attached to control.sock".to_owned(),
                );
            };
            match handler(&command, &arguments, approval_token.as_deref(), live_state) {
                Ok(output) => encode_ok_line(&output),
                Err(err) => encode_error_line(&err.code, err.message),
            }
        }
    }
}

/// Invokes the registered [`ServiceRpcHandler`], returning `service_unavailable` if none is attached.
fn dispatch_service_rpc(
    request: ServiceRpcRequest,
    handler: Option<&ServiceRpcHandler>,
) -> Zeroizing<Vec<u8>> {
    let Some(handler) = handler else {
        return encode_error_line(
            "service_unavailable",
            "live OwO Speak desktop runtime is not attached to control.sock".to_owned(),
        );
    };
    match handler(request) {
        Ok(data) => encode_ok_line(&data),
        Err(err) => encode_error_line(&err.code, err.message),
    }
}

/// Reads `speak.toml` from `config_dir` (`~/.config/owo`) for `get_settings`.
///
/// Returns defaults when `speak.toml` is absent. Fails when `config_dir` is a temp dir,
/// or the file is unreadable, not private, over [`MAX_CONFIG_BYTES`], or invalid.
fn load_readonly_speak_config(config_dir: &Path) -> StoreResult<SpeakConfig> {
    validate_non_tmp_dir(config_dir)?;
    let speak_toml = config_dir.join("speak.toml");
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
    let raw = read_bounded_private(config_dir, Path::new("speak.toml"), MAX_CONFIG_BYTES as u64)?;
    let cfg = match SpeakConfig::from_toml_bytes(&raw) {
        Ok(cfg) => cfg,
        Err(primary_err) => {
            if let Ok(text) = std::str::from_utf8(&raw)
                && !text.trim().is_empty()
                && !text.contains("schema_version")
                && let Ok(migrated) = SpeakConfig::migrate_legacy_toml(text)
            {
                eprintln!(
                    "owo-speak: deprecated pre-v1 speak.toml at {}; migrated in-memory to schema_version = 1",
                    speak_toml.display()
                );
                migrated
            } else {
                return Err(primary_err.into());
            }
        }
    };
    Ok(cfg)
}

/// Builds the `get_transcript` view of `transcript`, adding its rendered Markdown.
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

/// Walks the index page by page and returns the first [`SessionMode::Dictation`] transcript.
///
/// The index is sorted most recently updated first, so that is the latest dictation. Returns
/// `None` when there is none; fails on an index or record load error.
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

/// One registered `watch_events` subscriber's event queue.
struct WatcherSlot {
    /// Unique id from [`ControlRuntimeState::next_watcher_id`], used to unregister.
    id: u64,
    /// Bounded sender ([`MAX_WATCH_EVENT_QUEUE`]) feeding the subscriber's writer thread.
    tx: mpsc::SyncSender<ControlEvent>,
}

/// State shared by the accept loop, every connection, and the stdin pipe of a running server.
struct ControlRuntimeState {
    /// Latest live desktop state from the `owo-ui` pipe, surfaced in `status`.
    live_state: Mutex<ControlLiveState>,
    /// Bounded in-memory ring buffer of live partial/final transcript turns for `live.snapshot`.
    live_transcript: Mutex<LiveTranscriptBuffer>,
    /// Source of `get_feedback_summary` metrics; `None` answers an all-zero summary.
    feedback_provider: Option<FeedbackSummaryProvider>,
    /// Live Service RPC handler bridged to `owo-ui`; `None` answers `service_unavailable`.
    service_rpc_handler: Option<ServiceRpcHandler>,
    /// Unified standalone `command.invoke` handler; `None` answers `service_unavailable`.
    command_invoke_handler: Option<ControlCommandInvokeHandler>,
    /// Sink delivering `ControlPipeMessage::RpcResponse` frames from `owo-ui` stdin.
    rpc_response_sink: Option<RpcResponseSink>,
    /// Active `watch_events` subscribers, at most [`MAX_WATCH_EVENT_CLIENTS`].
    watchers: Mutex<Vec<WatcherSlot>>,
    /// Writer threads of `watch_events` subscribers, joined on shutdown.
    watcher_threads: Mutex<Vec<JoinHandle<()>>>,
    /// Next subscriber id; starts at 1 and only grows.
    next_watcher_id: AtomicU64,
}

impl ControlRuntimeState {
    /// Empty live state and no subscribers, serving optional feedback and Service RPC callbacks.
    fn new(
        feedback_provider: Option<FeedbackSummaryProvider>,
        service_rpc_handler: Option<ServiceRpcHandler>,
        command_invoke_handler: Option<ControlCommandInvokeHandler>,
        rpc_response_sink: Option<RpcResponseSink>,
    ) -> Self {
        Self {
            live_state: Mutex::new(ControlLiveState::default()),
            live_transcript: Mutex::new(LiveTranscriptBuffer::default()),
            feedback_provider,
            service_rpc_handler,
            command_invoke_handler,
            rpc_response_sink,
            watchers: Mutex::new(Vec::new()),
            watcher_threads: Mutex::new(Vec::new()),
            next_watcher_id: AtomicU64::new(1),
        }
    }

    /// Updates active live transcript session metadata (`mode`, `record_id`, optional clear).
    fn set_live_session(
        &self,
        mode: LiveSessionMode,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        lock_or_recover(&self.live_transcript, "live transcript").set_session(
            mode,
            record_id,
            clear_entries,
        );
    }

    /// Appends one live partial/final transcript turn to the bounded in-memory ring buffer.
    fn push_live_transcript(
        &self,
        timestamp_ms: u64,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
    ) -> u64 {
        lock_or_recover(&self.live_transcript, "live transcript").push(
            timestamp_ms,
            speaker,
            text,
            is_final,
        )
    }

    /// Returns a copy of the live state.
    ///
    /// Fails with [`StoreError::LockPoisoned`] until a full update replaces a poisoned state.
    fn snapshot_live_state(&self) -> StoreResult<ControlLiveState> {
        self.live_state
            .lock()
            .map(|guard| guard.clone())
            .map_err(|_| StoreError::LockPoisoned {
                context: "control socket live state",
            })
    }

    /// Replaces the whole live state, which also heals a poisoned lock.
    fn replace_live_state(&self, state: ControlLiveState) {
        *lock_or_recover(&self.live_state, "live state") = state;
    }

    /// Replaces the live state and broadcasts `StateChanged`.
    fn update_live_state(&self, state: ControlLiveState, timestamp_unix_ms: u64) {
        self.replace_live_state(state.clone());
        self.publish_event(ControlEvent::StateChanged {
            timestamp_unix_ms,
            state,
        });
    }

    /// Offers `event` to every subscriber without blocking.
    ///
    /// A full queue drops the event for that subscriber only; a disconnected one is removed.
    fn publish_event(&self, event: ControlEvent) {
        lock_or_recover(&self.watchers, "watchers").retain(|slot| {
            match slot.tx.try_send(event.clone()) {
                Ok(()) | Err(mpsc::TrySendError::Full(_)) => true,
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            }
        });
    }

    /// Adds a subscriber with a fresh id and a bounded queue, returning the id and receiver.
    ///
    /// Returns `None` at [`MAX_WATCH_EVENT_CLIENTS`] subscribers.
    fn register_watcher(&self) -> Option<(u64, mpsc::Receiver<ControlEvent>)> {
        let mut slots = lock_or_recover(&self.watchers, "watchers");
        if slots.len() >= MAX_WATCH_EVENT_CLIENTS {
            return None;
        }
        let id = self.next_watcher_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(MAX_WATCH_EVENT_QUEUE);
        slots.push(WatcherSlot { id, tx });
        Some((id, rx))
    }

    /// Removes subscriber `id`, if present.
    fn unregister_watcher(&self, id: u64) {
        lock_or_recover(&self.watchers, "watchers").retain(|slot| slot.id != id);
    }

    /// Drops every subscriber's sender, then joins each writer thread, logging any that panicked.
    fn clear_watchers_and_join(&self) {
        lock_or_recover(&self.watchers, "watchers").clear();
        for handle in lock_or_recover(&self.watcher_threads, "watcher threads").drain(..) {
            if handle.join().is_err() {
                eprintln!("owo-store: control socket watcher thread panicked");
            }
        }
    }
}

/// Locks `mutex`, logging and clearing poison instead of skipping the work.
///
/// Only for state every holder leaves valid: whole-value replacement or `Vec` retain/push/clear.
fn lock_or_recover<'a, T>(mutex: &'a Mutex<T>, name: &str) -> MutexGuard<'a, T> {
    mutex.lock().unwrap_or_else(|poisoned| {
        eprintln!("owo-store: control socket {name} lock was poisoned; recovering");
        mutex.clear_poison();
        poisoned.into_inner()
    })
}

/// Hardened Unix domain socket server exposing transcript/snippet/feedback queries,
/// Service RPC actions, and bounded `watch_events` NDJSON streaming.
///
/// Dropping an unspawned server unlinks the socket file it bound.
pub struct ControlSocketServer<K: KeyProvider> {
    /// Bound listener; `None` once [`Self::spawn`] has moved it to the accept thread.
    listener: Option<UnixListener>,
    /// Canonical path of the bound `0600` socket.
    socket_path: PathBuf,
    /// Encrypted transcript store the read-only queries serve.
    store: Arc<TranscriptStore<K>>,
    /// Encrypted vault directory (`~/Library/Application Support/owo/speak/vault`) holding
    /// `dictionary.owoe` and `snippets.owoe`.
    vault_dir: PathBuf,
    /// Non-secret configuration directory (`~/.config/owo`) holding `speak.toml`.
    config_dir: PathBuf,
    /// Source of `get_feedback_summary` metrics; `None` answers an all-zero summary.
    feedback_provider: Option<FeedbackSummaryProvider>,
    /// Live Service RPC handler bridged to `owo-ui`; `None` answers `service_unavailable`.
    service_rpc_handler: Option<ServiceRpcHandler>,
    /// Unified standalone `command.invoke` handler; `None` answers `service_unavailable`.
    command_invoke_handler: Option<ControlCommandInvokeHandler>,
    /// Sink delivering `ControlPipeMessage::RpcResponse` frames from `owo-ui` stdin.
    rpc_response_sink: Option<RpcResponseSink>,
    /// Whether `Drop` must unlink the socket; cleared when the handle takes ownership.
    owns_socket_file: bool,
}

impl<K: KeyProvider + 'static> ControlSocketServer<K> {
    /// Binds `control.sock` ONLY when `config.meetings.control_socket_enabled == true` (default ON for
    /// headless OwO Speak per ADR-0003; explicit `false` opts out).
    ///
    /// Returns `Ok(None)` without touching the filesystem when disabled. When enabled,
    /// creates the `0700` parent if needed and replaces a stale socket the user owns. Fails on a
    /// temp-dir path, a path with no parent or filename, a symlink or non-socket in the way,
    /// or a bind whose result is not a `0600` socket owned by this user.
    pub fn bind_if_enabled(
        config: &SpeakConfig,
        socket_path: impl AsRef<Path>,
        store: Arc<TranscriptStore<K>>,
        vault_dir: PathBuf,
        config_dir: PathBuf,
    ) -> StoreResult<Option<Self>> {
        if !config.meetings.control_socket_enabled {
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
            vault_dir,
            config_dir,
            feedback_provider: None,
            service_rpc_handler: None,
            command_invoke_handler: None,
            rpc_response_sink: None,
            owns_socket_file: true,
        }))
    }

    /// Attaches a custom zero-raw-text [`FeedbackSummaryProvider`] for `get_feedback_summary`.
    #[must_use]
    pub fn with_feedback_summary_provider(mut self, provider: FeedbackSummaryProvider) -> Self {
        self.feedback_provider = Some(provider);
        self
    }

    /// Attaches a live [`ServiceRpcHandler`] for Service RPC verbs on `control.sock`.
    #[must_use]
    pub fn with_service_rpc_handler(mut self, handler: ServiceRpcHandler) -> Self {
        self.service_rpc_handler = Some(handler);
        self
    }

    /// Attaches a unified standalone [`ControlCommandInvokeHandler`] for `command.invoke` on `control.sock`.
    #[must_use]
    pub fn with_command_invoke_handler(mut self, handler: ControlCommandInvokeHandler) -> Self {
        self.command_invoke_handler = Some(handler);
        self
    }

    /// Attaches a [`RpcResponseSink`] invoked when `apply_pipe_line` receives `RpcResponse`.
    #[must_use]
    pub fn with_rpc_response_sink(mut self, sink: RpcResponseSink) -> Self {
        self.rpc_response_sink = Some(sink);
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

    /// Accepts, authenticates (`getpeereid()` + `LOCAL_PEERTOKEN`), and serves one connection synchronously.
    ///
    /// Uses a fresh empty live state. Fails when the listener was already spawned, or on an
    /// accept, auth, or I/O error.
    pub fn accept_once(&self) -> StoreResult<()> {
        let listener = self.listener.as_ref().ok_or_else(|| StoreError::Io {
            context: "control socket listener unavailable",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        let (stream, _) = listener.accept().map_err(|source| StoreError::Io {
            context: "accept control socket connection",
            source,
        })?;
        let runtime = Arc::new(ControlRuntimeState::new(
            self.feedback_provider.clone(),
            self.service_rpc_handler.clone(),
            self.command_invoke_handler.clone(),
            self.rpc_response_sink.clone(),
        ));
        let stop_flag = Arc::new(AtomicBool::new(false));
        serve_connection(
            stream,
            &self.store,
            &self.vault_dir,
            &self.config_dir,
            &runtime,
            &stop_flag,
        )
    }

    /// Spawns a background accept loop until [`ControlSocketHandle::shutdown`] is called.
    ///
    /// The returned handle owns the socket file from here on. A failed connection is logged and
    /// the loop keeps accepting; a run of accept errors is logged once and backs off
    /// [`ACCEPT_ERROR_BACKOFF`] per error. Fails when the listener was already taken or the
    /// thread cannot spawn.
    pub fn spawn(mut self) -> StoreResult<ControlSocketHandle> {
        let listener = self.listener.take().ok_or_else(|| StoreError::Io {
            context: "spawn control socket server",
            source: std::io::Error::new(ErrorKind::NotConnected, "listener already consumed"),
        })?;
        self.owns_socket_file = false;

        let socket_path = self.socket_path.clone();
        let store = Arc::clone(&self.store);
        let vault_dir = self.vault_dir.clone();
        let config_dir = self.config_dir.clone();
        let runtime = Arc::new(ControlRuntimeState::new(
            self.feedback_provider.take(),
            self.service_rpc_handler.take(),
            self.command_invoke_handler.take(),
            self.rpc_response_sink.take(),
        ));
        let worker_runtime = Arc::clone(&runtime);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);

        let worker = thread::Builder::new()
            .name("owo-control-sock".to_owned())
            .spawn(move || {
                run_accept_loop(
                    listener.incoming(),
                    &worker_stop,
                    |stream| {
                        serve_connection(
                            stream,
                            &store,
                            &vault_dir,
                            &config_dir,
                            &worker_runtime,
                            &worker_stop,
                        )
                    },
                    |message| eprintln!("owo-store: {message}"),
                    thread::sleep,
                );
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
///
/// Dropping it stops the server and unlinks the socket, like [`Self::shutdown`].
pub struct ControlSocketHandle {
    /// Canonical path of the bound socket, unlinked on shutdown.
    socket_path: PathBuf,
    /// Set to stop the accept loop and every `watch_events` writer.
    stop_flag: Arc<AtomicBool>,
    /// Live state and subscribers shared with the accept thread.
    runtime: Arc<ControlRuntimeState>,
    /// Accept-loop thread; `None` once joined.
    worker: Option<JoinHandle<()>>,
}

impl ControlSocketHandle {
    /// Returns the bound Unix domain socket path.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Updates the live desktop state snapshot surfaced in `status` and broadcasts `StateChanged`.
    ///
    /// Replaces the whole state, so it also clears a poisoned live-state lock.
    pub fn update_live_state(&self, state: ControlLiveState, timestamp_unix_ms: u64) {
        self.runtime.update_live_state(state, timestamp_unix_ms);
    }

    /// Publishes a typed [`ControlEvent`] to all connected `watch_events` NDJSON clients.
    pub fn publish_event(&self, event: ControlEvent) {
        self.runtime.publish_event(event);
    }

    /// Updates the in-memory live transcript session metadata surfaced by `live.snapshot`.
    pub fn set_live_session(
        &self,
        mode: LiveSessionMode,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        self.runtime
            .set_live_session(mode, record_id, clear_entries);
    }

    /// Appends one live partial/final transcript turn to the bounded in-memory ring buffer.
    pub fn push_live_transcript(
        &self,
        timestamp_ms: u64,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
    ) -> u64 {
        self.runtime
            .push_live_transcript(timestamp_ms, speaker, text, is_final)
    }

    /// Returns a bounded in-memory live transcript snapshot after `after_seq`.
    pub fn live_snapshot(&self, after_seq: u64) -> StoreResult<LiveSnapshotResponse> {
        let guard = self
            .runtime
            .live_transcript
            .lock()
            .map_err(|_| StoreError::LockPoisoned {
                context: "control socket live transcript buffer",
            })?;
        Ok(guard.snapshot(after_seq))
    }

    /// Returns a thread-safe [`LiveSnapshotProvider`] backed by this server's live transcript ring.
    #[must_use]
    pub fn live_snapshot_provider(&self) -> LiveSnapshotProvider {
        let runtime = Arc::clone(&self.runtime);
        Arc::new(move |after_seq| {
            let guard = runtime
                .live_transcript
                .lock()
                .map_err(|_| StoreError::LockPoisoned {
                    context: "control socket live transcript buffer",
                })?;
            Ok(guard.snapshot(after_seq))
        })
    }

    /// Parses one JSONL line from the `owo-ui -> owo-speak control-socket serve` stdin pipe
    /// without mutating state. Returns `Ok(None)` for blank lines.
    pub fn parse_pipe_line(line: &str) -> StoreResult<Option<ControlPipeMessage>> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(None);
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
        Ok(Some(msg))
    }

    /// Applies a pre-parsed [`ControlPipeMessage`] to the live state snapshot and subscribers.
    pub fn apply_pipe_message(&self, msg: &ControlPipeMessage) {
        match msg {
            ControlPipeMessage::StateUpdate {
                timestamp_unix_ms,
                state,
            } => self.update_live_state(state.clone(), *timestamp_unix_ms),
            ControlPipeMessage::Event { event } => {
                if let ControlEvent::StateChanged { state, .. } = event {
                    self.runtime.replace_live_state(state.clone());
                }
                self.publish_event(event.clone());
            }
            ControlPipeMessage::RpcResponse { id, response } => {
                if let Some(sink) = &self.runtime.rpc_response_sink {
                    sink(*id, response.clone());
                }
            }
            ControlPipeMessage::LiveSession {
                mode,
                record_id,
                clear_entries,
            } => {
                self.set_live_session(*mode, record_id.clone(), *clear_entries);
            }
            ControlPipeMessage::LiveTranscript {
                timestamp_ms,
                speaker,
                text,
                is_final,
            } => {
                let _ = self.push_live_transcript(*timestamp_ms, *speaker, text, *is_final);
            }
        }
    }

    /// Parses one JSONL line from the `owo-ui -> owo-speak control-socket serve` stdin pipe
    /// and applies it to the live state snapshot and event subscribers.
    ///
    /// Returns `Ok(true)` when a valid message was applied, `Ok(false)` for blank lines,
    /// and `Err` for malformed or oversized frames.
    pub fn apply_pipe_line(&self, line: &str) -> StoreResult<bool> {
        let Some(msg) = Self::parse_pipe_line(line)? else {
            return Ok(false);
        };
        self.apply_pipe_message(&msg);
        Ok(true)
    }

    /// Signals the accept loop and all `watch_events` streams to stop, joins threads, and unlinks `control.sock`.
    ///
    /// Fails with [`StoreError::LockPoisoned`] when the accept thread panicked.
    pub fn shutdown(mut self) -> StoreResult<()> {
        self.stop_worker()?;
        remove_socket_file_best_effort(&self.socket_path);
        Ok(())
    }

    /// Sets the stop flag, wakes and joins the accept thread, then drops and joins every
    /// subscriber. Idempotent. Fails with [`StoreError::LockPoisoned`] when the accept thread
    /// panicked.
    fn stop_worker(&mut self) -> StoreResult<()> {
        self.stop_flag.store(true, Ordering::Release);
        // The accept thread is parked in `accept()`; a self-connect wakes it to see the stop flag.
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
    ///
    /// Half-closes the write side, then reads to EOF. Fails on a temp-dir path, a symlink or
    /// non-socket at the path, a connect or I/O error (including the 2 s timeout), or a response
    /// over [`MAX_CONTROL_RESPONSE_BYTES`].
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
    ///
    /// Fails as [`Self::send_raw`] does, or when `request` cannot serialize.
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
    ///
    /// The stream keeps the 2 s read timeout, so a quiet server surfaces as a timed-out read.
    /// Fails on the same path checks as [`Self::send_raw`], or a connect or write error.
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
    /// Umask in force before [`Self::apply`], restored on drop.
    previous: libc::mode_t,
}

impl UmaskGuard {
    /// Sets the process umask to `mask` and remembers the old one.
    ///
    /// The umask is process-wide: hold `UMASK_LOCK` for the guard's whole life.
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
///
/// Fails, unlinking what it bound where it safely can, when the bind or chmod fails, or the
/// result is a symlink, not a socket, owned by another user, or not exactly `0600`.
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
///
/// An absent path is fine. Also fails on a socket owned by another user, or an I/O error.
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
///
/// Logs a failed unlink (other than not-found) to stderr; never fails.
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

/// Serves each accepted connection until `stop` is set, passing failures to `report`.
///
/// A run of back-to-back accept errors is reported once, with a `pause` of
/// [`ACCEPT_ERROR_BACKOFF`] after each.
fn run_accept_loop(
    incoming: impl IntoIterator<Item = std::io::Result<UnixStream>>,
    stop: &AtomicBool,
    mut serve: impl FnMut(UnixStream) -> StoreResult<()>,
    mut report: impl FnMut(String),
    mut pause: impl FnMut(Duration),
) {
    let mut accept_failing = false;
    for incoming in incoming {
        if stop.load(Ordering::Acquire) {
            break;
        }
        match incoming {
            Ok(stream) => {
                accept_failing = false;
                if let Err(err) = serve(stream) {
                    report(format!("control socket connection failed: {err}"));
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                if !accept_failing {
                    report(format!("control socket accept failed: {err}"));
                }
                accept_failing = true;
                pause(ACCEPT_ERROR_BACKOFF);
            }
        }
    }
}

/// Authenticates an accepted peer via `getpeereid()` and `LOCAL_PEERTOKEN` BEFORE reading
/// payload bytes, reads one bounded request frame, and either writes a structured JSON response
/// or upgrades the connection into a bounded `watch_events` NDJSON stream (max 4 clients).
///
/// An oversized frame gets a `request_too_large` reply, not an error. Fails on a timeout setup,
/// auth, read, or write error.
fn serve_connection<K: KeyProvider>(
    mut stream: UnixStream,
    store: &TranscriptStore<K>,
    vault_dir: &Path,
    config_dir: &Path,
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

    let response = match runtime.snapshot_live_state() {
        Ok(live_snapshot) => handle_raw_request_with_service_rpc(
            store,
            vault_dir,
            config_dir,
            &frame,
            &live_snapshot,
            runtime.feedback_provider.as_ref(),
            runtime.service_rpc_handler.as_ref(),
            runtime.command_invoke_handler.as_ref(),
            Some(&runtime.live_transcript),
        ),
        Err(err) => encode_store_error_line(&err),
    };
    write_and_close(stream, &response)
}

/// Writes `response`, flushes, and shuts the stream down both ways.
///
/// Fails on a write or flush error.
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

/// Turns an accepted `watch_events` connection into a subscriber served on its own thread.
///
/// Answers `too_many_clients` at [`MAX_WATCH_EVENT_CLIENTS`], and `lock_poisoned` when the
/// live state is poisoned. Otherwise writes the current live state as an initial `StateChanged`
/// (timestamp `0`), then streams events until stop, a write error, the peer closing, or the queue
/// disconnecting. A failed first write or thread spawn drops the subscriber quietly. Fails only
/// when the `too_many_clients` or `lock_poisoned` reply cannot be written.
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

    let state = match runtime.snapshot_live_state() {
        Ok(state) => state,
        Err(err) => {
            runtime.unregister_watcher(watcher_id);
            return write_and_close(stream, &encode_store_error_line(&err));
        }
    };
    let initial_snapshot = ControlEvent::StateChanged {
        timestamp_unix_ms: 0,
        state,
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
            let mut threads = lock_or_recover(&runtime.watcher_threads, "watcher threads");
            threads.retain(|h| !h.is_finished());
            threads.push(handle);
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
///
/// The newline is not kept; bytes after it in the same read are dropped. Fails with
/// [`StoreError::RequestTooLarge`] past the limit, or on a read error or timeout.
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

/// Strips every trailing `\r` and `\n` from `raw`.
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

/// Encodes `{"ok":true,"data":...}` plus `\n`; a serialization failure encodes a
/// `serialization_error` line instead.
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

/// Encodes `{"ok":false,"error":{code,message}}` plus `\n`.
///
/// Falls back to a fixed `internal_error` line if encoding fails, so it never fails.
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

/// Encodes `err` as an error line, mapping it to a stable wire code (`not_found`,
/// `crypto_error`, `security_error`, ...; `store_error` for the rest).
fn encode_store_error_line(err: &StoreError) -> Zeroizing<Vec<u8>> {
    let code = match err {
        StoreError::InvalidTranscriptId { .. } => "invalid_transcript_id",
        StoreError::TranscriptNotFound { .. } => "not_found",
        StoreError::InvalidPagination { .. } => "invalid_pagination",
        StoreError::RequestTooLarge { .. } => "request_too_large",
        StoreError::MissingMasterKey => "missing_master_key",
        StoreError::RecordIdMismatch { .. } => "record_id_mismatch",
        StoreError::LimitExceeded { .. } => "limit_exceeded",
        StoreError::LockPoisoned { .. } => "lock_poisoned",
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

/// Effective UID of this process.
fn current_euid() -> u32 {
    // SAFETY: `geteuid(2)` takes no arguments, has no preconditions, and never fails.
    unsafe { libc::geteuid() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use owo_core::InMemoryKeyProvider;

    /// Poisons `mutex` by unwinding out of a thread that holds its guard.
    fn poison<T: Send>(mutex: &Mutex<T>) {
        let joined = thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _guard = mutex.lock();
                    std::panic::resume_unwind(Box::new("poison for test"));
                })
                .join()
        });
        assert!(joined.is_err(), "the poisoning thread must unwind");
        assert!(mutex.is_poisoned());
    }

    /// Sends `request` to `serve_connection` over a socket pair and returns the response line.
    fn serve_one(
        runtime: &Arc<ControlRuntimeState>,
        request: &str,
    ) -> Result<String, Box<dyn std::error::Error>> {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let deps_dir = std::env::current_exe()?
            .parent()
            .ok_or("test binary has no parent dir")?
            .to_path_buf();
        let root = deps_dir.join(format!(
            "owo-store-unit-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        let store = TranscriptStore::open(root.join("store"), InMemoryKeyProvider::new())?;
        let (server, mut client) = UnixStream::pair()?;
        client.set_read_timeout(Some(CONTROL_SOCKET_IO_TIMEOUT))?;
        client.write_all(request.as_bytes())?;
        client.write_all(b"\n")?;
        let served = serve_connection(
            server,
            &store,
            &root.join("vault"),
            &root.join("config"),
            runtime,
            &Arc::new(AtomicBool::new(false)),
        );
        fs::remove_dir_all(&root)?;
        served?;
        let mut line = Vec::new();
        let mut byte = [0_u8; 1];
        while client.read(&mut byte)? == 1 && byte[0] != b'\n' {
            line.push(byte[0]);
        }
        Ok(String::from_utf8(line)?)
    }

    #[test]
    fn poisoned_live_state_answers_an_error_not_the_idle_default()
    -> Result<(), Box<dyn std::error::Error>> {
        for request in [r#"{"op":"status"}"#, r#"{"op":"watch_events"}"#] {
            let runtime = Arc::new(ControlRuntimeState::new(None, None, None, None));
            poison(&runtime.live_state);
            let reply = serve_one(&runtime, request)?;
            assert!(
                reply.contains(r#""ok":false"#) && reply.contains("lock_poisoned"),
                "{request} answered {reply}"
            );
        }
        Ok(())
    }

    #[test]
    fn full_state_update_heals_a_poisoned_live_state() -> Result<(), Box<dyn std::error::Error>> {
        let runtime = Arc::new(ControlRuntimeState::new(None, None, None, None));
        poison(&runtime.live_state);
        let state = ControlLiveState {
            live_state: Some("listening".to_owned()),
            ..ControlLiveState::default()
        };
        runtime.update_live_state(state, 1);
        let reply = serve_one(&runtime, r#"{"op":"status"}"#)?;
        assert!(reply.contains(r#""live_state":"listening""#), "{reply}");
        Ok(())
    }

    #[test]
    fn poisoned_watchers_lock_still_registers_and_publishes()
    -> Result<(), Box<dyn std::error::Error>> {
        let runtime = ControlRuntimeState::new(None, None, None, None);
        poison(&runtime.watchers);
        let Some((id, rx)) = runtime.register_watcher() else {
            return Err("register_watcher refused a subscriber on a poisoned lock".into());
        };
        runtime.update_live_state(ControlLiveState::default(), 7);
        assert!(matches!(
            rx.try_recv()?,
            ControlEvent::StateChanged {
                timestamp_unix_ms: 7,
                ..
            }
        ));
        runtime.unregister_watcher(id);
        assert!(
            runtime
                .watchers
                .lock()
                .map_err(|_| "still poisoned")?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn read_peer_audit_token_fails_closed_on_invalid_fd() {
        let err = read_peer_audit_token_fd(-1);
        assert!(
            matches!(err, Err(StoreError::PeerAuthFailed { ref reason }) if reason.contains("LOCAL_PEERTOKEN")),
            "expected PeerAuthFailed for invalid fd, got {err:?}"
        );
    }

    #[test]
    fn accept_error_runs_are_reported_once_and_the_loop_keeps_serving()
    -> Result<(), Box<dyn std::error::Error>> {
        let (served_stream, _peer) = UnixStream::pair()?;
        let incoming = vec![
            Err(std::io::Error::other("injected accept failure")),
            Err(std::io::Error::other("repeat of the same failure")),
            Err(std::io::Error::from(ErrorKind::Interrupted)),
            Ok(served_stream),
        ];
        let mut served = 0_usize;
        let mut reports = Vec::new();
        let mut pauses = Vec::new();
        run_accept_loop(
            incoming,
            &AtomicBool::new(false),
            |_| {
                served += 1;
                Ok(())
            },
            |message| reports.push(message),
            |pause| pauses.push(pause),
        );
        assert_eq!(pauses, [ACCEPT_ERROR_BACKOFF; 2]);
        assert_eq!(served, 1);
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert!(
            reports[0].contains("injected accept failure"),
            "{reports:?}"
        );
        Ok(())
    }

    #[test]
    fn format_speaker_label_formats_numeric_speakers_with_index() {
        assert_eq!(format_speaker_label(SpeakerLabel::Me), "Me");
        assert_eq!(format_speaker_label(SpeakerLabel::Others), "Others");
        assert_eq!(format_speaker_label(SpeakerLabel::Speaker(1)), "Speaker 1");
        assert_eq!(format_speaker_label(SpeakerLabel::Speaker(2)), "Speaker 2");
        assert_eq!(
            format_speaker_label(SpeakerLabel::Speaker(12)),
            "Speaker 12"
        );
    }

    #[test]
    fn live_transcript_buffer_enforces_ring_bound_monotonic_seq_and_redaction() {
        let mut buf = LiveTranscriptBuffer::new(3);
        assert_eq!(buf.snapshot(0).mode, LiveSessionMode::Idle);
        assert_eq!(buf.snapshot(0).latest_seq, 0);

        buf.set_session(LiveSessionMode::Meeting, Some("mtg-1".to_owned()), true);
        let s1 = buf.push(100, SpeakerLabel::Me, "one", true);
        let s2 = buf.push(200, SpeakerLabel::Speaker(1), "two", true);
        let s3 = buf.push(300, SpeakerLabel::Speaker(2), "three", true);
        let s4 = buf.push(400, SpeakerLabel::Others, "four", false);
        assert_eq!((s1, s2, s3, s4), (1, 2, 3, 4));

        let snap = buf.snapshot(0);
        assert_eq!(snap.mode, LiveSessionMode::Meeting);
        assert_eq!(snap.record_id.as_deref(), Some("mtg-1"));
        assert_eq!(snap.latest_seq, 4);
        assert_eq!(snap.entries.len(), 3);
        assert_eq!(snap.entries[0].seq, 2);
        assert_eq!(snap.entries[0].speaker, "Speaker 1");
        assert_eq!(snap.entries[1].seq, 3);
        assert_eq!(snap.entries[1].speaker, "Speaker 2");
        assert_eq!(snap.entries[2].seq, 4);
        assert_eq!(snap.entries[2].speaker, "Others");
        assert!(!snap.entries[2].is_final);

        let dbg = format!("{:?}", snap.entries[0]);
        assert!(dbg.contains(REDACTED) && !dbg.contains("two"), "{dbg}");
        let pipe_dbg = format!(
            "{:?}",
            ControlPipeMessage::LiveTranscript {
                timestamp_ms: 1,
                speaker: SpeakerLabel::Me,
                text: "secret-phrase".to_owned(),
                is_final: true,
            }
        );
        assert!(
            pipe_dbg.contains(REDACTED) && !pipe_dbg.contains("secret-phrase"),
            "{pipe_dbg}"
        );
        const { assert!(MAX_LIVE_ENTRY_TEXT_BYTES * 6 < MAX_CONTROL_REQUEST_BYTES) };

        let delta = buf.snapshot(3);
        assert_eq!(delta.entries.len(), 1);
        assert_eq!(delta.entries[0].seq, 4);
        assert!(buf.snapshot(4).entries.is_empty());

        buf.set_session(LiveSessionMode::Dictation, None, true);
        assert!(buf.snapshot(0).entries.is_empty());
        let s5 = buf.push(500, SpeakerLabel::Me, &"é".repeat(3000), false);
        assert_eq!(s5, 5);
        let after_reset = buf.snapshot(4);
        assert_eq!(after_reset.entries.len(), 1);
        assert_eq!(after_reset.entries[0].seq, 5);
        assert!(after_reset.entries[0].text.len() <= MAX_LIVE_ENTRY_TEXT_BYTES);
    }

    #[test]
    fn poisoned_live_transcript_answers_lock_poisoned() -> Result<(), Box<dyn std::error::Error>> {
        let runtime = Arc::new(ControlRuntimeState::new(None, None, None, None));
        poison(&runtime.live_transcript);
        let reply = serve_one(&runtime, r#"{"op":"live.snapshot"}"#)?;
        assert!(
            reply.contains(r#""ok":false"#) && reply.contains("lock_poisoned"),
            "{reply}"
        );
        Ok(())
    }
}
