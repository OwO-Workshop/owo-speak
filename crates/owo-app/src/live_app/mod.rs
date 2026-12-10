//! Live interactive macOS desktop runloop for `OwO Speak.app` (`owo-ui`).
//!
//! Wires together:
//! - [`LiveDesktopCoordinator`] — pure, clock-injected, headlessly testable orchestrator bridging
//!   `HotkeyStateMachine`, `HudStateMachine`, `DaemonStatus`, Accessibility retry, and Meeting timer.
//! - `LivePipelineWorker` — off-UI-thread audio/ASR/cleanup/injection & dual-channel Meeting Mode
//!   worker (zero blocking on AppKit's main thread so the 120 Hz Metal `o w o` pill stays smooth).
//!   The ML runtimes (Parakeet ASR, Qwen3 cleanup) run inside the sandboxed `owo-core.xpc`, reached
//!   through `RemoteAsrBackend` / `RemoteCleanupBackend`; there is no in-process fallback.
//! - [`run_live_desktop_app`] — native AppKit `NSApplicationActivationPolicy::Accessory` (`LSUIElement`)
//!   headless runloop mounting `OwOPillWindow`, `MetalWaveformRenderer`, and `EventTapHandle`.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::NSApplication;
use objc2_foundation::{NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSTimer};
use owo_asr::{
    AsrBackend, AsrError, AsrRequest, FixtureAsrBackend, HotwordEntry, HotwordHints,
    MAX_CLAUSE_PAUSE_MS, MAX_HOTWORD_ALIASES, MIN_CLAUSE_PAUSE_MS, ProgressiveAsrSession,
    ProgressiveConfig, VAD_CONTINUE_THRESHOLD, samples_to_duration_ms,
};
use owo_audio::{
    AudioConfig, AudioSupervisor, AudioTransferConsumer, AuhalCaptureFactory, CaptureMode,
    CoreAudioHardware, DspWorker, EarshotVad, HostTimeBase, PRE_ROLL_MAX_MS, PRE_ROLL_MIN_MS,
    PreRollSnapshot, RouteHandlingOutcome, TARGET_SAMPLE_RATE_HZ, TransferStats, TransportType,
    VadAudioFrame, VadEngine,
};
use owo_core::{
    AppContext, DictionaryEntry, FeedbackSettings, KeyProvider, KeychainKeyProvider,
    MAX_CONTEXT_CHARS, MeetingAutoDetectMode, MeetingDetectionSettings, SpeakConfig, SpeakerLabel,
    ToneProfile, disable_core_dumps,
};
use owo_core_xpc::{
    BackendConfig, CoreBackends, CoreEngine, OWO_CORE_XPC_SERVICE_ID, RemoteAsrBackend,
    RemoteCleanupBackend, XpcClientConnection, XpcCoreClient, XpcCoreError, XpcCoreResult,
    XpcPeerAuthPolicy,
};
pub use owo_core_xpc::{
    LiveAsrBox, LiveAsrFlavor, LiveAsrProbe, approved_model_root_for,
    discover_coreml_parakeet_config, open_live_asr_backend_for_model, probe_live_asr_backend,
};
use owo_dictation::{
    AppProfile, ProfileSignalsOwned, ProgressiveClauseFormatter, UndoStrategy, VoiceCommand,
    classify_profile_with_agent, extract_dictionary_candidates, parse_voice_command,
    profiles::classify_from_context, select_undo_strategy, stitch_at_caret,
};
use owo_llm::{LifecycleConfig, LlmError, RamState};
use owo_macos::{
    AccessibilityStatus, AudioCaptureTccStatus, CameraDisclosurePublisher, CarbonHotKeyHandle,
    ContextExtractError, ContextExtractor, ContextExtractorConfig, ContextWorker, DaemonStatus,
    DarwinNotifier, DictationDisplayState, EditOutcome, EditWatchConfig, EventTapHandle,
    ExtractedContext, FnConflictStatus, FocusMismatch, FocusProbeBackend, FocusSnapshot,
    HotkeyAction, HotkeyState, HotkeyStateMachine, HotkeySummary, HudAction, HudEvent, HudState,
    HudStateMachine, InjectionConfig, InjectionResult, KVK_ESCAPE, MacOsError, MenuBarAction,
    MetalWaveformRenderer, MicrophoneTccStatus, OwOPillWindow, OwOStatusBarItem, PasteboardBackend,
    PostPasteEditWatcher, RawTapEvent, RealAxEditProbeBackend, RealContextBackend,
    RealDirectAxBackend, RealFocusProbeBackend, RealKeyEventBackend, RealPasteboardBackend, Rect,
    RepoContext, RepoSymbol, ScreenGeometry, SharedMeterBuffer, SystemSettingsPane,
    TccPermissionsState, TextInjector, ThemePaths, ThemeWatcher, ThreadSleeper, TransientMarkers,
    TriggerKey, UnifiedTheme, accessibility_status, active_screen_geometry, check_fn_conflict,
    configure_accessory_activation_policy, current_unix_ms, is_terminal_bundle,
    microphone_authorization_status, open_system_settings_pane, request_accessibility_trust_prompt,
    request_microphone_access_prompt, request_post_event_access_prompt, resolve_current_app_bundle,
    resolve_theme_for_preset, spawn_app_relaunch, verify_focus_same_app,
};
use owo_meeting::{
    AudioProcessInfo, AudioTapSource, CoreAudioProcessTap, DetectedMeetingApp, DetectorEvent,
    DetectorState, MeetingConfig, MeetingDetector, MeetingError, MeetingEvent, MeetingResult,
    MeetingSession, MicAudioSource, TapMode, list_audio_processes,
};
use owo_store::{
    ConfigReloadResponse, ControlErrorBody, ControlEvent, ControlLiveState, ControlPipeMessage,
    ControlPipeRpcRequest, ControlResponse, DICTIONARY_ENCRYPTED_FILENAME, DictationActionResponse,
    FEEDBACK_AUDIO_SAMPLE_RATE_HZ, FEEDBACK_SCHEMA_VERSION, FeedbackSecurityContext, FeedbackStore,
    FeedbackTrace, InjectionOutcomeKind, LifecycleCloseWindowsRpcResponse,
    LifecycleQuitRpcResponse, LiveSessionMode, MAX_CONTROL_REQUEST_BYTES,
    MAX_FEEDBACK_AUDIO_SAMPLES, MAX_LIVE_ENTRY_TEXT_BYTES, MeetingActionResponse,
    OwodStatusResponse, PermissionOpenSettingsResponse, PermissionRequestAction,
    PermissionRequestResponse, PermissionsStatusResponse, PostPasteEditRecord,
    PostPasteOutcomeKind, ProgressiveClauseTrace, SNIPPETS_ENCRYPTED_FILENAME, SaveTraceOutcome,
    ServicePermissionKind, ServiceRpcRequest, ServiceRpcResponse, ServiceSettingsPane,
    StageLatenciesMs, ThemeSetResponse, TranscriptCopyResponse, TranscriptFlagResponse,
    TranscriptStore, UpdateDrainRpcResponse, load_dictionary, truncate_live_text,
};
use zeroize::{Zeroize, Zeroizing};

use crate::commands::{
    AppPaths, add_dictionary_entry, build_dictation_pipeline_with_config, load_speak_config,
};
use crate::error::{AppError, AppResult};
use crate::settings_launcher::{
    is_login_item_launch, open_meeting_surface, open_settings_surface,
    should_open_settings_on_first_run,
};
use crate::transcript_feed::{
    TranscriptEntry, TranscriptFeedModel, ready_delivery_line, trigger_display_label,
};
use crate::ui_host::{UiHostConfig, resolve_trigger_with_override};

/// Main-thread UI poll cadence (`16 ms` ≈ 60 Hz polling of lock-free rings & worker replies).
const UI_TICK_INTERVAL_SECS: f64 = 0.016;
/// Retry interval when Accessibility TCC trust is not yet granted (`2 s`).
const ACCESSIBILITY_RETRY_INTERVAL_NS: u64 = 2_000_000_000;
/// Periodic live `CGEventTap` health & `AppleFnUsageType` conflict poll cadence (`2 s`).
const TAP_HEALTH_CHECK_INTERVAL_NS: u64 = 2_000_000_000;
/// Hot-reload poll cadence for `owo.toml` theme and `speak.toml` trigger changes (`500 ms`).
const THEME_POLL_INTERVAL_NS: u64 = 500_000_000;
/// CoreAudio process poll cadence for automatic meeting detection (`2 s`; `0 Hz` when `Off`).
const MEETING_DETECT_POLL_INTERVAL_NS: u64 = 2_000_000_000;
/// Audio/DSP worker sleep between empty SPSC polls while dictating (`8 ms`).
const AUDIO_POLL_SLEEP: Duration = Duration::from_millis(8);
/// Idle poll interval keeping the `AlwaysWarm` 500 ms `PreRollRing` fresh (`24 ms` ≈ 42 Hz).
const WARM_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(24);
/// Maximum post-release capture tail grace window (`350 ms`) preventing hotkey-release word clipping.
pub const POST_RELEASE_TAIL_GRACE_MS: u64 = 350;
/// Confirmed post-release VAD silence threshold (`200 ms`, `>= VAD_HANGOVER_MS` = `180 ms`) for
/// early tail-grace exit without cutting off voiceless stop-consonant closures.
pub const POST_RELEASE_SILENCE_STOP_MS: u64 = 200;

/// Explicit user-copy pasteboard markers (normal clipboard item, visible to Cmd+V and tools).
const USER_COPY_MARKERS: TransientMarkers = TransientMarkers {
    transient: false,
    auto_generated: false,
    concealed: false,
};

/// Returns `true` ONLY when `feedback.enabled == true` so the optional global Carbon
/// `Cmd+Shift+B` flag hotkey is never registered while feedback is disabled.
#[must_use]
pub const fn should_register_flag_hotkey(feedback_enabled: bool) -> bool {
    feedback_enabled
}

/// Redaction sentinel emitted by `Debug` on sensitive runtime buffers.
const REDACTED: &str = "[REDACTED]";

/// Tracks the most recent text injected into a target application so `"scratch that"`,
/// `"undo last dictation"`, and no-selection Command Mode (`Fn+Cmd` / `"rephrase that: ..."`)
/// can undo and rewrite the last utterance deterministically.
#[derive(Clone, PartialEq, Eq)]
pub struct LastInjection {
    /// Exact text injected into the target application (zeroized on drop).
    pub text: String,
    /// Character count of the injected text (used to select terminal Backspace vs `Cmd+Z`).
    pub char_count: usize,
    /// Frontmost target application bundle identifier at injection time.
    pub bundle_id: String,
    /// Frontmost target application PID at injection time.
    pub pid: i32,
    /// Whether the target application was a terminal emulator.
    pub is_terminal: bool,
    /// Unix epoch timestamp in milliseconds when the injection succeeded.
    pub injected_at_unix_ms: u64,
}

impl LastInjection {
    /// Constructs a [`LastInjection`] record from injected text and target focus metadata.
    #[must_use]
    pub fn new(text: String, bundle_id: String, pid: i32, injected_at_unix_ms: u64) -> Self {
        let char_count = text.chars().count();
        let is_terminal = is_terminal_bundle(&bundle_id);
        Self {
            text,
            char_count,
            bundle_id,
            pid,
            is_terminal,
            injected_at_unix_ms,
        }
    }

    /// Selects the deterministic undo strategy (`TerminalBackspace` for `<= 240` chars inside a
    /// terminal, otherwise layout-aware `CmdZ`).
    #[must_use]
    pub const fn undo_strategy(&self) -> UndoStrategy {
        select_undo_strategy(self.is_terminal, self.char_count)
    }
}

impl fmt::Debug for LastInjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LastInjection")
            .field("text", &REDACTED)
            .field("char_count", &self.char_count)
            .field("bundle_id", &self.bundle_id)
            .field("pid", &self.pid)
            .field("is_terminal", &self.is_terminal)
            .field("injected_at_unix_ms", &self.injected_at_unix_ms)
            .finish()
    }
}

impl Drop for LastInjection {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

/// Resolves whether a dictation turn should enter no-selection Command Mode targeting
/// `last_injection` (either via `Fn+Cmd` with empty selection, or via `"rephrase that: ..."`).
///
/// Returns `(effective_instruction, last_injection)` when rewriting `LastInjection`.
#[must_use]
pub fn resolve_no_selection_command_target(
    raw_text: &str,
    command_mode: bool,
    has_selected_text: bool,
    last_injection: Option<&LastInjection>,
) -> Option<(String, LastInjection)> {
    let last = last_injection?;
    if let Some(VoiceCommand::RephraseLast { instruction }) = parse_voice_command(raw_text) {
        return Some((instruction, last.clone()));
    }
    if command_mode && !has_selected_text && !raw_text.trim().is_empty() {
        return Some((raw_text.trim().to_owned(), last.clone()));
    }
    None
}

/// Recovery action when TOCTOU focus verification detects a focus delta at paste time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusMismatchRecovery {
    /// Same app & PID remain frontmost (e.g. dynamic AX element hash shifted during AX wake);
    /// safe to retry live injection against the fresh focus snapshot (security gate still runs).
    RetrySameApp,
    /// Frontmost app or PID changed mid-dictation; never blind-paste into the wrong app, copy to
    /// clipboard instead so the user can press `Cmd+V`.
    CopyToClipboard,
}

/// Decides how live dictation should recover from a [`FocusMismatch`].
#[must_use]
pub fn classify_focus_mismatch(mismatch: &FocusMismatch) -> FocusMismatchRecovery {
    if mismatch.expected_pid > 0
        && mismatch.expected_pid == mismatch.actual_pid
        && mismatch
            .expected_bundle_id
            .eq_ignore_ascii_case(&mismatch.actual_bundle_id)
    {
        FocusMismatchRecovery::RetrySameApp
    } else {
        FocusMismatchRecovery::CopyToClipboard
    }
}

/// Returns the user-facing clipboard fallback message for an Accessibility or PostEvent TCC failure.
#[must_use]
pub const fn accessibility_fallback_message(status: AccessibilityStatus) -> &'static str {
    match status {
        AccessibilityStatus::TapUnavailable => {
            "Copied to clipboard — re-toggle Accessibility for OwO Speak in System Settings to auto-paste"
        }
        AccessibilityStatus::NotTrusted | AccessibilityStatus::Trusted => {
            "Copied to clipboard — enable Accessibility for OwO Speak to auto-paste"
        }
    }
}

/// Active runtime neural backend snapshot surfaced in UI status and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeBackendStatus {
    /// Active local ASR flavor (`coreml-parakeet-ane` or `apple-on-device-speech`).
    pub asr_flavor: LiveAsrFlavor,
    /// Active local cleanup backend (`"qwen3-metal"` or `"deterministic"`).
    pub cleanup_backend: String,
    /// Attached LoRA adapter path when active on `qwen3-metal`.
    pub lora_adapter: Option<PathBuf>,
    /// Explicit diagnostic reason when CoreML ANE Parakeet fell back to Apple on-device Speech.
    pub asr_fallback_reason: Option<String>,
    /// Explicit diagnostic reason when `qwen3-metal` fell back to `deterministic`.
    pub cleanup_fallback_reason: Option<String>,
}

impl Default for RuntimeBackendStatus {
    fn default() -> Self {
        Self {
            asr_flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            cleanup_backend: "deterministic".to_owned(),
            lora_adapter: None,
            asr_fallback_reason: None,
            cleanup_fallback_reason: None,
        }
    }
}

/// Commands emitted by [`LiveDesktopCoordinator`] for the native AppKit shell & worker thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopCommand {
    /// Start live microphone capture + context extraction + progressive ASR.
    StartDictation {
        /// Monotonic session identifier preventing stale cancel/fail events from clobbering a new session.
        session_id: u64,
        /// Whether Command Mode (`Fn+Cmd`) was requested.
        command_mode: bool,
    },
    /// Upgrade an already-listening dictation session to Command Mode (mid-press `Fn -> Fn+Cmd`).
    UpgradeToCommandMode {
        /// Active session identifier to upgrade.
        session_id: u64,
    },
    /// Flush ASR, run 7-layer cleanup, inject at cursor, and save encrypted transcript.
    CommitDictation {
        /// Active session identifier to commit.
        session_id: u64,
    },
    /// Cancel active dictation immediately, zeroize buffers, and perform zero paste.
    CancelDictation {
        /// Active session identifier to cancel.
        session_id: u64,
    },
    /// Start live dual-channel Meeting Mode (`Me` + `Others`).
    StartMeeting,
    /// Open `owo ui speak/meeting --detach` off the main thread (Meeting Mode only).
    OpenMeetingSurface,
    /// Stop live Meeting Mode and finalize encrypted `*.owoe` transcript.
    StopMeeting,
    /// Broadcast a non-PII `ControlEvent::MeetingDetected` notification over `control.sock`.
    NotifyMeetingDetected {
        /// Normalized macOS bundle identifier of the detected conferencing/browser app.
        bundle_id: String,
        /// Human-readable application display name.
        app_name: String,
        /// `true` when the prompt is active; `false` when dismissed, expired, or accepted.
        active: bool,
    },
    /// Synchronize native `OwOPillWindow`, `MetalWaveformRenderer`, and `control.sock` live state.
    SyncUi,
    /// Attempt to re-arm `CGEventTap` after Accessibility permission is granted.
    RetryEventTap,
    /// Copy plain text directly to the macOS clipboard on the main thread.
    CopyTextNow(String),
    /// Copy the most recent encrypted transcript to the clipboard.
    CopyLastTranscript,
    /// Flag the most recent dictation trace in the opt-in encrypted feedback vault (`Cmd+Shift+B`).
    FlagLastDictation,
    /// Immediately apply a validated OwO Line theme preset to the HUD pill and Metal waveform.
    ApplyTheme {
        /// Canonical theme preset identifier (e.g. `"owo_brass"`, `"nord"`).
        preset: String,
    },
    /// Force an immediate reload of `speak.toml` and/or `owo.toml` theme settings.
    ReloadConfig {
        /// Canonical config filename (`"speak.toml"` or `"owo.toml"`).
        file: String,
    },
    /// Terminate `OwO Speak.app` cleanly after flushing active sessions for a centralized update.
    DrainAndExit,
    /// Terminate `OwO Speak.app` cleanly after flushing active sessions and relaunch the `.app` bundle.
    RestartAndExit,
    /// Record whether the sibling helper is currently connected to `owod.sock` so standalone
    /// 500 ms `mtime` polling suspends while `owod` pushes `theme.set` and `config.speak.changed`.
    SetOwodConnected(bool),
}

/// Asynchronous events posted from the background pipeline worker back to the main-thread coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerEvent {
    /// Active runtime backend snapshot resolved at startup or config hot-reload.
    BackendsUpdated {
        /// Active ASR flavor, cleanup backend, optional LoRA adapter, and fallback reasons.
        status: RuntimeBackendStatus,
    },
    /// Recent decrypted transcripts loaded from the local encrypted store at startup.
    InitialTranscriptsLoaded {
        /// Newest-first decrypted entries.
        entries: Vec<TranscriptEntry>,
    },
    /// Microphone capture opened cleanly (`kTCCServiceMicrophone` granted).
    MicrophoneActive {
        /// Session identifier that opened the microphone.
        session_id: u64,
    },
    /// Real-time pause-formatted preview updated while dictation is still in progress.
    DictationPartial {
        /// Active session identifier.
        session_id: u64,
        /// Live formatted clause text (fillers stripped, ITN/casing applied on pauses).
        live_text: String,
    },
    /// Dictation finalized and pasted/copied cleanly.
    DictationCommitted {
        /// Session identifier that completed.
        session_id: u64,
        /// Encrypted `owo-store` record ID if persisted.
        record_id: Option<String>,
        /// Cleaned transcript text held in the live feed for Copy Last Transcript.
        clean_text: String,
        /// Human-readable paste/clipboard delivery summary.
        delivery: String,
    },
    /// Dictation finished with silence / empty transcript (no paste).
    DictationEmpty {
        /// Session identifier that completed empty.
        session_id: u64,
    },
    /// Dictation aborted by fail-closed security gate or user cancel.
    DictationAborted {
        /// Session identifier that was aborted.
        session_id: u64,
        /// Short non-PII reason string.
        reason: String,
    },
    /// Dictation encountered an error (e.g. missing mic or ASR backend).
    DictationFailed {
        /// Session identifier that failed.
        session_id: u64,
        /// Short non-PII error message.
        reason: String,
    },
    /// Dual-channel Meeting Mode started cleanly.
    MeetingStarted {
        /// Active encrypted record ID.
        record_id: String,
    },
    /// A finalized chronological speaker turn was committed during Meeting Mode.
    MeetingSegmentCommitted {
        /// Session-relative start timestamp in milliseconds.
        timestamp_ms: u64,
        /// Speaker label (`Me`, `Others`, or `Speaker(n)`).
        speaker: SpeakerLabel,
        /// Finalized segment text forwarded in memory to `control.sock`.
        text: String,
    },
    /// Meeting Mode detected silent-zero `Ch1` (`kTCCServiceAudioCapture` denied).
    MeetingAudioCaptureDenied,
    /// Meeting Mode stopped cleanly.
    MeetingStopped {
        /// Saved encrypted record ID.
        record_id: String,
        /// `Ch1` samples the tap ring dropped because the worker fell behind; `0` when none.
        dropped_samples: u64,
    },
    /// The dictation that just ended lost mic samples because its transfer ring overflowed.
    MicAudioDropped {
        /// Mic samples dropped during the dictation.
        dropped_samples: u64,
    },
    /// Meeting Mode failed to start or run.
    MeetingFailed {
        /// Short non-PII error message.
        reason: String,
    },
    /// Copying, exporting or flagging the last transcript failed.
    TranscriptActionFailed {
        /// Short non-PII error message.
        reason: String,
    },
    /// Feedback flag action completed off the UI thread.
    FeedbackFlagged {
        /// Trace ID that was flagged, if one existed.
        trace_id: Option<String>,
    },
    /// Active frontmost app profile & repository basename observed at dictation start.
    ContextObserved {
        /// Classified application profile label (`chat`, `ide_code`, `email`, etc.).
        active_profile: Option<String>,
        /// Active git repository basename (never full filesystem path).
        active_repo: Option<String>,
    },
}

/// Sends `msg` to the other side of a UI channel.
fn send_while_running<T>(tx: &mpsc::Sender<T>, msg: T) {
    if tx.send(msg).is_err() {
        crate::logging::log_debug(
            "speak::ui",
            "channel.receiver_disconnected",
            "dropped channel message after receiver disconnect",
        );
    }
}

mod audio_run;
mod coordinator;
mod ipc_bridge;
#[cfg(test)]
mod tests;
mod worker;

use audio_run::*;
use ipc_bridge::*;
use worker::*;

pub use audio_run::{
    SharedAsrBackend, capture_post_release_tail, clamp_preroll_ms, drain_dsp_frames_into_asr,
    inject_preroll_snapshot_into_asr,
};
pub use coordinator::{LiveDesktopCoordinator, discover_models_dir};
pub(crate) use worker::resolve_asr_model_id;
pub use worker::{
    MAX_LIVE_HOTWORDS, VocabMtimeStamp, WHOLE_UTTERANCE_WORD_LIMIT, bench_dictation_wav,
    build_hotword_hints, build_hotword_hints_with_repo, build_progressive_config,
    load_speak_config_or_default, should_use_progressive_tail_finalize,
};

/// Everything the main-thread tick handler owns.
struct LiveLoopState {
    /// Pure desktop state machine.
    coordinator: LiveDesktopCoordinator,
    /// Path of `speak.toml`.
    config_path: PathBuf,
    /// Helper process serving `control.sock`.
    control_socket_helper: ControlSocketHelper,
    /// Carbon `Cmd+O` hotkey, when armed.
    carbon_hotkey: Option<CarbonHotKeyHandle>,
    /// Carbon hotkey that flags the last dictation, when armed.
    flag_hotkey: Option<CarbonHotKeyHandle>,
    /// `CGEventTap` for `Fn` and Escape, when armed.
    event_tap: Option<EventTapHandle>,
    /// HUD actions from the pill.
    hud_rx: mpsc::Receiver<HudAction>,
    /// Actions from the top menu bar `NSStatusItem`.
    menu_bar_rx: mpsc::Receiver<MenuBarAction>,
    /// Native top menu bar status item; removed on teardown.
    status_bar: OwOStatusBarItem,
    /// Pending quit/restart waiting for an in-flight session to drain off the main thread.
    pending_exit: Option<PendingExit>,
    /// The HUD pill window.
    pill: OwOPillWindow,
    /// Metal waveform renderer; `None` when Metal is unavailable.
    waveform: Option<MetalWaveformRenderer>,
    /// Follows system appearance changes.
    theme_watcher: Option<ThemeWatcher>,
    /// Monotonic ns of the last theme poll.
    last_theme_poll_ns: u64,
    /// `true` while `owo-speak control-socket serve` is connected to `owod.sock` (suspends
    /// standalone 500 ms `mtime` polling; disconnecting restores fallback immediately).
    owod_connected: bool,
    /// `true` when an inbound `config.speak.changed` reload was deferred during an active session.
    pending_speak_config_reload: bool,
    /// `speak.toml` modification time at the last trigger check.
    speak_config_mtime: Option<SystemTime>,
    /// Sibling `speak.local.toml` modification time at the last trigger check.
    local_config_mtime: Option<SystemTime>,
    /// Shared `owo.toml` modification time at the last `[logging]` check.
    owo_config_mtime: Option<SystemTime>,
    /// Monotonic ns of the last tap health check.
    last_health_check_ns: u64,
    /// Monotonic ns of the last CoreAudio process poll for automatic meeting detection.
    last_meeting_detect_poll_ns: u64,
    /// The live-pipeline worker.
    worker: LivePipelineWorker,
    /// Set once Quit begins, so later ticks do nothing.
    shutting_down: Arc<AtomicBool>,
}

/// Ivars of the tick target.
struct LiveTimerIvars {
    /// The loop state; `None` after teardown.
    state: RefCell<Option<LiveLoopState>>,
}

/// Spawns `owo ui speak --detach` (or posts the missing-`owo` notification) off the main thread.
fn spawn_open_settings_surface() {
    let spawned = thread::Builder::new()
        .name("owo-open-settings".to_owned())
        .spawn(|| {
            if let Err(err) = open_settings_surface() {
                crate::logging::log_warn(
                    "speak::ui",
                    "settings.open_failed",
                    format!("opening settings failed: {err}"),
                );
            }
        });
    if let Err(err) = spawned {
        crate::logging::log_warn(
            "speak::ui",
            "settings.spawn_failed",
            format!("failed to spawn Open Settings thread: {err}"),
        );
    }
}

/// Spawns `owo ui speak/meeting --detach` off the main thread (non-blocking; ignores missing `owo`).
fn spawn_open_meeting_surface() {
    let spawned = thread::Builder::new()
        .name("owo-open-meeting".to_owned())
        .spawn(|| match open_meeting_surface() {
            Ok(Some(_)) => {}
            Ok(None) => {
                crate::logging::log_info(
                    "speak::ui",
                    "meeting.surface_cli_missing",
                    "owo CLI not found; skipping meeting live transcript auto-open",
                );
            }
            Err(err) => {
                crate::logging::log_warn(
                    "speak::ui",
                    "meeting.surface_open_failed",
                    format!("opening speak/meeting surface failed: {err}"),
                );
            }
        });
    if let Err(err) = spawned {
        crate::logging::log_warn(
            "speak::ui",
            "meeting.surface_spawn_failed",
            format!("failed to spawn Open Meeting thread: {err}"),
        );
    }
}

/// Cleanly tears down all live-loop handles (`control.sock` helper, hotkeys, event tap, worker,
/// and Metal display link) when `OwO Speak.app` terminates.
fn teardown_live_loop(state: &mut LiveLoopState) {
    if state.shutting_down.swap(true, Ordering::Relaxed) {
        return;
    }
    state.status_bar.remove();
    state.control_socket_helper.stop();
    if let Some(hotkey) = state.carbon_hotkey.as_mut() {
        hotkey.stop();
    }
    if let Some(flag_hk) = state.flag_hotkey.as_mut() {
        flag_hk.stop();
    }
    if let Some(tap) = state.event_tap.as_mut() {
        tap.stop();
    }
    state.worker.shutdown();
    if let Some(wf) = state.waveform.as_ref() {
        wf.invalidate();
    }
}

define_class!(
    /// Main-thread `NSObject` acting as the UI tick timer target and `NSApplication` delegate.
    ///
    /// Owns the whole live loop state through its ivars, so AppKit callbacks reach it only here.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = LiveTimerIvars]
    struct LiveTickTarget;

    unsafe impl NSObjectProtocol for LiveTickTarget {}

    impl LiveTickTarget {
        /// `NSApplicationDelegate` relaunch hook: opening an already-running `OwO Speak.app`
        /// launches `owo ui speak --detach` (or notifies with the install command if `owo` is absent).
        #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
        fn application_should_handle_reopen(
            &self,
            _sender: &AnyObject,
            _has_visible_windows: bool,
        ) -> bool {
            spawn_open_settings_surface();
            false
        }

        /// `NSApplicationDelegate` termination hook: cleanly stops hotkeys, event tap, control
        /// socket helper, worker thread, and Metal display link before exit.
        #[unsafe(method(applicationWillTerminate:))]
        fn application_will_terminate(&self, _notification: &AnyObject) {
            if let Ok(mut guard) = self.ivars().state.try_borrow_mut()
                && let Some(state) = guard.as_mut()
            {
                teardown_live_loop(state);
            }
        }

        /// One UI tick (`UI_TICK_INTERVAL_SECS`): drains hotkey, HUD, Service RPC, and worker
        /// events into the coordinator and runs the commands it returns.
        ///
        /// Forwards committed dictations, meeting changes and feedback flags to the control
        /// socket. Every `TAP_HEALTH_CHECK_INTERVAL_NS` it drops a dead event tap and re-probes
        /// Accessibility and the `Fn` conflict; every `THEME_POLL_INTERVAL_NS` it reloads the
        /// theme and the trigger from `speak.toml`. On `Quit` it stops the hotkeys and worker
        /// and terminates the app. Does nothing off the main thread, after teardown, or once
        /// shutting down.
        #[unsafe(method(onTick:))]
        fn on_tick(&self, _timer: &NSTimer) {
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };
            let mut guard = self.ivars().state.borrow_mut();
            let Some(state) = guard.as_mut() else {
                return;
            };
            if state.shutting_down.load(Ordering::Relaxed) {
                return;
            }

            let now_ns = monotonic_uptime_ns();
            let mut commands: Vec<DesktopCommand> = Vec::new();

            if let Some(hotkey) = state.carbon_hotkey.as_mut() {
                while let Some(ev) = hotkey.try_recv() {
                    commands.extend(state.coordinator.on_tap_event(ev));
                }
            }
            if let Some(flag_hk) = state.flag_hotkey.as_mut() {
                while let Some(ev) = flag_hk.try_recv() {
                    if matches!(ev, RawTapEvent::KeyDown { .. }) {
                        commands.extend(state.coordinator.on_flag_hotkey());
                    }
                }
            }
            if let Some(tap) = state.event_tap.as_mut() {
                while let Some(ev) = tap.try_recv() {
                    commands.extend(state.coordinator.on_tap_event(ev));
                }
            }
            while let Ok(hud_action) = state.hud_rx.try_recv() {
                commands.extend(state.coordinator.on_hud_action(hud_action, now_ns));
            }
            while let Ok(menu_action) = state.menu_bar_rx.try_recv() {
                commands.extend(state.coordinator.on_menu_bar_action(menu_action, now_ns));
            }
            let (rpc_requests, pipe_disconnected) = state.control_socket_helper.drain_rpc_requests();
            for rpc_req in rpc_requests {
                let (response, rpc_cmds) = handle_service_rpc_request(
                    &mut state.coordinator,
                    rpc_req.request,
                    now_ns,
                    &RealPermissionBackend,
                );
                commands.extend(rpc_cmds);
                if rpc_req.id != 0 {
                    state
                        .control_socket_helper
                        .send_rpc_response(rpc_req.id, response);
                }
            }
            while let Some(worker_ev) = state.worker.try_recv_event() {
                match &worker_ev {
                    WorkerEvent::DictationPartial {
                        session_id,
                        live_text,
                    } => {
                        if state.coordinator.active_dictation_id() == Some(*session_id) {
                            state.control_socket_helper.push_live_dictation_turn(
                                *session_id,
                                now_unix_ms(),
                                live_text,
                                false,
                            );
                        }
                    }
                    WorkerEvent::DictationCommitted {
                        session_id,
                        record_id,
                        clean_text,
                        ..
                    } => {
                        if state.coordinator.active_dictation_id() == Some(*session_id) {
                            state.control_socket_helper.push_live_dictation_turn(
                                *session_id,
                                now_unix_ms(),
                                clean_text,
                                true,
                            );
                            state.control_socket_helper.end_live_dictation(
                                *session_id,
                                record_id.clone(),
                                false,
                            );
                        }
                        state.control_socket_helper.send_event(
                            ControlEvent::DictationCommitted {
                                timestamp_unix_ms: now_unix_ms(),
                                record_id: record_id.clone(),
                                active_profile: state.coordinator.control_live_state().active_profile,
                            },
                        );
                    }
                    WorkerEvent::DictationEmpty { session_id }
                    | WorkerEvent::DictationAborted { session_id, .. }
                    | WorkerEvent::DictationFailed { session_id, .. } => {
                        if state.coordinator.active_dictation_id() == Some(*session_id) {
                            state
                                .control_socket_helper
                                .end_live_dictation(*session_id, None, false);
                        }
                    }
                    WorkerEvent::MeetingStarted { record_id } => {
                        state.control_socket_helper.set_live_session(
                            LiveSessionMode::Meeting,
                            Some(record_id.clone()),
                            true,
                        );
                        state.control_socket_helper.send_event(
                            ControlEvent::MeetingStateChanged {
                                timestamp_unix_ms: now_unix_ms(),
                                active: true,
                                record_id: Some(record_id.clone()),
                            },
                        );
                    }
                    WorkerEvent::MeetingSegmentCommitted {
                        timestamp_ms,
                        speaker,
                        text,
                    } => {
                        if !text.trim().is_empty() {
                            state.control_socket_helper.push_live_transcript(
                                *timestamp_ms,
                                *speaker,
                                text,
                                true,
                            );
                        }
                    }
                    WorkerEvent::MeetingStopped { record_id, .. } => {
                        state.control_socket_helper.set_live_session(
                            LiveSessionMode::Idle,
                            Some(record_id.clone()),
                            false,
                        );
                        state.control_socket_helper.send_event(
                            ControlEvent::MeetingStateChanged {
                                timestamp_unix_ms: now_unix_ms(),
                                active: false,
                                record_id: Some(record_id.clone()),
                            },
                        );
                    }
                    WorkerEvent::MeetingFailed { .. } => {
                        state.control_socket_helper.set_live_session(
                            LiveSessionMode::Idle,
                            None,
                            false,
                        );
                        state.control_socket_helper.send_event(
                            ControlEvent::MeetingStateChanged {
                                timestamp_unix_ms: now_unix_ms(),
                                active: false,
                                record_id: None,
                            },
                        );
                    }
                    WorkerEvent::FeedbackFlagged { trace_id } => {
                        state.control_socket_helper.send_event(
                            ControlEvent::FeedbackFlagged {
                                timestamp_unix_ms: now_unix_ms(),
                                trace_id: trace_id.clone(),
                            },
                        );
                    }
                    _ => {}
                }
                commands.extend(state.coordinator.on_worker_event(worker_ev, now_ns));
            }
            commands.extend(state.coordinator.on_tick(now_ns));

            if now_ns.saturating_sub(state.last_health_check_ns) >= TAP_HEALTH_CHECK_INTERVAL_NS {
                state.last_health_check_ns = now_ns;
                let tap_healthy = state
                    .event_tap
                    .as_ref()
                    .is_some_and(EventTapHandle::is_healthy);
                if !tap_healthy && let Some(mut dead_tap) = state.event_tap.take() {
                    dead_tap.stop();
                }
                let ax = accessibility_status();
                let fn_conflict = check_fn_conflict(state.coordinator.trigger_key());
                commands.extend(state.coordinator.on_tap_health_check(
                    tap_healthy,
                    ax,
                    fn_conflict,
                    state.carbon_hotkey.is_some(),
                ));
            }

            if state.coordinator.meeting_detection_enabled()
                && now_ns.saturating_sub(state.last_meeting_detect_poll_ns)
                    >= MEETING_DETECT_POLL_INTERVAL_NS
            {
                state.last_meeting_detect_poll_ns = now_ns;
                match list_audio_processes() {
                    Ok(processes) => {
                        commands.extend(state.coordinator.on_audio_processes(
                            &processes,
                            Instant::now(),
                            now_ns,
                        ));
                    }
                    Err(err) => {
                        crate::logging::log_warn(
                            "speak::ui",
                            "audio.process_poll_failed",
                            format!("CoreAudio process poll failed: {err}"),
                        );
                    }
                }
            }

            let mut need_sync = false;

            for cmd in commands {
                match cmd {
                    DesktopCommand::StartDictation {
                        session_id,
                        command_mode,
                    } => {
                        if let Some(screen) = active_screen_geometry(mtm)
                            && let Err(err) = state.pill.reanchor_to_screen(screen)
                        {
                            crate::logging::log_warn(
                                "speak::ui",
                                "pill.reanchor_failed",
                                format!("moving the pill to the active screen failed: {err}"),
                            );
                        }
                        if !command_mode && !state.coordinator.daemon_status().meeting.active {
                            state.control_socket_helper.begin_live_dictation(session_id);
                        }
                        state.worker.send(WorkerCommand::StartDictation {
                            session_id,
                            command_mode,
                        });
                    }
                    DesktopCommand::UpgradeToCommandMode { session_id } => {
                        state
                            .control_socket_helper
                            .end_live_dictation(session_id, None, true);
                        state
                            .worker
                            .send(WorkerCommand::UpgradeToCommandMode { session_id });
                    }
                    DesktopCommand::CommitDictation { session_id } => {
                        state
                            .worker
                            .send(WorkerCommand::CommitDictation { session_id });
                    }
                    DesktopCommand::CancelDictation { session_id } => {
                        state
                            .control_socket_helper
                            .end_live_dictation(session_id, None, false);
                        state
                            .worker
                            .send(WorkerCommand::CancelDictation { session_id });
                    }
                    DesktopCommand::StartMeeting => {
                        if let Some(screen) = active_screen_geometry(mtm)
                            && let Err(err) = state.pill.reanchor_to_screen(screen)
                        {
                            crate::logging::log_warn(
                                "speak::ui",
                                "pill.reanchor_failed",
                                format!("moving the pill to the active screen failed: {err}"),
                            );
                        }
                        state.worker.send(WorkerCommand::StartMeeting);
                    }
                    DesktopCommand::OpenMeetingSurface => {
                        spawn_open_meeting_surface();
                    }
                    DesktopCommand::StopMeeting => {
                        state.worker.send(WorkerCommand::StopMeeting);
                    }
                    DesktopCommand::NotifyMeetingDetected {
                        bundle_id,
                        app_name,
                        active,
                    } => {
                        if active
                            && let Some(screen) = active_screen_geometry(mtm)
                            && let Err(err) = state.pill.reanchor_to_screen(screen)
                        {
                            crate::logging::log_warn(
                                "speak::ui",
                                "pill.reanchor_failed",
                                format!("moving the pill to the active screen failed: {err}"),
                            );
                        }
                        state
                            .control_socket_helper
                            .send_event(ControlEvent::MeetingDetected {
                                timestamp_unix_ms: now_unix_ms(),
                                bundle_id,
                                app_name,
                                active,
                            });
                    }
                    DesktopCommand::SyncUi => {
                        need_sync = true;
                    }
                    DesktopCommand::RetryEventTap => {
                        let ax = accessibility_status();
                        if ax == AccessibilityStatus::Trusted {
                            let desired = state.coordinator.desired_trigger();
                            let promoting_from_fallback =
                                desired != TriggerKey::CommandO && state.carbon_hotkey.is_some();
                            let tap_trigger =
                                if desired == TriggerKey::CommandO && state.carbon_hotkey.is_some() {
                                    TriggerKey::Fn
                                } else {
                                    desired
                                };
                            match EventTapHandle::start_for_trigger(tap_trigger) {
                                Ok(handle) => {
                                    if promoting_from_fallback
                                        && let Some(mut carbon) = state.carbon_hotkey.take()
                                    {
                                        carbon.stop();
                                    }
                                    state.event_tap = Some(handle);
                                    let trigger_changed = state
                                        .coordinator
                                        .set_active_trigger(desired)
                                        .unwrap_or(false);
                                    let tap_changed = state
                                        .coordinator
                                        .set_tap_status(true, AccessibilityStatus::Trusted);
                                    if trigger_changed || tap_changed {
                                        need_sync = true;
                                    }
                                }
                                Err(_) => {
                                    if state
                                        .coordinator
                                        .set_tap_status(false, AccessibilityStatus::TapUnavailable)
                                    {
                                        need_sync = true;
                                    }
                                }
                            }
                        } else if state.coordinator.set_tap_status(false, ax) {
                            need_sync = true;
                        }
                        if !state.coordinator.is_tap_armed() && arm_cmd_o_fallback(state, mtm) {
                            need_sync = true;
                        }
                    }
                    DesktopCommand::CopyTextNow(text) => {
                        let mut pb = RealPasteboardBackend;
                        if let Err(err) = pb.write_transient_string(&text, USER_COPY_MARKERS) {
                            crate::logging::log_warn(
                                "speak::ui",
                                "clipboard.copy_feed_failed",
                                format!("copying the feed text failed: {err}"),
                            );
                        }
                    }
                    DesktopCommand::CopyLastTranscript => {
                        let record_id = state.coordinator.last_transcript_id().map(ToOwned::to_owned);
                        state
                            .worker
                            .send(WorkerCommand::CopyLastTranscript { record_id });
                    }
                    DesktopCommand::FlagLastDictation => {
                        let record_id = state.coordinator.last_transcript_id().map(ToOwned::to_owned);
                        state
                            .worker
                            .send(WorkerCommand::FlagLastDictation { record_id });
                    }
                    DesktopCommand::ApplyTheme { preset } => {
                        let resolved = resolve_theme_for_preset(
                            state.theme_watcher.as_ref().map(ThemeWatcher::paths),
                            &preset,
                        )
                        .or_else(|| UnifiedTheme::builtin_preset(&preset));
                        if let Some(updated_theme) = resolved {
                            state.pill.apply_theme(updated_theme.clone());
                            if let Some(wf) = state.waveform.as_mut() {
                                wf.set_theme(updated_theme.clone());
                            }
                            if let Some(watcher) = state.theme_watcher.as_mut() {
                                watcher.set_current(updated_theme);
                            }
                        }
                    }
                    DesktopCommand::ReloadConfig { file } => {
                        if file == "owo.toml" {
                            if let Some(watcher) = state.theme_watcher.as_mut()
                                && let Some(updated_theme) = watcher.poll_reload().cloned()
                            {
                                state.pill.apply_theme(updated_theme.clone());
                                if let Some(wf) = state.waveform.as_mut() {
                                    wf.set_theme(updated_theme);
                                }
                            }
                            reload_logging_if_owo_config_changed(state, true);
                        } else if file == "speak.toml" {
                            state.speak_config_mtime = None;
                            state.local_config_mtime = None;
                            if state.coordinator.is_session_active() {
                                state.pending_speak_config_reload = true;
                            } else {
                                state.pending_speak_config_reload = false;
                                if reload_trigger_if_config_changed(state, mtm) {
                                    need_sync = true;
                                }
                            }
                        }
                    }
                    DesktopCommand::DrainAndExit => {
                        state.pending_exit =
                            Some(PendingExit::merge(state.pending_exit, false, now_ns));
                    }
                    DesktopCommand::RestartAndExit => {
                        state.pending_exit =
                            Some(PendingExit::merge(state.pending_exit, true, now_ns));
                    }
                    DesktopCommand::SetOwodConnected(connected) => {
                        if state.owod_connected && !connected {
                            // Force an immediate standalone catch-up poll on disconnect.
                            state.last_theme_poll_ns = 0;
                        }
                        state.owod_connected = connected;
                    }
                }
            }

            if pipe_disconnected {
                state.owod_connected = false;
                state.last_theme_poll_ns = 0;
            }

            if state.pending_speak_config_reload && !state.coordinator.is_session_active() {
                state.pending_speak_config_reload = false;
                reload_logging_if_owo_config_changed(state, false);
                if reload_trigger_if_config_changed(state, mtm) {
                    need_sync = true;
                }
            }

            if should_poll_standalone_config(state.owod_connected, now_ns, state.last_theme_poll_ns)
            {
                state.last_theme_poll_ns = now_ns;
                if let Some(watcher) = state.theme_watcher.as_mut()
                    && let Some(updated_theme) = watcher.poll_reload().cloned()
                {
                    state.pill.apply_theme(updated_theme.clone());
                    if let Some(wf) = state.waveform.as_mut() {
                        wf.set_theme(updated_theme);
                    }
                }
                reload_logging_if_owo_config_changed(state, false);
                if reload_trigger_if_config_changed(state, mtm) {
                    need_sync = true;
                }
            }

            if let Some(pending) = state.pending_exit
                && pending.ready_to_terminate(state.coordinator.is_session_active(), now_ns)
            {
                teardown_live_loop(state);
                drop(guard);
                if pending.restart {
                    match resolve_current_app_bundle() {
                        Some(bundle_path) => {
                            if let Err(err) = spawn_app_relaunch(&bundle_path) {
                                crate::logging::log_error(
                                    "speak::ui",
                                    "app.relaunch_failed",
                                    format!("failed to relaunch OwO Speak.app: {err}"),
                                );
                            }
                        }
                        None => {
                            crate::logging::log_warn(
                                "speak::ui",
                                "app.relaunch_outside_bundle",
                                "cannot restart: current executable is not inside an OwO Speak.app bundle",
                            );
                        }
                    }
                }
                NSApplication::sharedApplication(mtm).terminate(None);
                return;
            }

            if need_sync {
                let hud_state = state.coordinator.hud_state();
                state.pill.apply_state(hud_state);
                if let Some(wf) = state.waveform.as_mut() {
                    wf.set_hud_state(hud_state);
                }
                state
                    .control_socket_helper
                    .sync_state(state.coordinator.control_live_state());
            }
        }
    }
);

impl LiveTickTarget {
    /// Wraps `state` in a tick target on the main thread.
    fn new(state: LiveLoopState, mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(LiveTimerIvars {
            state: RefCell::new(Some(state)),
        });
        // SAFETY: `NSObject::init` initializes the allocated subclass instance on the main thread.
        unsafe { msg_send![super(this), init] }
    }
}

/// Launches the live persistent `OwO Speak.app` Accessory runloop on macOS.
pub fn run_live_desktop_app(config: UiHostConfig) -> AppResult<()> {
    let mtm = MainThreadMarker::new().ok_or_else(|| AppError::Config {
        context: "owo-ui live runloop",
        message: "must execute on the macOS main thread".to_owned(),
    })?;

    configure_accessory_activation_policy(mtm);

    let paths = AppPaths::from_default_env()?;
    let speak_cfg = load_speak_config_or_default(&paths.config_path);
    let mut config = config;
    config.hud.resting_pill_enabled = speak_cfg.pill.enabled;

    let ArmedTrigger {
        carbon_hotkey,
        event_tap,
        tap_armed,
        ax_status,
    } = arm_trigger(config.hotkey.trigger, mtm);

    let flag_hotkey = if should_register_flag_hotkey(speak_cfg.runtime.feedback.enabled) {
        match CarbonHotKeyHandle::register_flag_feedback(mtm) {
            Ok(handle) => Some(handle),
            Err(err) => {
                crate::logging::log_warn(
                    "speak::ui",
                    "hotkey.flag_registration_failed",
                    format!("Carbon Cmd+Shift+B flag hotkey registration failed: {err}"),
                );
                None
            }
        }
    } else {
        None
    };
    let mut coordinator = LiveDesktopCoordinator::new(&config, tap_armed, ax_status)?;
    coordinator.apply_armed_trigger(
        config.hotkey.trigger,
        tap_armed,
        ax_status,
        carbon_hotkey.is_some(),
    )?;
    coordinator.set_control_socket_enabled(speak_cfg.meetings.control_socket_enabled);
    coordinator.set_feedback_enabled(speak_cfg.runtime.feedback.enabled);
    let _ = coordinator.set_meeting_detection_settings(speak_cfg.runtime.meeting_detection.clone());
    let mut control_socket_helper = ControlSocketHelper::new();
    if speak_cfg.meetings.control_socket_enabled {
        control_socket_helper.start();
        control_socket_helper.sync_state(coordinator.control_live_state());
    }
    let (hud_tx, hud_rx) = mpsc::channel::<HudAction>();
    let (menu_bar_tx, menu_bar_rx) = mpsc::channel::<MenuBarAction>();
    let status_bar = OwOStatusBarItem::new(
        Arc::new(move |action| {
            send_while_running(&menu_bar_tx, action);
        }),
        mtm,
    );

    let initial_screen = active_screen_geometry(mtm).unwrap_or(ScreenGeometry {
        visible_frame: Rect::new(0.0, 0.0, 1440.0, 900.0),
        scale_factor: 2.0,
    });
    let pill = OwOPillWindow::new(
        config.hud,
        initial_screen,
        Arc::new(move |action| {
            send_while_running(&hud_tx, action);
        }),
        mtm,
    )?;

    let shared_meter = Arc::new(SharedMeterBuffer::new());
    let mut waveform = MetalWaveformRenderer::attach_to_view(
        pill.waveform_host_view(),
        Arc::clone(&shared_meter),
        initial_screen.scale_factor,
        mtm,
    )
    .ok();

    let theme_watcher = ThemePaths::default_paths().map(ThemeWatcher::new);
    if let Some(watcher) = theme_watcher.as_ref() {
        let initial_theme = watcher.current().clone();
        pill.apply_theme(initial_theme.clone());
        if let Some(wf) = waveform.as_mut() {
            wf.set_theme(initial_theme);
        }
    }

    let initial_hud_state = coordinator.hud_state();
    pill.apply_state(initial_hud_state);
    if let Some(wf) = waveform.as_mut() {
        wf.set_hud_state(initial_hud_state);
    }

    let config_path = paths.config_path.clone();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let login_item_env = std::env::var("OWO_SPEAK_LOGIN_ITEM").ok();
    let is_login_item = is_login_item_launch(&args, login_item_env.as_deref());
    match should_open_settings_on_first_run(&paths.app_support_dir, is_login_item) {
        Ok(true) => spawn_open_settings_surface(),
        Ok(false) => {}
        Err(err) => crate::logging::log_warn(
            "speak::ui",
            "startup.first_run_check_failed",
            format!("first-run marker check failed: {err}"),
        ),
    }
    let speak_config_mtime = file_mtime(&config_path);
    let local_config_mtime =
        file_mtime(&config_path.with_file_name(crate::commands::LOCAL_RUNTIME_CONFIG_FILE));
    let worker = LivePipelineWorker::spawn(paths, shared_meter)?;
    let shutting_down = Arc::new(AtomicBool::new(false));
    let last_theme_poll_ns = monotonic_uptime_ns();
    let owo_config_mtime = owo_toml_path_for(theme_watcher.as_ref()).and_then(|p| file_mtime(&p));

    let tick_target = LiveTickTarget::new(
        LiveLoopState {
            coordinator,
            config_path,
            control_socket_helper,
            carbon_hotkey,
            flag_hotkey,
            event_tap,
            hud_rx,
            menu_bar_rx,
            status_bar,
            pending_exit: None,
            pill,
            waveform,
            theme_watcher,
            last_theme_poll_ns,
            owod_connected: false,
            pending_speak_config_reload: false,
            speak_config_mtime,
            local_config_mtime,
            owo_config_mtime,
            last_health_check_ns: last_theme_poll_ns,
            last_meeting_detect_poll_ns: last_theme_poll_ns,
            worker,
            shutting_down,
        },
        mtm,
    );

    let app = NSApplication::sharedApplication(mtm);
    // SAFETY: `tick_target` implements `applicationShouldHandleReopen:hasVisibleWindows:` on the
    // main thread and outlives `NSApplication::run()`.
    unsafe {
        let () = msg_send![&*app, setDelegate: &*tick_target];
    }

    // SAFETY: `tick_target` implements `onTick:` on the main thread and is retained for the
    // duration of `NSApplication::run()`.
    let timer = unsafe {
        NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(
            UI_TICK_INTERVAL_SECS,
            &tick_target,
            sel!(onTick:),
            None,
            true,
        )
    };
    let main_run_loop = NSRunLoop::mainRunLoop();
    // SAFETY: Adding the timer to `NSRunLoopCommonModes` on the main thread keeps hotkey/meter
    // polling alive across modal tracking loops.
    unsafe {
        main_run_loop.addTimer_forMode(&timer, NSRunLoopCommonModes);
    }

    app.run();
    timer.invalidate();
    // SAFETY: Detach the delegate before `tick_target` drops so `NSApp` holds no dangling pointer.
    unsafe {
        let () = msg_send![&*app, setDelegate: std::ptr::null::<AnyObject>()];
    }
    if let Ok(mut guard) = tick_target.ivars().state.try_borrow_mut()
        && let Some(state) = guard.as_mut()
    {
        teardown_live_loop(state);
    }
    Ok(())
}

/// Hotkey handles produced by arming a trigger (Carbon `Cmd+O` and/or `CGEventTap`).
struct ArmedTrigger {
    /// Carbon `Cmd+O` hotkey, when armed.
    carbon_hotkey: Option<CarbonHotKeyHandle>,
    /// `CGEventTap`, when armed.
    event_tap: Option<EventTapHandle>,
    /// Whether the tap is armed.
    tap_armed: bool,
    /// Accessibility state observed while arming.
    ax_status: AccessibilityStatus,
}

/// Arms `trigger`: Carbon for `Cmd+O`, `CGEventTap` otherwise, with a temporary Carbon `Cmd+O`
/// fallback when `Fn` cannot get a tap (Accessibility not granted).
fn arm_trigger(trigger: TriggerKey, mtm: MainThreadMarker) -> ArmedTrigger {
    let unarmed_status = || {
        let status = accessibility_status();
        if status == AccessibilityStatus::Trusted {
            AccessibilityStatus::TapUnavailable
        } else {
            status
        }
    };
    let register_cmd_o = |what: &str| match CarbonHotKeyHandle::register_cmd_o(mtm) {
        Ok(handle) => Some(handle),
        Err(err) => {
            crate::logging::log_warn(
                "speak::ui",
                "hotkey.registration_failed",
                format!("{what} registration failed: {err}"),
            );
            None
        }
    };
    if trigger == TriggerKey::CommandO {
        let carbon_hotkey = register_cmd_o("Carbon Cmd+O hotkey");
        // When Carbon handles Cmd+O directly, keep CGEventTap in non-Cmd+O mode so Escape
        // cancel works without duplicate Cmd+O events.
        let tap_trigger = if carbon_hotkey.is_some() {
            TriggerKey::Fn
        } else {
            TriggerKey::CommandO
        };
        return match EventTapHandle::start_for_trigger(tap_trigger) {
            Ok(handle) => ArmedTrigger {
                carbon_hotkey,
                event_tap: Some(handle),
                tap_armed: true,
                ax_status: AccessibilityStatus::Trusted,
            },
            Err(_) => ArmedTrigger {
                carbon_hotkey,
                event_tap: None,
                tap_armed: false,
                ax_status: unarmed_status(),
            },
        };
    }
    match EventTapHandle::start_for_trigger(trigger) {
        Ok(handle) => ArmedTrigger {
            carbon_hotkey: None,
            event_tap: Some(handle),
            tap_armed: true,
            ax_status: AccessibilityStatus::Trusted,
        },
        Err(_) => {
            let ax_status = unarmed_status();
            let carbon_hotkey = if trigger == TriggerKey::Fn {
                prompt_accessibility_once(ax_status);
                register_cmd_o("temporary Carbon Cmd+O fallback")
            } else {
                None
            };
            ArmedTrigger {
                carbon_hotkey,
                event_tap: None,
                tap_armed: false,
                ax_status,
            }
        }
    }
}

/// Registers the temporary Carbon `Cmd+O` fallback when a desired `Fn` tap could not be re-armed
/// and none is registered yet. Returns `true` when the hotkey switched to `Cmd+O`. A failed
/// registration is not logged since it repeats every retry; the "No hotkey armed" notice shows it.
fn arm_cmd_o_fallback(state: &mut LiveLoopState, mtm: MainThreadMarker) -> bool {
    if state.carbon_hotkey.is_some() || state.coordinator.desired_trigger() != TriggerKey::Fn {
        return false;
    }
    let Ok(handle) = CarbonHotKeyHandle::register_cmd_o(mtm) else {
        return false;
    };
    state.carbon_hotkey = Some(handle);
    let status = state.coordinator.daemon_status().permissions.accessibility;
    if let Err(err) = state
        .coordinator
        .apply_armed_trigger(TriggerKey::Fn, false, status, true)
    {
        crate::logging::log_warn(
            "speak::ui",
            "hotkey.fallback_failed",
            format!("switching to the Cmd+O fallback failed: {err}"),
        );
    }
    true
}

/// Returns `true` when standalone `owo.toml` + `speak.toml` 500 ms `mtime` polling should run.
///
/// Suspended while `owod.sock` is connected (push updates arrive via `theme.set` and
/// `config.speak.changed`); restored immediately when `owod` is absent or disconnected.
#[must_use]
const fn should_poll_standalone_config(
    owod_connected: bool,
    now_ns: u64,
    last_poll_ns: u64,
) -> bool {
    !owod_connected && now_ns.saturating_sub(last_poll_ns) >= THEME_POLL_INTERVAL_NS
}

/// Resolves `owo.toml` path from `theme_watcher` or the canonical default `~/.config/owo/owo.toml`.
fn owo_toml_path_for(theme_watcher: Option<&ThemeWatcher>) -> Option<PathBuf> {
    theme_watcher
        .map(|w| w.paths().owo_toml.clone())
        .or_else(crate::logging::default_owo_toml_path)
}

/// Reloads `[logging]` from `owo.toml` when `force` is set or the file's `mtime` changed.
fn reload_logging_if_owo_config_changed(state: &mut LiveLoopState, force: bool) {
    let Some(owo_toml) = owo_toml_path_for(state.theme_watcher.as_ref()) else {
        return;
    };
    let mtime = file_mtime(&owo_toml);
    if !force && mtime == state.owo_config_mtime {
        return;
    }
    state.owo_config_mtime = mtime;
    let _ = crate::logging::reload_speak_logging_from_path(&owo_toml);
}

/// Modification time of `path`, or `None` when unreadable.
fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Re-arms the hotkey when `speak.toml`'s effective dictation trigger changed on disk (`owo ui speak`,
/// `owo_speak_config_set`, `owo` CLI). Returns `true` when daemon state needs a sync.
fn reload_trigger_if_config_changed(state: &mut LiveLoopState, mtm: MainThreadMarker) -> bool {
    let mtime = file_mtime(&state.config_path);
    let local_mtime = file_mtime(
        &state
            .config_path
            .with_file_name(crate::commands::LOCAL_RUNTIME_CONFIG_FILE),
    );
    // Keep the old mtime while a session runs so the change applies once it ends.
    if (mtime == state.speak_config_mtime && local_mtime == state.local_config_mtime)
        || state.coordinator.is_session_active()
    {
        return false;
    }
    state.speak_config_mtime = mtime;
    state.local_config_mtime = local_mtime;
    let cfg = match load_speak_config(&state.config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            crate::logging::log_warn(
                "speak::ui",
                "config.speak_reload_failed",
                format!("keeping current trigger; speak.toml reload failed: {err}"),
            );
            return false;
        }
    };
    let mut changed = false;
    for cmd in state
        .coordinator
        .set_meeting_detection_settings(cfg.runtime.meeting_detection.clone())
    {
        match cmd {
            DesktopCommand::NotifyMeetingDetected {
                bundle_id,
                app_name,
                active,
            } => {
                state
                    .control_socket_helper
                    .send_event(ControlEvent::MeetingDetected {
                        timestamp_unix_ms: now_unix_ms(),
                        bundle_id,
                        app_name,
                        active,
                    });
            }
            DesktopCommand::SyncUi => {
                changed = true;
            }
            _ => {}
        }
    }
    let env_override = std::env::var("OWO_SPEAK_TRIGGER").ok();
    let desired = resolve_trigger_with_override(env_override.as_deref(), &cfg);
    if desired == state.coordinator.desired_trigger() {
        return changed;
    }
    if let Some(mut carbon) = state.carbon_hotkey.take() {
        carbon.stop();
    }
    if let Some(mut tap) = state.event_tap.take() {
        tap.stop();
    }
    let armed = arm_trigger(desired, mtm);
    let cmd_o_fallback = armed.carbon_hotkey.is_some();
    state.carbon_hotkey = armed.carbon_hotkey;
    state.event_tap = armed.event_tap;
    if let Err(err) = state.coordinator.apply_armed_trigger(
        desired,
        armed.tap_armed,
        armed.ax_status,
        cmd_o_fallback,
    ) {
        crate::logging::log_warn(
            "speak::ui",
            "hotkey.reloaded_trigger_apply_failed",
            format!("failed to apply reloaded trigger: {err}"),
        );
    }
    true
}

/// Shows the system Accessibility or PostEvent prompt once per process per permission kind.
fn prompt_accessibility_once(status: AccessibilityStatus) {
    /// Latches the Accessibility prompt so it never nags twice in one process.
    static ACCESSIBILITY_PROMPTED: AtomicBool = AtomicBool::new(false);
    /// Latches the PostEvent prompt independently so stale TCC still prompts after an earlier AX prompt.
    static POST_EVENT_PROMPTED: AtomicBool = AtomicBool::new(false);
    match status {
        AccessibilityStatus::NotTrusted => {
            if !ACCESSIBILITY_PROMPTED.swap(true, Ordering::Relaxed) {
                let _ = request_accessibility_trust_prompt();
            }
        }
        AccessibilityStatus::TapUnavailable => {
            if !POST_EVENT_PROMPTED.swap(true, Ordering::Relaxed) {
                let _ = request_post_event_access_prompt();
            }
        }
        AccessibilityStatus::Trusted => {}
    }
}

/// Current Unix time in milliseconds; `0` before the epoch, `u64::MAX` on overflow.
fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Monotonic uptime in ns, the clock `CGEvent` and `AudioTimeStamp::mHostTime` use.
fn monotonic_uptime_ns() -> u64 {
    unsafe extern "C" {
        /// Darwin libSystem: nanoseconds on `clock_id`; never fails for a valid clock id.
        fn clock_gettime_nsec_np(clock_id: libc::clockid_t) -> u64;
    }
    // SAFETY: `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` is a Darwin libSystem syscall returning
    // monotonic uptime nanoseconds matching `CGEvent` and `AudioTimeStamp::mHostTime`.
    unsafe { clock_gettime_nsec_np(libc::CLOCK_UPTIME_RAW) }
}
