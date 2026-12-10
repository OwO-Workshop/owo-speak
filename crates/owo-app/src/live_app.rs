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
    FeedbackTrace, InjectionOutcomeKind, LiveSessionMode, MAX_CONTROL_REQUEST_BYTES,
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
#[expect(
    clippy::let_underscore_must_use,
    reason = "the receiver only goes away while the app shuts down, so there is no one left to tell"
)]
fn send_while_running<T>(tx: &mpsc::Sender<T>, msg: T) {
    let _ = tx.send(msg);
}

/// Pure, clock-injected desktop coordinator testable headlessly without an AppKit window server.
pub struct LiveDesktopCoordinator {
    /// Maps hotkey events to dictation start, commit and cancel (and double-tap upgrades to Command Mode).
    hotkey_sm: HotkeyStateMachine,
    /// Trigger the user chose in `speak.toml`; while `Fn` lacks Accessibility the active trigger falls back to `Cmd+O`.
    desired_trigger: TriggerKey,
    /// Drives the HUD pill's visual state.
    hud_sm: HudStateMachine,
    /// Headless daemon status: dictation label, permissions, hotkey, notice.
    daemon_status: DaemonStatus,
    /// Backends the XPC last reported, shown in the status line.
    backends: RuntimeBackendStatus,
    /// `true` once the background worker has emitted `WorkerEvent::BackendsUpdated`.
    backends_initialized: bool,
    /// Classified profile label of the frontmost app at the last dictation start.
    active_profile: Option<String>,
    /// Git repository basename observed at the last dictation start (never a full path).
    active_repo: Option<String>,
    /// Transcript feed kept in RAM for copy-last and status reporting.
    feed: TranscriptFeedModel,
    /// Whether the `CGEventTap` is armed.
    tap_armed: bool,
    /// Whether the last arming left no hotkey at all (tap unarmed, no Carbon `Cmd+O`).
    hotkey_unarmed: bool,
    /// Monotonic ns of the last tap re-arm attempt, to rate-limit retries.
    last_tap_retry_ns: u64,
    /// Monotonic ns when the running meeting started; `None` when no meeting runs.
    meeting_started_ns: Option<u64>,
    /// Record id of the most recent committed transcript, for copy and export.
    last_transcript_id: Option<String>,
    /// Id of the dictation session in flight; `None` when idle.
    active_dictation_id: Option<u64>,
    /// Id handed to the next dictation session; increments on every start.
    next_dictation_id: u64,
    /// Monotonic ns at which the HUD returns to idle after a short tap, or `None` when no hide is pending.
    pending_short_tap_hide_deadline_ns: Option<u64>,
    /// Automatic CoreAudio process-based meeting detection settings (`Off` by default).
    meeting_detection_settings: MeetingDetectionSettings,
    /// Pure, clock-injected automatic meeting detector state machine.
    meeting_detector: MeetingDetector,
    /// Currently surfaced meeting detection prompt awaiting user accept/dismiss/timeout.
    pending_meeting_prompt: Option<DetectedMeetingApp>,
    /// Whether the currently active meeting was initiated via automatic meeting detection.
    auto_started_meeting: bool,
}

impl LiveDesktopCoordinator {
    /// Creates a coordinator initialized with `config` and observed Accessibility trust.
    pub fn new(
        config: &UiHostConfig,
        tap_armed: bool,
        initial_accessibility: AccessibilityStatus,
    ) -> AppResult<Self> {
        let hotkey_sm = HotkeyStateMachine::new(config.hotkey)?;
        let hud_sm = HudStateMachine::new(config.hud)?;
        let daemon_status = DaemonStatus {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::from_trigger(config.hotkey.trigger, false),
            fn_conflict: check_fn_conflict(config.hotkey.trigger),
            permissions: TccPermissionsState {
                accessibility: initial_accessibility,
                microphone: MicrophoneTccStatus::NotDetermined,
                audio_capture: AudioCaptureTccStatus::UnverifiedUntilCapture,
            },
            ..DaemonStatus::default()
        };
        let backends = RuntimeBackendStatus::default();
        let status_line = format_status_line(&daemon_status, &backends);
        Ok(Self {
            hotkey_sm,
            desired_trigger: config.hotkey.trigger,
            hud_sm,
            daemon_status,
            backends,
            backends_initialized: false,
            active_profile: None,
            active_repo: None,
            feed: TranscriptFeedModel::with_trigger(status_line, config.hotkey.trigger),
            tap_armed,
            hotkey_unarmed: false,
            last_tap_retry_ns: 0,
            meeting_started_ns: None,
            last_transcript_id: None,
            active_dictation_id: None,
            next_dictation_id: 1,
            pending_short_tap_hide_deadline_ns: None,
            meeting_detection_settings: MeetingDetectionSettings::default(),
            meeting_detector: MeetingDetector::new(MeetingDetectionSettings::default()),
            pending_meeting_prompt: None,
            auto_started_meeting: false,
        })
    }

    /// Active runtime backend status (`asr_flavor`, `cleanup_backend`, optional LoRA & fallback reasons).
    #[must_use]
    pub const fn runtime_backends(&self) -> &RuntimeBackendStatus {
        &self.backends
    }

    /// Snapshot of live desktop runtime metadata piped as JSONL into `owo-speak control-socket serve`.
    #[must_use]
    pub fn control_live_state(&self) -> ControlLiveState {
        let live_state = if self.daemon_status.meeting.active {
            "meeting"
        } else {
            match self.daemon_status.dictation {
                DictationDisplayState::Idle => match self.hud_sm.state() {
                    HudState::Committed => "committed",
                    HudState::Sleeping => "sleeping",
                    _ => "idle",
                },
                DictationDisplayState::Listening => "listening",
                DictationDisplayState::Transcribing => "transcribing",
                DictationDisplayState::CommandMode => "command_mode",
            }
        };
        let permission_alert = self.daemon_status.permissions.microphone
            == MicrophoneTccStatus::Denied
            || self.daemon_status.permissions.accessibility != AccessibilityStatus::Trusted;
        let runtime_error = self.hud_sm.state() == HudState::Error;
        ControlLiveState {
            live_state: Some(live_state.to_owned()),
            active_profile: self.active_profile.clone(),
            asr_flavor: Some(self.backends.asr_flavor.label().to_owned()),
            cleanup_backend: Some(self.backends.cleanup_backend.clone()),
            active_repo: self.active_repo.clone(),
            model_loaded: Some(self.backends_initialized),
            permission_alert: Some(permission_alert),
            runtime_error: Some(runtime_error),
        }
    }

    /// Current live transcript feed model (copy-last, status and delivery lines).
    #[must_use]
    pub const fn feed_model(&self) -> &TranscriptFeedModel {
        &self.feed
    }

    /// Active physical trigger key (`Fn`, `RightOption`, or `Cmd+O`).
    #[must_use]
    pub fn trigger_key(&self) -> TriggerKey {
        self.hotkey_sm.config().trigger
    }

    /// User-configured desired trigger key (differs from [`Self::trigger_key`] only while a
    /// temporary Carbon `Cmd+O` fallback is active awaiting Accessibility TCC for `Fn`).
    #[must_use]
    pub const fn desired_trigger(&self) -> TriggerKey {
        self.desired_trigger
    }

    /// Switches the active [`HotkeyStateMachine`], daemon status summary, and feed copy to `trigger`
    /// (used for temporary Carbon `Cmd+O` fallback and promotion back to `Fn`).
    pub fn set_active_trigger(&mut self, trigger: TriggerKey) -> AppResult<bool> {
        if self.hotkey_sm.config().trigger == trigger {
            return Ok(false);
        }
        let mut next_cfg = self.hotkey_sm.config();
        next_cfg.trigger = trigger;
        self.hotkey_sm = HotkeyStateMachine::new(next_cfg)?;
        self.daemon_status.hotkey = HotkeySummary::from_trigger(trigger, false);
        self.daemon_status.fn_conflict = check_fn_conflict(trigger);
        self.feed.set_trigger(trigger);
        if self.active_dictation_id.is_none() {
            self.feed.set_delivery(ready_delivery_line(trigger));
        }
        self.refresh_trigger_notice();
        self.refresh_feed_status();
        Ok(true)
    }

    /// Records a fresh hotkey arming result for `desired` (startup or `speak.toml` reload):
    /// `Fn` without an armed tap but with the Carbon fallback runs on `Cmd+O` and says so in the menu.
    pub fn apply_armed_trigger(
        &mut self,
        desired: TriggerKey,
        tap_armed: bool,
        ax_status: AccessibilityStatus,
        cmd_o_fallback: bool,
    ) -> AppResult<()> {
        self.desired_trigger = desired;
        self.hotkey_unarmed = !tap_armed && !cmd_o_fallback;
        let active = if desired == TriggerKey::Fn && !tap_armed && cmd_o_fallback {
            TriggerKey::CommandO
        } else {
            desired
        };
        self.set_active_trigger(active)?;
        self.set_tap_status(tap_armed, ax_status);
        self.refresh_trigger_notice();
        Ok(())
    }

    /// Sets the runtime notice to [`Self::trigger_notice`], clearing it when that is `None`.
    fn refresh_trigger_notice(&mut self) {
        self.daemon_status.notice = self.trigger_notice();
    }

    /// The "No hotkey armed" notice, or the fallback notice when the active trigger differs from
    /// the desired one; `None` otherwise. The cause reads "event tap is down" when the stored
    /// Accessibility status is `TapUnavailable` (granted, but the tap died), else
    /// "needs Accessibility".
    fn trigger_notice(&self) -> Option<String> {
        let (cause, until) = if self.daemon_status.permissions.accessibility
            == AccessibilityStatus::TapUnavailable
        {
            (
                "event tap is down (re-toggle Accessibility if it persists)",
                "it re-arms",
            )
        } else {
            ("needs Accessibility", "granted")
        };
        if self.hotkey_unarmed {
            let fallback = if matches!(self.desired_trigger, TriggerKey::Fn | TriggerKey::CommandO)
            {
                " and Cmd+O registration failed"
            } else {
                ""
            };
            return Some(format!(
                "No hotkey armed: {} {cause}{fallback}",
                trigger_display_label(self.desired_trigger)
            ));
        }
        let active = self.hotkey_sm.config().trigger;
        (active != self.desired_trigger).then(|| {
            format!(
                "{} {cause} — using {} until {until}",
                trigger_display_label(self.desired_trigger),
                trigger_display_label(active)
            )
        })
    }

    /// Applies periodic `EventTapHandle::is_healthy()` and live `check_fn_conflict()` probe
    /// results, scheduling immediate tap recreation when a post-sleep dead tap or TCC revocation
    /// is detected and refreshing the `Fn` conflict banner without requiring a restart.
    /// A dead tap with no Carbon `Cmd+O` (`cmd_o_armed == false`) shows "No hotkey armed".
    /// While a session runs, the re-arm is left to [`Self::on_tick`] once it ends.
    pub fn on_tap_health_check(
        &mut self,
        tap_healthy: bool,
        ax_status: AccessibilityStatus,
        fn_conflict: FnConflictStatus,
        cmd_o_armed: bool,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        let mut changed = false;

        if self.daemon_status.fn_conflict != fn_conflict {
            self.daemon_status.fn_conflict = fn_conflict;
            changed = true;
        }

        if self.tap_armed && !tap_healthy {
            self.tap_armed = false;
            self.hotkey_unarmed = !cmd_o_armed;
            let reported = if ax_status == AccessibilityStatus::Trusted {
                AccessibilityStatus::TapUnavailable
            } else {
                ax_status
            };
            self.daemon_status.permissions.accessibility = reported;
            self.refresh_trigger_notice();
            self.refresh_feed_status();
            changed = true;
            if !self.is_session_active() {
                out.push(DesktopCommand::RetryEventTap);
            }
        }

        if changed {
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Current HUD state (`Hidden`, `Resting`, `Starting`, `Listening`, `Processing`, `MeetingDetected`, `MeetingRecording`, `Committed`, `Error`).
    #[must_use]
    pub const fn hud_state(&self) -> HudState {
        self.hud_sm.state()
    }

    /// Current headless daemon status snapshot.
    #[must_use]
    pub const fn daemon_status(&self) -> &DaemonStatus {
        &self.daemon_status
    }

    /// Whether a dictation or meeting runs. Hotkey swaps (`speak.toml` reload, tap re-arm) wait
    /// until it ends, since a swap mid-session drops its key-up / stop trigger.
    #[must_use]
    const fn is_session_active(&self) -> bool {
        self.daemon_status.dictation.is_active() || self.daemon_status.meeting.active
    }

    /// Whether the `CGEventTap` is currently armed.
    #[must_use]
    pub const fn is_tap_armed(&self) -> bool {
        self.tap_armed
    }

    /// Most recently persisted transcript record ID, if any.
    #[must_use]
    pub fn last_transcript_id(&self) -> Option<&str> {
        self.last_transcript_id.as_deref()
    }

    /// Active dictation session identifier, or `None` when no dictation is in flight.
    #[must_use]
    pub const fn active_dictation_id(&self) -> Option<u64> {
        self.active_dictation_id
    }

    /// Synchronizes the local `control.sock` flag (loaded from `speak.toml` at startup).
    pub fn set_control_socket_enabled(&mut self, enabled: bool) {
        self.daemon_status.control_socket_enabled = enabled;
    }

    /// Synchronizes the opt-in feedback vault flag (loaded from `speak.toml` at startup).
    pub fn set_feedback_enabled(&mut self, enabled: bool) {
        self.daemon_status.feedback_enabled = enabled;
    }

    /// Returns `true` when automatic meeting detection is enabled (`mode != Off`).
    #[must_use]
    pub const fn meeting_detection_enabled(&self) -> bool {
        !matches!(
            self.meeting_detection_settings.mode,
            MeetingAutoDetectMode::Off
        )
    }

    /// Updates automatic meeting detection settings, resetting the detector and clearing any
    /// active meeting prompt when settings change.
    pub fn set_meeting_detection_settings(
        &mut self,
        settings: MeetingDetectionSettings,
    ) -> Vec<DesktopCommand> {
        if self.meeting_detection_settings == settings {
            return Vec::new();
        }
        self.meeting_detection_settings = settings.clone();
        self.meeting_detector = MeetingDetector::new(settings);
        let mut out = Vec::new();
        self.clear_meeting_prompt(&mut out);
        out
    }

    /// Feeds one CoreAudio process snapshot into [`MeetingDetector`], deferring prompts and
    /// auto-starts whenever dictation, command mode, or a manually-started meeting is active.
    pub fn on_audio_processes(
        &mut self,
        processes: &[AudioProcessInfo],
        now: Instant,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        if !self.meeting_detection_enabled() {
            return Vec::new();
        }
        if self.daemon_status.dictation.is_active()
            || self.active_dictation_id.is_some()
            || (self.daemon_status.meeting.active && !self.auto_started_meeting)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        let Some(event) = self.meeting_detector.poll(processes, now) else {
            return out;
        };
        match event {
            DetectorEvent::PromptMeeting(app) => {
                if !self.daemon_status.meeting.active {
                    self.pending_short_tap_hide_deadline_ns = None;
                    self.pending_meeting_prompt = Some(app.clone());
                    let _ = self.hud_sm.handle_event(HudEvent::ShowMeetingDetected {
                        timestamp_ns: now_ns,
                    });
                    out.push(DesktopCommand::NotifyMeetingDetected {
                        bundle_id: app.bundle_id,
                        app_name: app.display_name,
                        active: true,
                    });
                    out.push(DesktopCommand::SyncUi);
                }
            }
            DetectorEvent::PromptExpired(_app) => {
                self.clear_meeting_prompt(&mut out);
            }
            DetectorEvent::AutoStartMeeting(_app) => {
                if !self.daemon_status.meeting.active {
                    self.auto_started_meeting = true;
                    out.extend(self.start_meeting(now_ns));
                }
            }
            DetectorEvent::AutoStopMeeting(_app) => {
                if self.daemon_status.meeting.active && self.auto_started_meeting {
                    self.auto_started_meeting = false;
                    out.extend(self.stop_meeting_inner());
                }
            }
        }
        out
    }

    /// Dismisses and snoozes an active automatic meeting detection prompt (pill `×` or
    /// `meeting.dismiss_prompt` Service RPC).
    pub fn dismiss_meeting_prompt(&mut self, now: Instant) -> Vec<DesktopCommand> {
        self.meeting_detector.dismiss_prompt(now);
        let mut out = Vec::new();
        self.clear_meeting_prompt(&mut out);
        out
    }

    /// Clears any active meeting prompt, collapses `HudState::MeetingDetected` to idle, and
    /// emits `NotifyMeetingDetected { active: false }` plus a single `SyncUi` when state changed.
    fn clear_meeting_prompt(&mut self, out: &mut Vec<DesktopCommand>) {
        let mut changed = false;
        if let Some(app) = self.pending_meeting_prompt.take() {
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
            changed = true;
        }
        if self.hud_sm.state() == HudState::MeetingDetected {
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            changed = true;
        }
        if changed {
            out.push(DesktopCommand::SyncUi);
        }
    }

    /// Handles the optional global Carbon `Cmd+Shift+B` hotkey press when `feedback.enabled == true`.
    pub fn on_flag_hotkey(&mut self) -> Vec<DesktopCommand> {
        if !self.daemon_status.feedback_enabled {
            return Vec::new();
        }
        self.feed
            .set_delivery("Flagged last dictation in encrypted local feedback vault.".to_owned());
        vec![DesktopCommand::FlagLastDictation, DesktopCommand::SyncUi]
    }

    /// Updates `CGEventTap` armed status after an initial start or retry attempt, refreshing the
    /// trigger notice and feed status line. Returns `true` when the armed flag or status changed.
    pub fn set_tap_status(&mut self, armed: bool, status: AccessibilityStatus) -> bool {
        let changed =
            self.tap_armed != armed || self.daemon_status.permissions.accessibility != status;
        self.tap_armed = armed;
        self.daemon_status.permissions.accessibility = status;
        let newly_armed = armed && self.hotkey_unarmed;
        if newly_armed {
            self.hotkey_unarmed = false;
        }
        if changed || newly_armed {
            self.refresh_trigger_notice();
        }
        if changed {
            self.refresh_feed_status();
        }
        changed
    }

    /// Feeds one raw `CGEventTap` event through [`HotkeyStateMachine`] and maps actions to commands.
    ///
    /// `Esc` also cancels an active dictation session (e.g. during in-flight transcription or
    /// cleanup) after [`HotkeyStateMachine`] has already returned to `Idle`.
    pub fn on_tap_event(&mut self, event: RawTapEvent) -> Vec<DesktopCommand> {
        let escape_timestamp_ns = match event {
            RawTapEvent::KeyDown {
                timestamp_ns,
                keycode: KVK_ESCAPE,
                ..
            } => Some(timestamp_ns),
            _ => None,
        };
        let immediate_cancel =
            escape_timestamp_ns.is_some() || matches!(event, RawTapEvent::OtherKeyPressed { .. });
        let actions = self.hotkey_sm.handle_event(event);
        let mut out = Vec::new();
        for action in actions {
            match action {
                HotkeyAction::CaptureStart { timestamp_ns } => {
                    self.start_dictation_transition(false, timestamp_ns, &mut out);
                }
                HotkeyAction::StartCommandMode { timestamp_ns } => {
                    self.start_dictation_transition(true, timestamp_ns, &mut out);
                }
                HotkeyAction::CommitDictation { timestamp_ns }
                | HotkeyAction::CommitCommandMode { timestamp_ns } => {
                    self.commit_dictation_transition(timestamp_ns, &mut out);
                }
                HotkeyAction::CancelDictation { timestamp_ns } => {
                    self.cancel_dictation_transition(timestamp_ns, !immediate_cancel, &mut out);
                }
                HotkeyAction::EnterHandsFree { .. } | HotkeyAction::TapReenabled { .. } => {}
            }
        }
        if let Some(timestamp_ns) = escape_timestamp_ns
            && self.active_dictation_id.is_some()
        {
            self.cancel_dictation_transition(timestamp_ns, false, &mut out);
        }
        out
    }

    /// Handles a click on the floating OwO Pill (resting capsule or active `×`/`✓` buttons).
    pub fn on_hud_action(&mut self, action: HudAction, now_ns: u64) -> Vec<DesktopCommand> {
        self.on_hud_action_at(action, now_ns, Instant::now())
    }

    /// Clock-injected variant of [`Self::on_hud_action`] for deterministic meeting prompt tests.
    pub fn on_hud_action_at(
        &mut self,
        action: HudAction,
        now_ns: u64,
        now: Instant,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if action == HudAction::StartDictation
            && (self.is_session_active()
                || self.active_dictation_id.is_some()
                || self.hud_sm.state() != HudState::Resting)
        {
            return out;
        }
        if self.hud_sm.state() == HudState::MeetingDetected {
            match action {
                HudAction::Commit => {
                    out.extend(self.start_meeting(now_ns));
                }
                HudAction::Cancel => {
                    out.extend(self.dismiss_meeting_prompt(now));
                }
                HudAction::StartDictation => {}
            }
            return out;
        }
        let _ = self.hud_sm.handle_event(HudEvent::ButtonClicked {
            action,
            timestamp_ns: now_ns,
        });
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        match action {
            HudAction::StartDictation => {
                self.hotkey_sm.enter_hands_free();
                self.start_dictation_transition(false, now_ns, &mut out);
            }
            HudAction::Cancel => self.cancel_dictation_transition(now_ns, false, &mut out),
            HudAction::Commit => self.commit_dictation_transition(now_ns, &mut out),
        }
        out
    }

    /// Dispatches a native top menu bar action (`Quit` or `Restart`), flushing any active
    /// dictation or meeting session before emitting the terminal exit command.
    pub fn on_menu_bar_action(
        &mut self,
        action: MenuBarAction,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status().dictation.is_active() {
            out.extend(self.stop_dictation(now_ns));
        }
        if self.daemon_status().meeting.active {
            out.extend(self.stop_meeting());
        }
        match action {
            MenuBarAction::Quit => out.push(DesktopCommand::DrainAndExit),
            MenuBarAction::Restart => out.push(DesktopCommand::RestartAndExit),
        }
        out
    }

    /// Starts a hands-free dictation session (called by Service RPC `dictation.start`).
    pub fn start_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        self.start_dictation_with_mode(false, now_ns)
    }

    /// Starts a hands-free dictation or Command Mode session (called by Service RPC `dictation.start`).
    pub fn start_dictation_with_mode(
        &mut self,
        command_mode: bool,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        self.start_dictation_transition(command_mode, now_ns, &mut out);
        out
    }

    /// Cancels the active dictation session without pasting (called by Service RPC `dictation.cancel`).
    pub fn cancel_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        self.cancel_dictation_transition(now_ns, false, &mut out);
        out
    }

    /// Commits the active dictation session (called by Service RPC `dictation.stop`).
    pub fn stop_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        self.commit_dictation_transition(now_ns, &mut out);
        out
    }

    /// Starts dual-channel Meeting Mode recording (called by Service RPC `meeting.start`).
    pub fn start_meeting(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        self.pending_short_tap_hide_deadline_ns = None;
        if let Some(app) = self.pending_meeting_prompt.take() {
            let _ = self.meeting_detector.accept_prompt();
            self.auto_started_meeting = true;
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
        }
        if !self.daemon_status.meeting.active {
            self.daemon_status.meeting.active = true;
            self.daemon_status.meeting.elapsed_secs = 0;
            self.meeting_started_ns = Some(now_ns);
            let _ = self.hud_sm.handle_event(HudEvent::StartMeeting {
                timestamp_ns: now_ns,
            });
            out.push(DesktopCommand::StartMeeting);
            out.push(DesktopCommand::OpenMeetingSurface);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Stops dual-channel Meeting Mode recording (called by Service RPC `meeting.stop`) and
    /// snoozes any active detected call so it does not immediately re-trigger.
    pub fn stop_meeting(&mut self) -> Vec<DesktopCommand> {
        self.stop_meeting_at(Instant::now())
    }

    /// Clock-injected variant of [`Self::stop_meeting`] for deterministic snooze tests.
    pub fn stop_meeting_at(&mut self, now: Instant) -> Vec<DesktopCommand> {
        self.meeting_detector.notify_manual_stop(now);
        self.auto_started_meeting = false;
        self.stop_meeting_inner()
    }

    /// Stops the active meeting session without modifying detector snooze state.
    fn stop_meeting_inner(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status.meeting.active {
            self.daemon_status.meeting.active = false;
            self.meeting_started_ns = None;
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            out.push(DesktopCommand::StopMeeting);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Copies the latest transcript to the clipboard (called by Service RPC `transcript.copy_last`).
    pub fn copy_last_transcript(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Some(text) = self.feed.latest_text() {
            let owned = text.to_owned();
            self.feed
                .set_delivery("Copied latest transcript to clipboard.".to_owned());
            out.push(DesktopCommand::CopyTextNow(owned));
            out.push(DesktopCommand::SyncUi);
        } else {
            out.push(DesktopCommand::CopyLastTranscript);
        }
        out
    }

    /// Flags the most recent dictation trace in the opt-in feedback vault
    /// (called by Service RPC `transcript.flag_last`).
    pub fn flag_last_dictation(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status.feedback_enabled {
            self.feed.set_delivery(
                "Flagged last dictation in encrypted local feedback vault.".to_owned(),
            );
            out.push(DesktopCommand::FlagLastDictation);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Handles an asynchronous [`WorkerEvent`] reported by the background pipeline worker.
    pub fn on_worker_event(&mut self, event: WorkerEvent, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        match event {
            WorkerEvent::BackendsUpdated { status } => {
                self.backends = status;
                self.backends_initialized = true;
                self.refresh_feed_status();
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::InitialTranscriptsLoaded { entries } => {
                if let Some(first) = entries.first() {
                    self.last_transcript_id = Some(first.id.clone());
                    self.daemon_status.has_last_transcript = true;
                    self.feed.set_delivery(format!(
                        "Loaded {} saved transcript(s) from encrypted local store.",
                        entries.len()
                    ));
                }
                self.feed.set_initial_entries(entries);
                self.refresh_feed_status();
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MicrophoneActive { session_id } => {
                if self.active_dictation_id == Some(session_id) {
                    self.daemon_status.permissions.microphone = MicrophoneTccStatus::Granted;
                    let is_command_mode =
                        self.daemon_status.dictation == DictationDisplayState::CommandMode;
                    if self.hud_sm.state() == HudState::Starting {
                        let hud_event = if is_command_mode {
                            HudEvent::StartCommandListening {
                                timestamp_ns: now_ns,
                            }
                        } else {
                            HudEvent::StartListening {
                                timestamp_ns: now_ns,
                            }
                        };
                        let _ = self.hud_sm.handle_event(hud_event);
                    }
                    if self.daemon_status.dictation != DictationDisplayState::Transcribing {
                        let delivery = if is_command_mode {
                            "Command Mode active — speak rewrite instruction…".to_owned()
                        } else {
                            "Listening to microphone… pauses format live, release hotkey to paste."
                                .to_owned()
                        };
                        self.feed.set_delivery(delivery);
                    }
                    self.refresh_feed_status();
                    out.push(DesktopCommand::SyncUi);
                }
            }
            WorkerEvent::DictationPartial {
                session_id,
                live_text,
            } => {
                if self.active_dictation_id == Some(session_id)
                    && self.daemon_status.dictation != DictationDisplayState::CommandMode
                    && !live_text.trim().is_empty()
                {
                    self.feed.push_entry(TranscriptEntry {
                        id: format!("live-{session_id}"),
                        label: "Live (formatting…)".to_owned(),
                        text: live_text,
                        delivery: "Formatting clauses on pauses…".to_owned(),
                    });
                    self.feed
                        .set_delivery("Listening — clauses formatted live on pauses…".to_owned());
                    out.push(DesktopCommand::SyncUi);
                }
            }
            WorkerEvent::DictationCommitted {
                session_id,
                record_id,
                clean_text,
                delivery,
            } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                let entry_id = record_id
                    .clone()
                    .unwrap_or_else(|| format!("dict-{now_ns}"));
                if let Some(id) = record_id {
                    self.last_transcript_id = Some(id);
                    self.daemon_status.has_last_transcript = true;
                }
                self.feed.push_entry(TranscriptEntry {
                    id: entry_id,
                    label: "Dictation".to_owned(),
                    text: clean_text,
                    delivery: delivery.clone(),
                });
                self.feed.set_delivery(format!("Last: {delivery}"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::CommitSuccess {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationEmpty { session_id } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(
                    "Last: No speech recognized (check mic input / hold slightly longer)"
                        .to_owned(),
                );
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationAborted { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(format!("Last: Aborted ({reason})"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationFailed { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                if reason.to_ascii_lowercase().contains("microphone") {
                    self.daemon_status.permissions.microphone = MicrophoneTccStatus::Denied;
                }
                self.show_last_error(&reason);
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStarted { record_id } => {
                self.refresh_trigger_notice();
                self.last_transcript_id = Some(record_id);
                self.daemon_status.has_last_transcript = true;
                self.daemon_status.permissions.audio_capture =
                    AudioCaptureTccStatus::ActiveAudioDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingSegmentCommitted { .. } => {}
            WorkerEvent::MeetingAudioCaptureDenied => {
                self.daemon_status.permissions.audio_capture =
                    AudioCaptureTccStatus::SilentZeroDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStopped {
                record_id,
                dropped_samples,
            } => {
                self.daemon_status.meeting.active = false;
                self.meeting_started_ns = None;
                self.auto_started_meeting = false;
                self.last_transcript_id = Some(record_id);
                self.daemon_status.has_last_transcript = true;
                if dropped_samples > 0 {
                    self.show_last_error(&format!(
                        "meeting audio dropped {dropped_samples} samples; the transcript may have gaps"
                    ));
                }
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MicAudioDropped { dropped_samples } => {
                self.show_last_error(&format!(
                    "dictation audio dropped {dropped_samples} samples; the transcript may have gaps"
                ));
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingFailed { reason } => {
                self.daemon_status.meeting.active = false;
                self.meeting_started_ns = None;
                self.auto_started_meeting = false;
                self.meeting_detector.notify_manual_stop(Instant::now());
                self.show_last_error(&reason);
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::TranscriptActionFailed { reason } => {
                self.show_last_error(&reason);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::FeedbackFlagged { trace_id } => {
                if let Some(id) = trace_id {
                    self.feed
                        .set_delivery(format!("Flagged dictation `{id}` in feedback vault."));
                } else {
                    self.feed
                        .set_delivery("No recorded feedback trace available to flag.".to_owned());
                }
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::ContextObserved {
                active_profile,
                active_repo,
            } => {
                self.active_profile = active_profile;
                self.active_repo = active_repo;
                out.push(DesktopCommand::SyncUi);
            }
        }
        out
    }

    /// Periodic monotonic tick advancing hotkey hold promotion, HUD timers, Meeting clock, and tap retries.
    /// A tap retry is asked for every [`ACCESSIBILITY_RETRY_INTERVAL_NS`] while the tap is down
    /// and no session runs.
    pub fn on_tick(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = self.on_tap_event(RawTapEvent::Tick {
            timestamp_ns: now_ns,
        });
        let mut need_sync = false;

        let hud_before = self.hud_sm.state();
        if let Some(deadline_ns) = self.pending_short_tap_hide_deadline_ns
            && now_ns >= deadline_ns
        {
            self.pending_short_tap_hide_deadline_ns = None;
            if self.active_dictation_id.is_none()
                && !self.daemon_status.meeting.active
                && self.pending_meeting_prompt.is_none()
            {
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            }
        }
        let _ = self.hud_sm.tick(now_ns);
        if self.hud_sm.state() != hud_before {
            need_sync = true;
        }

        if let Some(started_ns) = self.meeting_started_ns
            && self.daemon_status.meeting.active
        {
            let elapsed_secs = now_ns.saturating_sub(started_ns) / 1_000_000_000;
            if elapsed_secs != self.daemon_status.meeting.elapsed_secs {
                self.daemon_status.meeting.elapsed_secs = elapsed_secs;
                need_sync = true;
            }
        }

        if !self.tap_armed
            && !self.is_session_active()
            && now_ns.saturating_sub(self.last_tap_retry_ns) >= ACCESSIBILITY_RETRY_INTERVAL_NS
        {
            self.last_tap_retry_ns = now_ns;
            out.push(DesktopCommand::RetryEventTap);
        }

        if need_sync {
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Resets `hotkey_sm` to `Idle` if a dictation ends while `HandsFreeActive`.
    fn clear_hands_free_hotkey_state(&mut self) {
        if self.hotkey_sm.state() == HotkeyState::HandsFreeActive
            && let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config())
        {
            self.hotkey_sm = fresh;
        }
    }

    /// Shows `reason` in the feed's delivery line and runtime notice until the next
    /// dictation or meeting starts. An Accessibility fallback notice stays first, since it is
    /// the one the user can act on.
    fn show_last_error(&mut self, reason: &str) {
        let error = format!("Last error: {reason}");
        self.feed.set_delivery(error.clone());
        self.daemon_status.notice = Some(match self.trigger_notice() {
            Some(fallback) => format!("{fallback} · {error}"),
            None => error,
        });
        self.refresh_feed_status();
    }

    /// Pushes the status line and whether dictation is active into the transcript feed.
    fn refresh_feed_status(&mut self) {
        self.feed.set_status(
            format_status_line(&self.daemon_status, &self.backends),
            self.daemon_status.dictation.is_active(),
        );
    }

    /// Opens a dictation session.
    ///
    /// If one is already active and not yet transcribing, `command_mode` upgrades it to Command
    /// Mode and nothing else changes. Otherwise allocates a session id, moves HUD into `Starting`
    /// warmup (`HudEvent::StartWarmup`) until `WorkerEvent::MicrophoneActive` arrives, and emits
    /// `StartDictation` plus `SyncUi`.
    fn start_dictation_transition(
        &mut self,
        command_mode: bool,
        now_ns: u64,
        out: &mut Vec<DesktopCommand>,
    ) {
        self.pending_short_tap_hide_deadline_ns = None;
        if self.meeting_detector.state() == DetectorState::DebouncingStart {
            let _ = self.meeting_detector.poll(&[], Instant::now());
        }
        if let Some(app) = self.pending_meeting_prompt.take() {
            self.meeting_detector.dismiss_prompt(Instant::now());
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
        }
        if let Some(session_id) = self.active_dictation_id {
            if command_mode && self.daemon_status.dictation != DictationDisplayState::Transcribing {
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::CommandMode;
                self.feed
                    .set_delivery("Command Mode active — speak rewrite instruction…".to_owned());
                self.refresh_feed_status();
                if self.hud_sm.state() != HudState::Starting || self.hud_sm.has_pending_ready() {
                    let _ = self.hud_sm.handle_event(HudEvent::StartCommandListening {
                        timestamp_ns: now_ns,
                    });
                }
                out.push(DesktopCommand::UpgradeToCommandMode { session_id });
                out.push(DesktopCommand::SyncUi);
            }
            return;
        }
        let session_id = self.next_dictation_id;
        self.next_dictation_id = self.next_dictation_id.saturating_add(1);
        self.active_dictation_id = Some(session_id);
        self.daemon_status.dictation = if command_mode {
            DictationDisplayState::CommandMode
        } else {
            DictationDisplayState::Listening
        };
        self.refresh_trigger_notice();
        self.feed.set_delivery("Opening microphone…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartWarmup {
            timestamp_ns: now_ns,
        });
        out.push(DesktopCommand::StartDictation {
            session_id,
            command_mode,
        });
        out.push(DesktopCommand::SyncUi);
    }

    /// Moves the active session to transcribing and emits `CommitDictation`; no-op when idle.
    fn commit_dictation_transition(&mut self, now_ns: u64, out: &mut Vec<DesktopCommand>) {
        let Some(session_id) = self.active_dictation_id else {
            return;
        };
        if self.daemon_status.dictation == DictationDisplayState::Transcribing {
            return;
        }
        self.daemon_status.dictation = DictationDisplayState::Transcribing;
        self.feed
            .set_delivery("Transcribing locally on Apple Silicon…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartProcessing {
            timestamp_ns: now_ns,
        });
        out.push(DesktopCommand::CommitDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }

    /// Ends the active session and emits `CancelDictation`, dropping its live feed entry.
    ///
    /// With no active session it only returns the HUD to idle, unless `defer_hud_hide_for_double_tap`
    /// holds it up for the double-tap window.
    fn cancel_dictation_transition(
        &mut self,
        now_ns: u64,
        defer_hud_hide_for_double_tap: bool,
        out: &mut Vec<DesktopCommand>,
    ) {
        let Some(session_id) = self.active_dictation_id.take() else {
            if !defer_hud_hide_for_double_tap {
                self.pending_short_tap_hide_deadline_ns = None;
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            }
            return;
        };
        self.feed.remove_entry(&format!("live-{session_id}"));
        self.daemon_status.dictation = DictationDisplayState::Idle;
        self.refresh_feed_status();
        if defer_hud_hide_for_double_tap {
            // Keep the pill smoothly visible across the double-tap window so Tap 1 -> Tap 2
            // never strobes the HUD off and back on; `on_tick` returns to idle if no Tap 2 arrives.
            self.hud_sm.clear_pending_ready();
            self.pending_short_tap_hide_deadline_ns =
                Some(now_ns.saturating_add(self.hotkey_sm.config().double_tap_window_ns));
        } else {
            self.pending_short_tap_hide_deadline_ns = None;
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
        }
        out.push(DesktopCommand::CancelDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }
}

/// One-line status text: dictation state, hotkey, ASR and cleanup backends (marking fallbacks,
/// and LoRA when attached) and Accessibility.
fn format_status_line(status: &DaemonStatus, backends: &RuntimeBackendStatus) -> String {
    let ax_label = match status.permissions.accessibility {
        AccessibilityStatus::Trusted => "Granted",
        AccessibilityStatus::NotTrusted => "Not Granted",
        AccessibilityStatus::TapUnavailable => "Re-toggle in Settings",
    };
    let cleanup_suffix = if backends.lora_adapter.is_some() {
        format!("{} + LoRA", backends.cleanup_backend)
    } else {
        backends.cleanup_backend.clone()
    };
    let fallback = |reason: &Option<String>| if reason.is_some() { " (FALLBACK)" } else { "" };
    format!(
        "Status: {}  •  {}  •  ASR: {}{}  •  Cleanup: {}{}  •  Accessibility: {ax_label}",
        status.dictation.label(),
        status.hotkey.label(),
        backends.asr_flavor.label(),
        fallback(&backends.asr_fallback_reason),
        cleanup_suffix,
        fallback(&backends.cleanup_fallback_reason),
    )
}

/// Returns [`owo_core_xpc::default_models_dir`] when it exists on disk.
#[must_use]
pub fn discover_models_dir() -> Option<PathBuf> {
    owo_core_xpc::default_models_dir().filter(|dir| dir.is_dir())
}

/// Commands the UI thread sends the live-pipeline worker.
enum WorkerCommand {
    /// Opens a dictation session.
    StartDictation {
        /// Session id from the coordinator.
        session_id: u64,
        /// Whether to start in Command Mode.
        command_mode: bool,
    },
    /// Turns the running session into Command Mode.
    UpgradeToCommandMode {
        /// Session to upgrade.
        session_id: u64,
    },
    /// Ends capture and runs transcription, cleanup and paste.
    CommitDictation {
        /// Session to commit.
        session_id: u64,
    },
    /// Drops the session without pasting.
    CancelDictation {
        /// Session to cancel.
        session_id: u64,
    },
    /// Starts a meeting recording.
    StartMeeting,
    /// Stops the meeting and saves it.
    StopMeeting,
    /// Copies a transcript to the pasteboard.
    CopyLastTranscript {
        /// Transcript to copy; `None` copies the worker's last one.
        record_id: Option<String>,
    },
    /// Flags a dictation's feedback trace as bad.
    FlagLastDictation {
        /// Record to flag; `None` flags the latest trace.
        record_id: Option<String>,
    },
    /// Stops the worker loop.
    Shutdown,
}

/// Clamps `speak_config.dictation.pre_roll_ms` into `PreRollRing`'s validated `1..=500 ms` range.
#[must_use]
pub fn clamp_preroll_ms(configured_ms: u32) -> u16 {
    let clamped = configured_ms.clamp(u32::from(PRE_ROLL_MIN_MS), u32::from(PRE_ROLL_MAX_MS));
    u16::try_from(clamped).unwrap_or(PRE_ROLL_MAX_MS)
}

/// Injects a chronological [`PreRollSnapshot`] into [`ProgressiveAsrSession`] in aligned 16 ms
/// (`VAD_FRAME_SAMPLES`) frames evaluated by `vad` with exact interpolated `mHostTime` stamps.
///
/// Any trailing `< 256`-sample remainder is evaluated on a zero-padded scratch frame and pushed
/// with its exact unpadded sample count so zero onset audio is dropped.
///
/// Returns the injected sample count. Fails on the first VAD or ASR push error, since the onset
/// audio behind it is lost.
pub fn inject_preroll_snapshot_into_asr(
    preroll: &PreRollSnapshot,
    vad: &mut dyn VadEngine,
    asr_session: &mut ProgressiveAsrSession,
    timebase: HostTimeBase,
) -> Result<usize, String> {
    let samples = preroll.samples.expose();
    if samples.is_empty() {
        return Ok(0);
    }

    let frame_len = vad.frame_samples().max(1);
    let mut injected = 0_usize;
    let mut offset = 0_usize;

    while offset + frame_len <= samples.len() {
        let slice = &samples[offset..offset + frame_len];
        let decision = vad
            .process_frame(slice)
            .map_err(|err| format!("pre-roll VAD failed: {err}"))?;
        let delta_ticks = timebase
            .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
            .unwrap_or(0);
        let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
        asr_session
            .push_frame(slice, decision, frame_host_time)
            .map_err(|err| format!("ASR dropped pre-roll audio: {err}"))?;
        injected += slice.len();
        offset += frame_len;
    }

    if offset < samples.len() {
        let tail = &samples[offset..];
        let mut padded = vec![0.0_f32; frame_len];
        padded[..tail.len()].copy_from_slice(tail);
        let decision = vad
            .process_frame(&padded)
            .map_err(|err| format!("pre-roll VAD failed: {err}"))?;
        let delta_ticks = timebase
            .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
            .unwrap_or(0);
        let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
        asr_session
            .push_frame(tail, decision, frame_host_time)
            .map_err(|err| format!("ASR dropped pre-roll audio: {err}"))?;
        injected += tail.len();
    }

    Ok(injected)
}

/// Loop-drains `dsp.poll_once()` until the Tier-1 transfer ring is empty, forwarding every aligned
/// 16 ms [`VadAudioFrame`] directly to [`ProgressiveAsrSession`] with zero fake VAD fallbacks.
///
/// Returns the forwarded sample count. Fails on the first DSP step or ASR push error, since the
/// audio behind it is lost and the dictation can no longer be trusted.
pub fn drain_dsp_frames_into_asr(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    mut on_frame: impl FnMut(&VadAudioFrame),
) -> Result<usize, String> {
    let mut forwarded_samples = 0_usize;
    loop {
        let report = dsp
            .poll_once()
            .map_err(|err| format!("audio processing failed: {err}"))?;
        if report.input_samples_drained == 0 {
            break;
        }
        for frame in &report.vad_frames {
            on_frame(frame);
            asr_session
                .push_frame(&frame.samples_16k, frame.decision, frame.start_host_time)
                .map_err(|err| format!("ASR dropped audio: {err}"))?;
            forwarded_samples += frame.samples_16k.len();
        }
    }
    Ok(forwarded_samples)
}

/// Runs the post-release capture tail grace window (`grace_ms`, stopping early once
/// `silence_stop_ms` of confirmed post-release VAD silence is observed), stops/ends dictation
/// capture via `on_stop_capture`, loop-drains remaining Tier-1 audio until empty, and flushes any
/// trailing `< 256`-sample `vad_accum` buffer into `asr_session`.
///
/// Fails like [`drain_dsp_frames_into_asr`]; capture is stopped first either way.
pub fn capture_post_release_tail<F, S>(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    grace_ms: u64,
    silence_stop_ms: u64,
    poll_interval: Duration,
    mut on_stop_capture: F,
    mut sleep_step: S,
) -> Result<usize, String>
where
    F: FnMut(),
    S: FnMut(Duration) -> bool,
{
    let step_ms = u64::try_from(poll_interval.as_millis()).unwrap_or(8).max(1);
    let mut elapsed_ms = 0_u64;
    let mut confirmed_silence_ms = 0_u64;
    let mut total_forwarded = 0_usize;

    loop {
        let drained = drain_dsp_frames_into_asr(dsp, asr_session, |frame| {
            let is_silent =
                !frame.decision.is_speech && frame.decision.probability < VAD_CONTINUE_THRESHOLD;
            if is_silent {
                confirmed_silence_ms = confirmed_silence_ms
                    .saturating_add(samples_to_duration_ms(frame.samples_16k.len()));
            } else {
                confirmed_silence_ms = 0;
            }
        });
        match drained {
            Ok(samples) => total_forwarded += samples,
            Err(reason) => {
                on_stop_capture();
                return Err(reason);
            }
        }

        if confirmed_silence_ms >= silence_stop_ms || elapsed_ms >= grace_ms {
            break;
        }
        if !sleep_step(poll_interval) {
            break;
        }
        elapsed_ms = elapsed_ms.saturating_add(step_ms);
    }

    on_stop_capture();

    total_forwarded += drain_dsp_frames_into_asr(dsp, asr_session, |_| {})?;
    let tail = dsp
        .flush_vad_tail()
        .map_err(|err| format!("audio processing failed: {err}"))?;
    if let Some(tail_frame) = tail {
        asr_session
            .push_frame(
                &tail_frame.samples_16k,
                tail_frame.decision,
                tail_frame.start_host_time,
            )
            .map_err(|err| format!("ASR dropped audio: {err}"))?;
        total_forwarded += tail_frame.samples_16k.len();
    }

    Ok(total_forwarded)
}

/// Thread-safe handle reusing one warm [`AsrBackend`] instance across dictation sessions so
/// `AppleSpeechBackend` availability checks and CoreML `.mlmodelc` loads do not repeat per press.
#[derive(Clone)]
pub struct SharedAsrBackend(Arc<Mutex<Box<dyn AsrBackend>>>);

impl SharedAsrBackend {
    /// Wraps an opened [`AsrBackend`] for zero-reinit reuse across sequential dictation sessions.
    #[must_use]
    pub fn new(backend: Box<dyn AsrBackend>) -> Self {
        Self(Arc::new(Mutex::new(backend)))
    }
}

impl AsrBackend for SharedAsrBackend {
    fn transcribe_segment(
        &mut self,
        request: &AsrRequest,
    ) -> owo_asr::AsrResult<owo_asr::AsrTranscript> {
        let mut guard = self.0.lock().map_err(|_| AsrError::InferenceFailed {
            backend: "shared-live-asr",
            detail: "cached ASR backend lock poisoned".to_owned(),
        })?;
        guard.transcribe_segment(request)
    }

    fn supports_hotwords(&self) -> bool {
        self.0
            .lock()
            .map(|guard| guard.supports_hotwords())
            .unwrap_or(false)
    }

    fn backend_name(&self) -> &'static str {
        self.0
            .lock()
            .map(|guard| guard.backend_name())
            .unwrap_or("shared-live-asr")
    }
}

/// Maps `SpeakConfig.audio.vad_aggressiveness` (`0..=3`, default `2`) to an [`EarshotVad`]
/// probability threshold in `(0.0, 1.0)`.
fn vad_threshold_for_aggressiveness(aggressiveness: u8) -> f32 {
    match aggressiveness {
        0 => 0.30,
        1 => 0.40,
        2 => 0.50,
        3 => 0.70,
        _ => owo_audio::DEFAULT_VAD_THRESHOLD,
    }
}

/// Constructs an [`EarshotVad`] configured for `aggressiveness`, falling back safely to
/// `EarshotVad::new()` if threshold validation ever fails.
fn build_earshot_vad(aggressiveness: u8) -> EarshotVad {
    EarshotVad::with_threshold(vad_threshold_for_aggressiveness(aggressiveness))
        .unwrap_or_else(|_| EarshotVad::new())
}

/// The always-warm microphone pipeline: capture supervisor, DSP worker and meter, kept running
/// between dictations so the next hotkey press loses no audio.
struct WarmAudioPipeline {
    /// Capture supervisor that owns the AUHAL session.
    supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    /// DSP worker that drains captured audio, runs VAD and fills the pre-roll ring.
    dsp: DspWorker,
    /// Consumer end of the level meter that drives the waveform.
    meter_consumer: owo_audio::MeterConsumer,
    /// Configured VAD aggressiveness tier (`0..=3`) used when rebuilding `dsp` after route changes.
    vad_aggressiveness: u8,
}

impl WarmAudioPipeline {
    /// Starts capture in `AlwaysWarm` mode and builds its DSP worker.
    ///
    /// Fails with a message when the microphone cannot init, capture cannot start or returns no session.
    fn open_always_warm(vad_aggressiveness: u8) -> Result<Self, String> {
        let audio_cfg = AudioConfig {
            capture_mode: CaptureMode::AlwaysWarm,
            ..AudioConfig::default()
        };
        let mut supervisor =
            AudioSupervisor::new(audio_cfg, CoreAudioHardware, AuhalCaptureFactory)
                .map_err(|err| format!("microphone init failed: {err}"))?;
        let active_audio = supervisor
            .start()
            .map_err(|err| format!("microphone capture failed: {err}"))?
            .ok_or_else(|| "microphone capture returned no session".to_owned())?;
        let dsp = DspWorker::new(
            active_audio.transfer_consumer,
            active_audio.granted_format.sample_rate_hz,
            Box::new(build_earshot_vad(vad_aggressiveness)),
            active_audio.meter_producer,
        )
        .map_err(|err| format!("DSP worker init failed: {err}"))?;
        Ok(Self {
            supervisor,
            dsp,
            meter_consumer: active_audio.meter_consumer,
            vad_aggressiveness,
        })
    }

    /// Rebuilds the DSP worker and meter after an audio route change; keeps the old ones if the
    /// rebuild fails.
    fn handle_route_events(&mut self) {
        if let Ok(RouteHandlingOutcome::Rebuilt { session, .. }) =
            self.supervisor.handle_route_events()
            && let Ok(dsp) = DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(build_earshot_vad(self.vad_aggressiveness)),
                session.meter_producer,
            )
        {
            self.dsp = dsp;
            self.meter_consumer = session.meter_consumer;
        }
    }

    /// Polls the DSP worker until it has no input left, so the pre-roll ring holds the latest audio.
    fn drain_to_preroll(&mut self) {
        while let Ok(report) = self.dsp.poll_once() {
            if report.input_samples_drained == 0 {
                break;
            }
        }
    }

    /// Stops capture; a stop error is logged.
    fn stop(&mut self) {
        if let Err(err) = self.supervisor.stop() {
            eprintln!("owo-ui: stopping audio capture failed: {err}");
        }
    }

    /// Ends the dictation's capture (the mic stays warm in always-warm mode); an error is logged.
    fn end_capture(&mut self) {
        if let Err(err) = self.supervisor.end_dictation() {
            eprintln!("owo-ui: ending dictation capture failed: {err}");
        }
    }
}

/// State of the one dictation in flight, from hotkey press to commit.
struct ActiveDictationRun {
    /// Session id from the coordinator; commit and cancel commands must match it.
    session_id: u64,
    /// Warm audio pipeline borrowed for the session and handed back when it ends.
    audio: WarmAudioPipeline,
    /// Streaming ASR session that receives audio frames and commits clauses on VAD pauses.
    asr_session: ProgressiveAsrSession,
    /// Context read from the focused window at start; `None` when extraction failed.
    extracted_context: Option<ExtractedContext>,
    /// Focus snapshot taken when context extraction gave none, so paste can still target a window.
    fallback_focus: Option<FocusSnapshot>,
    /// App profile, bundle id and tone the cleanup prompt uses.
    app_context: AppContext,
    /// Code symbols from the focused repo that bias cleanup.
    code_symbols: Vec<String>,
    /// Profile signals (browser host, AX subrole, placeholder, coding agent) behind profile selection.
    profile_signals: ProfileSignalsOwned,
    /// Text before the caret in the focused field.
    cursor_before: Option<String>,
    /// Text after the caret in the focused field.
    cursor_after: Option<String>,
    /// Formats each clause as its VAD pause commits it.
    clause_formatter: ProgressiveClauseFormatter,
    /// Whether per-pause clause cleanup runs for this session.
    progressive_enabled: bool,
    /// Whether this session is Command Mode (a rewrite instruction), which skips clause cleanup.
    command_mode: bool,
    /// Wall-clock start time, Unix milliseconds; also seeds the record id.
    started_unix_ms: u64,
    /// Monotonic start, for the audio duration.
    started_instant: Instant,
    /// Milliseconds the context extraction took (stage S0).
    s0_context_ms: u64,
    /// Trace of each progressive clause, for the feedback record.
    progressive_clauses: Vec<ProgressiveClauseTrace>,
    /// Guard violations and snippet use gathered across clause formatting.
    clause_trace_accum: ClauseTraceAccum,
    /// 16 kHz audio kept for the feedback record; `Some` only when feedback audio capture is on.
    captured_audio_16k: Option<Zeroizing<Vec<i16>>>,
    /// Mic transfer counters when the dictation started.
    mic_stats_at_start: Arc<TransferStats>,
    /// `mic_stats_at_start`'s dropped samples when the dictation started.
    mic_dropped_at_start: u64,
}

/// Mic samples dropped since `start_count` was read from `start`. A route rebuild swaps in a
/// fresh ring, so `now` then counts from zero and drops on the old ring after the start are lost.
fn mic_drops_since(start: &Arc<TransferStats>, start_count: u64, now: &Arc<TransferStats>) -> u64 {
    if Arc::ptr_eq(start, now) {
        now.dropped_samples().saturating_sub(start_count)
    } else {
        now.dropped_samples()
    }
}

/// Guard violations and snippet use collected while clauses are formatted.
#[derive(Default)]
struct ClauseTraceAccum {
    /// Guard violations from every formatted clause.
    guard_violations: Vec<String>,
    /// Whether any clause expanded a snippet.
    used_snippet_hydration: bool,
}

/// Payload for off-critical-path encrypted feedback trace recording + AX edit watching.
struct RecordFeedbackJob {
    /// Directory of the encrypted feedback store.
    feedback_dir: PathBuf,
    /// Directory of the vocabulary files the edit watcher may learn from.
    vocab_dir: PathBuf,
    /// Feedback settings in force at paste time.
    settings: FeedbackSettings,
    /// The trace to store.
    trace: FeedbackTrace,
    /// Security context the trace was taken under.
    security: FeedbackSecurityContext,
    /// Dictation audio to store alongside the trace; `None` unless audio capture is on.
    audio_pcm16: Option<Zeroizing<Vec<i16>>>,
    /// Focused window to watch for post-paste edits.
    focus: Option<FocusSnapshot>,
    /// AX subrole of the focused field.
    focused_subrole: Option<String>,
    /// Unix ms when the paste finished.
    paste_completed_unix_ms: u64,
}

/// Jobs executed strictly off the paste critical path on the dedicated `"owo-ui-feedback"` thread.
enum FeedbackJob {
    /// Saves the trace (and audio), then watches the pasted text for edits.
    RecordAndWatch(Box<RecordFeedbackJob>),
    /// Flags a trace as a bad dictation and replies with the id flagged.
    FlagLastDictation {
        /// Feedback store directory.
        feedback_dir: PathBuf,
        /// Trace to flag; `None` flags the latest.
        trace_id: Option<String>,
        /// Channel the `FeedbackFlagged` reply goes to.
        reply_tx: mpsc::Sender<WorkerEvent>,
    },
    /// Stops the worker loop.
    Shutdown,
}

/// Off-critical-path background feedback recorder & post-paste AX edit watcher dispatcher.
///
/// Sending a [`FeedbackJob`] is a non-blocking channel push strictly after paste completes,
/// adding `0 ms` to the dictation paste critical path.
struct FeedbackRecorderWorker {
    /// Channel to the worker thread.
    tx: mpsc::Sender<FeedbackJob>,
    /// Worker thread handle; `None` after shutdown or a failed spawn.
    join: Option<JoinHandle<()>>,
}

impl FeedbackRecorderWorker {
    /// Starts the `owo-ui-feedback` thread; if the spawn fails, that is logged and jobs are dropped.
    fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<FeedbackJob>();
        let join = thread::Builder::new()
            .name("owo-ui-feedback".to_owned())
            .spawn(move || {
                run_feedback_worker_loop(rx);
            })
            .inspect_err(|err| eprintln!("owo-ui: feedback thread did not start: {err}"))
            .ok();
        Self { tx, join }
    }

    /// Queues `job`; a stopped worker drops it and that is logged.
    fn send(&self, job: FeedbackJob) {
        if self.tx.send(job).is_err() {
            eprintln!("owo-ui: feedback worker is not running, feedback job dropped");
        }
    }

    /// Sends `Shutdown` and joins the thread; safe to call twice.
    fn shutdown(&mut self) {
        if let Some(join) = self.join.take() {
            if self.tx.send(FeedbackJob::Shutdown).is_err() {
                eprintln!("owo-ui: feedback worker already stopped before shutdown");
            }
            if join.join().is_err() {
                eprintln!("owo-ui: feedback worker panicked");
            }
        }
    }
}

impl Drop for FeedbackRecorderWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Runs feedback jobs until `Shutdown` or the channel closes.
///
/// A disabled setting, an unopenable store or a failed save (the last two logged), or a trace
/// the store excludes, skips the job; a saved trace may start an edit watcher thread and its
/// outcome is applied by [`apply_post_paste_outcome`].
fn run_feedback_worker_loop(rx: mpsc::Receiver<FeedbackJob>) {
    while let Ok(job) = rx.recv() {
        match job {
            FeedbackJob::RecordAndWatch(job) => {
                let RecordFeedbackJob {
                    feedback_dir,
                    vocab_dir,
                    settings,
                    trace,
                    security,
                    audio_pcm16,
                    focus,
                    focused_subrole,
                    paste_completed_unix_ms,
                } = *job;
                if !settings.enabled {
                    continue;
                }
                let store = match FeedbackStore::open(
                    &feedback_dir,
                    KeychainKeyProvider::default_feedback(),
                ) {
                    Ok(store) => store,
                    Err(err) => {
                        eprintln!("owo-ui: feedback vault did not open, trace not saved: {err}");
                        continue;
                    }
                };
                let trace_id = trace.trace_id.clone();
                let pasted_text = trace.final_text.clone();
                let should_watch = settings.watch_post_paste_edits
                    && trace.injection_outcome.is_auto_paste_success();

                match store.save_trace(&trace, &security, &settings, paste_completed_unix_ms) {
                    Ok(SaveTraceOutcome::Saved) => {}
                    Ok(_) => continue,
                    Err(err) => {
                        eprintln!("owo-ui: saving the feedback trace failed: {err}");
                        continue;
                    }
                }

                if let Some(pcm16) = audio_pcm16
                    && settings.capture_audio
                    && let Err(err) = store.save_audio_pcm16(
                        &trace_id,
                        &pcm16,
                        FEEDBACK_AUDIO_SAMPLE_RATE_HZ,
                        &settings,
                        paste_completed_unix_ms,
                    )
                {
                    eprintln!("owo-ui: saving feedback audio failed: {err}");
                }

                if should_watch && let Some(focus_snap) = focus {
                    let watch_cfg = EditWatchConfig::from_feedback_settings(
                        &settings.edit_sample_delays_secs,
                        settings.excluded_bundles.clone(),
                    );
                    let watcher = PostPasteEditWatcher::start(
                        0,
                        &pasted_text,
                        &focus_snap,
                        focused_subrole.as_deref(),
                        watch_cfg,
                    );
                    if !watcher.is_finished() {
                        // Own thread: the 5s/15s edit watch must not delay later traces' saves.
                        let spawned = thread::Builder::new()
                            .name("owo-ui-edit-watch".to_owned())
                            .spawn(move || {
                                let mut backend = RealAxEditProbeBackend;
                                let mut sleeper = ThreadSleeper;
                                let outcome = watcher.run_blocking(&mut backend, &mut sleeper);
                                apply_post_paste_outcome(
                                    &feedback_dir,
                                    &vocab_dir,
                                    &settings,
                                    &trace_id,
                                    &pasted_text,
                                    outcome,
                                );
                            });
                        if let Err(err) = spawned {
                            eprintln!("owo-ui: post-paste edit watch did not start: {err}");
                        }
                    }
                }
            }
            FeedbackJob::FlagLastDictation {
                feedback_dir,
                trace_id,
                reply_tx,
            } => {
                send_while_running(
                    &reply_tx,
                    flag_feedback_event(
                        &feedback_dir,
                        KeychainKeyProvider::default_feedback(),
                        trace_id,
                    ),
                );
            }
            FeedbackJob::Shutdown => break,
        }
    }
}

/// Flags `trace_id` (or, when it is `None` or not found, the latest trace) in the feedback vault
/// at `feedback_dir`. A store error comes back as `TranscriptActionFailed` so the menu shows the
/// real cause instead of "nothing to flag".
fn flag_feedback_event<K: KeyProvider>(
    feedback_dir: &Path,
    key_provider: K,
    trace_id: Option<String>,
) -> WorkerEvent {
    let flagged = FeedbackStore::open(feedback_dir, key_provider).and_then(|store| {
        if let Some(id) = trace_id
            && store.flag_trace(&id, None)?
        {
            return Ok(Some(id));
        }
        store.flag_latest_trace(None)
    });
    match flagged {
        Ok(trace_id) => WorkerEvent::FeedbackFlagged { trace_id },
        Err(err) => {
            let reason = format!("flagging the dictation failed: {err}");
            eprintln!("owo-ui: {reason}");
            WorkerEvent::TranscriptActionFailed { reason }
        }
    }
}

/// Records what the user did to the pasted text after the watch window (skipped, accepted,
/// reverted, edited) on the trace; an edit also teaches the vocabulary where eligible.
/// Returns without effect (logged) when the feedback store cannot open.
fn apply_post_paste_outcome(
    feedback_dir: &Path,
    vocab_dir: &Path,
    settings: &FeedbackSettings,
    trace_id: &str,
    pasted_text: &str,
    outcome: EditOutcome,
) {
    let store = match FeedbackStore::open(feedback_dir, KeychainKeyProvider::default_feedback()) {
        Ok(store) => store,
        Err(err) => {
            eprintln!("owo-ui: feedback vault did not open, edit outcome not saved: {err}");
            return;
        }
    };
    let (record, maybe_edited) = match outcome {
        EditOutcome::Skipped(_) => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Skipped,
                chat_sent: false,
                edited_text: None,
                observed_after_ms: 0,
            },
            None,
        ),
        EditOutcome::Accepted {
            observed_after_ms,
            chat_sent,
        } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Accepted,
                chat_sent,
                edited_text: None,
                observed_after_ms,
            },
            None,
        ),
        EditOutcome::Reverted { observed_after_ms } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Reverted,
                chat_sent: false,
                edited_text: None,
                observed_after_ms,
            },
            None,
        ),
        EditOutcome::Edited {
            edited_text,
            observed_after_ms,
        } => {
            let owned = edited_text.expose().to_owned();
            (
                PostPasteEditRecord {
                    outcome: PostPasteOutcomeKind::Edited,
                    chat_sent: false,
                    edited_text: Some(owned.clone()),
                    observed_after_ms,
                },
                Some(owned),
            )
        }
        EditOutcome::MajorRewrite {
            edited_text,
            observed_after_ms,
        } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::MajorRewrite,
                chat_sent: false,
                edited_text: Some(edited_text.expose().to_owned()),
                observed_after_ms,
            },
            None,
        ),
    };

    if let Err(err) = store.attach_post_paste_edit(trace_id, record) {
        eprintln!("owo-ui: saving the post-paste edit outcome failed: {err}");
    }

    if let Some(edited) = maybe_edited {
        let corrections = extract_dictionary_candidates(pasted_text, &edited);
        if !corrections.is_empty() {
            let vocab_kp = KeychainKeyProvider::default_speak();
            if let Err(err) = store.record_learned_corrections(
                &corrections,
                settings,
                vocab_dir,
                &vocab_kp,
                now_unix_ms(),
            ) {
                eprintln!("owo-ui: learning dictionary corrections failed: {err}");
            }
        }
    }
}

/// Adapter wrapping live CoreAudio AUHAL capture as `owo_meeting::MicAudioSource` (`Ch0: Me`).
struct LiveAuhalMicSource {
    /// Capture supervisor that owns the on-demand microphone session.
    supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    /// Consumer end of the microphone's transfer ring.
    consumer: AudioTransferConsumer,
    /// Sample rate the capture granted.
    sample_rate_hz: u32,
}

impl LiveAuhalMicSource {
    /// Starts an on-demand microphone capture session.
    ///
    /// Fails when the supervisor cannot init, capture cannot start or no session comes back.
    fn open() -> MeetingResult<Self> {
        let cfg = AudioConfig {
            capture_mode: CaptureMode::OnDemand,
            ..AudioConfig::default()
        };
        let mut supervisor = AudioSupervisor::new(cfg, CoreAudioHardware, AuhalCaptureFactory)?;
        let session = supervisor
            .begin_dictation()?
            .ok_or(MeetingError::CoreAudio {
                operation: "AudioSupervisor::begin_dictation",
                status: -1,
            })?;
        let sample_rate_hz = session.granted_format.sample_rate_hz;
        Ok(Self {
            supervisor,
            consumer: session.transfer_consumer,
            sample_rate_hz,
        })
    }
}

impl MicAudioSource for LiveAuhalMicSource {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        let (count, anchor) = self.consumer.pop_chunk(dst);
        if count == 0 {
            return Ok(None);
        }
        let host_time = anchor.map_or(0, |a| a.host_time);
        Ok(Some((count, host_time)))
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.supervisor.stop()?;
        Ok(())
    }
}

/// Live `Ch1 (Others)` tap source honoring `meetings.capture_others_via_process_tap`.
enum LiveMeetingTap {
    /// Active CoreAudio process tap capturing system/call audio.
    ProcessTap(CoreAudioProcessTap),
    /// Mic-only fallback when `meetings.capture_others_via_process_tap == false`.
    Disabled,
}

impl AudioTapSource for LiveMeetingTap {
    fn sample_rate_hz(&self) -> u32 {
        match self {
            Self::ProcessTap(tap) => tap.sample_rate_hz(),
            Self::Disabled => TARGET_SAMPLE_RATE_HZ,
        }
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        match self {
            Self::ProcessTap(tap) => tap.drain_chunk(dst),
            Self::Disabled => Ok(None),
        }
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        match self {
            Self::ProcessTap(tap) => tap.any_tapped_process_running_output(),
            Self::Disabled => Ok(false),
        }
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        match self {
            Self::ProcessTap(tap) => tap.active_output_transport(),
            Self::Disabled => Ok(TransportType::Other(0)),
        }
    }

    fn dropped_samples(&self) -> u64 {
        match self {
            Self::ProcessTap(tap) => tap.dropped_samples(),
            Self::Disabled => 0,
        }
    }

    fn stop(&mut self) -> MeetingResult<()> {
        match self {
            Self::ProcessTap(tap) => tap.stop(),
            Self::Disabled => Ok(()),
        }
    }
}

/// The meeting session type driven by the live worker.
type LiveMeetingSession =
    MeetingSession<LiveAuhalMicSource, LiveMeetingTap, LiveAsrBox, KeychainKeyProvider>;

/// Lock-free cancellation watermark shared between the UI thread and the live pipeline worker.
///
/// Tracks the highest cancelled `session_id` via `fetch_max` so cancelling a newer session cannot
/// erase an earlier in-flight session's cancellation while it is still finishing.
#[derive(Clone, Default)]
struct SessionCancelToken {
    /// Highest cancelled dictation `session_id` (`0` means none cancelled yet).
    cancelled_through: Arc<AtomicU64>,
}

impl SessionCancelToken {
    /// Creates a fresh cancellation token with no cancelled sessions.
    fn new() -> Self {
        Self::default()
    }

    /// Marks `session_id` (and any earlier session) as cancelled immediately across threads.
    fn cancel(&self, session_id: u64) {
        self.cancelled_through
            .fetch_max(session_id, Ordering::AcqRel);
    }

    /// Returns `true` if `session_id` has been cancelled.
    fn is_cancelled(&self, session_id: u64) -> bool {
        session_id > 0 && self.cancelled_through.load(Ordering::Acquire) >= session_id
    }
}

/// Builds the worker abort event emitted when the user cancels an in-flight dictation.
fn cancelled_dictation_event(session_id: u64) -> WorkerEvent {
    WorkerEvent::DictationAborted {
        session_id,
        reason: "cancelled by user".to_owned(),
    }
}

/// Runs `op` only while `session_id` has not been cancelled; otherwise returns `Err(DictationAborted)`.
fn run_if_not_cancelled<T>(
    session_id: u64,
    cancel_token: &SessionCancelToken,
    op: impl FnOnce() -> T,
) -> Result<T, WorkerEvent> {
    if cancel_token.is_cancelled(session_id) {
        return Err(cancelled_dictation_event(session_id));
    }
    Ok(op())
}

/// Handle to the live-pipeline worker thread: commands go in, events come out.
struct LivePipelineWorker {
    /// Command channel into the worker.
    cmd_tx: mpsc::Sender<WorkerCommand>,
    /// Event channel out of the worker, polled from the UI tick.
    event_rx: mpsc::Receiver<WorkerEvent>,
    /// Shared cancellation token read by in-flight `finish_live_dictation` before side effects.
    cancel_token: SessionCancelToken,
    /// Worker thread handle; `None` after shutdown.
    join: Option<JoinHandle<()>>,
}

impl LivePipelineWorker {
    /// Starts the `owo-ui-live-pipeline` thread. Fails with `AppError::Io` when the spawn fails.
    fn spawn(paths: AppPaths, shared_meter: Arc<SharedMeterBuffer>) -> AppResult<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let cancel_token = SessionCancelToken::new();
        let worker_cancel_token = cancel_token.clone();

        let join = thread::Builder::new()
            .name("owo-ui-live-pipeline".to_owned())
            .spawn(move || {
                run_pipeline_worker_loop(
                    paths,
                    shared_meter,
                    cmd_rx,
                    event_tx,
                    worker_cancel_token,
                );
            })
            .map_err(|source| AppError::Io {
                context: "spawn owo-ui live pipeline worker",
                source,
            })?;

        Ok(Self {
            cmd_tx,
            event_rx,
            cancel_token,
            join: Some(join),
        })
    }

    /// Queues `cmd`; a stopped worker drops it and that is logged.
    fn send(&self, cmd: WorkerCommand) {
        if let WorkerCommand::CancelDictation { session_id } = cmd {
            self.cancel_token.cancel(session_id);
        }
        if self.cmd_tx.send(cmd).is_err() {
            eprintln!("owo-ui: live pipeline worker is not running, command dropped");
        }
    }

    /// Takes one pending worker event without blocking.
    fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }

    /// Sends `Shutdown` and joins the thread; safe to call twice.
    fn shutdown(&mut self) {
        if let Some(join) = self.join.take() {
            if self.cmd_tx.send(WorkerCommand::Shutdown).is_err() {
                eprintln!("owo-ui: live pipeline worker already stopped before shutdown");
            }
            if join.join().is_err() {
                eprintln!("owo-ui: live pipeline worker panicked");
            }
        }
    }
}

impl Drop for LivePipelineWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Dictation engine whose cleanup runs over XPC; ASR stays on the separate shared XPC connection.
type PersistentCoreEngine =
    CoreEngine<FixtureAsrBackend, RemoteCleanupBackend<XpcCoreClient>, KeychainKeyProvider>;

/// Snapshot of config and encrypted vault vocabulary file mtimes used to detect live reloads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VocabMtimeStamp {
    /// `speak.toml` modification time.
    config_mtime: Option<SystemTime>,
    /// Sibling `speak.local.toml` modification time.
    local_config_mtime: Option<SystemTime>,
    /// Encrypted `dictionary.owoe` modification time.
    dict_owoe_mtime: Option<SystemTime>,
    /// Encrypted `snippets.owoe` modification time.
    snip_owoe_mtime: Option<SystemTime>,
}

impl VocabMtimeStamp {
    /// Captures current modification times for `speak.toml`, `speak.local.toml`,
    /// `dictionary.owoe`, and `snippets.owoe`.
    #[must_use]
    pub fn capture(paths: &AppPaths) -> Self {
        let mtime = |p: PathBuf| std::fs::metadata(p).ok().and_then(|m| m.modified().ok());
        Self {
            config_mtime: mtime(paths.config_path.clone()),
            local_config_mtime: mtime(
                paths
                    .config_path
                    .with_file_name(crate::commands::LOCAL_RUNTIME_CONFIG_FILE),
            ),
            dict_owoe_mtime: mtime(paths.vocab_dir.join(DICTIONARY_ENCRYPTED_FILENAME)),
            snip_owoe_mtime: mtime(paths.vocab_dir.join(SNIPPETS_ENCRYPTED_FILENAME)),
        }
    }
}

/// Everything the worker thread keeps between dictations.
struct PersistentWorkerState {
    /// Keychain key for the transcript store and encrypted vocabulary.
    key_provider: KeychainKeyProvider,
    /// Config as last loaded from `speak.toml`.
    speak_config: SpeakConfig,
    /// Personal dictionary used for hotword hints.
    dictionary_entries: Vec<DictionaryEntry>,
    /// File times at the last load, to detect edits.
    vocab_stamp: VocabMtimeStamp,
    /// Dictation engine; `None` when the XPC or store was unavailable (dictation then fails).
    engine: Option<PersistentCoreEngine>,
    /// Shared ASR connection, reused across dictations; `None` until it opens.
    cached_asr: Option<SharedAsrBackend>,
    /// Warm microphone pipeline; `None` when it failed to open (reopened on the next dictation).
    warm_audio: Option<WarmAudioPipeline>,
    /// Backends the XPC last reported.
    backend_status: RuntimeBackendStatus,
    /// The last paste, for undo.
    last_injection: Option<LastInjection>,
    /// Last dictation or wake time, for the idle RAM timers.
    last_activity: Instant,
    /// Idle timeouts for standby and deep sleep.
    lifecycle: LifecycleConfig,
    /// Whether the last idle RAM transition failed; only the first failure of a streak is logged.
    ram_transition_failing: bool,
}

impl PersistentWorkerState {
    /// Loads config, vocabulary and the engine, opens the shared ASR and warm audio; each part
    /// that fails to open is left `None` and logged.
    fn init(paths: &AppPaths) -> Self {
        let key_provider = KeychainKeyProvider::default_speak();
        let speak_config = load_speak_config_or_default(&paths.config_path);
        let vocab_stamp = VocabMtimeStamp::capture(paths);
        let dictionary_entries = load_dictionary_entries(paths, &key_provider);
        let (engine, backend_status) = build_persistent_engine(paths, &key_provider, &speak_config);
        let cached_asr = match open_remote_asr(&speak_config) {
            Ok((asr, _)) => Some(SharedAsrBackend::new(Box::new(asr))),
            Err(reason) => {
                // Retried at the next dictation start, which fails with this reason if it persists.
                eprintln!("owo-ui: live ASR unavailable at startup: {reason}");
                None
            }
        };
        eprintln!(
            "owo-ui: active backends — asr={} cleanup={}{}",
            backend_status.asr_flavor.label(),
            backend_status.cleanup_backend,
            backend_status
                .lora_adapter
                .as_ref()
                .map(|p| format!(" lora={}", p.display()))
                .unwrap_or_default()
        );
        let warm_audio = WarmAudioPipeline::open_always_warm(speak_config.audio.vad_aggressiveness)
            .inspect_err(|reason| {
                eprintln!("owo-ui: warm microphone unavailable at startup: {reason}")
            })
            .ok();
        Self {
            key_provider,
            speak_config,
            dictionary_entries,
            vocab_stamp,
            engine,
            cached_asr,
            warm_audio,
            backend_status,
            last_injection: None,
            last_activity: Instant::now(),
            lifecycle: LifecycleConfig::default(),
            ram_transition_failing: false,
        }
    }

    /// Drops the XPC-backed engine and ASR after a transport failure, so the next dictation
    /// reconnects instead of reusing a dead connection.
    fn drop_xpc_clients(&mut self) {
        self.engine = None;
        self.cached_asr = None;
    }

    /// Returns the cached ASR backend with its flavor and fallback reason, opening one over XPC
    /// when none is cached. Fails with the XPC's reason when no usable ASR exists.
    fn get_or_open_asr_backend(
        &mut self,
    ) -> Result<(SharedAsrBackend, LiveAsrFlavor, Option<String>), String> {
        if let Some(ref cached) = self.cached_asr {
            return Ok((
                cached.clone(),
                self.backend_status.asr_flavor,
                self.backend_status.asr_fallback_reason.clone(),
            ));
        }
        let (backend, backends) = open_remote_asr(&self.speak_config)?;
        let shared = SharedAsrBackend::new(Box::new(backend));
        self.cached_asr = Some(shared.clone());
        Ok((
            shared,
            asr_flavor_of(&backends),
            backends.asr_fallback_reason,
        ))
    }

    /// Reloads config and vocabulary when a file changed on disk (or the engine is missing).
    ///
    /// A changed backend setting rebuilds the engine, which sends `Configure` to the XPC; any other
    /// change only swaps in a fresh dictation pipeline. Returns `true` when the engine was rebuilt.
    fn refresh_if_changed(&mut self, paths: &AppPaths) -> bool {
        let current_stamp = VocabMtimeStamp::capture(paths);
        if current_stamp == self.vocab_stamp && self.engine.is_some() {
            return false;
        }
        let next_config = load_speak_config_or_default(&paths.config_path);
        let backend_changed = next_config.runtime.dictation.cleanup_provider
            != self.speak_config.runtime.dictation.cleanup_provider
            || next_config.cleanup.model != self.speak_config.cleanup.model
            || next_config.runtime.lora_adapter_path != self.speak_config.runtime.lora_adapter_path
            || next_config.asr.model != self.speak_config.asr.model;
        self.speak_config = next_config;
        if let Some(warm) = self.warm_audio.as_mut()
            && warm.vad_aggressiveness != self.speak_config.audio.vad_aggressiveness
        {
            warm.stop();
            self.warm_audio = None;
        }
        self.dictionary_entries = load_dictionary_entries(paths, &self.key_provider);
        self.vocab_stamp = current_stamp;

        if self.engine.is_none() || backend_changed {
            self.cached_asr = None;
            // Sends the new `Configure`, so `owo-core.xpc` reopens its backends now.
            let (engine, backend_status) =
                build_persistent_engine(paths, &self.key_provider, &self.speak_config);
            self.engine = engine;
            self.backend_status = backend_status;
            return true;
        } else if let Some(engine) = self.engine.as_mut()
            && let Ok(pipeline) =
                build_dictation_pipeline_with_config(paths, &self.key_provider, &self.speak_config)
        {
            engine.set_dictation_pipeline(pipeline);
        }
        false
    }

    /// Ends `audio`'s capture and keeps it warm after a dictation failed to start, returning the
    /// failure to report.
    fn fail_dictation_start(
        &mut self,
        mut audio: WarmAudioPipeline,
        reason: String,
    ) -> DictationStartError {
        audio.end_capture();
        audio.dsp.reset();
        self.warm_audio = Some(audio);
        DictationStartError::Failed(reason)
    }

    /// Ends `run`'s capture, cancels its ASR session and keeps its audio pipeline warm for the
    /// next dictation.
    fn recycle_dictation_run(&mut self, mut run: ActiveDictationRun) {
        run.audio.end_capture();
        run.audio.dsp.reset();
        self.warm_audio = Some(run.audio);
        run.asr_session.cancel();
    }

    /// Marks activity and wakes the engine from standby or deep sleep.
    fn wake_for_dictation(&mut self) {
        self.last_activity = Instant::now();
        if let Some(engine) = self.engine.as_mut()
            && let Err(err) = engine.ensure_active()
        {
            eprintln!("owo-ui: waking the dictation engine failed: {err}");
        }
    }

    /// Marks activity so the idle RAM timers restart.
    fn record_activity(&mut self) {
        self.last_activity = Instant::now();
    }

    /// Moves the engine to deep sleep or standby once idle past the lifecycle thresholds.
    fn poll_idle_ram_lifecycle(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let idle_ms = u64::try_from(self.last_activity.elapsed().as_millis()).unwrap_or(u64::MAX);
        let outcome = if idle_ms >= self.lifecycle.deep_sleep_after_ms {
            if engine.ram_state() == RamState::DeepSleep {
                return;
            }
            engine
                .enter_deep_sleep()
                .map_err(|err| format!("deep sleep failed: {err}"))
        } else if idle_ms >= self.lifecycle.standby_after_ms
            && engine.ram_state() == RamState::Active
        {
            engine
                .enter_standby()
                .map_err(|err| format!("standby failed: {err}"))
        } else {
            return;
        };
        match outcome {
            Ok(_) => self.ram_transition_failing = false,
            Err(reason) => {
                if !self.ram_transition_failing {
                    eprintln!("owo-ui: engine {reason}");
                }
                self.ram_transition_failing = true;
            }
        }
    }
}

/// Loads `speak.toml`, falling back to the defaults (and logging why) when it cannot be read.
pub fn load_speak_config_or_default(config_path: &Path) -> SpeakConfig {
    load_speak_config(config_path).unwrap_or_else(|err| {
        eprintln!("owo-ui: speak.toml unreadable, using defaults: {err}");
        SpeakConfig::default()
    })
}

/// Runs `runs` timed S2 (ASR) + S3 (cleanup) passes over a 16 kHz mono WAV through the live
/// backends (after one untimed warm-up) and returns a JSON report. Never opens the microphone.
pub fn bench_dictation_wav(wav_path: &Path, runs: usize) -> AppResult<String> {
    let wav = crate::wav::read_wav_mono_f32(wav_path)?;
    if wav.sample_rate_hz != TARGET_SAMPLE_RATE_HZ {
        return Err(AppError::Config {
            context: "bench-dictation",
            message: format!(
                "WAV must be {TARGET_SAMPLE_RATE_HZ} Hz mono, got {} Hz",
                wav.sample_rate_hz
            ),
        });
    }
    let paths = AppPaths::from_default_env()?;
    let key_provider = KeychainKeyProvider::default_speak();
    let speak_config = load_speak_config_or_default(&paths.config_path);
    let (mut asr, _) = open_remote_asr(&speak_config).map_err(|message| AppError::Config {
        context: "bench-dictation",
        message,
    })?;
    let (engine, status) = build_persistent_engine(&paths, &key_provider, &speak_config);
    let (asr_fallback, cleanup_label, cleanup_fallback) = (
        status.asr_fallback_reason,
        status.cleanup_backend,
        status.cleanup_fallback_reason,
    );
    let mut engine = engine.ok_or_else(|| AppError::Config {
        context: "bench-dictation",
        message: "dictation engine unavailable".to_owned(),
    })?;
    let app_context = AppContext {
        bundle_id: "com.apple.TextEdit".to_owned(),
        app_name: "TextEdit".to_owned(),
        tone: ToneProfile::Structured,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };
    let mut asr_ms = Vec::with_capacity(runs);
    let mut cleanup_ms = Vec::with_capacity(runs);
    let mut last = (String::new(), String::new(), String::new());
    for run in 0..=runs {
        let started = Instant::now();
        let request = AsrRequest::new(wav.samples.to_vec(), None, Some("en-US".to_owned()), 0)?;
        let transcript = asr.transcribe_segment(&request)?;
        let s2 = started.elapsed().as_secs_f64() * 1_000.0;
        let raw = transcript.full_text().expose().to_owned();
        let started = Instant::now();
        let reply = engine.run_dictation_text_with_context(
            &format!("bench-{run}"),
            &raw,
            &app_context,
            &ProfileSignalsOwned::default(),
            None,
            None,
            &[],
            false,
            false,
        )?;
        let s3 = started.elapsed().as_secs_f64() * 1_000.0;
        if run > 0 {
            asr_ms.push(s2);
            cleanup_ms.push(s3);
        }
        last = (raw, reply.clean_text.clone(), reply.execution_path.clone());
    }
    let pct = |v: &[f64], p: f64| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        s.get(((s.len().saturating_sub(1)) as f64 * p).round() as usize)
            .copied()
            .unwrap_or(0.0)
    };
    let total: Vec<f64> = asr_ms.iter().zip(&cleanup_ms).map(|(a, c)| a + c).collect();
    Ok(serde_json::json!({
        "asr_backend": asr.backend_name(),
        "asr_fallback": asr_fallback,
        "cleanup_backend": cleanup_label,
        "cleanup_fallback": cleanup_fallback,
        "audio_ms": samples_to_duration_ms(wav.samples.len()),
        "runs": runs,
        "asr_ms": {"p50": pct(&asr_ms, 0.5), "p90": pct(&asr_ms, 0.9), "all": asr_ms},
        "cleanup_ms": {"p50": pct(&cleanup_ms, 0.5), "p90": pct(&cleanup_ms, 0.9), "all": cleanup_ms},
        "total_ms": {"p50": pct(&total, 0.5), "p90": pct(&total, 0.9)},
        "raw_asr": last.0,
        "clean_text": last.1,
        "execution_path": last.2,
    })
    .to_string())
}

/// Loads the personal dictionary from encrypted `dictionary.owoe`; empty when it cannot load.
fn load_dictionary_entries(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
) -> Vec<DictionaryEntry> {
    load_dictionary(&paths.vocab_dir, key_provider).unwrap_or_default()
}

/// Prefixes an `owo-core.xpc` connect/configure error the way dictation failures report it.
fn xpc_unavailable(err: &XpcCoreError) -> String {
    format!("owo-core.xpc unavailable: {err}")
}

/// Resolves the preferred ASR model ID, honoring a non-empty `OWO_SPEAK_ASR_MODEL` override
/// before falling back to `cfg.asr.model`.
#[must_use]
pub(crate) fn resolve_asr_model_id(env_override: Option<&str>, cfg: &SpeakConfig) -> String {
    env_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map_or_else(|| cfg.asr.model.as_str().to_owned(), str::to_owned)
}

/// Maps `speak_config` onto the XPC `Configure` payload (models, cleanup provider, LoRA path).
fn backend_config(speak_config: &SpeakConfig) -> BackendConfig {
    let env_asr = std::env::var("OWO_SPEAK_ASR_MODEL").ok();
    BackendConfig {
        asr_model_id: resolve_asr_model_id(env_asr.as_deref(), speak_config),
        cleanup_provider: speak_config.runtime.dictation.cleanup_provider,
        cleanup_model_id: speak_config.cleanup.model.as_str().to_owned(),
        lora_adapter_path: speak_config.runtime.lora_adapter_path.clone(),
    }
}

/// Opens an authenticated client connection to `owo-core.xpc`, pinned to its bundle id.
fn connect_core() -> XpcCoreResult<XpcCoreClient> {
    XpcClientConnection::connect(
        OWO_CORE_XPC_SERVICE_ID,
        &XpcPeerAuthPolicy::bundle_identifier_pinned(OWO_CORE_XPC_SERVICE_ID),
    )
    .map(XpcCoreClient::new)
}

/// Connects a [`RemoteAsrBackend`] on its own XPC connection, configured from `speak_config`.
/// Fails when `owo-core.xpc` has no usable ASR, so dictation fails at start with the reason.
fn open_remote_asr(
    speak_config: &SpeakConfig,
) -> Result<(RemoteAsrBackend<XpcCoreClient>, CoreBackends), String> {
    let (asr, backends) = connect_core()
        .and_then(|client| RemoteAsrBackend::connect(client, backend_config(speak_config)))
        .map_err(|err| xpc_unavailable(&err))?;
    if asr_flavor_of(&backends) == LiveAsrFlavor::Unavailable {
        return Err(backends
            .asr_fallback_reason
            .unwrap_or_else(|| "owo-core.xpc has no usable ASR backend".to_owned()));
    }
    Ok((asr, backends))
}

/// `"unavailable"` is the stand-in ASR `owo-core.xpc` installs when nothing opens.
fn asr_flavor_of(backends: &CoreBackends) -> LiveAsrFlavor {
    match backends.asr_backend.as_deref() {
        Some("coreml-ane-parakeet-tdt") => LiveAsrFlavor::CoreMlParakeetAne,
        Some("unavailable") | None => LiveAsrFlavor::Unavailable,
        Some(_) => LiveAsrFlavor::AppleOnDeviceSpeech,
    }
}

/// Builds the UI status from the backends `owo-core.xpc` reported for `speak_config`.
fn runtime_status(backends: &CoreBackends, speak_config: &SpeakConfig) -> RuntimeBackendStatus {
    let cleanup_backend = backends
        .cleanup_backend
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    // The XPC falls back to deterministic when a configured LoRA fails, so Qwen3 without a
    // fallback means the adapter is attached.
    let lora_attached =
        cleanup_backend == "qwen3-metal" && backends.cleanup_fallback_reason.is_none();
    RuntimeBackendStatus {
        asr_flavor: asr_flavor_of(backends),
        lora_adapter: speak_config
            .runtime
            .lora_adapter_path
            .clone()
            .filter(|_| lora_attached),
        cleanup_backend,
        asr_fallback_reason: backends.asr_fallback_reason.clone(),
        cleanup_fallback_reason: backends.cleanup_fallback_reason.clone(),
    }
}

/// Connects to the XPC and builds the dictation engine over its cleanup backend, the encrypted
/// transcript store and the dictation pipeline, plus the backend status to show.
///
/// Fails closed: when the XPC is unreachable the engine is `None` and the status reads
/// unavailable. A store or pipeline failure also gives `None`, with the XPC's status.
fn build_persistent_engine(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
    speak_config: &SpeakConfig,
) -> (Option<PersistentCoreEngine>, RuntimeBackendStatus) {
    let (cleanup, backends) = match connect_core()
        .and_then(|client| RemoteCleanupBackend::connect(client, backend_config(speak_config)))
    {
        Ok(connected) => connected,
        Err(err) => {
            // Fail closed: no in-process ASR/cleanup fallback when the XPC is unreachable.
            let reason = xpc_unavailable(&err);
            eprintln!("owo-ui: {reason}");
            let status = RuntimeBackendStatus {
                asr_flavor: LiveAsrFlavor::Unavailable,
                cleanup_backend: "unavailable".to_owned(),
                lora_adapter: None,
                asr_fallback_reason: Some(reason.clone()),
                cleanup_fallback_reason: Some(reason),
            };
            return (None, status);
        }
    };
    let status = runtime_status(&backends, speak_config);

    let store = match TranscriptStore::open(&paths.store_dir, key_provider.clone()) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("owo-ui: failed to open encrypted transcript store: {err}");
            return (None, status);
        }
    };
    let pipeline = match build_dictation_pipeline_with_config(paths, key_provider, speak_config) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("owo-ui: failed to initialize dictation pipeline: {err}");
            return (None, status);
        }
    };
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        cleanup,
        pipeline,
        store,
        disable_core_dumps().is_ok(),
    );
    (Some(engine), status)
}

/// Maximum hotword hints passed to live ASR backends (matches Apple Speech 100-term cap).
pub const MAX_LIVE_HOTWORDS: usize = 100;

/// Maximum stitched raw word count that runs one unified whole-utterance Stage 2 cleanup pass
/// on hotkey release (fits within the 2048-token Stage 2 LLM context window while preserving
/// cross-clause numbered lists and paragraphs on long dictations `> 150` words).
pub const WHOLE_UTTERANCE_WORD_LIMIT: usize = 500;

/// Builds a validated [`ProgressiveConfig`] with `speak_config.dictation.vad_pause_ms` clamped
/// into the progressive clause pause range (`MIN_CLAUSE_PAUSE_MS..=MAX_CLAUSE_PAUSE_MS`).
#[must_use]
pub fn build_progressive_config(
    vad_pause_ms: u32,
    hotwords: Option<HotwordHints>,
) -> ProgressiveConfig {
    let pause_threshold_ms =
        u64::from(vad_pause_ms).clamp(MIN_CLAUSE_PAUSE_MS, MAX_CLAUSE_PAUSE_MS);
    ProgressiveConfig {
        pause_threshold_ms,
        hotwords,
        progressive_splitting: true,
        ..ProgressiveConfig::default()
    }
}

/// Returns `true` only when hotkey release must fall back to progressive tail finalization
/// (`> WHOLE_UTTERANCE_WORD_LIMIT` words so single-pass Stage 2 stays within the 2048-token LLM
/// context budget); utterances `<= 500` words run one whole-utterance Stage 2 cleanup pass on
/// release so cross-clause numbered lists and paragraphs are preserved.
#[must_use]
pub fn should_use_progressive_tail_finalize(
    command_mode: bool,
    progressive_enabled: bool,
    ingested_clauses: usize,
    raw_text: &str,
) -> bool {
    !command_mode
        && progressive_enabled
        && ingested_clauses > 0
        && raw_text.split_whitespace().count() > WHOLE_UTTERANCE_WORD_LIMIT
}

/// Builds bounded [`HotwordHints`] (`<= MAX_LIVE_HOTWORDS`) combining personal dictionary entries
/// (preserving `phonetic_aliases`), extracted IDE/terminal [`RepoSymbol`]s (preserving
/// `spoken_aliases`), and repository filenames for Parakeet/Apple Speech biasing.
#[must_use]
pub fn build_hotword_hints(
    dictionary_entries: &[DictionaryEntry],
    repo_symbols: &[RepoSymbol],
    filenames: &[String],
) -> Option<HotwordHints> {
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    let push_entry = |term: &str,
                      raw_aliases: &[String],
                      seen: &mut BTreeSet<String>,
                      entries: &mut Vec<HotwordEntry>| {
        if entries.len() >= MAX_LIVE_HOTWORDS {
            return;
        }
        let trimmed = term.trim();
        if trimmed.len() < 2 || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
            return;
        }
        let canon_lower = trimmed.to_ascii_lowercase();
        if !seen.insert(canon_lower.clone()) {
            return;
        }
        let mut alias_seen = BTreeSet::new();
        alias_seen.insert(canon_lower);
        let mut bounded_aliases = Vec::new();
        for alias in raw_aliases {
            if bounded_aliases.len() >= MAX_HOTWORD_ALIASES {
                break;
            }
            let clean = alias.trim();
            if clean.len() < 2 || clean.len() > 64 || clean.chars().any(char::is_control) {
                continue;
            }
            if alias_seen.insert(clean.to_ascii_lowercase()) {
                bounded_aliases.push(clean.to_owned());
            }
        }
        if let Ok(entry) = HotwordEntry::new(trimmed.to_owned(), bounded_aliases) {
            entries.push(entry);
        }
    };

    for entry in dictionary_entries {
        push_entry(
            &entry.canonical,
            &entry.phonetic_aliases,
            &mut seen,
            &mut entries,
        );
    }
    for sym in repo_symbols {
        push_entry(&sym.canonical, &sym.spoken_aliases, &mut seen, &mut entries);
    }
    for filename in filenames {
        push_entry(filename, &[], &mut seen, &mut entries);
    }

    if entries.is_empty() {
        None
    } else {
        HotwordHints::new(entries).ok()
    }
}

/// Builds priority-ranked bounded [`HotwordHints`] (`<= MAX_LIVE_HOTWORDS`) using full live
/// [`RepoContext`] intelligence while preserving dictionary `phonetic_aliases` and symbol
/// `spoken_aliases`:
/// 1. Personal dictionary entries (`phonetic_aliases`)
/// 2. Live repo branch, workspace crates/packages, and repo slash commands
/// 3. Active/recent declaration symbols (`spoken_aliases`)
/// 4. Repository filenames
#[must_use]
pub fn build_hotword_hints_with_repo(
    dictionary_entries: &[DictionaryEntry],
    repo: Option<&RepoContext>,
) -> Option<HotwordHints> {
    let Some(repo_ctx) = repo else {
        return build_hotword_hints(dictionary_entries, &[], &[]);
    };

    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    let push_entry = |term: &str,
                      raw_aliases: &[String],
                      seen: &mut BTreeSet<String>,
                      entries: &mut Vec<HotwordEntry>| {
        if entries.len() >= MAX_LIVE_HOTWORDS {
            return;
        }
        let trimmed = term.trim();
        if trimmed.len() < 2 || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
            return;
        }
        let canon_lower = trimmed.to_ascii_lowercase();
        if !seen.insert(canon_lower.clone()) {
            return;
        }
        let mut alias_seen = BTreeSet::new();
        alias_seen.insert(canon_lower);
        let mut bounded_aliases = Vec::new();
        for alias in raw_aliases {
            if bounded_aliases.len() >= MAX_HOTWORD_ALIASES {
                break;
            }
            let clean = alias.trim();
            if clean.len() < 2 || clean.len() > 64 || clean.chars().any(char::is_control) {
                continue;
            }
            if alias_seen.insert(clean.to_ascii_lowercase()) {
                bounded_aliases.push(clean.to_owned());
            }
        }
        if let Ok(entry) = HotwordEntry::new(trimmed.to_owned(), bounded_aliases) {
            entries.push(entry);
        }
    };

    for entry in dictionary_entries {
        push_entry(
            &entry.canonical,
            &entry.phonetic_aliases,
            &mut seen,
            &mut entries,
        );
    }

    if let Some(branch) = repo_ctx.git_branch.as_deref() {
        push_entry(branch, &[], &mut seen, &mut entries);
        for part in branch.split(['/', '-', '_']) {
            if part.len() >= 3 && !part.bytes().all(|b| b.is_ascii_digit()) {
                push_entry(part, &[], &mut seen, &mut entries);
            }
        }
    }
    for pkg in &repo_ctx.workspace_packages {
        push_entry(pkg, &[], &mut seen, &mut entries);
    }
    for cmd in &repo_ctx.slash_commands {
        push_entry(&format!("/{cmd}"), &[], &mut seen, &mut entries);
        push_entry(cmd, &[], &mut seen, &mut entries);
    }

    for sym in &repo_ctx.symbols {
        push_entry(&sym.canonical, &sym.spoken_aliases, &mut seen, &mut entries);
    }

    for filename in &repo_ctx.filenames {
        push_entry(filename, &[], &mut seen, &mut entries);
    }

    if entries.is_empty() {
        None
    } else {
        HotwordHints::new(entries).ok()
    }
}

/// Cleans one committed clause through the engine, recording snippet use and guard violations
/// in `accum`. An empty clause gives an empty string; with no engine, or on an engine error, the
/// trimmed clause is returned as is.
#[allow(clippy::too_many_arguments)]
fn format_clause_with_engine(
    engine: Option<&mut PersistentCoreEngine>,
    session_id: u64,
    clause_seq: u64,
    raw_clause: &str,
    app_context: &AppContext,
    profile_signals: &ProfileSignalsOwned,
    code_symbols: &[String],
    accum: &mut ClauseTraceAccum,
) -> String {
    let trimmed = raw_clause.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Some(engine) = engine else {
        return trimmed.to_owned();
    };
    let scratch_id = format!("live-{session_id}-{clause_seq}");
    match engine.run_dictation_text_with_context(
        &scratch_id,
        trimmed,
        app_context,
        profile_signals,
        None,
        None,
        code_symbols,
        false,
        false,
    ) {
        Ok(reply) => {
            if reply.used_snippet_hydration {
                accum.used_snippet_hydration = true;
            }
            accum
                .guard_violations
                .extend(reply.guard_violations.iter().cloned());
            reply.clean_text.trim().to_owned()
        }
        Err(err) => {
            eprintln!("owo-ui: live clause cleanup failed, showing the raw clause: {err}");
            trimmed.to_owned()
        }
    }
}

/// Appends `src` to `dst` as 16-bit PCM clamped to `[-1, 1]`, stopping at
/// `MAX_FEEDBACK_AUDIO_SAMPLES` in total.
fn append_pcm_f32_clamped_i16(dst: &mut Vec<i16>, src: &[f32]) {
    let remaining = MAX_FEEDBACK_AUDIO_SAMPLES.saturating_sub(dst.len());
    if remaining == 0 {
        return;
    }
    for &sample in src.iter().take(remaining) {
        let clamped = sample.clamp(-1.0, 1.0);
        dst.push((clamped * f32::from(i16::MAX)) as i16);
    }
}

/// The live-pipeline worker thread: owns the audio, ASR, engine and meeting state and runs
/// `WorkerCommand`s until `Shutdown`, sending `WorkerEvent`s back. Publishes the level meter while
/// audio runs and polls for config reloads and idle RAM transitions.
fn run_pipeline_worker_loop(
    paths: AppPaths,
    shared_meter: Arc<SharedMeterBuffer>,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    cancel_token: SessionCancelToken,
) {
    let context_worker =
        ContextExtractor::new(RealContextBackend, ContextExtractorConfig::default())
            .inspect_err(|err| eprintln!("owo-ui: context extractor unavailable: {err}"))
            .ok()
            .and_then(|ex| {
                ContextWorker::spawn(ex)
                    .inspect_err(|err| eprintln!("owo-ui: context worker did not start: {err}"))
                    .ok()
            });

    let mut worker_state = PersistentWorkerState::init(&paths);
    send_while_running(
        &event_tx,
        WorkerEvent::BackendsUpdated {
            status: worker_state.backend_status.clone(),
        },
    );
    let mut feedback_worker = FeedbackRecorderWorker::spawn();

    let initial_entries = load_recent_transcript_entries(&paths, 20);
    if !initial_entries.is_empty() {
        send_while_running(
            &event_tx,
            WorkerEvent::InitialTranscriptsLoaded {
                entries: initial_entries,
            },
        );
    }

    let mut active_dictation: Option<ActiveDictationRun> = None;
    let mut active_meeting: Option<LiveMeetingSession> = None;
    let mut active_meeting_id: Option<String> = None;
    let mut last_lifecycle_poll = Instant::now();
    let mut camera_publisher = CameraDisclosurePublisher::new(paths.camera_state_path())
        .inspect_err(|err| eprintln!("owo-ui: camera disclosure publisher unavailable: {err}"))
        .ok();
    sync_camera_disclosure(
        &mut camera_publisher,
        &worker_state.speak_config.camera,
        false,
        false,
        current_unix_ms(),
    );

    loop {
        let next_cmd = if active_dictation.is_some() || active_meeting.is_some() {
            match cmd_rx.try_recv() {
                Ok(cmd) => Some(cmd),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else if worker_state.warm_audio.is_some() {
            match cmd_rx.recv_timeout(WARM_IDLE_POLL_INTERVAL) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(audio) = worker_state.warm_audio.as_mut() {
                        audio.handle_route_events();
                        audio.drain_to_preroll();
                    }
                    if last_lifecycle_poll.elapsed() >= Duration::from_secs(5) {
                        worker_state.poll_idle_ram_lifecycle();
                        last_lifecycle_poll = Instant::now();
                    }
                    None
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match cmd_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    worker_state.poll_idle_ram_lifecycle();
                    last_lifecycle_poll = Instant::now();
                    None
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };

        if let Some(cmd) = next_cmd {
            match cmd {
                WorkerCommand::StartDictation {
                    session_id,
                    command_mode,
                } => {
                    if let Some(old) = active_dictation.take() {
                        worker_state.recycle_dictation_run(old);
                    }
                    if worker_state.refresh_if_changed(&paths) {
                        send_while_running(
                            &event_tx,
                            WorkerEvent::BackendsUpdated {
                                status: worker_state.backend_status.clone(),
                            },
                        );
                    }
                    worker_state.wake_for_dictation();
                    match begin_live_dictation(
                        session_id,
                        context_worker.as_ref(),
                        &mut worker_state,
                        command_mode,
                    ) {
                        Ok((run, asr_flavor, asr_fallback_reason)) => {
                            if worker_state.backend_status.asr_flavor != asr_flavor
                                || worker_state.backend_status.asr_fallback_reason
                                    != asr_fallback_reason
                            {
                                worker_state.backend_status.asr_flavor = asr_flavor;
                                worker_state.backend_status.asr_fallback_reason =
                                    asr_fallback_reason;
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::BackendsUpdated {
                                        status: worker_state.backend_status.clone(),
                                    },
                                );
                            }
                            let observed_profile = Some(
                                app_profile_label(classify_from_context(
                                    &run.app_context,
                                    &run.profile_signals.as_borrowed(),
                                ))
                                .to_owned(),
                            );
                            let observed_repo = run
                                .extracted_context
                                .as_ref()
                                .and_then(|c| c.repo_context.as_ref())
                                .and_then(|r| r.repo_root.file_name())
                                .and_then(|n| n.to_str())
                                .map(ToOwned::to_owned);
                            send_while_running(
                                &event_tx,
                                WorkerEvent::ContextObserved {
                                    active_profile: observed_profile,
                                    active_repo: observed_repo,
                                },
                            );
                            active_dictation = Some(run);
                            send_while_running(
                                &event_tx,
                                WorkerEvent::MicrophoneActive { session_id },
                            );
                        }
                        Err(DictationStartError::Aborted(reason)) => {
                            send_while_running(
                                &event_tx,
                                WorkerEvent::DictationAborted { session_id, reason },
                            );
                        }
                        Err(DictationStartError::Failed(reason)) => {
                            eprintln!("owo-ui: dictation start failed: {reason}");
                            send_while_running(
                                &event_tx,
                                WorkerEvent::DictationFailed { session_id, reason },
                            );
                        }
                    }
                }
                WorkerCommand::UpgradeToCommandMode { session_id } => {
                    if let Some(run) = active_dictation.as_mut()
                        && run.session_id == session_id
                    {
                        run.command_mode = true;
                        run.clause_formatter = ProgressiveClauseFormatter::new();
                    }
                }
                WorkerCommand::CommitDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(run) = active_dictation.take()
                    {
                        if cancel_token.is_cancelled(session_id) {
                            worker_state.recycle_dictation_run(run);
                            shared_meter.clear();
                            send_while_running(&event_tx, cancelled_dictation_event(session_id));
                        } else {
                            if worker_state.refresh_if_changed(&paths) {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::BackendsUpdated {
                                        status: worker_state.backend_status.clone(),
                                    },
                                );
                            }
                            worker_state.record_activity();
                            let outcome = finish_live_dictation(
                                run,
                                &mut worker_state,
                                &paths,
                                &shared_meter,
                                &feedback_worker,
                                &event_tx,
                                &cancel_token,
                            );
                            send_while_running(&event_tx, outcome);
                        }
                    }
                }
                WorkerCommand::CancelDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(run) = active_dictation.take()
                    {
                        worker_state.recycle_dictation_run(run);
                        shared_meter.clear();
                    }
                }
                WorkerCommand::StartMeeting => {
                    if active_meeting.is_none() {
                        worker_state.refresh_if_changed(&paths);
                        if let Some(mut warm) = worker_state.warm_audio.take() {
                            warm.stop();
                        }
                        match begin_live_meeting(&paths, &worker_state.speak_config) {
                            Ok((session, record_id)) => {
                                active_meeting = Some(session);
                                active_meeting_id = Some(record_id.clone());
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingStarted { record_id },
                                );
                            }
                            Err(reason) => {
                                eprintln!("owo-ui: meeting start failed: {reason}");
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingFailed { reason },
                                );
                            }
                        }
                    }
                }
                WorkerCommand::StopMeeting => {
                    if let Some(mut session) = active_meeting.take() {
                        let record_id = active_meeting_id.take().unwrap_or_default();
                        match session.stop() {
                            Ok(events) => {
                                for ev in events {
                                    if let MeetingEvent::SegmentCommitted { segment, .. } = ev {
                                        send_while_running(
                                            &event_tx,
                                            WorkerEvent::MeetingSegmentCommitted {
                                                timestamp_ms: segment.start_ms,
                                                speaker: segment.speaker.to_speaker_label(),
                                                text: segment.text().to_owned(),
                                            },
                                        );
                                    }
                                }
                                let dropped_samples = session.stats().ch1_dropped_samples;
                                if dropped_samples > 0 {
                                    eprintln!(
                                        "owo-ui: meeting tap dropped {dropped_samples} samples"
                                    );
                                }
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingStopped {
                                        record_id,
                                        dropped_samples,
                                    },
                                );
                            }
                            Err(err) => {
                                let reason = format!(
                                    "meeting stop failed, the record may be incomplete: {err}"
                                );
                                eprintln!("owo-ui: {reason}");
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingFailed { reason },
                                );
                            }
                        }
                    }
                }
                WorkerCommand::CopyLastTranscript { record_id } => {
                    if let Some(id) = record_id
                        && let Err(err) = copy_transcript_to_pasteboard(&paths, &id)
                    {
                        let reason = format!("copying the transcript failed: {err}");
                        eprintln!("owo-ui: {reason}");
                        send_while_running(
                            &event_tx,
                            WorkerEvent::TranscriptActionFailed { reason },
                        );
                    }
                }
                WorkerCommand::FlagLastDictation { record_id } => {
                    feedback_worker.send(FeedbackJob::FlagLastDictation {
                        feedback_dir: paths.feedback_dir(),
                        trace_id: record_id,
                        reply_tx: event_tx.clone(),
                    });
                }
                WorkerCommand::Shutdown => {
                    if let Some(mut run) = active_dictation.take() {
                        run.audio.stop();
                        run.asr_session.cancel();
                    }
                    if let Some(mut warm) = worker_state.warm_audio.take() {
                        warm.stop();
                    }
                    if let Some(mut session) = active_meeting.take()
                        && let Err(err) = session.stop()
                    {
                        eprintln!("owo-ui: meeting stop at shutdown failed: {err}");
                    }
                    drop(camera_publisher.take());
                    feedback_worker.shutdown();
                    break;
                }
            }
        }

        let mut drain_failure = None;
        if let Some(run) = active_dictation.as_mut() {
            run.audio.handle_route_events();
            let captured_audio = &mut run.captured_audio_16k;
            let drained =
                drain_dsp_frames_into_asr(&mut run.audio.dsp, &mut run.asr_session, |frame| {
                    if let Some(audio_buf) = captured_audio.as_mut() {
                        append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
                    }
                });
            drain_failure = drained.err();
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);

            if drain_failure.is_none() && !run.command_mode && run.progressive_enabled {
                let committed_clauses = run.asr_session.committed_clauses_snapshot();
                for (seq, raw_clause) in committed_clauses {
                    let session_id = run.session_id;
                    let app_ctx = &run.app_context;
                    let signals = &run.profile_signals;
                    let symbols = &run.code_symbols;
                    let mut clause_formatted_out: Option<String> = None;
                    if let Some(live_text) =
                        run.clause_formatter.push_clause(seq, &raw_clause, |chunk| {
                            let formatted = format_clause_with_engine(
                                worker_state.engine.as_mut(),
                                session_id,
                                seq,
                                chunk,
                                app_ctx,
                                signals,
                                symbols,
                                &mut run.clause_trace_accum,
                            );
                            clause_formatted_out = Some(formatted.clone());
                            formatted
                        })
                        && !live_text.is_empty()
                    {
                        if let Some(formatted_clause) = clause_formatted_out {
                            run.progressive_clauses.push(ProgressiveClauseTrace {
                                seq,
                                raw_clause: raw_clause.clone(),
                                formatted_clause,
                            });
                        }
                        worker_state.record_activity();
                        send_while_running(
                            &event_tx,
                            WorkerEvent::DictationPartial {
                                session_id,
                                live_text,
                            },
                        );
                    }
                }
            }
        }

        if let Some(reason) = drain_failure
            && let Some(run) = active_dictation.take()
        {
            eprintln!("owo-ui: live dictation failed: {reason}");
            let session_id = run.session_id;
            worker_state.recycle_dictation_run(run);
            shared_meter.clear();
            send_while_running(
                &event_tx,
                WorkerEvent::DictationFailed { session_id, reason },
            );
        }

        if let Some(session) = active_meeting.as_mut() {
            match session.step() {
                Ok(events) => {
                    for ev in events {
                        match ev {
                            MeetingEvent::AudioCapturePermissionDenied { .. } => {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingAudioCaptureDenied,
                                );
                            }
                            MeetingEvent::SegmentCommitted { segment, .. } => {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingSegmentCommitted {
                                        timestamp_ms: segment.start_ms,
                                        speaker: segment.speaker.to_speaker_label(),
                                        text: segment.text().to_owned(),
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
                Err(err) => {
                    if let Err(stop_err) = session.stop() {
                        eprintln!("owo-ui: meeting stop after a failed step failed: {stop_err}");
                    }
                    active_meeting = None;
                    active_meeting_id = None;
                    let reason = format!("meeting recording failed: {err}");
                    eprintln!("owo-ui: {reason}");
                    send_while_running(&event_tx, WorkerEvent::MeetingFailed { reason });
                }
            }
        }

        sync_camera_disclosure(
            &mut camera_publisher,
            &worker_state.speak_config.camera,
            active_dictation.is_some(),
            active_meeting.is_some(),
            current_unix_ms(),
        );

        if active_dictation.is_some() || active_meeting.is_some() {
            thread::sleep(AUDIO_POLL_SLEEP);
        }
    }
}

/// Synchronizes the virtual camera disclosure state publisher from live worker state, logging
/// errors without interrupting audio capture.
fn sync_camera_disclosure<N: DarwinNotifier>(
    publisher: &mut Option<CameraDisclosurePublisher<N>>,
    config: &owo_core::CameraConfig,
    is_dictating: bool,
    is_recording: bool,
    now_unix_ms: u64,
) {
    if let Some(pub_state) = publisher.as_mut()
        && let Err(err) = pub_state.sync(config, is_dictating, is_recording, now_unix_ms)
    {
        eprintln!("owo-ui: camera disclosure state sync failed: {err}");
    }
}

/// Why a dictation did not start.
enum DictationStartError {
    /// Context extraction aborted the dictation on a security gate; the message is shown to the user.
    Aborted(String),
    /// The microphone or ASR could not start; the message is shown to the user.
    Failed(String),
}

/// Starts a dictation: makes sure capture is live first so early speech is kept, extracts focus
/// context, opens the ASR session, and feeds it the pre-roll snapshot plus audio buffered during
/// extraction.
///
/// Returns the run with the ASR flavor and fallback reason, or a [`DictationStartError`]. The
/// warm audio pipeline is handed back on failure.
fn begin_live_dictation(
    session_id: u64,
    context_worker: Option<&ContextWorker>,
    worker_state: &mut PersistentWorkerState,
    command_mode: bool,
) -> Result<(ActiveDictationRun, LiveAsrFlavor, Option<String>), DictationStartError> {
    let now_ms = now_unix_ms();
    let preroll_ms = clamp_preroll_ms(worker_state.speak_config.runtime.dictation.pre_roll_ms);
    let progressive_enabled = worker_state
        .speak_config
        .runtime
        .dictation
        .progressive_pause_cleanup;
    let capture_feedback_audio = worker_state.speak_config.runtime.feedback.enabled
        && worker_state.speak_config.runtime.feedback.capture_audio;
    let vad_aggressiveness = worker_state.speak_config.audio.vad_aggressiveness;

    // Capture must be live before the slow Accessibility extraction so early speech is not clipped.
    let warm_audio = match worker_state.warm_audio.take() {
        Some(mut warm) if warm.vad_aggressiveness != vad_aggressiveness => {
            warm.stop();
            None
        }
        other => other,
    };
    let (mut audio, preroll_snapshot) = if let Some(mut warm) = warm_audio {
        warm.handle_route_events();
        match warm.supervisor.begin_dictation() {
            Ok(None) => {}
            Ok(Some(session)) => match DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(build_earshot_vad(vad_aggressiveness)),
                session.meter_producer,
            ) {
                Ok(dsp) => {
                    warm.dsp = dsp;
                    warm.meter_consumer = session.meter_consumer;
                }
                Err(err) => {
                    let reason = format!("DSP worker init failed: {err}");
                    return Err(worker_state.fail_dictation_start(warm, reason));
                }
            },
            Err(err) => {
                let reason = format!("microphone capture failed: {err}");
                return Err(worker_state.fail_dictation_start(warm, reason));
            }
        }
        warm.drain_to_preroll();
        let snap = warm.dsp.snapshot_preroll(preroll_ms).ok();
        warm.dsp.clear_vad_accum();
        (warm, snap)
    } else {
        let mut fresh = WarmAudioPipeline::open_always_warm(vad_aggressiveness)
            .map_err(DictationStartError::Failed)?;
        if let Err(err) = fresh.supervisor.begin_dictation() {
            let reason = format!("microphone capture failed: {err}");
            return Err(worker_state.fail_dictation_start(fresh, reason));
        }
        (fresh, None)
    };

    let mic_stats_at_start = audio.dsp.transfer_stats();
    let mic_dropped_at_start = mic_stats_at_start.dropped_samples();

    // Audio keeps buffering in the transfer ring while the context extracts.
    let s0_started = Instant::now();
    let extracted_context = if let Some(worker) = context_worker {
        match worker.extract_at(now_ms) {
            Ok(ctx) => Some(ctx),
            Err(ContextExtractError::Aborted(abort)) => {
                audio.end_capture();
                audio.dsp.reset();
                worker_state.warm_audio = Some(audio);
                return Err(DictationStartError::Aborted(format!("{abort:?}")));
            }
            Err(ContextExtractError::Failed(_)) => None,
        }
    } else {
        None
    };
    let s0_context_ms = u64::try_from(s0_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let fallback_focus = if extracted_context.is_none() {
        RealFocusProbeBackend
            .probe_security_and_focus()
            .ok()
            .map(|live| live.focus)
    } else {
        None
    };

    let app_context = extracted_context
        .as_ref()
        .map(|ctx| ctx.app_context.clone())
        .unwrap_or_else(|| AppContext {
            bundle_id: "com.apple.TextEdit".to_owned(),
            app_name: "Unknown".to_owned(),
            tone: ToneProfile::Structured,
            selected_text: None,
            surrounding_context: None,
            is_secure_field: false,
        });

    let repo_ref = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.repo_context.as_ref());

    let mut code_symbols: Vec<String> = Vec::new();
    if let Some(repo) = repo_ref {
        for cmd in &repo.slash_commands {
            code_symbols.push(format!("/{cmd}"));
        }
        for pkg in &repo.workspace_packages {
            code_symbols.push(pkg.clone());
        }
        for sym in &repo.symbols {
            code_symbols.push(sym.canonical.clone());
        }
        for fname in &repo.filenames {
            code_symbols.push(fname.clone());
        }
    }

    let profile_signals = extracted_context
        .as_ref()
        .map(|ctx| ProfileSignalsOwned {
            browser_host: ctx.browser_host.clone(),
            ax_subrole: ctx.subrole.clone(),
            ax_placeholder: ctx.placeholder.as_ref().map(|p| p.expose().to_owned()),
            coding_agent_process: ctx.active_coding_agent.clone(),
            repo_branch: ctx.repo_context.as_ref().and_then(|r| r.git_branch.clone()),
            repo_name: ctx.repo_context.as_ref().and_then(|r| r.repo_name.clone()),
            active_file: ctx
                .repo_context
                .as_ref()
                .and_then(|r| r.active_file.clone()),
        })
        .unwrap_or_default();
    let cursor_before = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_before.as_ref())
        .map(|s| s.expose().to_owned());
    let cursor_after = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_after.as_ref())
        .map(|s| s.expose().to_owned());

    let (shared_asr, asr_flavor, asr_fallback_reason) = match worker_state.get_or_open_asr_backend()
    {
        Ok(res) => res,
        Err(reason) => return Err(worker_state.fail_dictation_start(audio, reason)),
    };

    let progressive_cfg = build_progressive_config(
        worker_state.speak_config.runtime.dictation.vad_pause_ms,
        build_hotword_hints_with_repo(&worker_state.dictionary_entries, repo_ref),
    );
    let mut asr_session = match ProgressiveAsrSession::start(Box::new(shared_asr), progressive_cfg)
    {
        Ok(session) => session,
        Err(err) => {
            let reason = format!("ASR session init failed: {err}");
            return Err(worker_state.fail_dictation_start(audio, reason));
        }
    };

    let mut captured_audio_16k = capture_feedback_audio.then(|| Zeroizing::new(Vec::new()));

    if let Some(ref preroll) = preroll_snapshot
        && !preroll.samples.is_empty()
    {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, preroll.samples.expose());
        }
        let mut preroll_vad = build_earshot_vad(vad_aggressiveness);
        let injected = inject_preroll_snapshot_into_asr(
            preroll,
            &mut preroll_vad,
            &mut asr_session,
            HostTimeBase::system(),
        );
        if let Err(reason) = injected {
            asr_session.cancel();
            return Err(worker_state.fail_dictation_start(audio, reason));
        }
    }
    let drained = drain_dsp_frames_into_asr(&mut audio.dsp, &mut asr_session, |frame| {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
        }
    });
    if let Err(reason) = drained {
        asr_session.cancel();
        return Err(worker_state.fail_dictation_start(audio, reason));
    }

    Ok((
        ActiveDictationRun {
            session_id,
            audio,
            asr_session,
            extracted_context,
            fallback_focus,
            app_context,
            code_symbols,
            profile_signals,
            cursor_before,
            cursor_after,
            clause_formatter: ProgressiveClauseFormatter::new(),
            progressive_enabled,
            command_mode,
            started_unix_ms: now_ms,
            started_instant: Instant::now(),
            s0_context_ms,
            progressive_clauses: Vec::new(),
            clause_trace_accum: ClauseTraceAccum::default(),
            captured_audio_16k,
            mic_stats_at_start,
            mic_dropped_at_start,
        },
        asr_flavor,
        asr_fallback_reason,
    ))
}

/// Empty text after clauses passed the pre-ASR speech gate, with nothing removed by the post-ASR
/// filter, is a backend failure surfaced as an error; otherwise it is plain silence or noise.
fn empty_transcript_event(session_id: u64, metrics: &owo_asr::AsrMetrics) -> WorkerEvent {
    let post_asr_filtered = metrics.diagnostic_flags.iter().any(|flag| {
        !matches!(
            flag,
            owo_asr::FilterDiagnosticFlag::SilenceGated
                | owo_asr::FilterDiagnosticFlag::NonSpeechGated
        )
    });
    if metrics.clauses_dispatched == 0 || post_asr_filtered {
        return WorkerEvent::DictationEmpty { session_id };
    }
    WorkerEvent::DictationFailed {
        session_id,
        reason: format!(
            "speech detected but ASR returned no text ({} clause(s))",
            metrics.clauses_dispatched
        ),
    }
}

/// Ends a dictation: captures the post-release audio tail, finishes the ASR session, then
/// runs voice commands, cleanup, paste and the feedback hand-off.
///
/// Returns the `WorkerEvent` that reports the outcome (committed, empty, aborted or failed).
/// When the mic ring dropped samples during the dictation, `MicAudioDropped` goes out first.
fn finish_live_dictation(
    mut run: ActiveDictationRun,
    worker_state: &mut PersistentWorkerState,
    paths: &AppPaths,
    shared_meter: &SharedMeterBuffer,
    feedback_worker: &FeedbackRecorderWorker,
    event_tx: &mpsc::Sender<WorkerEvent>,
    cancel_token: &SessionCancelToken,
) -> WorkerEvent {
    let session_id = run.session_id;
    let s1_audio_ms = u64::try_from(run.started_instant.elapsed().as_millis()).unwrap_or(u64::MAX);

    let tail = capture_post_release_tail(
        &mut run.audio.dsp,
        &mut run.asr_session,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        AUDIO_POLL_SLEEP,
        || {
            if let Err(err) = run.audio.supervisor.end_dictation() {
                eprintln!("owo-ui: ending dictation capture failed: {err}");
            }
        },
        |step| {
            if cancel_token.is_cancelled(session_id) {
                return false;
            }
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);
            thread::sleep(step);
            !cancel_token.is_cancelled(session_id)
        },
    );
    shared_meter.clear();
    if cancel_token.is_cancelled(session_id) {
        worker_state.recycle_dictation_run(run);
        return cancelled_dictation_event(session_id);
    }
    let mic_dropped = mic_drops_since(
        &run.mic_stats_at_start,
        run.mic_dropped_at_start,
        &run.audio.dsp.transfer_stats(),
    );
    if mic_dropped > 0 {
        eprintln!("owo-ui: dictation mic dropped {mic_dropped} samples");
        send_while_running(
            event_tx,
            WorkerEvent::MicAudioDropped {
                dropped_samples: mic_dropped,
            },
        );
    }
    if let Err(reason) = tail {
        worker_state.recycle_dictation_run(run);
        return WorkerEvent::DictationFailed { session_id, reason };
    }

    worker_state.warm_audio = Some(run.audio);

    let s2_started = Instant::now();
    let transcript = match run.asr_session.finalize() {
        Ok(t) => t,
        Err(err) => {
            if matches!(
                err,
                AsrError::BackendUnavailable {
                    backend: "owo-core.xpc",
                    ..
                }
            ) {
                worker_state.drop_xpc_clients();
            }
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("ASR finalize failed: {err}"),
            };
        }
    };
    let s2_asr_ms = u64::try_from(s2_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }

    let raw_text = transcript.full_text().expose().trim().to_owned();
    if raw_text.is_empty() {
        return empty_transcript_event(session_id, &transcript.metrics);
    }

    let focus = run
        .extracted_context
        .as_ref()
        .map(|ctx| ctx.focus_snapshot.clone())
        .or(run.fallback_focus.clone())
        .or_else(|| {
            RealFocusProbeBackend
                .probe_security_and_focus()
                .ok()
                .map(|live| live.focus)
        });

    match parse_voice_command(&raw_text) {
        Some(VoiceCommand::UndoLastDictation) => {
            return handle_voice_undo(session_id, worker_state, focus.as_ref());
        }
        Some(VoiceCommand::TeachSelection) => {
            let selected = run
                .app_context
                .selected_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            return match selected {
                Some(term) => handle_voice_teach_word(session_id, &term, worker_state, paths),
                None => WorkerEvent::DictationAborted {
                    session_id,
                    reason: "no selected text to teach".to_owned(),
                },
            };
        }
        Some(VoiceCommand::TeachWord { term }) => {
            return handle_voice_teach_word(session_id, &term, worker_state, paths);
        }
        Some(VoiceCommand::RephraseLast { .. }) | None => {}
    }

    if worker_state.engine.is_none() {
        let (engine, backend_status) = build_persistent_engine(
            paths,
            &worker_state.key_provider,
            &worker_state.speak_config,
        );
        worker_state.engine = engine;
        worker_state.backend_status = backend_status;
    }
    if worker_state.engine.is_none() {
        let reason = worker_state
            .backend_status
            .cleanup_fallback_reason
            .clone()
            .filter(|r| r.starts_with("owo-core.xpc unavailable"))
            .unwrap_or_else(|| {
                "encrypted transcript store or dictation pipeline unavailable".to_owned()
            });
        return WorkerEvent::DictationFailed { session_id, reason };
    }

    let record_id = format!("dict-{}", run.started_unix_ms);

    // Command Mode with no selection rewrites the last injection (undo, then re-paste).
    let has_selection = run
        .app_context
        .selected_text
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let mut effective_app_context = run.app_context.clone();
    let mut effective_command_mode = run.command_mode;
    let mut effective_raw_text = raw_text.clone();
    let mut undo_before_reinject: Option<LastInjection> = None;

    if let Some((instruction, last)) = resolve_no_selection_command_target(
        &raw_text,
        run.command_mode,
        has_selection,
        worker_state.last_injection.as_ref(),
    ) {
        let capped_last: String = last.text.chars().take(MAX_CONTEXT_CHARS).collect();
        effective_app_context.selected_text = Some(capped_last);
        effective_command_mode = true;
        effective_raw_text = instruction;
        undo_before_reinject = Some(last);
    }

    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }

    let s3_started = Instant::now();
    let (
        final_text,
        cleanup_input,
        cleanup_output,
        execution_path,
        guard_violations,
        used_snippet_hydration,
    ) = if should_use_progressive_tail_finalize(
        effective_command_mode,
        run.progressive_enabled,
        run.clause_formatter.ingested_count(),
        &effective_raw_text,
    ) {
        let app_ctx = &effective_app_context;
        let signals = &run.profile_signals;
        let symbols = &run.code_symbols;
        let combined = run
            .clause_formatter
            .finalize_tail(&effective_raw_text, |tail| {
                format_clause_with_engine(
                    worker_state.engine.as_mut(),
                    session_id,
                    u64::MAX,
                    tail,
                    app_ctx,
                    signals,
                    symbols,
                    &mut run.clause_trace_accum,
                )
            });
        let stitched = if run.cursor_before.is_some() || run.cursor_after.is_some() {
            stitch_at_caret(
                &combined,
                run.cursor_before.as_deref(),
                run.cursor_after.as_deref(),
            )
        } else {
            combined
        };
        let trimmed = stitched.trim().to_owned();
        let used_snip = run.clause_trace_accum.used_snippet_hydration;
        let c_in = (!used_snip).then(|| raw_text.clone());
        let c_out = (!used_snip).then(|| trimmed.clone());
        (
            trimmed,
            c_in,
            c_out,
            "progressive_clauses".to_owned(),
            std::mem::take(&mut run.clause_trace_accum.guard_violations),
            used_snip,
        )
    } else {
        let Some(engine) = worker_state.engine.as_mut() else {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: "encrypted transcript store or dictation pipeline unavailable".to_owned(),
            };
        };
        match engine.run_dictation_text_with_context(
            &record_id,
            &effective_raw_text,
            &effective_app_context,
            &run.profile_signals,
            run.cursor_before.as_deref(),
            run.cursor_after.as_deref(),
            &run.code_symbols,
            effective_command_mode,
            false,
        ) {
            Ok(reply) => (
                reply.clean_text.trim().to_owned(),
                reply.cleanup_input.clone(),
                reply.cleanup_output.clone(),
                reply.execution_path.clone(),
                reply.guard_violations.clone(),
                reply.used_snippet_hydration,
            ),
            Err(err) => {
                // The remote cleanup maps transport failures to `BackendUnavailable`.
                if matches!(err, XpcCoreError::Llm(LlmError::BackendUnavailable { .. })) {
                    worker_state.drop_xpc_clients();
                }
                return WorkerEvent::DictationFailed {
                    session_id,
                    reason: format!("dictation cleanup failed: {err}"),
                };
            }
        }
    };
    let s3_cleanup_ms = u64::try_from(s3_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }
    if final_text.is_empty() {
        return WorkerEvent::DictationEmpty { session_id };
    }

    let active_profile = classify_profile_with_agent(
        &effective_app_context.bundle_id,
        run.profile_signals.browser_host.as_deref(),
        run.profile_signals.ax_subrole.as_deref(),
        run.profile_signals.ax_placeholder.as_deref(),
        run.profile_signals.coding_agent_process.as_deref(),
    );

    // shortcut: dictated text stays on the clipboard so Cmd+V works after the paste; only
    // OWO_SPEAK_RESTORE_CLIPBOARD=1 restores the prior clipboard, upgrade to a preferences toggle.
    let keep_on_clipboard =
        std::env::var("OWO_SPEAK_RESTORE_CLIPBOARD").ok().as_deref() != Some("1");
    let injection_cfg = InjectionConfig {
        restore_clipboard: !keep_on_clipboard,
        modifier_settle_ms: 35,
        terminal_multiline_shift_return: active_profile == AppProfile::AgentPrompt
            && worker_state
                .speak_config
                .runtime
                .dictation
                .agent_multiline_shift_return,
        ..InjectionConfig::default()
    };

    let mut delivery = "Saved locally".to_owned();
    let mut injection_outcome = InjectionOutcomeKind::NothingToInject;
    let mut resolved_focus: Option<FocusSnapshot> = None;
    let focused_subrole = run
        .extracted_context
        .as_ref()
        .and_then(|ctx| ctx.subrole.clone());
    let mut injected_target: Option<(String, i32)> = None;

    let s4_started = Instant::now();
    let injector = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    );
    if let Err(err) = &injector {
        eprintln!("owo-ui: text injector unavailable: {err}");
        delivery = format!("Saved locally (paste unavailable: {err})");
    }
    if let Ok(mut injector) = injector {
        if let Some(focus) = focus {
            resolved_focus = Some(focus.clone());
            if let Some(ref prev) = undo_before_reinject {
                if cancel_token.is_cancelled(session_id) {
                    return cancelled_dictation_event(session_id);
                }
                if let Err(err) =
                    injector.undo_last_injection(prev.is_terminal, prev.char_count, &focus)
                {
                    eprintln!("owo-ui: undoing the previous injection failed: {err}");
                }
            }
            let inject_res = match run_if_not_cancelled(session_id, cancel_token, || {
                injector.inject(&final_text, &focus)
            }) {
                Ok(res) => res,
                Err(ev) => return ev,
            };
            match inject_res {
                Ok(InjectionResult::Aborted(abort)) => {
                    return WorkerEvent::DictationAborted {
                        session_id,
                        reason: format!("injection aborted: {abort:?}"),
                    };
                }
                Ok(InjectionResult::InsertedDirectAx) => {
                    injection_outcome = InjectionOutcomeKind::InsertedDirectAx;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    if keep_on_clipboard {
                        delivery = copy_for_user(
                            &final_text,
                            "Pasted at cursor (AX) + copied to clipboard",
                        );
                    } else {
                        delivery = "Pasted at cursor (AX)".to_owned();
                    }
                }
                Ok(InjectionResult::PastedAndRestored) => {
                    injection_outcome = InjectionOutcomeKind::PastedAndRestored;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = "Pasted at cursor (Cmd+V, clipboard restored)".to_owned();
                }
                Ok(InjectionResult::PastedWithoutRestore { .. }) => {
                    injection_outcome = InjectionOutcomeKind::PastedWithoutRestore;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = if keep_on_clipboard {
                        copy_for_user(
                            &final_text,
                            "Pasted at cursor (Cmd+V) + copied to clipboard",
                        )
                    } else {
                        "Pasted at cursor (Cmd+V) + copied to clipboard".to_owned()
                    };
                }
                Ok(InjectionResult::TypedUnicodeChunks { .. }) => {
                    injection_outcome = InjectionOutcomeKind::TypedUnicodeChunks;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = if keep_on_clipboard {
                        copy_for_user(&final_text, "Typed at cursor + copied to clipboard")
                    } else {
                        "Typed at cursor + copied to clipboard".to_owned()
                    };
                }
                Ok(InjectionResult::NothingToInject) => {
                    injection_outcome = InjectionOutcomeKind::NothingToInject;
                    delivery = "Nothing to inject after sanitization".to_owned();
                }
                Ok(InjectionResult::FocusChanged(mismatch)) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    match classify_focus_mismatch(&mismatch) {
                        FocusMismatchRecovery::RetrySameApp => {
                            if let Ok(live) = RealFocusProbeBackend.probe_security_and_focus() {
                                if cancel_token.is_cancelled(session_id) {
                                    return cancelled_dictation_event(session_id);
                                }
                                if verify_focus_same_app(&focus, &live.focus).is_err() {
                                    injection_outcome =
                                        InjectionOutcomeKind::CopiedFallbackFocusChanged;
                                    delivery = copy_for_user(
                                        &final_text,
                                        "Copied to clipboard (focus changed)",
                                    );
                                } else {
                                    if let Some(ref prev) = undo_before_reinject
                                        && let Err(err) = injector
                                            .undo_last_injection_same_app_retry(
                                                prev.is_terminal,
                                                prev.char_count,
                                                &focus,
                                            )
                                    {
                                        eprintln!(
                                            "owo-ui: undoing the previous injection failed: {err}"
                                        );
                                    }
                                    let retry_res =
                                        match run_if_not_cancelled(session_id, cancel_token, || {
                                            injector.inject_same_app_retry(&final_text, &focus)
                                        }) {
                                            Ok(res) => res,
                                            Err(ev) => return ev,
                                        };
                                    match retry_res {
                                        Ok(InjectionResult::Aborted(abort)) => {
                                            return WorkerEvent::DictationAborted {
                                                session_id,
                                                reason: format!("injection aborted: {abort:?}"),
                                            };
                                        }
                                        Err(MacOsError::Accessibility { status }) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                                            prompt_accessibility_once(status);
                                            delivery = copy_for_user(
                                                &final_text,
                                                accessibility_fallback_message(status),
                                            );
                                        }
                                        Ok(InjectionResult::FocusChanged(_)) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackFocusChanged;
                                            delivery =
                                                copy_for_user(&final_text, "Copied to clipboard");
                                        }
                                        Err(_) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackError;
                                            delivery =
                                                copy_for_user(&final_text, "Copied to clipboard");
                                        }
                                        Ok(retry_ok) => {
                                            resolved_focus = Some(live.focus.clone());
                                            injection_outcome = match retry_ok {
                                                InjectionResult::InsertedDirectAx => {
                                                    InjectionOutcomeKind::InsertedDirectAx
                                                }
                                                InjectionResult::PastedAndRestored => {
                                                    InjectionOutcomeKind::PastedAndRestored
                                                }
                                                InjectionResult::PastedWithoutRestore {
                                                    ..
                                                } => InjectionOutcomeKind::PastedWithoutRestore,
                                                InjectionResult::TypedUnicodeChunks { .. } => {
                                                    InjectionOutcomeKind::TypedUnicodeChunks
                                                }
                                                _ => InjectionOutcomeKind::NothingToInject,
                                            };
                                            injected_target =
                                                Some((focus.bundle_id.clone(), focus.pid));
                                            if keep_on_clipboard {
                                                delivery = copy_for_user(
                                                    &final_text,
                                                    "Pasted at cursor + copied to clipboard",
                                                );
                                            } else {
                                                delivery = "Pasted at cursor".to_owned();
                                            }
                                        }
                                    }
                                }
                            } else {
                                if cancel_token.is_cancelled(session_id) {
                                    return cancelled_dictation_event(session_id);
                                }
                                injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
                                delivery = copy_for_user(&final_text, "Copied to clipboard");
                            }
                        }
                        FocusMismatchRecovery::CopyToClipboard => {
                            injection_outcome = InjectionOutcomeKind::CopiedFallbackFocusChanged;
                            delivery =
                                copy_for_user(&final_text, "Copied to clipboard (focus changed)");
                        }
                    }
                }
                Err(MacOsError::Accessibility { status }) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                    prompt_accessibility_once(status);
                    delivery = copy_for_user(&final_text, accessibility_fallback_message(status));
                }
                Err(err) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackError;
                    delivery = copy_for_user(
                        &final_text,
                        &format!("Copied to clipboard (paste fallback: {err})"),
                    );
                }
            }
        } else {
            if cancel_token.is_cancelled(session_id) {
                return cancelled_dictation_event(session_id);
            }
            injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
            delivery = copy_for_user(&final_text, "Copied to clipboard (no focused window)");
        }
    }
    let s4_inject_ms = u64::try_from(s4_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    if let Some((bundle_id, pid)) = injected_target {
        worker_state.last_injection = Some(LastInjection::new(
            final_text.clone(),
            bundle_id,
            pid,
            now_unix_ms(),
        ));
    }
    if let Some(engine) = worker_state.engine.as_ref()
        && let Err(err) =
            engine.save_preformatted_dictation(&record_id, &final_text, &effective_app_context)
    {
        return WorkerEvent::DictationFailed {
            session_id,
            reason: format!("encrypted transcript save failed: {err}"),
        };
    }

    // Feedback persistence and the edit watcher run on a background thread to keep them off the paste path.
    if worker_state.speak_config.runtime.feedback.enabled {
        let paste_completed_unix_ms = now_unix_ms();
        let security = FeedbackSecurityContext {
            is_secure_field: run.app_context.is_secure_field,
            focused_subrole: focused_subrole.clone(),
            bundle_id: run.app_context.bundle_id.clone(),
            contains_hydrated_snippet: used_snippet_hydration,
        };
        let trace = FeedbackTrace {
            payload_version: FEEDBACK_SCHEMA_VERSION,
            trace_id: record_id.clone(),
            created_at_unix_ms: run.started_unix_ms,
            app_bundle_id: run.app_context.bundle_id.clone(),
            app_name: run.app_context.app_name.clone(),
            raw_asr: raw_text,
            progressive_clauses: run.progressive_clauses,
            cleanup_input,
            cleanup_output,
            final_text: final_text.clone(),
            execution_path,
            guard_violations,
            latencies_ms: StageLatenciesMs {
                s0_context_ms: run.s0_context_ms,
                s1_audio_ms,
                s2_asr_ms,
                s3_cleanup_ms,
                s4_inject_ms,
                total_release_to_paste_ms: s2_asr_ms
                    .saturating_add(s3_cleanup_ms)
                    .saturating_add(s4_inject_ms),
            },
            injection_outcome,
            post_paste: None,
            flagged: false,
            flag_note: None,
            has_audio: false,
            gold_label: None,
            label_tags: Vec::new(),
        };
        feedback_worker.send(FeedbackJob::RecordAndWatch(Box::new(RecordFeedbackJob {
            feedback_dir: paths.feedback_dir(),
            vocab_dir: paths.vocab_dir.clone(),
            settings: worker_state.speak_config.runtime.feedback.clone(),
            trace,
            security,
            audio_pcm16: run.captured_audio_16k.take(),
            focus: resolved_focus,
            focused_subrole,
            paste_completed_unix_ms,
        })));
    }

    WorkerEvent::DictationCommitted {
        session_id,
        record_id: Some(record_id),
        clean_text: final_text,
        delivery,
    }
}

/// Undoes the last injection (backspaces in a terminal, Cmd+Z elsewhere) and reports it.
///
/// Empty when nothing was injected; aborted when there is no focused window or focus changed.
/// Fails when the injector or the undo fails.
fn handle_voice_undo(
    session_id: u64,
    worker_state: &mut PersistentWorkerState,
    focus: Option<&FocusSnapshot>,
) -> WorkerEvent {
    let Some(last) = worker_state.last_injection.take() else {
        return WorkerEvent::DictationEmpty { session_id };
    };
    let Some(focus) = focus else {
        return WorkerEvent::DictationAborted {
            session_id,
            reason: "no focused window for undo".to_owned(),
        };
    };
    let injection_cfg = InjectionConfig {
        modifier_settle_ms: 35,
        ..InjectionConfig::default()
    };
    let Ok(mut injector) = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    ) else {
        return WorkerEvent::DictationFailed {
            session_id,
            reason: "text injector unavailable for undo".to_owned(),
        };
    };

    let strategy = last.undo_strategy();
    match injector.undo_last_injection(last.is_terminal, last.char_count, focus) {
        Ok(InjectionResult::Aborted(abort)) => WorkerEvent::DictationAborted {
            session_id,
            reason: format!("undo aborted: {abort:?}"),
        },
        Ok(InjectionResult::FocusChanged(_)) => WorkerEvent::DictationAborted {
            session_id,
            reason: "undo aborted: focus changed".to_owned(),
        },
        Ok(_) => {
            let delivery = match strategy {
                UndoStrategy::TerminalBackspace { count } => {
                    format!("Undid last dictation ({count} backspaces)")
                }
                UndoStrategy::CmdZ => "Undid last dictation (Cmd+Z)".to_owned(),
            };
            WorkerEvent::DictationCommitted {
                session_id,
                record_id: None,
                clean_text: String::new(),
                delivery,
            }
        }
        Err(err) => WorkerEvent::DictationFailed {
            session_id,
            reason: format!("undo failed: {err}"),
        },
    }
}

/// Adds the spoken word to the personal dictionary, reloads the vocabulary, and reports it.
/// Fails when the word is invalid or cannot be saved.
fn handle_voice_teach_word(
    session_id: u64,
    raw_term: &str,
    worker_state: &mut PersistentWorkerState,
    paths: &AppPaths,
) -> WorkerEvent {
    let trimmed = raw_term.trim();
    let entry = match DictionaryEntry::new(trimmed.to_owned(), Vec::new(), true) {
        Ok(entry) => entry,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("invalid dictionary word: {err}"),
            };
        }
    };
    match add_dictionary_entry(&paths.vocab_dir, &worker_state.key_provider, entry.clone()) {
        Ok(_) => {
            worker_state.vocab_stamp = VocabMtimeStamp::default();
            worker_state.refresh_if_changed(paths);
            WorkerEvent::DictationCommitted {
                session_id,
                record_id: None,
                clean_text: entry.canonical.clone(),
                delivery: format!("Taught `{}` to personal dictionary (0600)", entry.canonical),
            }
        }
        Err(err) => WorkerEvent::DictationFailed {
            session_id,
            reason: format!("failed to save dictionary word: {err}"),
        },
    }
}

/// Loads up to `limit` of the newest transcripts for the feed, skipping empty ones and any that
/// fail to load; empty when the store cannot open or list. Every error is logged.
fn load_recent_transcript_entries(paths: &AppPaths, limit: usize) -> Vec<TranscriptEntry> {
    let listed = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
        .and_then(|store| store.list(0, limit).map(|page| (store, page)));
    let (store, page) = match listed {
        Ok(listed) => listed,
        Err(err) => {
            eprintln!("owo-ui: loading recent transcripts failed: {err}");
            return Vec::new();
        }
    };
    let mut entries = Vec::with_capacity(page.transcripts.len());
    for summary in page.transcripts {
        let loaded = store.load(&summary.id).inspect_err(|err| {
            eprintln!("owo-ui: loading transcript {} failed: {err}", summary.id)
        });
        if let Ok(Some(stored)) = loaded {
            let text = stored.clean_text.trim().to_owned();
            if text.is_empty() {
                continue;
            }
            let label = match stored.record.mode {
                owo_core::SessionMode::Dictation => "Dictation".to_owned(),
                owo_core::SessionMode::Meeting => "Meeting".to_owned(),
            };
            entries.push(TranscriptEntry {
                id: summary.id.clone(),
                label,
                text,
                delivery: "Saved locally (encrypted)".to_owned(),
            });
        }
    }
    entries
}

/// Starts a meeting: opens ASR, the microphone and a global process tap (excluding this app),
/// then the meeting session under a `meeting-<unix ms>` record id.
///
/// Returns the session and record id; fails with a message from whichever step failed.
fn begin_live_meeting(
    paths: &AppPaths,
    speak_config: &SpeakConfig,
) -> Result<(LiveMeetingSession, String), String> {
    let now_ms = now_unix_ms();
    let record_id = format!("meeting-{now_ms}");
    let (asr, _) = open_remote_asr(speak_config)?;
    let mic = LiveAuhalMicSource::open().map_err(|err| err.to_string())?;
    let tap = if speak_config.meetings.capture_others_via_process_tap {
        LiveMeetingTap::ProcessTap(
            CoreAudioProcessTap::open(TapMode::GlobalExcludeSelf {
                exclude_bundle_ids: Vec::new(),
            })
            .map_err(|err| err.to_string())?,
        )
    } else {
        LiveMeetingTap::Disabled
    };
    let ch0_vad = build_earshot_vad(speak_config.audio.vad_aggressiveness);
    let ch1_vad = build_earshot_vad(speak_config.audio.vad_aggressiveness);
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
        .map_err(|err| err.to_string())?;

    let cfg = MeetingConfig::new(record_id.clone());

    let session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(ch0_vad),
        Box::new(ch1_vad),
        LiveAsrBox(Box::new(asr)),
        store,
        HostTimeBase::system(),
    )
    .map_err(|err| err.to_string())?;
    Ok((session, record_id))
}

/// Copies the transcript's clean text to the pasteboard with the user-copy markers.
/// A missing record is a no-op; fails on store or pasteboard errors.
fn copy_transcript_to_pasteboard(paths: &AppPaths, record_id: &str) -> AppResult<()> {
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())?;
    let Some(stored) = store.load(record_id)? else {
        return Ok(());
    };
    let mut pb = RealPasteboardBackend;
    let _ = pb.write_transient_string(&stored.clean_text, USER_COPY_MARKERS)?;
    Ok(())
}

/// Writes `text` to the clipboard for the user and returns `delivery`, or, when the write fails,
/// a delivery line saying so (also logged).
fn copy_for_user(text: &str, delivery: &str) -> String {
    let mut pb = RealPasteboardBackend;
    match pb.write_transient_string(text, USER_COPY_MARKERS) {
        Ok(_) => delivery.to_owned(),
        Err(err) => {
            eprintln!("owo-ui: clipboard write failed: {err}");
            format!("Clipboard write failed: {err}")
        }
    }
}

/// Short snake_case label for `profile`, as shown in the UI and traces.
fn app_profile_label(profile: AppProfile) -> &'static str {
    match profile {
        AppProfile::Chat => "chat",
        AppProfile::EmailBody => "email_body",
        AppProfile::EmailSubject => "email_subject",
        AppProfile::NotesDocs => "notes_docs",
        AppProfile::IdeCode => "ide_code",
        AppProfile::Terminal => "terminal",
        AppProfile::AgentPrompt => "agent_prompt",
        AppProfile::AiPrompt => "ai_prompt",
        AppProfile::Search => "search",
        AppProfile::Default => "default",
    }
}

/// Injectable TCC permission backend so Service RPC permission tools can be tested headlessly.
trait PermissionBackend {
    fn microphone_status(&self) -> MicrophoneTccStatus;
    fn request_microphone(&self) -> MicrophoneTccStatus;
    fn accessibility_status(&self) -> AccessibilityStatus;
    fn request_accessibility(&self) -> AccessibilityStatus;
    fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String>;
}

/// Real macOS TCC backend running in-process inside `OwO Speak.app` (`owo-ui`).
struct RealPermissionBackend;

impl PermissionBackend for RealPermissionBackend {
    fn microphone_status(&self) -> MicrophoneTccStatus {
        microphone_authorization_status()
    }

    fn request_microphone(&self) -> MicrophoneTccStatus {
        request_microphone_access_prompt()
    }

    fn accessibility_status(&self) -> AccessibilityStatus {
        accessibility_status()
    }

    fn request_accessibility(&self) -> AccessibilityStatus {
        request_accessibility_trust_prompt()
    }

    fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String> {
        open_system_settings_pane(pane).map_err(|err| err.to_string())
    }
}

fn dictation_state_slug(state: DictationDisplayState) -> String {
    match state {
        DictationDisplayState::Idle => "idle",
        DictationDisplayState::Listening => "listening",
        DictationDisplayState::Transcribing => "transcribing",
        DictationDisplayState::CommandMode => "command_mode",
    }
    .to_owned()
}

fn microphone_status_slug(status: MicrophoneTccStatus) -> String {
    match status {
        MicrophoneTccStatus::NotDetermined => "not_determined",
        MicrophoneTccStatus::Granted => "granted",
        MicrophoneTccStatus::Denied => "denied",
    }
    .to_owned()
}

fn accessibility_status_slug(status: AccessibilityStatus) -> String {
    match status {
        AccessibilityStatus::Trusted => "trusted",
        AccessibilityStatus::NotTrusted => "not_trusted",
        AccessibilityStatus::TapUnavailable => "tap_unavailable",
    }
    .to_owned()
}

fn audio_capture_status_slug(status: AudioCaptureTccStatus) -> String {
    match status {
        AudioCaptureTccStatus::UnverifiedUntilCapture => "unverified_until_capture",
        AudioCaptureTccStatus::ActiveAudioDetected => "active_audio_detected",
        AudioCaptureTccStatus::SilentZeroDetected => "silent_zero_detected",
    }
    .to_owned()
}

fn to_system_settings_pane(pane: ServiceSettingsPane) -> SystemSettingsPane {
    match pane {
        ServiceSettingsPane::Microphone => SystemSettingsPane::Microphone,
        ServiceSettingsPane::Accessibility => SystemSettingsPane::Accessibility,
        ServiceSettingsPane::AudioCapture => SystemSettingsPane::AudioCapture,
        ServiceSettingsPane::Keyboard => SystemSettingsPane::Keyboard,
    }
}

fn rpc_ok(data: ServiceRpcResponse) -> ControlResponse<ServiceRpcResponse> {
    ControlResponse::Ok { ok: true, data }
}

fn rpc_err(code: &str, message: impl Into<String>) -> ControlResponse<ServiceRpcResponse> {
    ControlResponse::Err {
        ok: false,
        error: ControlErrorBody {
            code: code.to_owned(),
            message: message.into(),
        },
    }
}

/// Preserves `TapUnavailable` when `AXIsProcessTrusted()` is true but the tap died.
fn resolve_ax_status(
    coordinator: &LiveDesktopCoordinator,
    perms: &dyn PermissionBackend,
) -> AccessibilityStatus {
    let live_ax = perms.accessibility_status();
    if live_ax == AccessibilityStatus::Trusted
        && coordinator.daemon_status.permissions.accessibility
            == AccessibilityStatus::TapUnavailable
    {
        AccessibilityStatus::TapUnavailable
    } else {
        live_ax
    }
}

/// Opens `pane` as the `permissions.request` fallback when macOS cannot re-raise the TCC prompt.
fn open_settings_fallback(
    perms: &dyn PermissionBackend,
    permission: ServicePermissionKind,
    pane: SystemSettingsPane,
    label: &str,
    status: String,
    sync_ui: bool,
) -> (ControlResponse<ServiceRpcResponse>, Vec<DesktopCommand>) {
    match perms.open_system_settings(pane) {
        Ok(()) => (
            rpc_ok(ServiceRpcResponse::PermissionRequest(
                PermissionRequestResponse {
                    permission,
                    action: PermissionRequestAction::OpenedSettings,
                    status,
                },
            )),
            if sync_ui {
                vec![DesktopCommand::SyncUi]
            } else {
                Vec::new()
            },
        ),
        Err(err) => (
            rpc_err(
                "platform_error",
                format!("failed to open {label} System Settings: {err}"),
            ),
            Vec::new(),
        ),
    }
}

/// Executes one Service RPC action in-process against `coordinator` and `perms`.
fn handle_service_rpc_request(
    coordinator: &mut LiveDesktopCoordinator,
    request: ServiceRpcRequest,
    now_ns: u64,
    perms: &dyn PermissionBackend,
) -> (ControlResponse<ServiceRpcResponse>, Vec<DesktopCommand>) {
    match request {
        ServiceRpcRequest::DictationStart { command_mode } => {
            let cmds = coordinator.start_dictation_with_mode(command_mode, now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::DictationStop => {
            let cmds = coordinator.stop_dictation(now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::DictationCancel => {
            let cmds = coordinator.cancel_dictation(now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingStart => {
            let cmds = coordinator.start_meeting(now_ns);
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingStop => {
            let cmds = coordinator.stop_meeting();
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingDismissPrompt => {
            let cmds = coordinator.dismiss_meeting_prompt(Instant::now());
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::TranscriptCopyLast => {
            if !coordinator.daemon_status().has_last_transcript
                && coordinator.feed.latest_text().is_none()
            {
                return (
                    rpc_err("not_found", "no transcript available to copy"),
                    Vec::new(),
                );
            }
            let record_id = coordinator.last_transcript_id().map(ToOwned::to_owned);
            let cmds = coordinator.copy_last_transcript();
            (
                rpc_ok(ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                    copied: true,
                    record_id,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::TranscriptFlagLast => {
            if !coordinator.daemon_status().feedback_enabled {
                return (
                    rpc_err("disabled", "feedback vault is disabled in speak.toml"),
                    Vec::new(),
                );
            }
            if !coordinator.daemon_status().has_last_transcript {
                return (
                    rpc_err("not_found", "no dictation available to flag"),
                    Vec::new(),
                );
            }
            let trace_id = coordinator.last_transcript_id().map(ToOwned::to_owned);
            let cmds = coordinator.flag_last_dictation();
            (
                rpc_ok(ServiceRpcResponse::TranscriptFlag(TranscriptFlagResponse {
                    flagged: true,
                    trace_id,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::PermissionsStatus => {
            let mic = perms.microphone_status();
            let ax = resolve_ax_status(coordinator, perms);
            coordinator.daemon_status.permissions.microphone = mic;
            coordinator.daemon_status.permissions.accessibility = ax;
            let audio_capture = coordinator.daemon_status.permissions.audio_capture;
            (
                rpc_ok(ServiceRpcResponse::PermissionsStatus(
                    PermissionsStatusResponse {
                        microphone: microphone_status_slug(mic),
                        accessibility: accessibility_status_slug(ax),
                        audio_capture: audio_capture_status_slug(audio_capture),
                    },
                )),
                vec![DesktopCommand::SyncUi],
            )
        }
        ServiceRpcRequest::PermissionsRequest { permission } => match permission {
            ServicePermissionKind::Microphone => {
                let current = perms.microphone_status();
                coordinator.daemon_status.permissions.microphone = current;
                match current {
                    MicrophoneTccStatus::Granted => (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: microphone_status_slug(current),
                            },
                        )),
                        vec![DesktopCommand::SyncUi],
                    ),
                    MicrophoneTccStatus::NotDetermined => {
                        let after = perms.request_microphone();
                        coordinator.daemon_status.permissions.microphone = after;
                        (
                            rpc_ok(ServiceRpcResponse::PermissionRequest(
                                PermissionRequestResponse {
                                    permission,
                                    action: PermissionRequestAction::Prompted,
                                    status: microphone_status_slug(after),
                                },
                            )),
                            vec![DesktopCommand::SyncUi],
                        )
                    }
                    MicrophoneTccStatus::Denied => open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::Microphone,
                        "Microphone",
                        microphone_status_slug(current),
                        true,
                    ),
                }
            }
            ServicePermissionKind::Accessibility => {
                let current = resolve_ax_status(coordinator, perms);
                coordinator.daemon_status.permissions.accessibility = current;
                match current {
                    AccessibilityStatus::Trusted => (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: accessibility_status_slug(current),
                            },
                        )),
                        vec![DesktopCommand::SyncUi],
                    ),
                    AccessibilityStatus::NotTrusted => {
                        let after = perms.request_accessibility();
                        coordinator.daemon_status.permissions.accessibility = after;
                        (
                            rpc_ok(ServiceRpcResponse::PermissionRequest(
                                PermissionRequestResponse {
                                    permission,
                                    action: PermissionRequestAction::Prompted,
                                    status: accessibility_status_slug(after),
                                },
                            )),
                            vec![DesktopCommand::SyncUi],
                        )
                    }
                    AccessibilityStatus::TapUnavailable => open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::Accessibility,
                        "Accessibility",
                        accessibility_status_slug(current),
                        true,
                    ),
                }
            }
            ServicePermissionKind::AudioCapture => {
                let current = coordinator.daemon_status.permissions.audio_capture;
                if current == AudioCaptureTccStatus::ActiveAudioDetected {
                    (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: audio_capture_status_slug(current),
                            },
                        )),
                        Vec::new(),
                    )
                } else {
                    open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::AudioCapture,
                        "System Audio",
                        audio_capture_status_slug(current),
                        false,
                    )
                }
            }
        },
        ServiceRpcRequest::PermissionsOpenSettings { permission } => {
            let pane = to_system_settings_pane(permission);
            match perms.open_system_settings(pane) {
                Ok(()) => (
                    rpc_ok(ServiceRpcResponse::PermissionOpenSettings(
                        PermissionOpenSettingsResponse {
                            permission,
                            opened: true,
                        },
                    )),
                    Vec::new(),
                ),
                Err(err) => (
                    rpc_err(
                        "platform_error",
                        format!("failed to open System Settings pane: {err}"),
                    ),
                    Vec::new(),
                ),
            }
        }
        ServiceRpcRequest::ThemeSet { preset } => {
            let trimmed = preset.trim();
            match UnifiedTheme::builtin_preset(trimmed) {
                Some(resolved) => {
                    let canonical = resolved.preset_id;
                    (
                        rpc_ok(ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                            preset: canonical.clone(),
                            applied: true,
                        })),
                        vec![DesktopCommand::ApplyTheme { preset: canonical }],
                    )
                }
                None => (
                    rpc_err(
                        "invalid_preset",
                        format!("unknown theme preset `{trimmed}`"),
                    ),
                    Vec::new(),
                ),
            }
        }
        ServiceRpcRequest::ConfigReload { file, blake3: _ } => {
            let canonical = file.trim().to_owned();
            if canonical == "speak.toml" || canonical == "owo.toml" {
                (
                    rpc_ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                        file: canonical.clone(),
                        reloaded: true,
                    })),
                    vec![DesktopCommand::ReloadConfig { file: canonical }],
                )
            } else {
                (
                    rpc_ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                        file: canonical,
                        reloaded: false,
                    })),
                    Vec::new(),
                )
            }
        }
        ServiceRpcRequest::UpdateDrain {
            target_version: _,
            deadline_ms: _,
            force,
        } => {
            let busy_reason = if coordinator.daemon_status().meeting.active {
                Some("active_meeting".to_owned())
            } else if coordinator.daemon_status().dictation.is_active() {
                Some("active_dictation".to_owned())
            } else {
                None
            };
            if busy_reason.is_some() && !force {
                return (
                    rpc_ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                        ready: false,
                        flushed: false,
                        exiting: false,
                        busy_reason,
                    })),
                    Vec::new(),
                );
            }
            let mut cmds = Vec::new();
            if coordinator.daemon_status().dictation.is_active() {
                cmds.extend(coordinator.stop_dictation(now_ns));
            }
            if coordinator.daemon_status().meeting.active {
                cmds.extend(coordinator.stop_meeting());
            }
            cmds.push(DesktopCommand::DrainAndExit);
            (
                rpc_ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                    ready: true,
                    flushed: true,
                    exiting: true,
                    busy_reason: None,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::OwodStatus { connected } => (
            rpc_ok(ServiceRpcResponse::OwodStatus(OwodStatusResponse {
                connected,
            })),
            vec![DesktopCommand::SetOwodConnected(connected)],
        ),
    }
}

/// Manages the isolated sibling `owo-speak control-socket serve` helper process so `owo-ui`
/// itself retains zero `_socket`/`_connect` symbols (`audit-zero-net.sh`) while serving the
/// `0600` `control.sock` Service RPC & query socket whenever enabled in `~/.config/owo/speak.toml`.
struct ControlSocketHelper {
    /// The running helper process; `None` when not started.
    child: Option<Child>,
    /// Last state sent, to skip duplicate updates.
    last_sent_state: Option<ControlLiveState>,
    /// Active dictation session currently owning the `control.sock` live transcript stream
    /// (`None` during Command Mode, Meeting Mode, or idle).
    live_dictation_session_id: Option<u64>,
    /// Incoming Service RPC requests read from helper stdout.
    rpc_rx: Option<mpsc::Receiver<ControlPipeRpcRequest>>,
    /// Background thread reading JSONL RPC requests from helper stdout.
    stdout_reader: Option<JoinHandle<()>>,
}

impl ControlSocketHelper {
    /// Creates a helper with nothing running.
    fn new() -> Self {
        Self {
            child: None,
            last_sent_state: None,
            live_dictation_session_id: None,
            rpc_rx: None,
            stdout_reader: None,
        }
    }

    /// Starts the helper unless it is already running. A failed launch is logged and leaves it stopped.
    fn start(&mut self) {
        if let Some(child) = self.child.as_mut()
            && matches!(child.try_wait(), Ok(None))
        {
            return;
        }
        self.stop();

        let Some(helper_bin) = resolve_sibling_owo_speak_bin() else {
            eprintln!(
                "owo-ui: sibling owo-speak helper missing next to executable; skipping control.sock helper launch"
            );
            return;
        };
        match Command::new(&helper_bin)
            .args(["control-socket", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    let (tx, rx) = mpsc::sync_channel::<ControlPipeRpcRequest>(32);
                    match thread::Builder::new()
                        .name("owo-ctrl-rpc-in".to_owned())
                        .spawn(move || {
                            let mut reader = BufReader::new(stdout);
                            let mut buf = Vec::new();
                            let max_line = MAX_CONTROL_REQUEST_BYTES.saturating_add(2);
                            loop {
                                buf.clear();
                                match reader.by_ref().take(max_line as u64).read_until(b'\n', &mut buf) {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {
                                        if buf.len() <= MAX_CONTROL_REQUEST_BYTES
                                            && let Ok(text) = std::str::from_utf8(&buf)
                                        {
                                            let trimmed = text.trim();
                                            if !trimmed.is_empty() {
                                                match serde_json::from_str::<ControlPipeRpcRequest>(trimmed) {
                                                    Ok(req) => {
                                                        if tx.try_send(req).is_err() {
                                                            eprintln!("owo-ui: dropped incoming control.sock RPC request (queue full or closed)");
                                                        }
                                                    }
                                                    Err(err) => {
                                                        eprintln!("owo-ui: malformed control.sock RPC pipe line dropped: {err}");
                                                    }
                                                }
                                            }
                                        } else {
                                            while buf.last() != Some(&b'\n') {
                                                buf.clear();
                                                match reader.by_ref().take(4096).read_until(b'\n', &mut buf) {
                                                    Ok(0) | Err(_) => break,
                                                    Ok(_) => {}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }) {
                        Ok(handle) => {
                            self.rpc_rx = Some(rx);
                            self.stdout_reader = Some(handle);
                        }
                        Err(err) => {
                            eprintln!("owo-ui: failed to spawn control.sock RPC reader thread: {err}");
                        }
                    }
                }
                self.child = Some(child);
                self.last_sent_state = None;
            }
            Err(err) => {
                eprintln!(
                    "owo-ui: failed to launch `{}` control-socket helper: {err}",
                    helper_bin.display()
                );
            }
        }
    }

    /// Drains any pending Service RPC requests received from `owo-speak control-socket serve`,
    /// returning `(requests, pipe_disconnected)`.
    fn drain_rpc_requests(&mut self) -> (Vec<ControlPipeRpcRequest>, bool) {
        let mut out = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = self.rpc_rx.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(req) => out.push(req),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            self.rpc_rx = None;
        }
        (out, disconnected)
    }

    /// Sends a Service RPC response back to `owo-speak control-socket serve` over stdin.
    fn send_rpc_response(&mut self, id: u64, response: ControlResponse<ServiceRpcResponse>) {
        let _ = self.send_pipe_message(&ControlPipeMessage::RpcResponse { id, response });
    }

    /// Sends `state` to the helper unless it equals the last one sent.
    fn sync_state(&mut self, state: ControlLiveState) {
        if self.last_sent_state.as_ref() == Some(&state) {
            return;
        }
        let msg = ControlPipeMessage::StateUpdate {
            timestamp_unix_ms: now_unix_ms(),
            state: state.clone(),
        };
        if self.send_pipe_message(&msg) {
            self.last_sent_state = Some(state);
        }
    }

    /// Sends `event` to the helper; a missing or broken pipe drops it.
    fn send_event(&mut self, event: ControlEvent) {
        let _ = self.send_pipe_message(&ControlPipeMessage::Event { event });
    }

    /// Updates the in-memory live transcript session metadata on `control.sock`.
    fn set_live_session(
        &mut self,
        mode: LiveSessionMode,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        if mode == LiveSessionMode::Meeting {
            self.live_dictation_session_id = None;
        }
        let _ = self.send_pipe_message(&ControlPipeMessage::LiveSession {
            mode,
            record_id,
            clear_entries,
        });
    }

    /// Marks `session_id` as the active non-command-mode dictation owner of the live stream.
    fn begin_live_dictation(&mut self, session_id: u64) {
        self.live_dictation_session_id = Some(session_id);
        self.set_live_session(LiveSessionMode::Dictation, None, true);
    }

    /// Releases live dictation ownership for `session_id` if it is still the active owner.
    fn end_live_dictation(
        &mut self,
        session_id: u64,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        if self.live_dictation_session_id == Some(session_id) {
            self.live_dictation_session_id = None;
            self.set_live_session(LiveSessionMode::Idle, record_id, clear_entries);
        }
    }

    /// Appends a live dictation turn only when `session_id` owns the live dictation stream.
    fn push_live_dictation_turn(
        &mut self,
        session_id: u64,
        timestamp_ms: u64,
        text: &str,
        is_final: bool,
    ) {
        if self.live_dictation_session_id == Some(session_id) && !text.trim().is_empty() {
            self.push_live_transcript(timestamp_ms, SpeakerLabel::Me, text, is_final);
        }
    }

    /// Appends one bounded live partial or finalized transcript turn to `control.sock`.
    fn push_live_transcript(
        &mut self,
        timestamp_ms: u64,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
    ) {
        let bounded = truncate_live_text(text, MAX_LIVE_ENTRY_TEXT_BYTES);
        let _ = self.send_pipe_message(&ControlPipeMessage::LiveTranscript {
            timestamp_ms,
            speaker,
            text: bounded,
            is_final,
        });
    }

    /// Writes `msg` as one JSON line to the helper's stdin. Returns `false` when there is no
    /// helper or the write fails.
    fn send_pipe_message(&mut self, msg: &ControlPipeMessage) -> bool {
        let Some(child) = self.child.as_mut() else {
            return false;
        };
        let Some(stdin) = child.stdin.as_mut() else {
            return false;
        };
        let Ok(encoded) = serde_json::to_string(msg) else {
            return false;
        };
        let mut line = Zeroizing::new(encoded);
        line.push('\n');
        stdin.write_all(line.as_bytes()).is_ok() && stdin.flush().is_ok()
    }

    /// Stops the helper: closes its stdin so it exits, waits up to 500 ms, then kills it.
    fn stop(&mut self) {
        self.live_dictation_session_id = None;
        self.last_sent_state = None;
        self.rpc_rx = None;
        if let Some(mut child) = self.child.take() {
            // Closing stdin is the EOF `owo-speak control-socket serve` waits for to drop its
            // `ControlSocketHandle`, which unlinks `control.sock`.
            drop(child.stdin.take());
            let mut exited = false;
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    exited = true;
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            if !exited {
                if let Err(err) = child.kill() {
                    eprintln!("owo-ui: killing the control.sock helper failed: {err}");
                }
                if let Err(err) = child.wait() {
                    eprintln!("owo-ui: reaping the control.sock helper failed: {err}");
                }
            }
        }
        if let Some(handle) = self.stdout_reader.take()
            && handle.join().is_err()
        {
            eprintln!("owo-ui: control.sock RPC reader thread panicked");
        }
    }
}

impl Drop for ControlSocketHelper {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Resolves the internal `owo-speak` helper strictly as a regular non-symlink sibling of `exe_path` (no `$PATH` fallback).
fn resolve_sibling_owo_speak_bin_for_exe(exe_path: &Path) -> Option<PathBuf> {
    let sibling = exe_path.parent()?.join("owo-speak");
    let is_regular = std::fs::symlink_metadata(&sibling)
        .ok()
        .is_some_and(|m| m.file_type().is_file());
    is_regular.then_some(sibling)
}

/// Resolves the internal `owo-speak` helper strictly as a sibling of the current executable.
fn resolve_sibling_owo_speak_bin() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    resolve_sibling_owo_speak_bin_for_exe(&exe)
}

/// Maximum time (`5 s`) to wait for an in-flight dictation or meeting session to finish draining
/// before forcing teardown on Quit/Restart (avoids blocking the main RunLoop while the worker runs
/// `DispatchQueue::main().exec_sync`).
const EXIT_DRAIN_TIMEOUT_NS: u64 = 5_000_000_000;

/// Pending graceful exit state tracked across main-thread ticks while an active session drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingExit {
    restart: bool,
    deadline_ns: u64,
}

impl PendingExit {
    /// Records a quit or restart request; an explicit quit (`restart == false`, e.g. `UpdateDrain`)
    /// always takes precedence over a pending restart.
    fn merge(current: Option<Self>, restart: bool, now_ns: u64) -> Self {
        let deadline_ns = current
            .map(|p| p.deadline_ns)
            .unwrap_or_else(|| now_ns.saturating_add(EXIT_DRAIN_TIMEOUT_NS));
        let effective_restart = match current {
            Some(p) if !p.restart => false,
            _ => restart,
        };
        Self {
            restart: effective_restart,
            deadline_ns,
        }
    }

    /// Returns `true` once all active sessions have finished draining or the drain deadline elapsed.
    const fn ready_to_terminate(self, session_active: bool, now_ns: u64) -> bool {
        !session_active || now_ns >= self.deadline_ns
    }
}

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
                eprintln!("owo-ui: opening settings failed: {err}");
            }
        });
    if let Err(err) = spawned {
        eprintln!("owo-ui: failed to spawn Open Settings thread: {err}");
    }
}

/// Spawns `owo ui speak/meeting --detach` off the main thread (non-blocking; ignores missing `owo`).
fn spawn_open_meeting_surface() {
    let spawned = thread::Builder::new()
        .name("owo-open-meeting".to_owned())
        .spawn(|| match open_meeting_surface() {
            Ok(Some(_)) => {}
            Ok(None) => {
                eprintln!("owo-ui: owo CLI not found; skipping meeting live transcript auto-open");
            }
            Err(err) => {
                eprintln!("owo-ui: opening speak/meeting surface failed: {err}");
            }
        });
    if let Err(err) = spawned {
        eprintln!("owo-ui: failed to spawn Open Meeting thread: {err}");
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
                        eprintln!("owo-ui: CoreAudio process poll failed: {err}");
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
                            eprintln!("owo-ui: moving the pill to the active screen failed: {err}");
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
                            eprintln!("owo-ui: moving the pill to the active screen failed: {err}");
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
                            eprintln!("owo-ui: moving the pill to the active screen failed: {err}");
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
                            eprintln!("owo-ui: copying the feed text failed: {err}");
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
                                eprintln!("owo-ui: failed to relaunch OwO Speak.app: {err}");
                            }
                        }
                        None => {
                            eprintln!(
                                "owo-ui: cannot restart: current executable is not inside an OwO Speak.app bundle"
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
                eprintln!("owo-ui: Carbon Cmd+Shift+B flag hotkey registration failed: {err}");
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
        Err(err) => eprintln!("owo-ui: first-run marker check failed: {err}"),
    }
    let speak_config_mtime = file_mtime(&config_path);
    let local_config_mtime =
        file_mtime(&config_path.with_file_name(crate::commands::LOCAL_RUNTIME_CONFIG_FILE));
    let worker = LivePipelineWorker::spawn(paths, shared_meter)?;
    let shutting_down = Arc::new(AtomicBool::new(false));
    let last_theme_poll_ns = monotonic_uptime_ns();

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
            eprintln!("owo-ui: {what} registration failed: {err}");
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
        eprintln!("owo-ui: switching to the Cmd+O fallback failed: {err}");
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
            eprintln!("owo-ui: keeping current trigger; speak.toml reload failed: {err}");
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
        eprintln!("owo-ui: failed to apply reloaded trigger: {err}");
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use owo_asr::{
        AsrMetrics, AsrResult, AsrSegment, AsrTranscript, FilterDiagnosticFlag, WordSpan,
    };
    use owo_audio::{
        AudioTransferRing, DEFAULT_TRANSFER_RING_CAPACITY, MeterRing, VAD_FRAME_SAMPLES,
        VadDecision,
    };

    use super::*;

    #[test]
    fn mic_drops_count_from_the_dictation_start_and_restart_on_a_rebuilt_ring() {
        let (mut tx, _rx) = AudioTransferRing::channel(4_096);
        let stats = tx.stats();
        tx.push_chunk(&vec![0.0; 5_000], 0);
        let start = stats.dropped_samples();
        tx.push_chunk(&vec![0.0; 100], 0);
        assert_eq!(mic_drops_since(&stats, start, &stats), 100);

        let (mut rebuilt, _rebuilt_rx) = AudioTransferRing::channel(4_096);
        rebuilt.push_chunk(&vec![0.0; 4_106], 0);
        assert_eq!(mic_drops_since(&stats, start, &rebuilt.stats()), 10);
    }

    /// Fake ASR that records each request's sample count and answers `utterance<n>` for the n-th call.
    struct RecordingAsrBackend {
        /// Calls so far, shared so the test reads it after the backend moves into the session.
        calls: Arc<AtomicUsize>,
        /// 16 kHz sample count of each request, in call order.
        received_samples: Arc<Mutex<Vec<usize>>>,
    }

    impl AsrBackend for RecordingAsrBackend {
        fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if let Ok(mut guard) = self.received_samples.lock() {
                guard.push(request.samples_16k().len());
            }
            let dur = request.duration_ms().max(1);
            let label = format!("utterance{n}");
            let word = WordSpan::new(label.clone(), 0, dur, 0.95)?;
            let seg = AsrSegment::new(label, 0, dur, vec![word], 0.95)?;
            Ok(AsrTranscript {
                segments: vec![seg],
                metrics: AsrMetrics {
                    audio_duration_ms: dur,
                    inference_ms: 2.0,
                    rtfx: AsrMetrics::compute_rtfx(dur, 2.0),
                    clauses_dispatched: 1,
                    clauses_suppressed: 0,
                    finalize_ms: 0.0,
                    diagnostic_flags: Vec::new(),
                },
            })
        }

        fn supports_hotwords(&self) -> bool {
            true
        }

        fn backend_name(&self) -> &'static str {
            "recording-test-asr"
        }
    }

    /// Deterministic threshold VAD for headless pipeline tests (no neural dependency on synthetic tones).
    struct RmsTestVad(f32);

    impl VadEngine for RmsTestVad {
        fn process_frame(&mut self, frame: &[f32]) -> owo_audio::AudioResult<VadDecision> {
            let rms = owo_audio::rms_safe(frame);
            if rms >= self.0 {
                Ok(VadDecision {
                    is_speech: true,
                    probability: 0.90,
                })
            } else {
                Ok(VadDecision {
                    is_speech: false,
                    probability: 0.05,
                })
            }
        }

        fn frame_samples(&self) -> usize {
            VAD_FRAME_SAMPLES
        }

        fn reset(&mut self) {}
    }

    /// `samples` of a 440 Hz sine at 48 kHz with peak `amplitude`; loud enough at 0.25 to pass
    /// `RmsTestVad(0.05)` as speech.
    fn synth_48k_tone(samples: usize, amplitude: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = (i as f32) / 48_000.0;
                amplitude * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn xpc_asr_flavor_reports_a_missing_asr_as_unavailable() {
        let with = |name: Option<&str>| CoreBackends {
            asr_backend: name.map(str::to_owned),
            ..CoreBackends::default()
        };
        assert_eq!(
            asr_flavor_of(&with(Some("coreml-ane-parakeet-tdt"))),
            LiveAsrFlavor::CoreMlParakeetAne
        );
        assert_eq!(
            asr_flavor_of(&with(Some("apple-speech-macos26"))),
            LiveAsrFlavor::AppleOnDeviceSpeech
        );
        assert_eq!(
            asr_flavor_of(&with(Some("unavailable"))),
            LiveAsrFlavor::Unavailable
        );
        assert_eq!(asr_flavor_of(&with(None)), LiveAsrFlavor::Unavailable);
    }

    #[test]
    fn empty_transcript_after_dispatched_speech_is_a_failure_not_silence() {
        let metrics = |clauses_dispatched, diagnostic_flags| AsrMetrics {
            audio_duration_ms: 1_000,
            inference_ms: 1.0,
            rtfx: 1.0,
            clauses_dispatched,
            clauses_suppressed: 0,
            finalize_ms: 0.0,
            diagnostic_flags,
        };
        assert!(matches!(
            empty_transcript_event(7, &metrics(0, vec![FilterDiagnosticFlag::SilenceGated])),
            WorkerEvent::DictationEmpty { session_id: 7 }
        ));
        assert!(matches!(
            empty_transcript_event(
                7,
                &metrics(1, vec![FilterDiagnosticFlag::BagOfHallucinationsSuppressed])
            ),
            WorkerEvent::DictationEmpty { session_id: 7 }
        ));
        assert!(matches!(
            empty_transcript_event(7, &metrics(2, vec![FilterDiagnosticFlag::NonSpeechGated])),
            WorkerEvent::DictationFailed { session_id: 7, ref reason } if reason.contains("no text")
        ));
    }

    #[test]
    fn clamp_preroll_ms_respects_speak_config_default_and_ring_bounds() {
        assert_eq!(clamp_preroll_ms(owo_core::DEFAULT_PRE_ROLL_MS), 180);
        assert_eq!(clamp_preroll_ms(0), PRE_ROLL_MIN_MS);
        assert_eq!(clamp_preroll_ms(350), 350);
        assert_eq!(clamp_preroll_ms(2_000), PRE_ROLL_MAX_MS);
    }

    #[test]
    fn post_release_tail_grace_constants_exceed_vad_hangover() {
        assert_eq!(POST_RELEASE_TAIL_GRACE_MS, 350);
        assert_eq!(POST_RELEASE_SILENCE_STOP_MS, 200);
        const { assert!(POST_RELEASE_SILENCE_STOP_MS >= owo_asr::VAD_HANGOVER_MS) };
    }

    #[test]
    fn preroll_snapshot_injects_aligned_16ms_frames_into_asr_at_start_dictation()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(32);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

        let preroll_48k = synth_48k_tone(19_200, 0.25); // 400 ms @ 48 kHz -> 6400 samples @ 16 kHz
        for (idx, chunk) in preroll_48k.chunks(1_920).enumerate() {
            let ts = (idx as u64) * 40_000_000;
            tx.push_chunk(chunk, ts);
            let _ = dsp.poll_once()?;
        }

        // Snapshot 350 ms (5600 samples = 21 * 256 + 224 remainder) at StartDictation.
        let snap = dsp.snapshot_preroll(350)?;
        assert_eq!(snap.samples.len(), 5_600);
        dsp.clear_vad_accum();

        let calls = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(Mutex::new(Vec::new()));
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::clone(&calls),
            received_samples: Arc::clone(&received),
        }));
        let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
        let mut preroll_vad = RmsTestVad(0.05);
        let injected = inject_preroll_snapshot_into_asr(&snap, &mut preroll_vad, &mut asr, tb)?;
        assert_eq!(injected, 5_600);

        let transcript = asr.finalize()?;
        assert_eq!(transcript.full_text().expose(), "utterance1");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let sizes = received.lock().map_err(|_| "lock poisoned")?;
        assert_eq!(sizes.as_slice(), &[5_600]);
        Ok(())
    }

    #[test]
    fn drain_dsp_frames_into_asr_returns_the_error_instead_of_dropping_frames()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(64);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::new(AtomicUsize::new(0)),
            received_samples: Arc::new(Mutex::new(Vec::new())),
        }));
        let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;

        let mut chunk = synth_48k_tone(7_680, 0.25);
        chunk[100] = f32::NAN;
        tx.push_chunk(&chunk, 1_000_000);
        let drained = drain_dsp_frames_into_asr(&mut dsp, &mut asr, |_| {});
        assert!(
            drained.is_err(),
            "a failed DSP step must fail the drain: {drained:?}"
        );
        Ok(())
    }

    #[test]
    fn preroll_injection_returns_the_asr_error_instead_of_dropping_frames()
    -> Result<(), Box<dyn std::error::Error>> {
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::new(AtomicUsize::new(0)),
            received_samples: Arc::new(Mutex::new(Vec::new())),
        }));
        let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
        let snap = PreRollSnapshot {
            samples: owo_core::SensitivePcm::from_samples(&[f32::NAN; 600]),
            start_host_time: 0,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        };
        let injected = inject_preroll_snapshot_into_asr(
            &snap,
            &mut RmsTestVad(0.05),
            &mut asr,
            HostTimeBase::NANOS_1TO1,
        );
        assert!(
            injected.is_err(),
            "a rejected push must fail the injection: {injected:?}"
        );
        Ok(())
    }

    #[test]
    fn post_release_tail_grace_captures_trailing_speech_and_flushes_subframe_tail()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(64);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

        let calls = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(Mutex::new(Vec::new()));
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::clone(&calls),
            received_samples: Arc::clone(&received),
        }));
        let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;

        // Initial active speech before hotkey release: 160 ms @ 48 kHz (7680 samples -> 2560 @ 16 kHz = 10 frames).
        let pre_speech = synth_48k_tone(7_680, 0.25);
        tx.push_chunk(&pre_speech, 1_000_000);
        let pre_forwarded = drain_dsp_frames_into_asr(&mut dsp, &mut asr, |_| {})?;
        assert_eq!(pre_forwarded, 2_560);

        // After hotkey release, user finishes their last word for ~80 ms PLUS a 128-sample (<256)
        // trailing sub-frame arriving during the grace window, then stops speaking.
        let mut step_idx = 0_u64;
        let mut stop_called = false;
        let post_forwarded = capture_post_release_tail(
            &mut dsp,
            &mut asr,
            POST_RELEASE_TAIL_GRACE_MS,
            POST_RELEASE_SILENCE_STOP_MS,
            Duration::from_millis(8),
            || {
                stop_called = true;
            },
            |_| {
                let ts = 200_000_000 + step_idx * 8_000_000;
                if step_idx < 11 {
                    // 11 * 8 ms = 88 ms = 1408 samples @ 16 kHz (5 full frames + 128-sample tail).
                    let chunk = synth_48k_tone(384, 0.25);
                    tx.push_chunk(&chunk, ts);
                }
                step_idx += 1;
                true
            },
        )?;

        assert!(stop_called);
        assert_eq!(
            post_forwarded, 1_408,
            "all 5 post-release 16 ms frames + trailing 128-sample vad_accum tail must be forwarded"
        );
        assert_eq!(dsp.pending_vad_samples(), 0);

        let transcript = asr.finalize()?;
        assert_eq!(transcript.full_text().expose(), "utterance1");
        let sizes = received.lock().map_err(|_| "lock poisoned")?;
        assert_eq!(sizes.as_slice(), &[2_560 + 1_408]);
        Ok(())
    }

    #[test]
    fn post_release_tail_grace_exits_early_after_200ms_confirmed_silence_and_reuses_cached_asr()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(64);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

        let calls = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(Mutex::new(Vec::new()));
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::clone(&calls),
            received_samples: Arc::clone(&received),
        }));

        // Session 1: speech then immediate silence after release -> must stop early at ~208 ms (< 350 ms).
        let mut asr1 =
            ProgressiveAsrSession::start(Box::new(shared.clone()), ProgressiveConfig::default())?;
        tx.push_chunk(&synth_48k_tone(7_680, 0.25), 1_000_000);
        drain_dsp_frames_into_asr(&mut dsp, &mut asr1, |_| {})?;

        let mut sleep_steps = 0_u64;
        capture_post_release_tail(
            &mut dsp,
            &mut asr1,
            POST_RELEASE_TAIL_GRACE_MS,
            POST_RELEASE_SILENCE_STOP_MS,
            Duration::from_millis(8),
            || {},
            |_| {
                sleep_steps += 1;
                // Push 8 ms of silence per tick (26 ticks = 208 ms >= 200 ms -> early exit).
                tx.push_chunk(&[0.0_f32; 384], 200_000_000 + sleep_steps * 8_000_000);
                true
            },
        )?;
        assert!(
            sleep_steps <= 28,
            "expected early exit near 200 ms silence (~26 ticks), ran {sleep_steps} ticks"
        );
        let t1 = asr1.finalize()?;
        assert_eq!(t1.full_text().expose(), "utterance1");

        let mut asr2 =
            ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
        tx.push_chunk(&synth_48k_tone(7_680, 0.25), 500_000_000);
        drain_dsp_frames_into_asr(&mut dsp, &mut asr2, |_| {})?;
        let t2 = asr2.finalize()?;
        assert_eq!(t2.full_text().expose(), "utterance2");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    /// A feedback vault that cannot open (here a regular file) reports the store error, not
    /// "nothing to flag" (#147).
    #[test]
    fn flag_feedback_event_reports_store_error() {
        let not_a_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let event = flag_feedback_event(
            &not_a_dir,
            owo_core::InMemoryKeyProvider::new(),
            Some("dict-1".to_owned()),
        );
        assert!(
            matches!(&event, WorkerEvent::TranscriptActionFailed { reason }
                if reason.starts_with("flagging the dictation failed: ")),
            "{event:?}"
        );
    }

    #[test]
    fn hud_start_dictation_from_idle_starts_hands_free_and_is_noop_when_busy()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        let started = coord.on_hud_action(HudAction::StartDictation, 1_000_000_000);
        assert_eq!(
            started,
            vec![
                DesktopCommand::StartDictation {
                    session_id: 1,
                    command_mode: false,
                },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Starting);
        assert_eq!(
            coord.daemon_status().dictation,
            DictationDisplayState::Listening
        );

        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 1 },
            1_050_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Starting);
        let promoted = coord.on_tick(1_300_000_000);
        assert!(promoted.contains(&DesktopCommand::SyncUi));
        assert_eq!(coord.hud_state(), HudState::Listening);

        assert!(
            coord
                .on_hud_action(HudAction::StartDictation, 1_350_000_000)
                .is_empty()
        );
        assert_eq!(coord.hud_state(), HudState::Listening);

        let committed = coord.on_hud_action(HudAction::Commit, 2_000_000_000);
        assert_eq!(
            committed,
            vec![
                DesktopCommand::CommitDictation { session_id: 1 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Processing);
        assert_eq!(
            coord.daemon_status().dictation,
            DictationDisplayState::Transcribing
        );
        assert!(
            coord
                .on_hud_action(HudAction::StartDictation, 2_100_000_000)
                .is_empty()
        );
        assert_eq!(coord.hud_state(), HudState::Processing);

        let _ = coord.on_worker_event(WorkerEvent::DictationEmpty { session_id: 1 }, 2_500_000_000);
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        let _ = coord.start_meeting(3_000_000_000);
        assert_eq!(coord.hud_state(), HudState::MeetingRecording);
        assert!(coord.daemon_status().meeting.active);
        assert!(
            coord
                .on_hud_action(HudAction::StartDictation, 3_100_000_000)
                .is_empty()
        );
        assert_eq!(coord.hud_state(), HudState::MeetingRecording);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        let _ = coord.stop_meeting();
        let started2 = coord.on_hud_action(HudAction::StartDictation, 4_500_000_000);
        assert_eq!(
            started2,
            vec![
                DesktopCommand::StartDictation {
                    session_id: 2,
                    command_mode: false,
                },
                DesktopCommand::SyncUi,
            ]
        );
        let cancelled = coord.on_hud_action(HudAction::Cancel, 4_600_000_000);
        assert_eq!(
            cancelled,
            vec![
                DesktopCommand::CancelDictation { session_id: 2 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Resting);

        let started3 = coord.on_hud_action(HudAction::StartDictation, 5_000_000_000);
        assert_eq!(
            started3,
            vec![
                DesktopCommand::StartDictation {
                    session_id: 3,
                    command_mode: false,
                },
                DesktopCommand::SyncUi,
            ]
        );
        let esc_cancelled = coord.on_tap_event(RawTapEvent::KeyDown {
            timestamp_ns: 5_100_000_000,
            keycode: KVK_ESCAPE,
            flags: owo_macos::ModifierFlags::empty(),
        });
        assert_eq!(
            esc_cancelled,
            vec![
                DesktopCommand::CancelDictation { session_id: 3 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Resting);

        let started4 = coord.on_hud_action(HudAction::StartDictation, 6_000_000_000);
        assert_eq!(
            started4,
            vec![
                DesktopCommand::StartDictation {
                    session_id: 4,
                    command_mode: false,
                },
                DesktopCommand::SyncUi,
            ]
        );
        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 6_100_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        let tap_committed = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 6_180_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::empty(),
        });
        assert_eq!(
            tap_committed,
            vec![
                DesktopCommand::CommitDictation { session_id: 4 },
                DesktopCommand::SyncUi,
            ]
        );
        let _ = coord.on_worker_event(
            WorkerEvent::DictationFailed {
                session_id: 4,
                reason: "mic unavailable".to_owned(),
            },
            6_200_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Error);
        assert!(
            coord
                .on_hud_action(HudAction::StartDictation, 6_300_000_000)
                .is_empty()
        );

        let _ = coord.on_tick(10_000_000_000);
        assert_eq!(coord.hud_state(), HudState::Resting);
        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 11_000_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
        });
        assert_eq!(
            coord.daemon_status().dictation,
            DictationDisplayState::CommandMode
        );
        assert!(
            coord
                .on_hud_action(HudAction::StartDictation, 11_100_000_000)
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn esc_cancels_during_transcribing_and_listening_and_is_noop_when_idle()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let esc_event = |timestamp_ns| RawTapEvent::KeyDown {
            timestamp_ns,
            keycode: KVK_ESCAPE,
            flags: owo_macos::ModifierFlags::empty(),
        };

        assert!(coord.on_tap_event(esc_event(100_000_000)).is_empty());
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 1_000_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        assert_eq!(coord.hud_state(), HudState::Starting);
        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 1 },
            1_050_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Starting);
        let _ = coord.on_tick(1_300_000_000);
        assert_eq!(coord.hud_state(), HudState::Listening);
        let cancel_listening = coord.on_tap_event(esc_event(1_400_000_000));
        assert_eq!(
            cancel_listening,
            vec![
                DesktopCommand::CancelDictation { session_id: 1 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_000_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        let _ = coord.on_tap_event(RawTapEvent::Tick {
            timestamp_ns: 2_400_000_000,
        });
        let commit_cmds = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_500_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::empty(),
        });
        assert_eq!(
            commit_cmds,
            vec![
                DesktopCommand::CommitDictation { session_id: 2 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Processing);
        assert_eq!(
            coord.daemon_status().dictation,
            DictationDisplayState::Transcribing
        );

        let cancel_transcribing = coord.on_tap_event(esc_event(2_600_000_000));
        assert_eq!(
            cancel_transcribing,
            vec![
                DesktopCommand::CancelDictation { session_id: 2 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        assert!(
            coord
                .on_worker_event(
                    WorkerEvent::DictationAborted {
                        session_id: 2,
                        reason: "cancelled by user".to_owned(),
                    },
                    2_700_000_000,
                )
                .is_empty()
        );
        assert_eq!(coord.hud_state(), HudState::Resting);

        let _ = coord.on_hud_action(HudAction::StartDictation, 3_000_000_000);
        let _ = coord.on_hud_action(HudAction::Commit, 3_500_000_000);
        assert_eq!(coord.hud_state(), HudState::Processing);
        assert_eq!(
            coord.daemon_status().dictation,
            DictationDisplayState::Transcribing
        );
        let pill_cancel = coord.on_hud_action(HudAction::Cancel, 3_600_000_000);
        assert_eq!(
            pill_cancel,
            vec![
                DesktopCommand::CancelDictation { session_id: 3 },
                DesktopCommand::SyncUi,
            ]
        );
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

        assert!(coord.on_tap_event(esc_event(3_700_000_000)).is_empty());
        Ok(())
    }

    #[test]
    fn starting_state_handles_mic_active_upgrade_commit_and_cancel_races()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;

        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 1_000_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        assert_eq!(coord.hud_state(), HudState::Starting);

        let upgrade = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 1_050_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
        });
        assert!(upgrade.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
        assert_eq!(coord.hud_state(), HudState::Starting);

        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 1 },
            1_100_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Starting);
        let _ = coord.on_tick(1_300_000_000);
        assert_eq!(coord.hud_state(), HudState::CommandListening);

        let _ = coord.on_hud_action(HudAction::Cancel, 1_400_000_000);
        assert_eq!(coord.hud_state(), HudState::Resting);

        let _ = coord.on_hud_action(HudAction::StartDictation, 2_000_000_000);
        assert_eq!(coord.hud_state(), HudState::Starting);
        let commit_early = coord.on_hud_action(HudAction::Commit, 2_050_000_000);
        assert!(commit_early.contains(&DesktopCommand::CommitDictation { session_id: 2 }));
        assert_eq!(coord.hud_state(), HudState::Processing);

        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 2 },
            2_100_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Processing);
        assert_eq!(
            coord.feed_model().delivery_line(),
            "Transcribing locally on Apple Silicon…"
        );

        let upgrade_while_processing = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: 2_150_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
        });
        assert!(upgrade_while_processing.is_empty());
        assert_eq!(coord.hud_state(), HudState::Processing);
        assert!(
            coord
                .on_hud_action(HudAction::Commit, 2_200_000_000)
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn spin_up_holds_visual_cue_while_capturing_immediately_and_handles_upgrade_and_double_tap()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let t0 = 1_000_000_000u64;

        let started = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: t0,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        assert!(started.contains(&DesktopCommand::StartDictation {
            session_id: 1,
            command_mode: false,
        }));
        assert_eq!(coord.hud_state(), HudState::Starting);

        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 1 },
            t0 + 5_000_000,
        );
        assert_eq!(coord.hud_state(), HudState::Starting);

        let upgrade = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: t0 + 100_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
        });
        assert!(upgrade.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
        assert_eq!(coord.hud_state(), HudState::Starting);

        let _ = coord.on_tick(t0 + 299_000_000);
        assert_eq!(coord.hud_state(), HudState::Starting);
        let promoted = coord.on_tick(t0 + 300_000_000);
        assert!(promoted.contains(&DesktopCommand::SyncUi));
        assert_eq!(coord.hud_state(), HudState::CommandListening);

        let _ = coord.on_tap_event(RawTapEvent::KeyDown {
            timestamp_ns: t0 + 400_000_000,
            keycode: KVK_ESCAPE,
            flags: owo_macos::ModifierFlags::empty(),
        });
        assert_eq!(coord.hud_state(), HudState::Resting);

        let tap1_t0 = t0 + 2_000_000_000;
        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: tap1_t0,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::SECONDARY_FN,
        });
        let _ = coord.on_worker_event(
            WorkerEvent::MicrophoneActive { session_id: 2 },
            tap1_t0 + 5_000_000,
        );
        let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
            timestamp_ns: tap1_t0 + 80_000_000,
            keycode: owo_macos::KVK_FUNCTION,
            flags: owo_macos::ModifierFlags::empty(),
        });
        assert_eq!(coord.hud_state(), HudState::Starting);

        let _ = coord.on_tick(tap1_t0 + 310_000_000);
        assert_eq!(coord.hud_state(), HudState::Starting);

        let _ = coord.on_tick(tap1_t0 + 80_000_000 + owo_macos::DEFAULT_DOUBLE_TAP_WINDOW_NS);
        assert_eq!(coord.hud_state(), HudState::Resting);
        Ok(())
    }

    #[test]
    fn worker_cancel_token_aborts_before_injection_and_preserves_monotonic_watermark() {
        let token = SessionCancelToken::new();
        assert!(!token.is_cancelled(0));
        assert!(!token.is_cancelled(1));

        token.cancel(1);
        let inject_ran = AtomicBool::new(false);
        let aborted = run_if_not_cancelled(1, &token, || {
            inject_ran.store(true, Ordering::SeqCst);
            "pasted"
        });
        assert!(matches!(
            aborted,
            Err(WorkerEvent::DictationAborted { session_id: 1, .. })
        ));
        assert!(!inject_ran.load(Ordering::SeqCst));

        let completed = run_if_not_cancelled(2, &token, || {
            inject_ran.store(true, Ordering::SeqCst);
            "pasted"
        });
        assert!(matches!(completed, Ok("pasted")));
        assert!(inject_ran.load(Ordering::SeqCst));

        token.cancel(3);
        token.cancel(4);
        assert!(token.is_cancelled(3));
        assert!(token.is_cancelled(4));
        assert!(!token.is_cancelled(5));
        assert!(!token.is_cancelled(0));
    }

    #[test]
    fn post_release_tail_exits_early_when_session_is_cancelled()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(64);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;
        let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
            calls: Arc::new(AtomicUsize::new(0)),
            received_samples: Arc::new(Mutex::new(Vec::new())),
        }));
        let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
        let token = SessionCancelToken::new();

        tx.push_chunk(&synth_48k_tone(7_680, 0.25), 1_000_000);
        let mut ticks = 0_u64;
        let mut stop_called = false;
        capture_post_release_tail(
            &mut dsp,
            &mut asr,
            POST_RELEASE_TAIL_GRACE_MS,
            POST_RELEASE_SILENCE_STOP_MS,
            Duration::from_millis(8),
            || {
                stop_called = true;
            },
            |_| {
                ticks += 1;
                if ticks == 2 {
                    token.cancel(9);
                }
                !token.is_cancelled(9)
            },
        )?;
        assert!(stop_called);
        assert_eq!(ticks, 2, "tail grace must abort as soon as Esc cancels");
        Ok(())
    }

    struct MockPermissionBackend {
        mic_status: std::cell::Cell<MicrophoneTccStatus>,
        ax_status: std::cell::Cell<AccessibilityStatus>,
        mic_prompts: std::cell::Cell<usize>,
        ax_prompts: std::cell::Cell<usize>,
        opened_panes: RefCell<Vec<SystemSettingsPane>>,
        open_error: Option<String>,
    }

    impl MockPermissionBackend {
        fn new(mic: MicrophoneTccStatus, ax: AccessibilityStatus) -> Self {
            Self {
                mic_status: std::cell::Cell::new(mic),
                ax_status: std::cell::Cell::new(ax),
                mic_prompts: std::cell::Cell::new(0),
                ax_prompts: std::cell::Cell::new(0),
                opened_panes: RefCell::new(Vec::new()),
                open_error: None,
            }
        }
    }

    impl PermissionBackend for MockPermissionBackend {
        fn microphone_status(&self) -> MicrophoneTccStatus {
            self.mic_status.get()
        }

        fn request_microphone(&self) -> MicrophoneTccStatus {
            self.mic_prompts.set(self.mic_prompts.get() + 1);
            self.mic_status.get()
        }

        fn accessibility_status(&self) -> AccessibilityStatus {
            self.ax_status.get()
        }

        fn request_accessibility(&self) -> AccessibilityStatus {
            self.ax_prompts.set(self.ax_prompts.get() + 1);
            self.ax_status.get()
        }

        fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String> {
            if let Some(err) = &self.open_error {
                return Err(err.clone());
            }
            self.opened_panes.borrow_mut().push(pane);
            Ok(())
        }
    }

    #[test]
    fn service_rpc_dictation_command_mode_and_cancel_transitions()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            false,
            AccessibilityStatus::NotTrusted,
        )?;
        let perms = MockPermissionBackend::new(
            MicrophoneTccStatus::NotDetermined,
            AccessibilityStatus::NotTrusted,
        );

        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::DictationStart { command_mode: true },
            100,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: true,
                    ref state
                })
            } if state == "command_mode"
        ));
        assert!(cmds.iter().any(|c| matches!(
            c,
            DesktopCommand::StartDictation {
                command_mode: true,
                ..
            }
        )));

        let (resp, cmds) =
            handle_service_rpc_request(&mut coord, ServiceRpcRequest::DictationCancel, 200, &perms);
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: false,
                    ref state
                })
            } if state == "idle"
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::CancelDictation { .. }))
        );
        Ok(())
    }

    #[test]
    fn service_rpc_dispatch_covers_dictation_meeting_transcript_and_permissions()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            false,
            AccessibilityStatus::NotTrusted,
        )?;
        let perms = MockPermissionBackend::new(
            MicrophoneTccStatus::NotDetermined,
            AccessibilityStatus::NotTrusted,
        );

        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::DictationStart {
                command_mode: false,
            },
            100,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Dictation(DictationActionResponse { active: true, .. })
            }
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::StartDictation { .. }))
        );

        let (resp, cmds) =
            handle_service_rpc_request(&mut coord, ServiceRpcRequest::DictationStop, 200, &perms);
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Dictation(DictationActionResponse { .. })
            }
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::CommitDictation { .. }))
        );

        let (resp, cmds) =
            handle_service_rpc_request(&mut coord, ServiceRpcRequest::MeetingStart, 300, &perms);
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: true, .. })
            }
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::StartMeeting))
        );

        let (resp, cmds) =
            handle_service_rpc_request(&mut coord, ServiceRpcRequest::MeetingStop, 400, &perms);
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: false, .. })
            }
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::StopMeeting))
        );

        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::TranscriptCopyLast,
            500,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Err { ok: false, ref error } if error.code == "not_found"
        ));
        assert!(cmds.is_empty());

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::TranscriptFlagLast,
            500,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Err { ok: false, ref error } if error.code == "disabled"
        ));

        coord.set_feedback_enabled(true);
        let _ = coord.on_worker_event(
            WorkerEvent::DictationCommitted {
                session_id: 1,
                clean_text: "hello world".to_owned(),
                record_id: Some("dict-42".to_owned()),
                delivery: "Pasted".to_owned(),
            },
            600,
        );
        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::TranscriptCopyLast,
            650,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                    copied: true,
                    record_id: Some(ref id),
                })
            } if id == "dict-42"
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::CopyTextNow(_)))
        );

        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::TranscriptFlagLast,
            660,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::TranscriptFlag(TranscriptFlagResponse {
                    flagged: true,
                    trace_id: Some(ref id),
                })
            } if id == "dict-42"
        ));
        assert!(
            cmds.iter()
                .any(|c| matches!(c, DesktopCommand::FlagLastDictation))
        );

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsStatus,
            700,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionsStatus(PermissionsStatusResponse {
                    ref microphone,
                    ref accessibility,
                    ref audio_capture,
                })
            } if microphone == "not_determined"
                && accessibility == "not_trusted"
                && audio_capture == "unverified_until_capture"
        ));

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsRequest {
                permission: ServicePermissionKind::Microphone,
            },
            710,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                    permission: ServicePermissionKind::Microphone,
                    action: PermissionRequestAction::Prompted,
                    ..
                })
            }
        ));
        assert_eq!(perms.mic_prompts.get(), 1);

        perms.mic_status.set(MicrophoneTccStatus::Denied);
        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsRequest {
                permission: ServicePermissionKind::Microphone,
            },
            720,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                    permission: ServicePermissionKind::Microphone,
                    action: PermissionRequestAction::OpenedSettings,
                    ..
                })
            }
        ));
        assert_eq!(
            perms.opened_panes.borrow().as_slice(),
            &[SystemSettingsPane::Microphone]
        );

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsRequest {
                permission: ServicePermissionKind::Accessibility,
            },
            730,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                    permission: ServicePermissionKind::Accessibility,
                    action: PermissionRequestAction::Prompted,
                    ..
                })
            }
        ));
        assert_eq!(perms.ax_prompts.get(), 1);

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsRequest {
                permission: ServicePermissionKind::AudioCapture,
            },
            740,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                    permission: ServicePermissionKind::AudioCapture,
                    action: PermissionRequestAction::OpenedSettings,
                    ..
                })
            }
        ));

        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsOpenSettings {
                permission: ServiceSettingsPane::Keyboard,
            },
            750,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::PermissionOpenSettings(PermissionOpenSettingsResponse {
                    permission: ServiceSettingsPane::Keyboard,
                    opened: true,
                })
            }
        ));
        assert_eq!(
            perms.opened_panes.borrow().as_slice(),
            &[
                SystemSettingsPane::Microphone,
                SystemSettingsPane::AudioCapture,
                SystemSettingsPane::Keyboard,
            ]
        );

        let mut failing_perms =
            MockPermissionBackend::new(MicrophoneTccStatus::Denied, AccessibilityStatus::Trusted);
        failing_perms.open_error = Some("NSWorkspace rejected URL".to_owned());
        let (resp, _) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::PermissionsOpenSettings {
                permission: ServiceSettingsPane::Microphone,
            },
            760,
            &failing_perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Err { ok: false, ref error } if error.code == "platform_error"
        ));

        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::ThemeSet {
                preset: "Tokyo-Night".to_owned(),
            },
            770,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                    ref preset,
                    applied: true,
                })
            } if preset == "tokyo_night"
        ));
        assert_eq!(
            cmds,
            vec![DesktopCommand::ApplyTheme {
                preset: "tokyo_night".to_owned(),
            }]
        );

        for invalid in ["", "   ", "nonexistent_palette"] {
            let (resp, cmds) = handle_service_rpc_request(
                &mut coord,
                ServiceRpcRequest::ThemeSet {
                    preset: invalid.to_owned(),
                },
                780,
                &perms,
            );
            assert!(matches!(
                resp,
                ControlResponse::Err { ok: false, ref error } if error.code == "invalid_preset"
            ));
            assert!(cmds.is_empty());
        }
        Ok(())
    }

    fn zoom_audio_process(pid: i32) -> AudioProcessInfo {
        AudioProcessInfo {
            object_id: 100,
            pid,
            bundle_id: Some("us.zoom.xos".to_owned()),
            is_running_input: true,
            is_running_output: true,
        }
    }

    #[test]
    fn meeting_detection_off_mode_never_prompts_or_auto_starts() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        assert!(!coord.meeting_detection_enabled());

        let t0 = Instant::now();
        let zoom = [zoom_audio_process(4242)];
        assert!(coord.on_audio_processes(&zoom, t0, 1_000).is_empty());
        assert!(
            coord
                .on_audio_processes(&zoom, t0 + Duration::from_secs(30), 31_000)
                .is_empty()
        );
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(!coord.daemon_status().meeting.active);
        Ok(())
    }

    #[test]
    fn meeting_detection_prompt_accept_dismiss_rpc_and_timeout_lifecycle() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let settings = MeetingDetectionSettings {
            mode: MeetingAutoDetectMode::Prompt,
            auto_stop: true,
            start_debounce_secs: 5,
            stop_grace_secs: 10,
            prompt_timeout_secs: 15,
            dismiss_cooldown_secs: 180,
            ..MeetingDetectionSettings::default()
        };
        assert!(coord.set_meeting_detection_settings(settings).is_empty());
        assert!(coord.meeting_detection_enabled());

        let t0 = Instant::now();
        let zoom = [zoom_audio_process(5001)];
        assert!(coord.on_audio_processes(&zoom, t0, 1_000).is_empty());

        let cmds = coord.on_audio_processes(&zoom, t0 + Duration::from_secs(5), 6_000);
        assert_eq!(coord.hud_state(), HudState::MeetingDetected);
        assert!(cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: true,
        }));

        let dismiss_cmds =
            coord.on_hud_action_at(HudAction::Cancel, 7_000, t0 + Duration::from_secs(6));
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(
            dismiss_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
                bundle_id: "us.zoom.xos".to_owned(),
                app_name: "Zoom".to_owned(),
                active: false,
            })
        );
        assert!(
            coord
                .on_audio_processes(&zoom, t0 + Duration::from_secs(30), 31_000)
                .is_empty()
        );

        let zoom_next = [zoom_audio_process(5002)];
        assert!(
            coord
                .on_audio_processes(&zoom_next, t0 + Duration::from_secs(32), 33_000)
                .is_empty()
        );
        let cmds = coord.on_audio_processes(&zoom_next, t0 + Duration::from_secs(37), 38_000);
        assert_eq!(coord.hud_state(), HudState::MeetingDetected);
        assert!(cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: true,
        }));

        let perms =
            MockPermissionBackend::new(MicrophoneTccStatus::Granted, AccessibilityStatus::Trusted);
        let (rpc_resp, rpc_cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::MeetingDismissPrompt,
            39_000,
            &perms,
        );
        assert!(matches!(
            rpc_resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: false, .. })
            }
        ));
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(rpc_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: false,
        }));

        let zoom_timeout = [zoom_audio_process(5003)];
        let t_to = t0 + Duration::from_secs(40);
        assert!(
            coord
                .on_audio_processes(&zoom_timeout, t_to, 41_000)
                .is_empty()
        );
        let _ = coord.on_audio_processes(&zoom_timeout, t_to + Duration::from_secs(5), 46_000);
        assert_eq!(coord.hud_state(), HudState::MeetingDetected);

        let expired_cmds =
            coord.on_audio_processes(&zoom_timeout, t_to + Duration::from_secs(21), 62_000);
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(
            expired_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
                bundle_id: "us.zoom.xos".to_owned(),
                app_name: "Zoom".to_owned(),
                active: false,
            })
        );

        let zoom_accept = [zoom_audio_process(5004)];
        let t_acc = t_to + Duration::from_secs(25);
        assert!(
            coord
                .on_audio_processes(&zoom_accept, t_acc, 66_000)
                .is_empty()
        );
        let _ = coord.on_audio_processes(&zoom_accept, t_acc + Duration::from_secs(5), 71_000);
        assert_eq!(coord.hud_state(), HudState::MeetingDetected);

        let accept_cmds =
            coord.on_hud_action_at(HudAction::Commit, 72_000, t_acc + Duration::from_secs(6));
        assert_eq!(coord.hud_state(), HudState::MeetingRecording);
        assert!(coord.daemon_status().meeting.active);
        assert!(accept_cmds.contains(&DesktopCommand::StartMeeting));
        assert!(accept_cmds.contains(&DesktopCommand::OpenMeetingSurface));
        assert!(
            accept_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
                bundle_id: "us.zoom.xos".to_owned(),
                app_name: "Zoom".to_owned(),
                active: false,
            })
        );

        assert!(
            coord
                .on_audio_processes(&[], t_acc + Duration::from_secs(10), 76_000)
                .is_empty()
        );
        let stop_cmds = coord.on_audio_processes(&[], t_acc + Duration::from_secs(21), 87_000);
        assert!(!coord.daemon_status().meeting.active);
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(stop_cmds.contains(&DesktopCommand::StopMeeting));
        Ok(())
    }

    #[test]
    fn meeting_detection_auto_record_and_dictation_non_interference() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let settings = MeetingDetectionSettings {
            mode: MeetingAutoDetectMode::AutoRecord,
            auto_stop: true,
            start_debounce_secs: 5,
            stop_grace_secs: 10,
            dismiss_cooldown_secs: 180,
            ..MeetingDetectionSettings::default()
        };
        let _ = coord.set_meeting_detection_settings(settings);

        let _ = coord.start_dictation(1_000);
        assert_eq!(coord.hud_state(), HudState::Starting);
        let t0 = Instant::now();
        let zoom = [zoom_audio_process(6001)];
        assert!(coord.on_audio_processes(&zoom, t0, 2_000).is_empty());
        assert!(
            coord
                .on_audio_processes(&zoom, t0 + Duration::from_secs(10), 12_000)
                .is_empty()
        );
        assert!(!coord.daemon_status().meeting.active);
        assert_eq!(coord.hud_state(), HudState::Starting);

        let active_id = coord.active_dictation_id().unwrap_or(0);
        let _ = coord.on_worker_event(
            WorkerEvent::DictationEmpty {
                session_id: active_id,
            },
            13_000,
        );
        assert_eq!(coord.hud_state(), HudState::Resting);

        let t1 = t0 + Duration::from_secs(15);
        assert!(coord.on_audio_processes(&zoom, t1, 16_000).is_empty());
        let start_cmds = coord.on_audio_processes(&zoom, t1 + Duration::from_secs(5), 21_000);
        assert!(coord.daemon_status().meeting.active);
        assert_eq!(coord.hud_state(), HudState::MeetingRecording);
        assert!(start_cmds.contains(&DesktopCommand::StartMeeting));
        assert!(start_cmds.contains(&DesktopCommand::OpenMeetingSurface));

        assert!(
            coord
                .on_audio_processes(&[], t1 + Duration::from_secs(8), 24_000)
                .is_empty()
        );
        let stop_cmds = coord.on_audio_processes(&[], t1 + Duration::from_secs(19), 35_000);
        assert!(!coord.daemon_status().meeting.active);
        assert_eq!(coord.hud_state(), HudState::Resting);
        assert!(stop_cmds.contains(&DesktopCommand::StopMeeting));
        Ok(())
    }

    #[test]
    fn manual_meeting_and_manual_stop_snooze_do_not_misbehave() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let settings = MeetingDetectionSettings {
            mode: MeetingAutoDetectMode::AutoRecord,
            auto_stop: true,
            start_debounce_secs: 5,
            stop_grace_secs: 10,
            dismiss_cooldown_secs: 180,
            ..MeetingDetectionSettings::default()
        };
        let _ = coord.set_meeting_detection_settings(settings);

        let _ = coord.start_meeting(1_000);
        assert!(coord.daemon_status().meeting.active);
        let t0 = Instant::now();
        let zoom = [zoom_audio_process(7001)];
        assert!(coord.on_audio_processes(&zoom, t0, 2_000).is_empty());
        assert!(
            coord
                .on_audio_processes(&zoom, t0 + Duration::from_secs(6), 8_000)
                .is_empty()
        );
        assert!(
            coord
                .on_audio_processes(&[], t0 + Duration::from_secs(20), 22_000)
                .is_empty()
        );
        assert!(coord.daemon_status().meeting.active);

        let _ = coord.stop_meeting_at(t0 + Duration::from_secs(21));
        assert!(!coord.daemon_status().meeting.active);

        let t1 = t0 + Duration::from_secs(25);
        assert!(coord.on_audio_processes(&zoom, t1, 26_000).is_empty());
        let start_cmds = coord.on_audio_processes(&zoom, t1 + Duration::from_secs(5), 31_000);
        assert!(coord.daemon_status().meeting.active);
        assert!(start_cmds.contains(&DesktopCommand::StartMeeting));

        let _ = coord.stop_meeting_at(t1 + Duration::from_secs(6));
        assert!(!coord.daemon_status().meeting.active);
        assert!(
            coord
                .on_audio_processes(&zoom, t1 + Duration::from_secs(20), 46_000)
                .is_empty()
        );
        assert!(!coord.daemon_status().meeting.active);

        let zoom_debounced = [zoom_audio_process(7002)];
        let t2 = t1 + Duration::from_secs(30);
        assert!(
            coord
                .on_audio_processes(&zoom_debounced, t2, 56_000)
                .is_empty()
        );
        let _ = coord.start_dictation(57_000);
        let active_id = coord.active_dictation_id().unwrap_or(0);
        let _ = coord.on_worker_event(
            WorkerEvent::DictationEmpty {
                session_id: active_id,
            },
            58_000,
        );
        assert!(
            coord
                .on_audio_processes(&zoom_debounced, t2 + Duration::from_secs(10), 66_000)
                .is_empty()
        );
        assert!(!coord.daemon_status().meeting.active);
        Ok(())
    }

    #[test]
    fn live_meeting_tap_disabled_is_mic_only_fallback() -> MeetingResult<()> {
        let mut tap = LiveMeetingTap::Disabled;
        let mut buf = [0.0f32; 64];
        assert_eq!(tap.sample_rate_hz(), TARGET_SAMPLE_RATE_HZ);
        assert_eq!(tap.drain_chunk(&mut buf)?, None);
        assert!(!tap.any_tapped_process_running_output()?);
        assert_eq!(tap.active_output_transport()?, TransportType::Other(0));
        assert_eq!(tap.dropped_samples(), 0);
        tap.stop()?;
        Ok(())
    }

    #[test]
    fn vad_aggressiveness_maps_thresholds_and_builds_earshot_vad()
    -> Result<(), owo_audio::AudioError> {
        let expected = [(0, 0.30_f32), (1, 0.40_f32), (2, 0.50_f32), (3, 0.70_f32)];
        let silence = [0.0_f32; owo_audio::VAD_FRAME_SAMPLES];
        for (tier, threshold) in expected {
            assert!((vad_threshold_for_aggressiveness(tier) - threshold).abs() < 1e-6);
            let mut vad = build_earshot_vad(tier);
            let decision = vad.process_frame(&silence)?;
            assert!(!decision.is_speech);
        }
        assert!(
            (vad_threshold_for_aggressiveness(99) - owo_audio::DEFAULT_VAD_THRESHOLD).abs() < 1e-6
        );
        Ok(())
    }

    #[test]
    fn resolve_asr_model_id_honors_env_override_and_falls_back_to_config() {
        let cfg = SpeakConfig::default();
        assert_eq!(resolve_asr_model_id(None, &cfg), cfg.asr.model.as_str());
        assert_eq!(resolve_asr_model_id(Some(""), &cfg), cfg.asr.model.as_str());
        assert_eq!(
            resolve_asr_model_id(Some("   "), &cfg),
            cfg.asr.model.as_str()
        );
        assert_eq!(resolve_asr_model_id(Some("v3"), &cfg), "v3");
        assert_eq!(
            resolve_asr_model_id(Some(" parakeet-tdt-0.6b-v3 "), &cfg),
            "parakeet-tdt-0.6b-v3"
        );
    }

    #[test]
    fn resolve_sibling_owo_speak_bin_requires_sibling_and_never_falls_back_to_path()
    -> Result<(), Box<dyn std::error::Error>> {
        struct TempRoot(PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                if let Err(err) = std::fs::remove_dir_all(&self.0) {
                    eprintln!("sibling test cleanup failed: {err}");
                }
            }
        }

        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .parent()
                    .and_then(Path::parent)
                    .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
                    .join("target")
            });
        std::fs::create_dir_all(&base)?;
        let root = base.join(format!("owo-sibling-test-{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root)?;
        }
        let macos_dir = root.join("OwO Speak.app/Contents/MacOS");
        std::fs::create_dir_all(&macos_dir)?;
        let _guard = TempRoot(root.clone());

        let fake_ui = macos_dir.join("owo-ui");
        std::fs::write(&fake_ui, b"")?;

        assert_eq!(
            resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
            None,
            "missing sibling must fail closed instead of falling back to PATH"
        );

        let external_target = root.join("external-owo-speak");
        std::fs::write(&external_target, b"")?;
        let fake_helper = macos_dir.join("owo-speak");
        std::os::unix::fs::symlink(&external_target, &fake_helper)?;
        assert_eq!(
            resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
            None,
            "symlink sibling must fail closed"
        );
        std::fs::remove_file(&fake_helper)?;

        std::fs::write(&fake_helper, b"")?;
        assert_eq!(
            resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
            Some(fake_helper)
        );

        Ok(())
    }

    #[test]
    fn standalone_config_polling_suspends_when_owod_connected_and_resumes_on_disconnect() {
        let last = 1_000_000_000_u64;
        let after_interval = last + THEME_POLL_INTERVAL_NS;
        // Disconnected: polls once interval elapses (and immediately when last == 0).
        assert!(!should_poll_standalone_config(false, last + 100, last));
        assert!(should_poll_standalone_config(false, after_interval, last));
        assert!(should_poll_standalone_config(false, after_interval, 0));

        // Connected: suspended even well past the 500 ms poll interval.
        assert!(!should_poll_standalone_config(true, after_interval, last));
        assert!(!should_poll_standalone_config(
            true,
            last + THEME_POLL_INTERVAL_NS * 10,
            0
        ));
    }

    #[test]
    fn owod_status_rpc_and_control_live_state_metadata_flags() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            false,
            AccessibilityStatus::NotTrusted,
        )?;
        let initial = coord.control_live_state();
        assert_eq!(initial.live_state.as_deref(), Some("idle"));
        assert_eq!(initial.model_loaded, Some(false));
        assert_eq!(initial.permission_alert, Some(true));
        assert_eq!(initial.runtime_error, Some(false));

        let _ = coord.on_worker_event(
            WorkerEvent::BackendsUpdated {
                status: RuntimeBackendStatus {
                    asr_flavor: LiveAsrFlavor::CoreMlParakeetAne,
                    cleanup_backend: "qwen3-metal".to_owned(),
                    ..RuntimeBackendStatus::default()
                },
            },
            10_000,
        );
        let _ = coord.set_tap_status(true, AccessibilityStatus::Trusted);
        let ready = coord.control_live_state();
        assert_eq!(ready.model_loaded, Some(true));
        assert_eq!(ready.permission_alert, Some(false));

        let (resp_on, cmds_on) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::OwodStatus { connected: true },
            20_000,
            &RealPermissionBackend,
        );
        assert!(matches!(
            resp_on,
            ControlResponse::Ok {
                data: ServiceRpcResponse::OwodStatus(OwodStatusResponse { connected: true }),
                ..
            }
        ));
        assert_eq!(cmds_on, vec![DesktopCommand::SetOwodConnected(true)]);

        let (resp_off, cmds_off) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::OwodStatus { connected: false },
            30_000,
            &RealPermissionBackend,
        );
        assert!(matches!(
            resp_off,
            ControlResponse::Ok {
                data: ServiceRpcResponse::OwodStatus(OwodStatusResponse { connected: false }),
                ..
            }
        ));
        assert_eq!(cmds_off, vec![DesktopCommand::SetOwodConnected(false)]);
        Ok(())
    }

    #[test]
    fn worker_camera_disclosure_sync_tracks_dictation_meeting_precedence_and_shutdown()
    -> AppResult<()> {
        #[derive(Clone, Default)]
        struct CountNotifier(Arc<std::sync::atomic::AtomicUsize>);
        impl DarwinNotifier for CountNotifier {
            fn post(&self, _name: &str) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let workspace_root = manifest_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(manifest_dir.as_path());
        let base = workspace_root
            .join("target/test-tmp")
            .join(format!("owo-app-cam-{}", std::process::id()));
        if let Err(err) = std::fs::remove_dir_all(&base)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(AppError::Io {
                context: "clean prior test dir",
                source: err,
            });
        }
        std::fs::create_dir_all(&base).map_err(|source| AppError::Io {
            context: "create test dir",
            source,
        })?;
        std::fs::set_permissions(
            &base,
            std::os::unix::fs::PermissionsExt::from_mode(owo_core::PRIVATE_DIR_MODE),
        )
        .map_err(|source| AppError::Io {
            context: "chmod test dir",
            source,
        })?;
        let state_path = base.join("camera-state.json");
        let notifier = CountNotifier::default();
        let mut publisher = Some(CameraDisclosurePublisher::with_notifier(
            state_path.clone(),
            notifier.clone(),
        )?);
        let cfg = owo_core::CameraConfig {
            enabled: true,
            upstream_camera_id: Some("cam-live-1".to_owned()),
        };

        let read_state = || -> AppResult<owo_macos::CameraDisclosureState> {
            let bytes = std::fs::read(&state_path).map_err(|source| AppError::Io {
                context: "read camera state",
                source,
            })?;
            let payload: owo_macos::CameraDisclosurePayload = serde_json::from_slice(&bytes)
                .map_err(|err| AppError::Config {
                    context: "parse camera state",
                    message: err.to_string(),
                })?;
            Ok(payload.state)
        };

        sync_camera_disclosure(&mut publisher, &cfg, true, false, 1_000);
        assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Dictating);

        sync_camera_disclosure(&mut publisher, &cfg, true, true, 1_100);
        assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Recording);

        drop(publisher);
        assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Off);
        assert_eq!(notifier.0.load(std::sync::atomic::Ordering::Relaxed), 3);

        std::fs::remove_dir_all(&base).map_err(|source| AppError::Io {
            context: "remove test dir",
            source,
        })?;
        Ok(())
    }

    #[test]
    fn menu_bar_quit_and_restart_emit_terminal_commands_and_flush_active_sessions() -> AppResult<()>
    {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        assert_eq!(
            coord.on_menu_bar_action(MenuBarAction::Quit, 1_000),
            vec![DesktopCommand::DrainAndExit]
        );
        assert_eq!(
            coord.on_menu_bar_action(MenuBarAction::Restart, 2_000),
            vec![DesktopCommand::RestartAndExit]
        );

        let _ = coord.start_dictation(3_000);
        let quit_cmds = coord.on_menu_bar_action(MenuBarAction::Quit, 4_000);
        assert!(
            quit_cmds
                .iter()
                .any(|c| matches!(c, DesktopCommand::CommitDictation { .. }))
        );
        assert_eq!(quit_cmds.last(), Some(&DesktopCommand::DrainAndExit));

        let _ = coord.start_meeting(5_000);
        let restart_cmds = coord.on_menu_bar_action(MenuBarAction::Restart, 6_000);
        assert!(restart_cmds.contains(&DesktopCommand::StopMeeting));
        assert_eq!(restart_cmds.last(), Some(&DesktopCommand::RestartAndExit));

        let pending_restart = PendingExit::merge(None, true, 10_000);
        assert!(pending_restart.restart);
        assert!(!pending_restart.ready_to_terminate(true, 10_000));
        assert!(pending_restart.ready_to_terminate(false, 10_000));
        assert!(pending_restart.ready_to_terminate(true, 10_000 + EXIT_DRAIN_TIMEOUT_NS));

        let overridden_by_quit = PendingExit::merge(Some(pending_restart), false, 11_000);
        assert!(!overridden_by_quit.restart);
        let restart_after_quit = PendingExit::merge(Some(overridden_by_quit), true, 12_000);
        assert!(!restart_after_quit.restart);
        Ok(())
    }
}
