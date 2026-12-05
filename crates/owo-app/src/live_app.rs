//! Live interactive macOS desktop runloop for `OwO Speak.app` (`owo-ui`).
//!
//! Wires together:
//! - [`LiveDesktopCoordinator`] — pure, clock-injected, headlessly testable orchestrator bridging
//!   `HotkeyStateMachine`, `HudStateMachine`, `MenuBarState`, Accessibility retry, and Meeting timer.
//! - `LivePipelineWorker` — off-UI-thread audio/ASR/cleanup/injection & dual-channel Meeting Mode
//!   worker (zero blocking on AppKit's main thread so the 120 Hz Metal `o w o` pill stays smooth).
//! - [`run_live_desktop_app`] — native AppKit `NSApplicationActivationPolicy::Accessory` (`LSUIElement`)
//!   runloop mounting `NativeMenuBarController`, `OwOPillWindow`, `MetalWaveformRenderer`, and
//!   `EventTapHandle`.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::NSApplication;
use objc2_foundation::{NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSString, NSTimer};
use owo_asr::{
    AppleSpeechBackend, AppleSpeechConfig, ApprovedModelRoot, AsrBackend, AsrError, AsrRequest,
    CoreMlParakeetBackend, CoreMlParakeetConfig, FixtureAsrBackend, HotwordEntry, HotwordHints,
    MAX_CLAUSE_PAUSE_MS, MAX_HOTWORD_ALIASES, MIN_CLAUSE_PAUSE_MS, ModelBundleLimits,
    ProgressiveAsrSession, ProgressiveConfig, VAD_CONTINUE_THRESHOLD, parse_parakeet_vocab_json,
    samples_to_duration_ms, validate_mlmodelc_bundle,
};
use owo_audio::{
    AudioConfig, AudioSupervisor, AudioTransferConsumer, AuhalCaptureFactory, CaptureMode,
    CoreAudioHardware, DspWorker, EarshotVad, HostTimeBase, PRE_ROLL_MAX_MS, PRE_ROLL_MIN_MS,
    PreRollSnapshot, RouteHandlingOutcome, TARGET_SAMPLE_RATE_HZ, VadAudioFrame, VadEngine,
};
use owo_core::{
    AppContext, DictionaryEntry, FeedbackSettings, KeychainKeyProvider, MAX_CONTEXT_CHARS,
    SpeakConfig, ToneProfile, disable_core_dumps,
};
use owo_core_xpc::{CoreEngine, LiveCleanupBackend, resolve_live_cleanup_backend};
use owo_dictation::{
    AppProfile, ProfileSignalsOwned, ProgressiveClauseFormatter, UndoStrategy, VoiceCommand,
    classify_profile_with_agent, extract_dictionary_candidates, parse_voice_command,
    profiles::classify_from_context, select_undo_strategy, stitch_at_caret,
};
use owo_llm::{LifecycleConfig, RamState};
use owo_macos::{
    AccessibilityStatus, AudioCaptureTccStatus, CarbonHotKeyHandle, ContextExtractError,
    ContextExtractor, ContextExtractorConfig, ContextWorker, DictationDisplayState, EditOutcome,
    EditWatchConfig, EventTapHandle, ExtractedContext, FnConflictStatus, FocusMismatch,
    FocusProbeBackend, FocusSnapshot, HotkeyAction, HotkeyStateMachine, HotkeySummary, HudAction,
    HudEvent, HudState, HudStateMachine, InjectionConfig, InjectionResult, KVK_ESCAPE, MacOsError,
    MenuBarAction, MenuBarPaths, MenuBarState, MetalWaveformRenderer, MicrophoneTccStatus,
    NativeMenuBarController, OwOPillWindow, PasteboardBackend, PostPasteEditWatcher, RawTapEvent,
    RealAxEditProbeBackend, RealContextBackend, RealDirectAxBackend, RealFocusProbeBackend,
    RealKeyEventBackend, RealPasteboardBackend, Rect, RepoContext, RepoSymbol, ScreenGeometry,
    SharedMeterBuffer, SystemSettingsPane, TccPermissionsState, TextInjector, ThemePaths,
    ThemeWatcher, ThreadSleeper, TransientMarkers, TriggerKey, accessibility_status,
    active_screen_geometry, check_fn_conflict, configure_accessory_activation_policy,
    is_terminal_bundle, open_system_settings_pane, request_accessibility_trust_prompt,
};
use owo_meeting::{
    CoreAudioProcessTap, MeetingConfig, MeetingError, MeetingEvent, MeetingResult, MeetingSession,
    MicAudioSource, TapMode,
};
use owo_store::{
    ControlEvent, ControlLiveState, ControlPipeMessage, DICTIONARY_ENCRYPTED_FILENAME,
    FEEDBACK_AUDIO_SAMPLE_RATE_HZ, FEEDBACK_SCHEMA_VERSION, FeedbackSecurityContext, FeedbackStore,
    FeedbackTrace, InjectionOutcomeKind, MAX_FEEDBACK_AUDIO_SAMPLES, PostPasteEditRecord,
    PostPasteOutcomeKind, ProgressiveClauseTrace, SNIPPETS_ENCRYPTED_FILENAME, SaveTraceOutcome,
    StageLatenciesMs, TranscriptStore, VocabLoadMode, load_dictionary,
};
use zeroize::{Zeroize, Zeroizing};

use crate::commands::{
    AppPaths, add_dictionary_entry, build_dictation_pipeline_with_config, load_speak_config,
    save_speak_config,
};
use crate::error::{AppError, AppResult};
use crate::settings_ui::{
    new_settings_token, open_settings, parse_settings_url, settings_bundle_path, trigger_slug,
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
/// Audio/DSP worker sleep between empty SPSC polls while dictating (`8 ms`).
const AUDIO_POLL_SLEEP: Duration = Duration::from_millis(8);
/// Idle poll interval keeping the `AlwaysWarm` 500 ms `PreRollRing` fresh (`24 ms` ≈ 42 Hz).
const WARM_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(24);
/// Maximum post-release capture tail grace window (`250 ms`) preventing hotkey-release word clipping.
pub const POST_RELEASE_TAIL_GRACE_MS: u64 = 250;
/// Confirmed post-release VAD silence threshold (`120 ms`) for early tail-grace exit.
pub const POST_RELEASE_SILENCE_STOP_MS: u64 = 120;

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

/// Selected local ASR runtime flavor discovered at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveAsrFlavor {
    /// CoreML ANE Parakeet TDT `.mlmodelc` bundle installed locally.
    CoreMlParakeetAne,
    /// Apple on-device Speech (`DictationTranscriber` on macOS 26+ / on-device `SFSpeechRecognizer` on macOS 15+).
    AppleOnDeviceSpeech,
}

impl LiveAsrFlavor {
    /// Human-readable backend identifier for diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreMlParakeetAne => "coreml-parakeet-ane",
            Self::AppleOnDeviceSpeech => "apple-on-device-speech",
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

/// Non-destructive probe result for local CoreML ANE Parakeet discovery & bundle validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveAsrProbe {
    /// Selected local ASR flavor (`CoreMlParakeetAne` when validated bundles exist, else `AppleOnDeviceSpeech`).
    pub flavor: LiveAsrFlavor,
    /// Canonical or discovered bundle directory when `CoreMlParakeetAne` is ready.
    pub bundle_path: Option<PathBuf>,
    /// Explicit discovery/validation failure reason when falling back to Apple on-device Speech.
    pub fallback_reason: Option<String>,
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
    /// Stop live Meeting Mode and finalize encrypted `*.owot` transcript.
    StopMeeting,
    /// Synchronize native `OwOPillWindow`, `MetalWaveformRenderer`, and `NativeMenuBarController`.
    SyncUi,
    /// Attempt to re-arm `CGEventTap` after Accessibility permission is granted.
    RetryEventTap,
    /// Open the requested macOS System Settings privacy/keyboard pane.
    OpenSystemSettings(SystemSettingsPane),
    /// Reveal a local config or transcripts path in Finder / default editor.
    OpenLocalPath(PathBuf),
    /// Open the local settings web app (OwO Mux `owo-ui://speak/` or the default browser).
    OpenSettings,
    /// Copy plain text directly to the macOS clipboard on the main thread.
    CopyTextNow(String),
    /// Copy the most recent encrypted transcript to the clipboard.
    CopyLastTranscript,
    /// Export the most recent transcript to a timestamped Markdown file.
    ExportLastTranscript,
    /// Flag the most recent dictation trace in the opt-in encrypted feedback vault (`Cmd+Shift+B`).
    FlagLastDictation,
    /// Enable or disable the opt-in read-only local query socket (`control.sock`) in `speak.toml`
    /// and start/stop the isolated sibling `owo-speak control-socket serve` helper process.
    SetControlSocketEnabled(bool),
    /// Cleanly terminate the `NSApplication` runloop.
    Quit,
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
    /// Meeting Mode detected silent-zero `Ch1` (`kTCCServiceAudioCapture` denied).
    MeetingAudioCaptureDenied,
    /// Meeting Mode stopped cleanly.
    MeetingStopped {
        /// Saved encrypted record ID.
        record_id: String,
    },
    /// Meeting Mode failed to start or run.
    MeetingFailed {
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

/// Pure, clock-injected desktop coordinator testable headlessly without an AppKit window server.
pub struct LiveDesktopCoordinator {
    hotkey_sm: HotkeyStateMachine,
    desired_trigger: TriggerKey,
    hud_sm: HudStateMachine,
    menu_state: MenuBarState,
    backends: RuntimeBackendStatus,
    active_profile: Option<String>,
    active_repo: Option<String>,
    feed: TranscriptFeedModel,
    paths: MenuBarPaths,
    tap_armed: bool,
    last_tap_retry_ns: u64,
    meeting_started_ns: Option<u64>,
    last_transcript_id: Option<String>,
    active_dictation_id: Option<u64>,
    next_dictation_id: u64,
    pending_short_tap_hide_deadline_ns: Option<u64>,
}

impl LiveDesktopCoordinator {
    /// Creates a coordinator initialized with `config`, `paths`, and observed Accessibility trust.
    pub fn new(
        config: &UiHostConfig,
        paths: MenuBarPaths,
        tap_armed: bool,
        initial_accessibility: AccessibilityStatus,
    ) -> AppResult<Self> {
        let hotkey_sm = HotkeyStateMachine::new(config.hotkey)?;
        let hud_sm = HudStateMachine::new(config.hud)?;
        let menu_state = MenuBarState {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::from_trigger(config.hotkey.trigger, false),
            fn_conflict: check_fn_conflict(config.hotkey.trigger),
            permissions: TccPermissionsState {
                accessibility: initial_accessibility,
                microphone: MicrophoneTccStatus::NotDetermined,
                audio_capture: AudioCaptureTccStatus::UnverifiedUntilCapture,
            },
            ..MenuBarState::default()
        };
        let backends = RuntimeBackendStatus::default();
        let status_line = format_status_line(&menu_state, &backends);
        Ok(Self {
            hotkey_sm,
            desired_trigger: config.hotkey.trigger,
            hud_sm,
            menu_state,
            backends,
            active_profile: None,
            active_repo: None,
            feed: TranscriptFeedModel::with_trigger(status_line, config.hotkey.trigger),
            paths,
            tap_armed,
            last_tap_retry_ns: 0,
            meeting_started_ns: None,
            last_transcript_id: None,
            active_dictation_id: None,
            next_dictation_id: 1,
            pending_short_tap_hide_deadline_ns: None,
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
        let live_state = if self.menu_state.meeting.active {
            "meeting"
        } else {
            match self.menu_state.dictation {
                DictationDisplayState::Idle => "idle",
                DictationDisplayState::Listening => "listening",
                DictationDisplayState::Transcribing => "transcribing",
                DictationDisplayState::CommandMode => "command_mode",
            }
        };
        ControlLiveState {
            live_state: Some(live_state.to_owned()),
            active_profile: self.active_profile.clone(),
            asr_flavor: Some(self.backends.asr_flavor.label().to_owned()),
            cleanup_backend: Some(self.backends.cleanup_backend.clone()),
            active_repo: self.active_repo.clone(),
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

    /// Switches the active [`HotkeyStateMachine`], Menu Bar summary, and feed copy to `trigger`
    /// (used for temporary Carbon `Cmd+O` fallback and promotion back to `Fn`).
    pub fn set_active_trigger(&mut self, trigger: TriggerKey) -> AppResult<bool> {
        if self.hotkey_sm.config().trigger == trigger {
            return Ok(false);
        }
        let mut next_cfg = self.hotkey_sm.config();
        next_cfg.trigger = trigger;
        self.hotkey_sm = HotkeyStateMachine::new(next_cfg)?;
        self.menu_state.hotkey = HotkeySummary::from_trigger(trigger, false);
        self.menu_state.fn_conflict = check_fn_conflict(trigger);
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

    fn refresh_trigger_notice(&mut self) {
        let active = self.hotkey_sm.config().trigger;
        self.menu_state.notice = (active != self.desired_trigger).then(|| {
            format!(
                "{} needs Accessibility — using {} until granted",
                trigger_display_label(self.desired_trigger),
                trigger_display_label(active)
            )
        });
    }

    /// Applies periodic `EventTapHandle::is_healthy()` and live `check_fn_conflict()` probe
    /// results, scheduling immediate tap recreation when a post-sleep dead tap or TCC revocation
    /// is detected and refreshing the `Fn` conflict banner without requiring a restart.
    pub fn on_tap_health_check(
        &mut self,
        tap_healthy: bool,
        ax_status: AccessibilityStatus,
        fn_conflict: FnConflictStatus,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        let mut changed = false;

        if self.menu_state.fn_conflict != fn_conflict {
            self.menu_state.fn_conflict = fn_conflict;
            changed = true;
        }

        if self.tap_armed && !tap_healthy {
            self.tap_armed = false;
            let reported = if ax_status == AccessibilityStatus::Trusted {
                AccessibilityStatus::TapUnavailable
            } else {
                ax_status
            };
            self.menu_state.permissions.accessibility = reported;
            self.refresh_feed_status();
            changed = true;
            out.push(DesktopCommand::RetryEventTap);
        }

        if changed {
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Current HUD state (`Hidden`, `Listening`, `Processing`, `MeetingRecording`, `Committed`, `Error`).
    #[must_use]
    pub const fn hud_state(&self) -> HudState {
        self.hud_sm.state()
    }

    /// Current Menu Bar state snapshot.
    #[must_use]
    pub const fn menu_state(&self) -> &MenuBarState {
        &self.menu_state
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

    /// Synchronizes the Menu Bar opt-in control socket flag (loaded from `speak.toml` at startup).
    pub fn set_control_socket_enabled(&mut self, enabled: bool) {
        self.menu_state.control_socket_enabled = enabled;
    }

    /// Synchronizes the opt-in feedback vault flag (loaded from `speak.toml` at startup).
    pub fn set_feedback_enabled(&mut self, enabled: bool) {
        self.menu_state.feedback_enabled = enabled;
    }

    /// Handles the optional global Carbon `Cmd+Shift+B` hotkey press when `feedback.enabled == true`.
    pub fn on_flag_hotkey(&mut self) -> Vec<DesktopCommand> {
        if !self.menu_state.feedback_enabled {
            return Vec::new();
        }
        self.feed
            .set_delivery("Flagged last dictation in encrypted local feedback vault.".to_owned());
        vec![DesktopCommand::FlagLastDictation, DesktopCommand::SyncUi]
    }

    /// Updates `CGEventTap` armed status after an initial start or retry attempt.
    pub fn set_tap_status(&mut self, armed: bool, status: AccessibilityStatus) -> bool {
        let changed =
            self.tap_armed != armed || self.menu_state.permissions.accessibility != status;
        self.tap_armed = armed;
        self.menu_state.permissions.accessibility = status;
        if changed {
            self.refresh_feed_status();
        }
        changed
    }

    /// Feeds one raw `CGEventTap` event through [`HotkeyStateMachine`] and maps actions to commands.
    pub fn on_tap_event(&mut self, event: RawTapEvent) -> Vec<DesktopCommand> {
        let immediate_cancel = matches!(
            event,
            RawTapEvent::KeyDown {
                keycode: KVK_ESCAPE,
                ..
            } | RawTapEvent::OtherKeyPressed { .. }
        );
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
        out
    }

    /// Handles a click on the floating OwO Pill's left `×` or right `✓` circular button.
    pub fn on_hud_action(&mut self, action: HudAction, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        let _ = self.hud_sm.handle_event(HudEvent::ButtonClicked {
            action,
            timestamp_ns: now_ns,
        });
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        match action {
            HudAction::Cancel => self.cancel_dictation_transition(now_ns, false, &mut out),
            HudAction::Commit => self.commit_dictation_transition(now_ns, &mut out),
        }
        out
    }

    /// Handles a native `NSStatusItem` Menu Bar click.
    pub fn on_menu_action(&mut self, action: MenuBarAction, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        match action {
            MenuBarAction::StartDictation => {
                self.start_dictation_transition(false, now_ns, &mut out);
            }
            MenuBarAction::StopDictation => {
                if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
                    self.hotkey_sm = fresh;
                }
                self.commit_dictation_transition(now_ns, &mut out);
            }
            MenuBarAction::StartMeeting => {
                if !self.menu_state.meeting.active {
                    self.menu_state.meeting.active = true;
                    self.menu_state.meeting.elapsed_secs = 0;
                    self.meeting_started_ns = Some(now_ns);
                    let _ = self.hud_sm.handle_event(HudEvent::StartMeeting {
                        timestamp_ns: now_ns,
                    });
                    out.push(DesktopCommand::StartMeeting);
                    out.push(DesktopCommand::SyncUi);
                }
            }
            MenuBarAction::StopMeeting => {
                if self.menu_state.meeting.active {
                    self.menu_state.meeting.active = false;
                    self.meeting_started_ns = None;
                    let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                    out.push(DesktopCommand::StopMeeting);
                    out.push(DesktopCommand::SyncUi);
                }
            }
            MenuBarAction::CopyLastTranscript => {
                if let Some(text) = self.feed.latest_text() {
                    let owned = text.to_owned();
                    self.feed
                        .set_delivery("Copied latest transcript to clipboard.".to_owned());
                    out.push(DesktopCommand::CopyTextNow(owned));
                    out.push(DesktopCommand::SyncUi);
                } else {
                    out.push(DesktopCommand::CopyLastTranscript);
                }
            }
            MenuBarAction::ExportLastTranscript => out.push(DesktopCommand::ExportLastTranscript),
            MenuBarAction::OpenTranscriptsFolder => {
                out.push(DesktopCommand::OpenLocalPath(
                    self.paths.transcripts_dir.clone(),
                ));
            }
            MenuBarAction::OpenSnippets => {
                out.push(DesktopCommand::OpenLocalPath(
                    self.paths.snippets_path.clone(),
                ));
            }
            MenuBarAction::OpenPersonalDictionary => {
                out.push(DesktopCommand::OpenLocalPath(
                    self.paths.dictionary_path.clone(),
                ));
            }
            MenuBarAction::ToggleControlSocket => {
                self.menu_state.control_socket_enabled = !self.menu_state.control_socket_enabled;
                let enabled = self.menu_state.control_socket_enabled;
                self.feed.set_delivery(if enabled {
                    "OwO Mux local query socket (control.sock) enabled.".to_owned()
                } else {
                    "OwO Mux local query socket (control.sock) disabled.".to_owned()
                });
                out.push(DesktopCommand::SetControlSocketEnabled(enabled));
                out.push(DesktopCommand::SyncUi);
            }
            MenuBarAction::OpenSystemSettings(pane) => {
                out.push(DesktopCommand::OpenSystemSettings(pane));
            }
            MenuBarAction::OpenSettings => out.push(DesktopCommand::OpenSettings),
            MenuBarAction::FlagLastDictation => {
                if self.menu_state.feedback_enabled {
                    self.feed.set_delivery(
                        "Flagged last dictation in encrypted local feedback vault.".to_owned(),
                    );
                    out.push(DesktopCommand::FlagLastDictation);
                    out.push(DesktopCommand::SyncUi);
                }
            }
            MenuBarAction::Quit => out.push(DesktopCommand::Quit),
        }
        out
    }

    /// Handles an asynchronous [`WorkerEvent`] reported by the background pipeline worker.
    pub fn on_worker_event(&mut self, event: WorkerEvent, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        match event {
            WorkerEvent::BackendsUpdated { status } => {
                self.backends = status;
                self.refresh_feed_status();
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::InitialTranscriptsLoaded { entries } => {
                if let Some(first) = entries.first() {
                    self.last_transcript_id = Some(first.id.clone());
                    self.menu_state.has_last_transcript = true;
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
                    self.menu_state.permissions.microphone = MicrophoneTccStatus::Granted;
                    self.feed.set_delivery(
                        "Listening to microphone… pauses format live, release hotkey to paste."
                            .to_owned(),
                    );
                    self.refresh_feed_status();
                    out.push(DesktopCommand::SyncUi);
                }
            }
            WorkerEvent::DictationPartial {
                session_id,
                live_text,
            } => {
                if self.active_dictation_id == Some(session_id)
                    && self.menu_state.dictation != DictationDisplayState::CommandMode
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
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.menu_state.dictation = DictationDisplayState::Idle;
                let entry_id = record_id
                    .clone()
                    .unwrap_or_else(|| format!("dict-{now_ns}"));
                if let Some(id) = record_id {
                    self.last_transcript_id = Some(id);
                    self.menu_state.has_last_transcript = true;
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
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.menu_state.dictation = DictationDisplayState::Idle;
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
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.menu_state.dictation = DictationDisplayState::Idle;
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
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.menu_state.dictation = DictationDisplayState::Idle;
                if reason.to_ascii_lowercase().contains("microphone") {
                    self.menu_state.permissions.microphone = MicrophoneTccStatus::Denied;
                }
                self.feed.set_delivery(format!("Last error: {reason}"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStarted { record_id } => {
                self.last_transcript_id = Some(record_id);
                self.menu_state.has_last_transcript = true;
                self.menu_state.permissions.audio_capture =
                    AudioCaptureTccStatus::ActiveAudioDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingAudioCaptureDenied => {
                self.menu_state.permissions.audio_capture =
                    AudioCaptureTccStatus::SilentZeroDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStopped { record_id } => {
                self.menu_state.meeting.active = false;
                self.meeting_started_ns = None;
                self.last_transcript_id = Some(record_id);
                self.menu_state.has_last_transcript = true;
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingFailed { .. } => {
                self.menu_state.meeting.active = false;
                self.meeting_started_ns = None;
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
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
            if self.active_dictation_id.is_none() && !self.menu_state.meeting.active {
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            }
        }
        let _ = self.hud_sm.tick(now_ns);
        if self.hud_sm.state() != hud_before {
            need_sync = true;
        }

        if let Some(started_ns) = self.meeting_started_ns
            && self.menu_state.meeting.active
        {
            let elapsed_secs = now_ns.saturating_sub(started_ns) / 1_000_000_000;
            if elapsed_secs != self.menu_state.meeting.elapsed_secs {
                self.menu_state.meeting.elapsed_secs = elapsed_secs;
                need_sync = true;
            }
        }

        if !self.tap_armed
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

    fn refresh_feed_status(&mut self) {
        self.feed.set_status(
            format_status_line(&self.menu_state, &self.backends),
            self.menu_state.dictation.is_active(),
        );
    }

    fn start_dictation_transition(
        &mut self,
        command_mode: bool,
        now_ns: u64,
        out: &mut Vec<DesktopCommand>,
    ) {
        self.pending_short_tap_hide_deadline_ns = None;
        if let Some(session_id) = self.active_dictation_id {
            if command_mode {
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.menu_state.dictation = DictationDisplayState::CommandMode;
                self.feed
                    .set_delivery("Command Mode active — speak rewrite instruction…".to_owned());
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::StartCommandListening {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::UpgradeToCommandMode { session_id });
                out.push(DesktopCommand::SyncUi);
            }
            return;
        }
        let session_id = self.next_dictation_id;
        self.next_dictation_id = self.next_dictation_id.saturating_add(1);
        self.active_dictation_id = Some(session_id);
        self.menu_state.dictation = if command_mode {
            DictationDisplayState::CommandMode
        } else {
            DictationDisplayState::Listening
        };
        self.feed.set_delivery("Opening microphone…".to_owned());
        self.refresh_feed_status();
        let hud_event = if command_mode {
            HudEvent::StartCommandListening {
                timestamp_ns: now_ns,
            }
        } else {
            HudEvent::StartListening {
                timestamp_ns: now_ns,
            }
        };
        let _ = self.hud_sm.handle_event(hud_event);
        out.push(DesktopCommand::StartDictation {
            session_id,
            command_mode,
        });
        out.push(DesktopCommand::SyncUi);
    }

    fn commit_dictation_transition(&mut self, now_ns: u64, out: &mut Vec<DesktopCommand>) {
        let Some(session_id) = self.active_dictation_id else {
            return;
        };
        self.menu_state.dictation = DictationDisplayState::Transcribing;
        self.feed
            .set_delivery("Transcribing locally on Apple Silicon…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartProcessing {
            timestamp_ns: now_ns,
        });
        out.push(DesktopCommand::CommitDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }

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
        self.menu_state.dictation = DictationDisplayState::Idle;
        self.refresh_feed_status();
        if defer_hud_hide_for_double_tap {
            // Keep the pill smoothly visible across the double-tap window so Tap 1 -> Tap 2
            // never strobes the HUD off and back on; `on_tick` returns to idle if no Tap 2 arrives.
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

fn format_status_line(menu: &MenuBarState, backends: &RuntimeBackendStatus) -> String {
    let ax_label = match menu.permissions.accessibility {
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
        menu.dictation.label(),
        menu.hotkey.label(),
        backends.asr_flavor.label(),
        fallback(&backends.asr_fallback_reason),
        cleanup_suffix,
        fallback(&backends.cleanup_fallback_reason),
    )
}

/// Maps `models_dir` to the strictest matching [`ApprovedModelRoot`] accepted by
/// `owo_asr::validate_mlmodelc_bundle` (`com.apple.aned.read-only`), avoiding `AppBundle`
/// rejections on `~/Library/...` and custom `OWO_SPEAK_MODELS_DIR` paths.
#[must_use]
pub fn approved_model_root_for(dir: &Path) -> ApprovedModelRoot {
    use std::ffi::OsStr;
    use std::path::Component;

    let has_app_bundle = dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name.to_string_lossy().ends_with(".app")));
    let has_contents = dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Contents")));
    if has_app_bundle && has_contents {
        return ApprovedModelRoot::AppBundle(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Group Containers")))
    {
        return ApprovedModelRoot::AppGroupContainer(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Library")))
    {
        return ApprovedModelRoot::XpcContainerLibrary(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Documents")))
    {
        return ApprovedModelRoot::XpcContainerDocuments(dir.to_path_buf());
    }

    ApprovedModelRoot::SecurityScopedDirectory(dir.to_path_buf())
}

/// Upstream FluidAudio token table shipped next to the four Parakeet `.mlmodelc` bundles.
const PARAKEET_VOCAB_FILE: &str = "parakeet_vocab.json";

/// Last path component of a bundle path for error messages (empty if not UTF-8).
fn rel_file_name(rel: &Path) -> &str {
    rel.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
}

/// Discovers and validates a local CoreML ANE Parakeet TDT `.mlmodelc` layout under `models_dir`,
/// supporting BOTH:
/// - flat layout (`<models_dir>/{Preprocessor,Encoder,Decoder,JointDecision}.mlmodelc` + `parakeet_vocab.json`), and
/// - nested layout (`<models_dir>/parakeet-tdt-0.6b-v{2,3}.mlmodelc/` holding the same files, plus optional `preferred_model_id`).
///
/// This is the upstream FluidInference CoreML export layout, shipped unmodified by `owo-fetch`.
///
/// Returns `Ok(None)` when no Parakeet bundle is installed, `Ok(Some(cfg))` when all required
/// bundles pass [`validate_mlmodelc_bundle`], or `Err(reason)` when a partial/corrupt/unapproved
/// bundle is detected (never silently swallowed).
pub fn discover_coreml_parakeet_config(
    models_dir: &Path,
    preferred_model_id: Option<&str>,
) -> Result<Option<CoreMlParakeetConfig>, String> {
    if !models_dir.is_dir() {
        return Ok(None);
    }

    let mut prefixes: Vec<PathBuf> = Vec::new();
    let mut push_unique = |rel: PathBuf| {
        if !prefixes.contains(&rel) {
            prefixes.push(rel);
        }
    };

    if let Some(raw_id) = preferred_model_id {
        let id = raw_id.trim();
        if !id.is_empty() && !id.contains(['/', '\\']) && id != ".." && id != "." {
            if id.ends_with(".mlmodelc") {
                push_unique(PathBuf::from(id));
            } else {
                push_unique(PathBuf::from(format!("{id}.mlmodelc")));
                push_unique(PathBuf::from(id));
            }
        }
    }
    push_unique(PathBuf::new());
    push_unique(PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc"));
    push_unique(PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc"));

    let mut first_error: Option<String> = None;
    let limits = ModelBundleLimits::default();

    for prefix in prefixes {
        let base_dir = if prefix.as_os_str().is_empty() {
            models_dir.to_path_buf()
        } else {
            models_dir.join(&prefix)
        };
        if !base_dir.is_dir() {
            continue;
        }

        let pre_rel = prefix.join("Preprocessor.mlmodelc");
        let enc_rel = prefix.join("Encoder.mlmodelc");
        let dec_rel = prefix.join("Decoder.mlmodelc");
        let joint_rel = prefix.join("JointDecision.mlmodelc");
        let vocab_path = base_dir.join(PARAKEET_VOCAB_FILE);

        let required = [&pre_rel, &enc_rel, &dec_rel, &joint_rel]
            .map(|rel| (rel_file_name(rel), models_dir.join(rel).is_dir()));
        let vocab_exists = vocab_path.is_file();

        if !vocab_exists && required.iter().all(|(_, present)| !present) {
            if !prefix.as_os_str().is_empty() && first_error.is_none() {
                first_error = Some(format!(
                    "Parakeet bundle directory `{}` is missing Preprocessor, Encoder, Decoder and JointDecision .mlmodelc and {PARAKEET_VOCAB_FILE}",
                    base_dir.display()
                ));
            }
            continue;
        }

        let missing: Vec<&str> = required
            .iter()
            .filter(|(_, present)| !present)
            .map(|(name, _)| *name)
            .chain((!vocab_exists).then_some(PARAKEET_VOCAB_FILE))
            .collect();
        if !missing.is_empty() {
            if first_error.is_none() {
                first_error = Some(format!(
                    "incomplete CoreML Parakeet layout in `{}` (missing: {})",
                    base_dir.display(),
                    missing.join(", ")
                ));
            }
            continue;
        }

        let vocab = match std::fs::read_to_string(&vocab_path)
            .map_err(|err| err.to_string())
            .and_then(|text| parse_parakeet_vocab_json(&text).map_err(|err| err.to_string()))
        {
            Ok(vocab) => vocab,
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(format!(
                        "invalid Parakeet vocab `{}`: {err}",
                        vocab_path.display()
                    ));
                }
                continue;
            }
        };

        let approved_root = approved_model_root_for(models_dir);
        let cfg =
            CoreMlParakeetConfig::new(approved_root, pre_rel, enc_rel, dec_rel, joint_rel, vocab);

        if let Err(err) = validate_coreml_parakeet_config(&cfg, &limits) {
            if first_error.is_none() {
                first_error = Some(format!(
                    "CoreML Parakeet validation failed in `{}`: {err}",
                    base_dir.display()
                ));
            }
            continue;
        }

        return Ok(Some(cfg));
    }

    if let Some(reason) = first_error {
        return Err(reason);
    }
    Ok(None)
}

fn validate_coreml_parakeet_config(
    cfg: &CoreMlParakeetConfig,
    limits: &ModelBundleLimits,
) -> Result<(), String> {
    cfg.validate().map_err(|err| err.to_string())?;
    for rel in [
        &cfg.preprocessor_rel,
        &cfg.encoder_rel,
        &cfg.decoder_rel,
        &cfg.joint_rel,
    ] {
        validate_mlmodelc_bundle(&cfg.approved_root, rel, limits)
            .map_err(|err| format!("{}: {err}", rel_file_name(rel)))?;
    }
    Ok(())
}

/// Probes whether local CoreML ANE Parakeet TDT bundles are installed and structurally valid,
/// returning explicit diagnostics whenever falling back to `apple-on-device-speech`.
#[must_use]
pub fn probe_live_asr_backend(
    models_dir: Option<&Path>,
    preferred_model_id: Option<&str>,
) -> LiveAsrProbe {
    let Some(dir) = models_dir else {
        return LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some("no local models directory configured or discovered".to_owned()),
        };
    };

    if !dir.is_dir() {
        return LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(format!(
                "models directory `{}` does not exist",
                dir.display()
            )),
        };
    }

    match discover_coreml_parakeet_config(dir, preferred_model_id) {
        Ok(Some(cfg)) => {
            let bundle_dir = cfg
                .preprocessor_rel
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| dir.to_path_buf(), |p| dir.join(p));
            LiveAsrProbe {
                flavor: LiveAsrFlavor::CoreMlParakeetAne,
                bundle_path: Some(bundle_dir),
                fallback_reason: None,
            }
        }
        Ok(None) => LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(format!(
                "no CoreML Parakeet TDT .mlmodelc bundle found in `{}`",
                dir.display()
            )),
        },
        Err(reason) => LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(reason),
        },
    }
}

/// Resolves the best available 100% local ASR backend with zero cloud calls:
/// 1. CoreML ANE Parakeet TDT `.mlmodelc` bundle if installed locally (flat or nested);
/// 2. Apple on-device Speech (`DictationTranscriber` on macOS 26+ or strict on-device
///    `SFSpeechRecognizer` with `requiresOnDeviceRecognition = true` on macOS 15+).
pub fn open_live_asr_backend(
    models_dir: Option<&Path>,
) -> AppResult<(Box<dyn AsrBackend>, LiveAsrFlavor)> {
    let (backend, flavor, _fallback_reason) = open_live_asr_backend_for_model(models_dir, None)?;
    Ok((backend, flavor))
}

/// Resolves the best available 100% local ASR backend for `preferred_model_id`, logging and
/// returning any CoreML ANE discovery, validation, or load error instead of swallowing it silently.
pub fn open_live_asr_backend_for_model(
    models_dir: Option<&Path>,
    preferred_model_id: Option<&str>,
) -> AppResult<(Box<dyn AsrBackend>, LiveAsrFlavor, Option<String>)> {
    let fallback_reason = if let Some(dir) = models_dir {
        match try_open_coreml_parakeet(dir, preferred_model_id) {
            Ok(Some(backend)) => {
                return Ok((backend, LiveAsrFlavor::CoreMlParakeetAne, None));
            }
            Ok(None) => Some(format!(
                "no CoreML Parakeet TDT .mlmodelc bundle found in `{}`",
                dir.display()
            )),
            Err(reason) => {
                eprintln!(
                    "owo-speak: CoreML ANE Parakeet unavailable ({reason}); falling back to apple-on-device-speech"
                );
                Some(reason)
            }
        }
    } else {
        Some("no local models directory configured or discovered".to_owned())
    };

    let apple = AppleSpeechBackend::open(AppleSpeechConfig::default()).map_err(|err| {
        AppError::Config {
            context: "live ASR backend",
            message: format!(
                "no local ASR backend available (no Parakeet bundle in the models dir and Apple on-device Speech failed): {err}"
            ),
        }
    })?;
    Ok((
        Box::new(apple),
        LiveAsrFlavor::AppleOnDeviceSpeech,
        fallback_reason,
    ))
}

fn try_open_coreml_parakeet(
    models_dir: &Path,
    preferred_model_id: Option<&str>,
) -> Result<Option<Box<dyn AsrBackend>>, String> {
    let Some(cfg) = discover_coreml_parakeet_config(models_dir, preferred_model_id)? else {
        return Ok(None);
    };
    let backend = CoreMlParakeetBackend::open(cfg)
        .map_err(|err| format!("CoreML ANE Parakeet load failed: {err}"))?;
    Ok(Some(Box::new(backend)))
}

/// Returns [`owo_core_xpc::default_models_dir`] when it exists on disk.
#[must_use]
pub fn discover_models_dir() -> Option<PathBuf> {
    owo_core_xpc::default_models_dir().filter(|dir| dir.is_dir())
}

enum WorkerCommand {
    StartDictation { session_id: u64, command_mode: bool },
    UpgradeToCommandMode { session_id: u64 },
    CommitDictation { session_id: u64 },
    CancelDictation { session_id: u64 },
    StartMeeting,
    StopMeeting,
    CopyLastTranscript { record_id: Option<String> },
    ExportLastTranscript { record_id: Option<String> },
    FlagLastDictation { record_id: Option<String> },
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
pub fn inject_preroll_snapshot_into_asr(
    preroll: &PreRollSnapshot,
    vad: &mut dyn VadEngine,
    asr_session: &mut ProgressiveAsrSession,
    timebase: HostTimeBase,
) -> usize {
    let samples = preroll.samples.expose();
    if samples.is_empty() {
        return 0;
    }

    let frame_len = vad.frame_samples().max(1);
    let mut injected = 0_usize;
    let mut offset = 0_usize;

    while offset + frame_len <= samples.len() {
        let slice = &samples[offset..offset + frame_len];
        let Ok(decision) = vad.process_frame(slice) else {
            break;
        };
        let delta_ticks = timebase
            .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
            .unwrap_or(0);
        let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
        if asr_session
            .push_frame(slice, decision, frame_host_time)
            .is_ok()
        {
            injected += slice.len();
        }
        offset += frame_len;
    }

    if offset < samples.len() {
        let tail = &samples[offset..];
        let mut padded = vec![0.0_f32; frame_len];
        padded[..tail.len()].copy_from_slice(tail);
        if let Ok(decision) = vad.process_frame(&padded) {
            let delta_ticks = timebase
                .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
                .unwrap_or(0);
            let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
            if asr_session
                .push_frame(tail, decision, frame_host_time)
                .is_ok()
            {
                injected += tail.len();
            }
        }
    }

    injected
}

/// Loop-drains `dsp.poll_once()` until the Tier-1 transfer ring is empty, forwarding every aligned
/// 16 ms [`VadAudioFrame`] directly to [`ProgressiveAsrSession`] with zero fake VAD fallbacks.
pub fn drain_dsp_frames_into_asr(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    mut on_frame: impl FnMut(&VadAudioFrame),
) -> usize {
    let mut forwarded_samples = 0_usize;
    while let Ok(report) = dsp.poll_once() {
        if report.input_samples_drained == 0 {
            break;
        }
        for frame in &report.vad_frames {
            on_frame(frame);
            if asr_session
                .push_frame(&frame.samples_16k, frame.decision, frame.start_host_time)
                .is_ok()
            {
                forwarded_samples += frame.samples_16k.len();
            }
        }
    }
    forwarded_samples
}

/// Runs the post-release capture tail grace window (`grace_ms`, stopping early once
/// `silence_stop_ms` of confirmed post-release VAD silence is observed), stops/ends dictation
/// capture via `on_stop_capture`, loop-drains remaining Tier-1 audio until empty, and flushes any
/// trailing `< 256`-sample `vad_accum` buffer into `asr_session`.
pub fn capture_post_release_tail<F, S>(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    grace_ms: u64,
    silence_stop_ms: u64,
    poll_interval: Duration,
    mut on_stop_capture: F,
    mut sleep_step: S,
) -> usize
where
    F: FnMut(),
    S: FnMut(Duration) -> bool,
{
    let step_ms = u64::try_from(poll_interval.as_millis()).unwrap_or(8).max(1);
    let mut elapsed_ms = 0_u64;
    let mut confirmed_silence_ms = 0_u64;
    let mut total_forwarded = 0_usize;

    loop {
        total_forwarded += drain_dsp_frames_into_asr(dsp, asr_session, |frame| {
            let is_silent =
                !frame.decision.is_speech && frame.decision.probability < VAD_CONTINUE_THRESHOLD;
            if is_silent {
                confirmed_silence_ms = confirmed_silence_ms
                    .saturating_add(samples_to_duration_ms(frame.samples_16k.len()));
            } else {
                confirmed_silence_ms = 0;
            }
        });

        if confirmed_silence_ms >= silence_stop_ms || elapsed_ms >= grace_ms {
            break;
        }
        if !sleep_step(poll_interval) {
            break;
        }
        elapsed_ms = elapsed_ms.saturating_add(step_ms);
    }

    on_stop_capture();

    total_forwarded += drain_dsp_frames_into_asr(dsp, asr_session, |_| {});
    if let Ok(Some(tail_frame)) = dsp.flush_vad_tail()
        && asr_session
            .push_frame(
                &tail_frame.samples_16k,
                tail_frame.decision,
                tail_frame.start_host_time,
            )
            .is_ok()
    {
        total_forwarded += tail_frame.samples_16k.len();
    }

    total_forwarded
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

struct WarmAudioPipeline {
    supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    dsp: DspWorker,
    meter_consumer: owo_audio::MeterConsumer,
}

impl WarmAudioPipeline {
    fn open_always_warm() -> Result<Self, String> {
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
            Box::new(EarshotVad::new()),
            active_audio.meter_producer,
        )
        .map_err(|err| format!("DSP worker init failed: {err}"))?;
        Ok(Self {
            supervisor,
            dsp,
            meter_consumer: active_audio.meter_consumer,
        })
    }

    fn handle_route_events(&mut self) {
        if let Ok(RouteHandlingOutcome::Rebuilt { session, .. }) =
            self.supervisor.handle_route_events()
            && let Ok(dsp) = DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(EarshotVad::new()),
                session.meter_producer,
            )
        {
            self.dsp = dsp;
            self.meter_consumer = session.meter_consumer;
        }
    }

    fn drain_to_preroll(&mut self) {
        while let Ok(report) = self.dsp.poll_once() {
            if report.input_samples_drained == 0 {
                break;
            }
        }
    }

    fn stop(&mut self) {
        let _ = self.supervisor.stop();
    }
}

struct ActiveDictationRun {
    session_id: u64,
    audio: WarmAudioPipeline,
    asr_session: ProgressiveAsrSession,
    extracted_context: Option<ExtractedContext>,
    fallback_focus: Option<FocusSnapshot>,
    app_context: AppContext,
    code_symbols: Vec<String>,
    profile_signals: ProfileSignalsOwned,
    cursor_before: Option<String>,
    cursor_after: Option<String>,
    clause_formatter: ProgressiveClauseFormatter,
    progressive_enabled: bool,
    command_mode: bool,
    started_unix_ms: u64,
    started_instant: Instant,
    s0_context_ms: u64,
    progressive_clauses: Vec<ProgressiveClauseTrace>,
    clause_trace_accum: ClauseTraceAccum,
    captured_audio_16k: Option<Zeroizing<Vec<i16>>>,
}

#[derive(Default)]
struct ClauseTraceAccum {
    guard_violations: Vec<String>,
    used_snippet_hydration: bool,
}

/// Payload for off-critical-path encrypted feedback trace recording + AX edit watching.
struct RecordFeedbackJob {
    feedback_dir: PathBuf,
    vocab_dir: PathBuf,
    settings: FeedbackSettings,
    trace: FeedbackTrace,
    security: FeedbackSecurityContext,
    audio_pcm16: Option<Zeroizing<Vec<i16>>>,
    focus: Option<FocusSnapshot>,
    focused_subrole: Option<String>,
    paste_completed_unix_ms: u64,
}

/// Jobs executed strictly off the paste critical path on the dedicated `"owo-ui-feedback"` thread.
enum FeedbackJob {
    RecordAndWatch(Box<RecordFeedbackJob>),
    FlagLastDictation {
        feedback_dir: PathBuf,
        trace_id: Option<String>,
        reply_tx: mpsc::Sender<WorkerEvent>,
    },
    Shutdown,
}

/// Off-critical-path background feedback recorder & post-paste AX edit watcher dispatcher.
///
/// Sending a [`FeedbackJob`] is a non-blocking channel push strictly after paste completes,
/// adding `0 ms` to the dictation paste critical path.
struct FeedbackRecorderWorker {
    tx: mpsc::Sender<FeedbackJob>,
    join: Option<JoinHandle<()>>,
}

impl FeedbackRecorderWorker {
    fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<FeedbackJob>();
        let join = thread::Builder::new()
            .name("owo-ui-feedback".to_owned())
            .spawn(move || {
                run_feedback_worker_loop(rx);
            })
            .ok();
        Self { tx, join }
    }

    fn send(&self, job: FeedbackJob) {
        let _ = self.tx.send(job);
    }

    fn shutdown(&mut self) {
        let _ = self.tx.send(FeedbackJob::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for FeedbackRecorderWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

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
                let Ok(store) =
                    FeedbackStore::open(&feedback_dir, KeychainKeyProvider::default_feedback())
                else {
                    continue;
                };
                let trace_id = trace.trace_id.clone();
                let pasted_text = trace.final_text.clone();
                let should_watch = settings.watch_post_paste_edits
                    && trace.injection_outcome.is_auto_paste_success();

                match store.save_trace(&trace, &security, &settings, paste_completed_unix_ms) {
                    Ok(SaveTraceOutcome::Saved) => {}
                    _ => continue,
                }

                if let Some(pcm16) = audio_pcm16
                    && settings.capture_audio
                {
                    let _ = store.save_audio_pcm16(
                        &trace_id,
                        &pcm16,
                        FEEDBACK_AUDIO_SAMPLE_RATE_HZ,
                        &settings,
                        paste_completed_unix_ms,
                    );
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
                        // Spawn a short-lived background watcher thread so subsequent dictations'
                        // trace saves are never delayed by the 5s/15s AX edit observation window.
                        let _ = thread::Builder::new()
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
                    }
                }
            }
            FeedbackJob::FlagLastDictation {
                feedback_dir,
                trace_id,
                reply_tx,
            } => {
                let flagged =
                    FeedbackStore::open(&feedback_dir, KeychainKeyProvider::default_feedback())
                        .ok()
                        .and_then(|store| {
                            if let Some(id) = trace_id
                                && store.flag_trace(&id, None).unwrap_or(false)
                            {
                                return Some(id);
                            }
                            store.flag_latest_trace(None).ok().flatten()
                        });
                let _ = reply_tx.send(WorkerEvent::FeedbackFlagged { trace_id: flagged });
            }
            FeedbackJob::Shutdown => break,
        }
    }
}

fn apply_post_paste_outcome(
    feedback_dir: &Path,
    vocab_dir: &Path,
    settings: &FeedbackSettings,
    trace_id: &str,
    pasted_text: &str,
    outcome: EditOutcome,
) {
    let Ok(store) = FeedbackStore::open(feedback_dir, KeychainKeyProvider::default_feedback())
    else {
        return;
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

    let _ = store.attach_post_paste_edit(trace_id, record);

    if let Some(edited) = maybe_edited {
        let corrections = extract_dictionary_candidates(pasted_text, &edited);
        if !corrections.is_empty() {
            let vocab_kp = KeychainKeyProvider::default_speak();
            let _ = store.record_learned_corrections(
                &corrections,
                settings,
                vocab_dir,
                &vocab_kp,
                now_unix_ms(),
            );
        }
    }
}

/// Adapter wrapping live CoreAudio AUHAL capture as `owo_meeting::MicAudioSource` (`Ch0: Me`).
struct LiveAuhalMicSource {
    supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    consumer: AudioTransferConsumer,
    sample_rate_hz: u32,
}

impl LiveAuhalMicSource {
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

struct LiveAsrBox(Box<dyn AsrBackend>);

impl AsrBackend for LiveAsrBox {
    fn transcribe_segment(
        &mut self,
        request: &AsrRequest,
    ) -> owo_asr::AsrResult<owo_asr::AsrTranscript> {
        self.0.transcribe_segment(request)
    }

    fn supports_hotwords(&self) -> bool {
        self.0.supports_hotwords()
    }

    fn backend_name(&self) -> &'static str {
        self.0.backend_name()
    }
}

type LiveMeetingSession =
    MeetingSession<LiveAuhalMicSource, CoreAudioProcessTap, LiveAsrBox, KeychainKeyProvider>;

struct LivePipelineWorker {
    cmd_tx: mpsc::Sender<WorkerCommand>,
    event_rx: mpsc::Receiver<WorkerEvent>,
    join: Option<JoinHandle<()>>,
}

impl LivePipelineWorker {
    fn spawn(paths: AppPaths, shared_meter: Arc<SharedMeterBuffer>) -> AppResult<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();

        let join = thread::Builder::new()
            .name("owo-ui-live-pipeline".to_owned())
            .spawn(move || {
                run_pipeline_worker_loop(paths, shared_meter, cmd_rx, event_tx);
            })
            .map_err(|source| AppError::Io {
                context: "spawn owo-ui live pipeline worker",
                source,
            })?;

        Ok(Self {
            cmd_tx,
            event_rx,
            join: Some(join),
        })
    }

    fn send(&self, cmd: WorkerCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }

    fn shutdown(&mut self) {
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for LivePipelineWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

type PersistentCoreEngine = CoreEngine<FixtureAsrBackend, LiveCleanupBackend, KeychainKeyProvider>;

/// Snapshot of config and vocabulary file mtimes used to detect live reloads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VocabMtimeStamp {
    config_mtime: Option<SystemTime>,
    dict_toml_mtime: Option<SystemTime>,
    dict_owoc_mtime: Option<SystemTime>,
    snip_toml_mtime: Option<SystemTime>,
    snip_owoc_mtime: Option<SystemTime>,
}

impl VocabMtimeStamp {
    /// Captures current modification times for `speak.toml`, `dictionary.{toml,owoc}`, and `snippets.{toml,owoc}`.
    #[must_use]
    pub fn capture(paths: &AppPaths) -> Self {
        let mtime = |p: PathBuf| std::fs::metadata(p).ok().and_then(|m| m.modified().ok());
        Self {
            config_mtime: mtime(paths.config_path.clone()),
            dict_toml_mtime: mtime(paths.vocab_dir.join("dictionary.toml")),
            dict_owoc_mtime: mtime(paths.vocab_dir.join(DICTIONARY_ENCRYPTED_FILENAME)),
            snip_toml_mtime: mtime(paths.vocab_dir.join("snippets.toml")),
            snip_owoc_mtime: mtime(paths.vocab_dir.join(SNIPPETS_ENCRYPTED_FILENAME)),
        }
    }
}

struct PersistentWorkerState {
    key_provider: KeychainKeyProvider,
    speak_config: SpeakConfig,
    dictionary_entries: Vec<DictionaryEntry>,
    vocab_stamp: VocabMtimeStamp,
    engine: Option<PersistentCoreEngine>,
    cached_asr: Option<SharedAsrBackend>,
    warm_audio: Option<WarmAudioPipeline>,
    backend_status: RuntimeBackendStatus,
    last_injection: Option<LastInjection>,
    last_activity: Instant,
    lifecycle: LifecycleConfig,
}

impl PersistentWorkerState {
    fn init(paths: &AppPaths) -> Self {
        let key_provider = KeychainKeyProvider::default_speak();
        let speak_config = load_speak_config(&paths.config_path).unwrap_or_default();
        let vocab_stamp = VocabMtimeStamp::capture(paths);
        let dictionary_entries = load_dictionary_entries(paths, &key_provider);
        let models_dir = discover_models_dir();
        let (cached_asr, asr_flavor, asr_fallback_reason) = match open_live_asr_backend_for_model(
            models_dir.as_deref(),
            Some(&speak_config.models.asr_model_id),
        ) {
            Ok((backend, flavor, fallback_reason)) => (
                Some(SharedAsrBackend::new(backend)),
                flavor,
                fallback_reason,
            ),
            Err(_) => {
                let probe = probe_live_asr_backend(
                    models_dir.as_deref(),
                    Some(&speak_config.models.asr_model_id),
                );
                (None, probe.flavor, probe.fallback_reason)
            }
        };
        let (engine, cleanup_label, lora_adapter, cleanup_fallback_reason) =
            build_persistent_engine(paths, &key_provider, &speak_config);
        let backend_status = RuntimeBackendStatus {
            asr_flavor,
            cleanup_backend: cleanup_label.to_owned(),
            lora_adapter,
            asr_fallback_reason,
            cleanup_fallback_reason,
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
        let warm_audio = WarmAudioPipeline::open_always_warm().ok();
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
        }
    }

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
        let models_dir = discover_models_dir();
        let (backend, flavor, fallback_reason) = open_live_asr_backend_for_model(
            models_dir.as_deref(),
            Some(&self.speak_config.models.asr_model_id),
        )
        .map_err(|err| err.to_string())?;
        let shared = SharedAsrBackend::new(backend);
        self.cached_asr = Some(shared.clone());
        Ok((shared, flavor, fallback_reason))
    }

    fn refresh_if_changed(&mut self, paths: &AppPaths) -> bool {
        let current_stamp = VocabMtimeStamp::capture(paths);
        if current_stamp == self.vocab_stamp && self.engine.is_some() {
            return false;
        }
        let next_config = load_speak_config(&paths.config_path).unwrap_or_default();
        let backend_changed = next_config.dictation.cleanup_provider
            != self.speak_config.dictation.cleanup_provider
            || next_config.models.cleanup_model_id != self.speak_config.models.cleanup_model_id
            || next_config.models.lora_adapter_path != self.speak_config.models.lora_adapter_path
            || next_config.models.asr_model_id != self.speak_config.models.asr_model_id;
        self.speak_config = next_config;
        self.dictionary_entries = load_dictionary_entries(paths, &self.key_provider);
        self.vocab_stamp = current_stamp;

        if self.engine.is_none() || backend_changed {
            self.cached_asr = None;
            let models_dir = discover_models_dir();
            let asr_probe = probe_live_asr_backend(
                models_dir.as_deref(),
                Some(&self.speak_config.models.asr_model_id),
            );
            let (engine, cleanup_label, lora_adapter, cleanup_fallback_reason) =
                build_persistent_engine(paths, &self.key_provider, &self.speak_config);
            self.engine = engine;
            self.backend_status = RuntimeBackendStatus {
                asr_flavor: asr_probe.flavor,
                cleanup_backend: cleanup_label.to_owned(),
                lora_adapter,
                asr_fallback_reason: asr_probe.fallback_reason,
                cleanup_fallback_reason,
            };
            return true;
        } else if let Some(engine) = self.engine.as_mut()
            && let Ok(pipeline) =
                build_dictation_pipeline_with_config(paths, &self.key_provider, &self.speak_config)
        {
            engine.set_dictation_pipeline(pipeline);
        }
        false
    }

    fn wake_for_dictation(&mut self) {
        self.last_activity = Instant::now();
        if let Some(engine) = self.engine.as_mut() {
            let _ = engine.ensure_active();
        }
    }

    fn record_activity(&mut self) {
        self.last_activity = Instant::now();
    }

    fn poll_idle_ram_lifecycle(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let idle_ms = u64::try_from(self.last_activity.elapsed().as_millis()).unwrap_or(u64::MAX);
        if idle_ms >= self.lifecycle.deep_sleep_after_ms {
            if engine.ram_state() != RamState::DeepSleep {
                let _ = engine.enter_deep_sleep();
            }
        } else if idle_ms >= self.lifecycle.standby_after_ms
            && engine.ram_state() == RamState::Active
        {
            let _ = engine.enter_standby();
        }
    }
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
    let speak_config = load_speak_config(&paths.config_path).unwrap_or_default();
    let models_dir = discover_models_dir();
    let (mut asr, _, asr_fallback) = open_live_asr_backend_for_model(
        models_dir.as_deref(),
        Some(&speak_config.models.asr_model_id),
    )?;
    let (engine, cleanup_label, _, cleanup_fallback) =
        build_persistent_engine(&paths, &key_provider, &speak_config);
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

fn load_dictionary_entries(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
) -> Vec<DictionaryEntry> {
    load_dictionary(
        &paths.vocab_dir,
        Some(key_provider),
        VocabLoadMode::EncryptedPreferred,
    )
    .unwrap_or_default()
}

fn build_persistent_engine(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
    speak_config: &SpeakConfig,
) -> (
    Option<PersistentCoreEngine>,
    &'static str,
    Option<PathBuf>,
    Option<String>,
) {
    let models_dir = discover_models_dir();
    let cleanup = resolve_live_cleanup_backend(
        models_dir.as_deref(),
        speak_config.dictation.cleanup_provider,
        &speak_config.models.cleanup_model_id,
        speak_config.models.lora_adapter_path.as_deref(),
    );
    let label = cleanup.label;
    let lora_adapter = cleanup.lora_adapter;
    let fallback_reason = cleanup.fallback_reason;

    let store = match TranscriptStore::open(&paths.store_dir, key_provider.clone()) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("owo-ui: failed to open encrypted transcript store: {err}");
            return (None, label, lora_adapter, fallback_reason);
        }
    };
    let pipeline = match build_dictation_pipeline_with_config(paths, key_provider, speak_config) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("owo-ui: failed to initialize dictation pipeline: {err}");
            return (None, label, lora_adapter, fallback_reason);
        }
    };
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        cleanup.backend,
        pipeline,
        store,
        disable_core_dumps().is_ok(),
    );
    (Some(engine), label, lora_adapter, fallback_reason)
}

/// Maximum hotword hints passed to live ASR backends (matches Apple Speech 100-term cap).
pub const MAX_LIVE_HOTWORDS: usize = 100;

/// Maximum stitched raw word count that runs one unified whole-utterance cleanup pass on hotkey
/// release so mid-sentence pauses never fragment final prose formatting.
pub const WHOLE_UTTERANCE_WORD_LIMIT: usize = 150;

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

/// Returns `true` when hotkey release should reuse progressive tail-only finalization (`> 150`
/// words); utterances `<= 150` words always run one whole-utterance cleanup pass so live pause
/// previews cannot fragment final punctuation or casing.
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

    // Tier 1: Personal dictionary entries with phonetic aliases.
    for entry in dictionary_entries {
        push_entry(
            &entry.canonical,
            &entry.phonetic_aliases,
            &mut seen,
            &mut entries,
        );
    }

    // Tier 2: Live repo branch, workspace packages/crates, and repo slash commands.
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

    // Tier 3: Active/recent declaration symbols with de-compounded spoken aliases.
    for sym in &repo_ctx.symbols {
        push_entry(&sym.canonical, &sym.spoken_aliases, &mut seen, &mut entries);
    }

    // Tier 4: Repository filenames fill remaining slots up to `MAX_LIVE_HOTWORDS`.
    for filename in &repo_ctx.filenames {
        push_entry(filename, &[], &mut seen, &mut entries);
    }

    if entries.is_empty() {
        None
    } else {
        HotwordHints::new(entries).ok()
    }
}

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
        Err(_) => trimmed.to_owned(),
    }
}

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

fn run_pipeline_worker_loop(
    paths: AppPaths,
    shared_meter: Arc<SharedMeterBuffer>,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
) {
    let context_worker =
        ContextExtractor::new(RealContextBackend, ContextExtractorConfig::default())
            .ok()
            .and_then(|ex| ContextWorker::spawn(ex).ok());

    let mut worker_state = PersistentWorkerState::init(&paths);
    let _ = event_tx.send(WorkerEvent::BackendsUpdated {
        status: worker_state.backend_status.clone(),
    });
    let mut feedback_worker = FeedbackRecorderWorker::spawn();

    let initial_entries = load_recent_transcript_entries(&paths, 20);
    if !initial_entries.is_empty() {
        let _ = event_tx.send(WorkerEvent::InitialTranscriptsLoaded {
            entries: initial_entries,
        });
    }

    let mut active_dictation: Option<ActiveDictationRun> = None;
    let mut active_meeting: Option<LiveMeetingSession> = None;
    let mut active_meeting_id: Option<String> = None;
    let mut last_lifecycle_poll = Instant::now();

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
                    if let Some(mut old) = active_dictation.take() {
                        let _ = old.audio.supervisor.end_dictation();
                        old.audio.dsp.reset();
                        worker_state.warm_audio = Some(old.audio);
                        old.asr_session.cancel();
                    }
                    if worker_state.refresh_if_changed(&paths) {
                        let _ = event_tx.send(WorkerEvent::BackendsUpdated {
                            status: worker_state.backend_status.clone(),
                        });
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
                                let _ = event_tx.send(WorkerEvent::BackendsUpdated {
                                    status: worker_state.backend_status.clone(),
                                });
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
                            let _ = event_tx.send(WorkerEvent::ContextObserved {
                                active_profile: observed_profile,
                                active_repo: observed_repo,
                            });
                            active_dictation = Some(run);
                            let _ = event_tx.send(WorkerEvent::MicrophoneActive { session_id });
                        }
                        Err(DictationStartError::Aborted(reason)) => {
                            let _ =
                                event_tx.send(WorkerEvent::DictationAborted { session_id, reason });
                        }
                        Err(DictationStartError::Failed(reason)) => {
                            eprintln!("owo-ui: dictation start failed: {reason}");
                            let _ =
                                event_tx.send(WorkerEvent::DictationFailed { session_id, reason });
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
                        if worker_state.refresh_if_changed(&paths) {
                            let _ = event_tx.send(WorkerEvent::BackendsUpdated {
                                status: worker_state.backend_status.clone(),
                            });
                        }
                        worker_state.record_activity();
                        let outcome = finish_live_dictation(
                            run,
                            &mut worker_state,
                            &paths,
                            &shared_meter,
                            &feedback_worker,
                        );
                        let _ = event_tx.send(outcome);
                    }
                }
                WorkerCommand::CancelDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(mut run) = active_dictation.take()
                    {
                        let _ = run.audio.supervisor.end_dictation();
                        run.audio.dsp.reset();
                        worker_state.warm_audio = Some(run.audio);
                        run.asr_session.cancel();
                        shared_meter.clear();
                    }
                }
                WorkerCommand::StartMeeting => {
                    if active_meeting.is_none() {
                        if let Some(mut warm) = worker_state.warm_audio.take() {
                            warm.stop();
                        }
                        match begin_live_meeting(&paths) {
                            Ok((session, record_id)) => {
                                active_meeting = Some(session);
                                active_meeting_id = Some(record_id.clone());
                                let _ = event_tx.send(WorkerEvent::MeetingStarted { record_id });
                            }
                            Err(reason) => {
                                eprintln!("owo-ui: meeting start failed: {reason}");
                                let _ = event_tx.send(WorkerEvent::MeetingFailed { reason });
                            }
                        }
                    }
                }
                WorkerCommand::StopMeeting => {
                    if let Some(mut session) = active_meeting.take() {
                        let _ = session.stop();
                        let record_id = active_meeting_id.take().unwrap_or_default();
                        let _ = event_tx.send(WorkerEvent::MeetingStopped { record_id });
                    }
                }
                WorkerCommand::CopyLastTranscript { record_id } => {
                    if let Some(id) = record_id {
                        let _ = copy_transcript_to_pasteboard(&paths, &id);
                    }
                }
                WorkerCommand::ExportLastTranscript { record_id } => {
                    if let Some(id) = record_id {
                        let _ = export_transcript_markdown(&paths, &id);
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
                    if let Some(mut session) = active_meeting.take() {
                        let _ = session.stop();
                    }
                    feedback_worker.shutdown();
                    break;
                }
            }
        }

        if let Some(run) = active_dictation.as_mut() {
            run.audio.handle_route_events();
            let captured_audio = &mut run.captured_audio_16k;
            let _ = drain_dsp_frames_into_asr(&mut run.audio.dsp, &mut run.asr_session, |frame| {
                if let Some(audio_buf) = captured_audio.as_mut() {
                    append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
                }
            });
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);

            // Real-time on-the-fly pause clause formatting: as soon as a VAD pause (>=250ms)
            // completes a clause, format it immediately so filler words disappear live!
            if !run.command_mode && run.progressive_enabled {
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
                        let _ = event_tx.send(WorkerEvent::DictationPartial {
                            session_id,
                            live_text,
                        });
                    }
                }
            }
        }

        if let Some(session) = active_meeting.as_mut()
            && let Ok(events) = session.step()
        {
            for ev in events {
                if matches!(ev, MeetingEvent::AudioCapturePermissionDenied { .. }) {
                    let _ = event_tx.send(WorkerEvent::MeetingAudioCaptureDenied);
                }
            }
        }

        if active_dictation.is_some() || active_meeting.is_some() {
            thread::sleep(AUDIO_POLL_SLEEP);
        }
    }
}

enum DictationStartError {
    Aborted(String),
    Failed(String),
}

fn begin_live_dictation(
    session_id: u64,
    context_worker: Option<&ContextWorker>,
    worker_state: &mut PersistentWorkerState,
    command_mode: bool,
) -> Result<(ActiveDictationRun, LiveAsrFlavor, Option<String>), DictationStartError> {
    let now_ms = now_unix_ms();
    let preroll_ms = clamp_preroll_ms(worker_state.speak_config.dictation.pre_roll_ms);
    let progressive_enabled = worker_state
        .speak_config
        .dictation
        .progressive_pause_cleanup;
    let capture_feedback_audio = worker_state.speak_config.feedback.enabled
        && worker_state.speak_config.feedback.capture_audio;

    // 1. Ensure AUHAL capture is live BEFORE `ContextWorker::extract_at()` so speech spoken
    //    immediately on hotkey press is never clipped during Accessibility IPC.
    let (mut audio, preroll_snapshot) = if let Some(mut warm) = worker_state.warm_audio.take() {
        warm.handle_route_events();
        if let Ok(Some(session)) = warm.supervisor.begin_dictation()
            && let Ok(dsp) = DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(EarshotVad::new()),
                session.meter_producer,
            )
        {
            warm.dsp = dsp;
            warm.meter_consumer = session.meter_consumer;
        }
        warm.drain_to_preroll();
        let snap = warm.dsp.snapshot_preroll(preroll_ms).ok();
        warm.dsp.clear_vad_accum();
        (warm, snap)
    } else {
        let mut fresh =
            WarmAudioPipeline::open_always_warm().map_err(DictationStartError::Failed)?;
        let _ = fresh.supervisor.begin_dictation();
        (fresh, None)
    };

    // 2. Extract focused window context concurrently while AUHAL buffers live audio into the
    //    32_768-sample Tier-1 transfer ring.
    let s0_started = Instant::now();
    let extracted_context = if let Some(worker) = context_worker {
        match worker.extract_at(now_ms) {
            Ok(ctx) => Some(ctx),
            Err(ContextExtractError::Aborted(abort)) => {
                let _ = audio.supervisor.end_dictation();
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

    // 3. Reuse the warm cached ASR backend across dictation sessions.
    let (shared_asr, asr_flavor, asr_fallback_reason) = match worker_state.get_or_open_asr_backend()
    {
        Ok(res) => res,
        Err(reason) => {
            let _ = audio.supervisor.end_dictation();
            worker_state.warm_audio = Some(audio);
            return Err(DictationStartError::Failed(reason));
        }
    };

    let progressive_cfg = build_progressive_config(
        worker_state.speak_config.dictation.vad_pause_ms,
        build_hotword_hints_with_repo(&worker_state.dictionary_entries, repo_ref),
    );
    let mut asr_session = match ProgressiveAsrSession::start(Box::new(shared_asr), progressive_cfg)
    {
        Ok(session) => session,
        Err(err) => {
            let _ = audio.supervisor.end_dictation();
            worker_state.warm_audio = Some(audio);
            return Err(DictationStartError::Failed(format!(
                "ASR session init failed: {err}"
            )));
        }
    };

    let mut captured_audio_16k = capture_feedback_audio.then(|| Zeroizing::new(Vec::new()));

    // 4. Inject the `PreRollRing` snapshot at `StartDictation` in aligned 16 ms VAD frames,
    //    then immediately drain any live audio captured while context extraction ran.
    if let Some(ref preroll) = preroll_snapshot
        && !preroll.samples.is_empty()
    {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, preroll.samples.expose());
        }
        let mut preroll_vad = EarshotVad::new();
        let _ = inject_preroll_snapshot_into_asr(
            preroll,
            &mut preroll_vad,
            &mut asr_session,
            HostTimeBase::system(),
        );
    }
    let _ = drain_dsp_frames_into_asr(&mut audio.dsp, &mut asr_session, |frame| {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
        }
    });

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

fn finish_live_dictation(
    mut run: ActiveDictationRun,
    worker_state: &mut PersistentWorkerState,
    paths: &AppPaths,
    shared_meter: &SharedMeterBuffer,
    feedback_worker: &FeedbackRecorderWorker,
) -> WorkerEvent {
    let session_id = run.session_id;
    let s1_audio_ms = u64::try_from(run.started_instant.elapsed().as_millis()).unwrap_or(u64::MAX);

    let _ = capture_post_release_tail(
        &mut run.audio.dsp,
        &mut run.asr_session,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        AUDIO_POLL_SLEEP,
        || {
            let _ = run.audio.supervisor.end_dictation();
        },
        |step| {
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);
            thread::sleep(step);
            true
        },
    );
    shared_meter.clear();

    // Keep the `AlwaysWarm` audio pipeline hot for 0 ms wake on the next dictation session.
    worker_state.warm_audio = Some(run.audio);

    let s2_started = Instant::now();
    let transcript = match run.asr_session.finalize() {
        Ok(t) => t,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("ASR finalize failed: {err}"),
            };
        }
    };
    let s2_asr_ms = u64::try_from(s2_started.elapsed().as_millis()).unwrap_or(u64::MAX);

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

    // Deterministic standalone voice commands (`"scratch that"`, `"undo last dictation"`,
    // `"teach this word"`, `"teach word X"`) run locally without invoking an LLM or pasting.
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
        let (engine, cleanup_label, lora_adapter, cleanup_fallback_reason) =
            build_persistent_engine(
                paths,
                &worker_state.key_provider,
                &worker_state.speak_config,
            );
        worker_state.engine = engine;
        worker_state.backend_status.cleanup_backend = cleanup_label.to_owned();
        worker_state.backend_status.lora_adapter = lora_adapter;
        worker_state.backend_status.cleanup_fallback_reason = cleanup_fallback_reason;
    }
    let Some(engine) = worker_state.engine.as_mut() else {
        return WorkerEvent::DictationFailed {
            session_id,
            reason: "encrypted transcript store or dictation pipeline unavailable".to_owned(),
        };
    };

    let record_id = format!("dict-{}", run.started_unix_ms);

    // No-selection Command Mode (`Fn+Cmd` without selection or `"rephrase that: ..."`) targets
    // `LastInjection` automatically (Undo + re-paste).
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
                    Some(engine),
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
        if !trimmed.is_empty()
            && let Err(err) =
                engine.save_preformatted_dictation(&record_id, &trimmed, &effective_app_context)
        {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("encrypted transcript save failed: {err}"),
            };
        }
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
        match engine.run_dictation_text_with_context(
            &record_id,
            &effective_raw_text,
            &effective_app_context,
            &run.profile_signals,
            run.cursor_before.as_deref(),
            run.cursor_after.as_deref(),
            &run.code_symbols,
            effective_command_mode,
            true,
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
                return WorkerEvent::DictationFailed {
                    session_id,
                    reason: format!("dictation cleanup failed: {err}"),
                };
            }
        }
    };
    let s3_cleanup_ms = u64::try_from(s3_started.elapsed().as_millis()).unwrap_or(u64::MAX);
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

    // shortcut: keep dictated text on clipboard by default during live testing so Cmd+V always works
    // alongside cursor paste; restore prior clipboard when OWO_SPEAK_RESTORE_CLIPBOARD=1 or preferences toggle is set.
    let keep_on_clipboard =
        std::env::var("OWO_SPEAK_RESTORE_CLIPBOARD").ok().as_deref() != Some("1");
    let injection_cfg = InjectionConfig {
        restore_clipboard: !keep_on_clipboard,
        modifier_settle_ms: 35,
        terminal_multiline_shift_return: active_profile == AppProfile::AgentPrompt
            && worker_state
                .speak_config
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
    if let Ok(mut injector) = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    ) {
        if let Some(focus) = focus {
            resolved_focus = Some(focus.clone());
            if let Some(ref prev) = undo_before_reinject {
                let _ = injector.undo_last_injection(prev.is_terminal, prev.char_count, &focus);
            }
            match injector.inject(&final_text, &focus) {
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
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                        delivery = "Pasted at cursor (AX) + copied to clipboard".to_owned();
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
                    if keep_on_clipboard {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    }
                    delivery = "Pasted at cursor (Cmd+V) + copied to clipboard".to_owned();
                }
                Ok(InjectionResult::TypedUnicodeChunks { .. }) => {
                    injection_outcome = InjectionOutcomeKind::TypedUnicodeChunks;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    if keep_on_clipboard {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    }
                    delivery = "Typed at cursor + copied to clipboard".to_owned();
                }
                Ok(InjectionResult::NothingToInject) => {
                    injection_outcome = InjectionOutcomeKind::NothingToInject;
                    delivery = "Nothing to inject after sanitization".to_owned();
                }
                Ok(InjectionResult::FocusChanged(mismatch)) => {
                    match classify_focus_mismatch(&mismatch) {
                        FocusMismatchRecovery::RetrySameApp => {
                            if let Ok(live) = RealFocusProbeBackend.probe_security_and_focus() {
                                resolved_focus = Some(live.focus.clone());
                                if let Some(ref prev) = undo_before_reinject {
                                    let _ = injector.undo_last_injection(
                                        prev.is_terminal,
                                        prev.char_count,
                                        &live.focus,
                                    );
                                }
                                match injector.inject(&final_text, &live.focus) {
                                    Ok(InjectionResult::Aborted(abort)) => {
                                        return WorkerEvent::DictationAborted {
                                            session_id,
                                            reason: format!("injection aborted: {abort:?}"),
                                        };
                                    }
                                    Err(MacOsError::Accessibility { .. }) => {
                                        injection_outcome =
                                            InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                                        prompt_accessibility_once();
                                        let mut pb = RealPasteboardBackend;
                                        let _ = pb
                                            .write_transient_string(&final_text, USER_COPY_MARKERS);
                                        delivery = "Copied to clipboard — enable Accessibility for OwO Speak to auto-paste".to_owned();
                                    }
                                    Ok(InjectionResult::FocusChanged(_)) => {
                                        injection_outcome =
                                            InjectionOutcomeKind::CopiedFallbackFocusChanged;
                                        let mut pb = RealPasteboardBackend;
                                        let _ = pb
                                            .write_transient_string(&final_text, USER_COPY_MARKERS);
                                        delivery = "Copied to clipboard".to_owned();
                                    }
                                    Err(_) => {
                                        injection_outcome =
                                            InjectionOutcomeKind::CopiedFallbackError;
                                        let mut pb = RealPasteboardBackend;
                                        let _ = pb
                                            .write_transient_string(&final_text, USER_COPY_MARKERS);
                                        delivery = "Copied to clipboard".to_owned();
                                    }
                                    Ok(retry_ok) => {
                                        injection_outcome = match retry_ok {
                                            InjectionResult::InsertedDirectAx => {
                                                InjectionOutcomeKind::InsertedDirectAx
                                            }
                                            InjectionResult::PastedAndRestored => {
                                                InjectionOutcomeKind::PastedAndRestored
                                            }
                                            InjectionResult::PastedWithoutRestore { .. } => {
                                                InjectionOutcomeKind::PastedWithoutRestore
                                            }
                                            InjectionResult::TypedUnicodeChunks { .. } => {
                                                InjectionOutcomeKind::TypedUnicodeChunks
                                            }
                                            _ => InjectionOutcomeKind::NothingToInject,
                                        };
                                        injected_target =
                                            Some((live.focus.bundle_id.clone(), live.focus.pid));
                                        if keep_on_clipboard {
                                            let mut pb = RealPasteboardBackend;
                                            let _ = pb.write_transient_string(
                                                &final_text,
                                                USER_COPY_MARKERS,
                                            );
                                            delivery =
                                                "Pasted at cursor + copied to clipboard".to_owned();
                                        } else {
                                            delivery = "Pasted at cursor".to_owned();
                                        }
                                    }
                                }
                            } else {
                                injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
                                let mut pb = RealPasteboardBackend;
                                let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                                delivery = "Copied to clipboard".to_owned();
                            }
                        }
                        FocusMismatchRecovery::CopyToClipboard => {
                            injection_outcome = InjectionOutcomeKind::CopiedFallbackFocusChanged;
                            let mut pb = RealPasteboardBackend;
                            let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                            delivery = "Copied to clipboard (focus changed)".to_owned();
                        }
                    }
                }
                Err(MacOsError::Accessibility { .. }) => {
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                    prompt_accessibility_once();
                    let mut pb = RealPasteboardBackend;
                    let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    delivery =
                        "Copied to clipboard — enable Accessibility for OwO Speak to auto-paste"
                            .to_owned();
                }
                Err(err) => {
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackError;
                    let mut pb = RealPasteboardBackend;
                    let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    delivery = format!("Copied to clipboard (paste fallback: {err})");
                }
            }
        } else {
            injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
            let mut pb = RealPasteboardBackend;
            let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
            delivery = "Copied to clipboard (no focused window)".to_owned();
        }
    }
    let s4_inject_ms = u64::try_from(s4_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    // Strictly off the paste critical path (0 ms added to paste latency): dispatch encrypted
    // feedback trace persistence + optional post-paste AX edit watcher to background thread.
    if worker_state.speak_config.feedback.enabled {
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
            settings: worker_state.speak_config.feedback.clone(),
            trace,
            security,
            audio_pcm16: run.captured_audio_16k.take(),
            focus: resolved_focus,
            focused_subrole,
            paste_completed_unix_ms,
        })));
    }

    if let Some((bundle_id, pid)) = injected_target {
        worker_state.last_injection = Some(LastInjection::new(
            final_text.clone(),
            bundle_id,
            pid,
            now_unix_ms(),
        ));
    }

    WorkerEvent::DictationCommitted {
        session_id,
        record_id: Some(record_id),
        clean_text: final_text,
        delivery,
    }
}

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
    match add_dictionary_entry(&paths.vocab_dir, entry.clone()) {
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

fn load_recent_transcript_entries(paths: &AppPaths, limit: usize) -> Vec<TranscriptEntry> {
    let Ok(store) = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
    else {
        return Vec::new();
    };
    let Ok(page) = store.list(0, limit) else {
        return Vec::new();
    };
    let mut entries = Vec::with_capacity(page.transcripts.len());
    for summary in page.transcripts {
        if let Ok(Some(stored)) = store.load(&summary.id) {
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

fn begin_live_meeting(paths: &AppPaths) -> Result<(LiveMeetingSession, String), String> {
    let now_ms = now_unix_ms();
    let record_id = format!("meeting-{now_ms}");
    let models_dir = discover_models_dir();
    let (asr, _) = open_live_asr_backend(models_dir.as_deref()).map_err(|err| err.to_string())?;
    let mic = LiveAuhalMicSource::open().map_err(|err| err.to_string())?;
    let tap = CoreAudioProcessTap::open(TapMode::GlobalExcludeSelf {
        exclude_bundle_ids: Vec::new(),
    })
    .map_err(|err| err.to_string())?;
    let ch0_vad = EarshotVad::new();
    let ch1_vad = EarshotVad::new();
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
        .map_err(|err| err.to_string())?;

    let cfg = MeetingConfig::new(record_id.clone());

    let session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(ch0_vad),
        Box::new(ch1_vad),
        LiveAsrBox(asr),
        store,
        HostTimeBase::system(),
    )
    .map_err(|err| err.to_string())?;
    Ok((session, record_id))
}

fn copy_transcript_to_pasteboard(paths: &AppPaths, record_id: &str) -> AppResult<()> {
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())?;
    let Some(stored) = store.load(record_id)? else {
        return Ok(());
    };
    let mut pb = RealPasteboardBackend;
    let _ = pb.write_transient_string(&stored.clean_text, USER_COPY_MARKERS)?;
    Ok(())
}

fn export_transcript_markdown(paths: &AppPaths, record_id: &str) -> AppResult<PathBuf> {
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())?;
    let filename = format!("{record_id}.md");
    let export_dir = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join("Downloads"))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| paths.store_dir.clone());
    let written = store.export_markdown(record_id, &export_dir, &filename)?;
    Ok(written)
}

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

/// Manages the isolated sibling `owo-speak control-socket serve` helper process so `owo-ui`
/// itself retains zero `_socket`/`_connect` symbols (`audit-zero-net.sh`) while serving the
/// opt-in `0600` `control.sock` v2 whenever enabled in `~/.config/owo/speak.toml`.
struct ControlSocketHelper {
    child: Option<Child>,
    last_sent_state: Option<ControlLiveState>,
}

impl ControlSocketHelper {
    fn new() -> Self {
        Self {
            child: None,
            last_sent_state: None,
        }
    }

    fn start(&mut self) {
        if let Some(child) = self.child.as_mut()
            && matches!(child.try_wait(), Ok(None))
        {
            return;
        }
        self.stop();

        let helper_bin = resolve_sibling_owo_speak_bin();
        match Command::new(&helper_bin)
            .args(["control-socket", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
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

    fn send_event(&mut self, event: ControlEvent) {
        let _ = self.send_pipe_message(&ControlPipeMessage::Event { event });
    }

    fn send_pipe_message(&mut self, msg: &ControlPipeMessage) -> bool {
        let Some(child) = self.child.as_mut() else {
            return false;
        };
        let Some(stdin) = child.stdin.as_mut() else {
            return false;
        };
        let Ok(mut line) = serde_json::to_string(msg) else {
            return false;
        };
        line.push('\n');
        stdin.write_all(line.as_bytes()).is_ok() && stdin.flush().is_ok()
    }

    fn stop(&mut self) {
        self.last_sent_state = None;
        let Some(mut child) = self.child.take() else {
            return;
        };
        // Closing stdin signals clean EOF so `owo-speak control-socket serve` drops its
        // `ControlSocketHandle` and unlinks `control.sock` cleanly without orphans.
        drop(child.stdin.take());
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for ControlSocketHelper {
    fn drop(&mut self) {
        self.stop();
    }
}

fn resolve_sibling_owo_speak_bin() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("owo-speak");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("owo-speak")
}

struct LiveLoopState {
    coordinator: LiveDesktopCoordinator,
    config_path: PathBuf,
    control_socket_helper: ControlSocketHelper,
    carbon_hotkey: Option<CarbonHotKeyHandle>,
    flag_hotkey: Option<CarbonHotKeyHandle>,
    event_tap: Option<EventTapHandle>,
    hud_rx: mpsc::Receiver<HudAction>,
    menu_rx: mpsc::Receiver<MenuBarAction>,
    pill: OwOPillWindow,
    waveform: Option<MetalWaveformRenderer>,
    theme_watcher: Option<ThemeWatcher>,
    last_theme_poll_ns: u64,
    speak_config_mtime: Option<SystemTime>,
    settings_token: Option<String>,
    url_handler_registered: bool,
    app_support_dir: PathBuf,
    last_health_check_ns: u64,
    menubar: NativeMenuBarController,
    worker: LivePipelineWorker,
    shutting_down: Arc<AtomicBool>,
}

struct LiveTimerIvars {
    state: RefCell<Option<LiveLoopState>>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = LiveTimerIvars]
    struct LiveTickTarget;

    unsafe impl NSObjectProtocol for LiveTickTarget {}

    impl LiveTickTarget {
        /// `kAEGetURL` handler for `owo-speak://` settings write-back from the web app.
        #[unsafe(method(handleGetURLEvent:withReplyEvent:))]
        fn handle_get_url_event(&self, event: &AnyObject, _reply: &AnyObject) {
            // SAFETY: `event` is the `NSAppleEventDescriptor` AppKit passes to Apple Event
            // handlers; `paramDescriptorForKeyword:` / `stringValue` return nil-able objects.
            let url: Option<Retained<NSString>> = unsafe {
                let param: Option<Retained<AnyObject>> =
                    msg_send![event, paramDescriptorForKeyword: KEY_DIRECT_OBJECT];
                match param {
                    Some(param) => msg_send![&*param, stringValue],
                    None => None,
                }
            };
            let Some(url) = url else {
                return;
            };
            match self.ivars().state.try_borrow_mut() {
                Ok(mut guard) => {
                    if let Some(state) = guard.as_mut() {
                        apply_settings_url(state, &url.to_string());
                    }
                }
                Err(_) => eprintln!("owo-ui: settings URL arrived mid-tick; ignored"),
            }
        }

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
            if !state.url_handler_registered {
                state.url_handler_registered = true;
                // SAFETY: `self` implements `handleGetURLEvent:withReplyEvent:` and is retained by
                // the runloop timer for the app's lifetime. Registered on the first tick, after
                // `finishLaunching`, so AppKit's own `kAEGetURL` setup cannot replace it.
                unsafe {
                    let manager: Retained<AnyObject> =
                        msg_send![objc2::class!(NSAppleEventManager), sharedAppleEventManager];
                    let () = msg_send![
                        &*manager,
                        setEventHandler: self,
                        andSelector: sel!(handleGetURLEvent:withReplyEvent:),
                        forEventClass: K_INTERNET_EVENT_CLASS,
                        andEventID: K_AE_GET_URL,
                    ];
                }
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
            while let Ok(menu_action) = state.menu_rx.try_recv() {
                commands.extend(state.coordinator.on_menu_action(menu_action, now_ns));
            }
            while let Some(worker_ev) = state.worker.try_recv_event() {
                match &worker_ev {
                    WorkerEvent::DictationCommitted { record_id, .. } => {
                        state.control_socket_helper.send_event(
                            ControlEvent::DictationCommitted {
                                timestamp_unix_ms: now_unix_ms(),
                                record_id: record_id.clone(),
                                active_profile: state.coordinator.control_live_state().active_profile,
                            },
                        );
                    }
                    WorkerEvent::MeetingStarted { record_id } => {
                        state.control_socket_helper.send_event(
                            ControlEvent::MeetingStateChanged {
                                timestamp_unix_ms: now_unix_ms(),
                                active: true,
                                record_id: Some(record_id.clone()),
                            },
                        );
                    }
                    WorkerEvent::MeetingStopped { record_id } => {
                        state.control_socket_helper.send_event(
                            ControlEvent::MeetingStateChanged {
                                timestamp_unix_ms: now_unix_ms(),
                                active: false,
                                record_id: Some(record_id.clone()),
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
                commands.extend(
                    state
                        .coordinator
                        .on_tap_health_check(tap_healthy, ax, fn_conflict),
                );
            }

            let mut need_sync = false;
            let mut should_quit = false;

            for cmd in commands {
                match cmd {
                    DesktopCommand::StartDictation {
                        session_id,
                        command_mode,
                    } => {
                        if let Some(screen) = active_screen_geometry(mtm) {
                            let _ = state.pill.reanchor_to_screen(screen);
                        }
                        state.worker.send(WorkerCommand::StartDictation {
                            session_id,
                            command_mode,
                        });
                    }
                    DesktopCommand::UpgradeToCommandMode { session_id } => {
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
                            .worker
                            .send(WorkerCommand::CancelDictation { session_id });
                    }
                    DesktopCommand::StartMeeting => {
                        if let Some(screen) = active_screen_geometry(mtm) {
                            let _ = state.pill.reanchor_to_screen(screen);
                        }
                        state.worker.send(WorkerCommand::StartMeeting);
                    }
                    DesktopCommand::StopMeeting => {
                        state.worker.send(WorkerCommand::StopMeeting);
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
                    }
                    DesktopCommand::OpenSystemSettings(pane) => {
                        let _ = open_system_settings_pane(pane);
                    }
                    DesktopCommand::OpenLocalPath(path) => {
                        let _ = Command::new("/usr/bin/open").arg(&path).status();
                    }
                    DesktopCommand::OpenSettings => {
                        let token = state.settings_token.clone();
                        let notice = state.coordinator.menu_state().notice.clone();
                        let spawned = thread::Builder::new()
                            .name("owo-open-settings".to_owned())
                            .spawn(move || {
                                if let Err(err) = open_settings(token, notice) {
                                    eprintln!("owo-ui: Open Settings failed: {err}");
                                }
                            });
                        if let Err(err) = spawned {
                            eprintln!("owo-ui: failed to spawn Open Settings thread: {err}");
                        }
                    }
                    DesktopCommand::CopyTextNow(text) => {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&text, USER_COPY_MARKERS);
                    }
                    DesktopCommand::CopyLastTranscript => {
                        let record_id = state.coordinator.last_transcript_id().map(ToOwned::to_owned);
                        state
                            .worker
                            .send(WorkerCommand::CopyLastTranscript { record_id });
                    }
                    DesktopCommand::ExportLastTranscript => {
                        let record_id = state.coordinator.last_transcript_id().map(ToOwned::to_owned);
                        state
                            .worker
                            .send(WorkerCommand::ExportLastTranscript { record_id });
                    }
                    DesktopCommand::FlagLastDictation => {
                        let record_id = state.coordinator.last_transcript_id().map(ToOwned::to_owned);
                        state
                            .worker
                            .send(WorkerCommand::FlagLastDictation { record_id });
                    }
                    DesktopCommand::SetControlSocketEnabled(enabled) => {
                        // Never overwrite an unreadable speak.toml with defaults (the reload poll
                        // would then switch the live trigger back to Fn).
                        match load_speak_config(&state.config_path) {
                            Ok(mut cfg) => {
                                cfg.mux_control_socket_enabled = enabled;
                                if let Err(err) = save_speak_config(&state.config_path, &cfg) {
                                    eprintln!(
                                        "owo-ui: failed to save speak.toml control.sock toggle: {err}"
                                    );
                                }
                            }
                            Err(err) => eprintln!(
                                "owo-ui: not saving control.sock toggle over unreadable speak.toml: {err}"
                            ),
                        }
                        if enabled {
                            state.control_socket_helper.start();
                            state
                                .control_socket_helper
                                .sync_state(state.coordinator.control_live_state());
                        } else {
                            state.control_socket_helper.stop();
                        }
                    }
                    DesktopCommand::Quit => {
                        should_quit = true;
                    }
                }
            }

            if now_ns.saturating_sub(state.last_theme_poll_ns) >= THEME_POLL_INTERVAL_NS {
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

            if need_sync {
                let hud_state = state.coordinator.hud_state();
                state.pill.apply_state(hud_state);
                if let Some(wf) = state.waveform.as_mut() {
                    wf.set_hud_state(hud_state);
                }
                state.menubar.update(state.coordinator.menu_state(), mtm);
                state
                    .control_socket_helper
                    .sync_state(state.coordinator.control_live_state());
            }

            if should_quit {
                state.shutting_down.store(true, Ordering::Relaxed);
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
                state.menubar.shutdown();
                match std::fs::remove_file(settings_bundle_path(&state.app_support_dir)) {
                    Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                        eprintln!("owo-ui: failed to remove settings bundle: {err}");
                    }
                    _ => {}
                }
                NSApplication::sharedApplication(mtm).terminate(None);
            }
        }
    }
);

impl LiveTickTarget {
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
    let speak_cfg = load_speak_config(&paths.config_path).unwrap_or_default();
    let mut config = config;
    config.hud.resting_pill_enabled = speak_cfg.hud.resting_pill_enabled;

    let menu_paths = MenuBarPaths {
        transcripts_dir: paths.store_dir.clone(),
        snippets_path: paths.vocab_dir.join("snippets.toml"),
        dictionary_path: paths.vocab_dir.join("dictionary.toml"),
        control_socket_path: paths.control_socket_path.clone(),
    };

    let ArmedTrigger {
        carbon_hotkey,
        event_tap,
        tap_armed,
        ax_status,
    } = arm_trigger(config.hotkey.trigger, mtm);

    let flag_hotkey = if should_register_flag_hotkey(speak_cfg.feedback.enabled) {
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
    let mut coordinator = LiveDesktopCoordinator::new(&config, menu_paths, tap_armed, ax_status)?;
    coordinator.apply_armed_trigger(
        config.hotkey.trigger,
        tap_armed,
        ax_status,
        carbon_hotkey.is_some(),
    )?;
    coordinator.set_control_socket_enabled(speak_cfg.mux_control_socket_enabled);
    coordinator.set_feedback_enabled(speak_cfg.feedback.enabled);
    let mut control_socket_helper = ControlSocketHelper::new();
    if speak_cfg.mux_control_socket_enabled {
        control_socket_helper.start();
        control_socket_helper.sync_state(coordinator.control_live_state());
    }
    let (hud_tx, hud_rx) = mpsc::channel::<HudAction>();
    let (menu_tx, menu_rx) = mpsc::channel::<MenuBarAction>();

    let initial_screen = active_screen_geometry(mtm).unwrap_or(ScreenGeometry {
        visible_frame: Rect::new(0.0, 0.0, 1440.0, 900.0),
        scale_factor: 2.0,
    });
    let pill = OwOPillWindow::new(
        config.hud,
        initial_screen,
        Arc::new(move |action| {
            let _ = hud_tx.send(action);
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

    // Apply initial HUD state immediately so the 0 Hz resting capsule appears above the Dock on launch.
    let initial_hud_state = coordinator.hud_state();
    pill.apply_state(initial_hud_state);
    if let Some(wf) = waveform.as_mut() {
        wf.set_hud_state(initial_hud_state);
    }

    let menubar = NativeMenuBarController::new(
        coordinator.menu_state(),
        Arc::new(move |action| {
            let _ = menu_tx.send(action);
        }),
        mtm,
    );

    let config_path = paths.config_path.clone();
    let app_support_dir = paths.app_support_dir.clone();
    // A crash skips the on-Quit cleanup; never leave a stale settings page behind.
    match std::fs::remove_file(settings_bundle_path(&app_support_dir)) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
            eprintln!("owo-ui: failed to remove stale settings bundle: {err}");
        }
        _ => {}
    }
    let speak_config_mtime = file_mtime(&config_path);
    let settings_token = match new_settings_token() {
        Ok(token) => Some(token),
        Err(err) => {
            eprintln!("owo-ui: settings web app will be read-only: {err}");
            None
        }
    };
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
            menu_rx,
            pill,
            waveform,
            theme_watcher,
            last_theme_poll_ns,
            speak_config_mtime,
            settings_token,
            url_handler_registered: false,
            app_support_dir,
            last_health_check_ns: last_theme_poll_ns,
            menubar,
            worker,
            shutting_down,
        },
        mtm,
    );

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
    // polling alive even while the `NSStatusItem` menu is pulled down.
    unsafe {
        main_run_loop.addTimer_forMode(&timer, NSRunLoopCommonModes);
    }

    NSApplication::sharedApplication(mtm).run();
    timer.invalidate();
    Ok(())
}

/// Apple Event class/ID for `owo-speak://` URL opens (`kInternetEventClass` / `kAEGetURL`).
const K_INTERNET_EVENT_CLASS: u32 = u32::from_be_bytes(*b"GURL");
const K_AE_GET_URL: u32 = u32::from_be_bytes(*b"GURL");
/// `keyDirectObject` holding the URL string inside a `kAEGetURL` event.
const KEY_DIRECT_OBJECT: u32 = u32::from_be_bytes(*b"----");

/// Hotkey handles produced by arming a trigger (Carbon `Cmd+O` and/or `CGEventTap`).
struct ArmedTrigger {
    carbon_hotkey: Option<CarbonHotKeyHandle>,
    event_tap: Option<EventTapHandle>,
    tap_armed: bool,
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
                prompt_accessibility_once();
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

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Re-arms the hotkey when `speak.toml`'s effective dictation trigger changed on disk (web app,
/// `owo_speak_config_set`, `owo` CLI). Returns `true` when the menu bar needs a sync.
fn reload_trigger_if_config_changed(state: &mut LiveLoopState, mtm: MainThreadMarker) -> bool {
    let mtime = file_mtime(&state.config_path);
    let menu = state.coordinator.menu_state();
    // Keep the old mtime while a session runs so the change applies once it ends; swapping the
    // hotkey mid-session would drop its key-up / stop trigger.
    if mtime == state.speak_config_mtime || menu.dictation.is_active() || menu.meeting.active {
        return false;
    }
    state.speak_config_mtime = mtime;
    let cfg = match load_speak_config(&state.config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("owo-ui: keeping current trigger; speak.toml reload failed: {err}");
            return false;
        }
    };
    let env_override = std::env::var("OWO_SPEAK_TRIGGER").ok();
    let desired = resolve_trigger_with_override(env_override.as_deref(), &cfg);
    if desired == state.coordinator.desired_trigger() {
        return false;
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

/// Applies a token-checked `owo-speak://settings/set` URL by writing `speak.toml`; the
/// `speak.toml` reload poll then re-arms the hotkey.
fn apply_settings_url(state: &mut LiveLoopState, url: &str) {
    let Some(token) = state.settings_token.as_deref() else {
        eprintln!("owo-ui: settings URL rejected: no settings token this session");
        return;
    };
    let trigger = match parse_settings_url(url, token) {
        Ok(trigger) => trigger,
        Err(err) => {
            eprintln!("owo-ui: settings URL rejected: {err}");
            return;
        }
    };
    let mut cfg = match load_speak_config(&state.config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("owo-ui: not overwriting unreadable speak.toml: {err}");
            return;
        }
    };
    cfg.hotkeys.dictation_shortcut = trigger_slug(trigger).to_owned();
    if let Err(err) = save_speak_config(&state.config_path, &cfg) {
        eprintln!("owo-ui: failed to save dictation trigger to speak.toml: {err}");
    }
}

fn prompt_accessibility_once() {
    static ACCESSIBILITY_PROMPTED: AtomicBool = AtomicBool::new(false);
    if !ACCESSIBILITY_PROMPTED.swap(true, Ordering::Relaxed) {
        let _ = request_accessibility_trust_prompt();
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn monotonic_uptime_ns() -> u64 {
    unsafe extern "C" {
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

    struct RecordingAsrBackend {
        calls: Arc<AtomicUsize>,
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

    fn synth_48k_tone(samples: usize, amplitude: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = (i as f32) / 48_000.0;
                amplitude * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect()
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
        assert_eq!(clamp_preroll_ms(owo_core::DEFAULT_PRE_ROLL_MS), 400);
        assert_eq!(clamp_preroll_ms(0), PRE_ROLL_MIN_MS);
        assert_eq!(clamp_preroll_ms(350), 350);
        assert_eq!(clamp_preroll_ms(2_000), PRE_ROLL_MAX_MS);
    }

    #[test]
    fn preroll_snapshot_injects_aligned_16ms_frames_into_asr_at_start_dictation()
    -> Result<(), Box<dyn std::error::Error>> {
        let tb = HostTimeBase::NANOS_1TO1;
        let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
        let (meter_tx, _meter_rx) = MeterRing::channel(32);
        let mut dsp =
            DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

        // Simulate 400 ms of speech already buffered in `PreRollRing` BEFORE hotkey press.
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
        let injected = inject_preroll_snapshot_into_asr(&snap, &mut preroll_vad, &mut asr, tb);
        assert_eq!(injected, 5_600);

        let transcript = asr.finalize()?;
        assert_eq!(transcript.full_text().expose(), "utterance1");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let sizes = received.lock().map_err(|_| "lock poisoned")?;
        assert_eq!(sizes.as_slice(), &[5_600]);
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
        let pre_forwarded = drain_dsp_frames_into_asr(&mut dsp, &mut asr, |_| {});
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
                    // 11 * 8 ms = 88 ms = 1408 samples @ 16 kHz (5 full frames + 128-sample tail!).
                    let chunk = synth_48k_tone(384, 0.25);
                    tx.push_chunk(&chunk, ts);
                }
                step_idx += 1;
                true
            },
        );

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
    fn post_release_tail_grace_exits_early_after_120ms_confirmed_silence_and_reuses_cached_asr()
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

        // Session 1: speech then immediate silence after release -> must stop early at ~128 ms (< 250 ms).
        let mut asr1 =
            ProgressiveAsrSession::start(Box::new(shared.clone()), ProgressiveConfig::default())?;
        tx.push_chunk(&synth_48k_tone(7_680, 0.25), 1_000_000);
        let _ = drain_dsp_frames_into_asr(&mut dsp, &mut asr1, |_| {});

        let mut sleep_steps = 0_u64;
        let _ = capture_post_release_tail(
            &mut dsp,
            &mut asr1,
            POST_RELEASE_TAIL_GRACE_MS,
            POST_RELEASE_SILENCE_STOP_MS,
            Duration::from_millis(8),
            || {},
            |_| {
                sleep_steps += 1;
                // Push 8 ms of silence per tick (16 ticks = 128 ms >= 120 ms -> early exit!).
                tx.push_chunk(&[0.0_f32; 384], 200_000_000 + sleep_steps * 8_000_000);
                true
            },
        );
        assert!(
            sleep_steps <= 18,
            "expected early exit near 120 ms silence (~16 ticks), ran {sleep_steps} ticks"
        );
        let t1 = asr1.finalize()?;
        assert_eq!(t1.full_text().expose(), "utterance1");

        // Session 2 reuses the exact same cached `SharedAsrBackend` cleanly without reopening!
        let mut asr2 =
            ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
        tx.push_chunk(&synth_48k_tone(7_680, 0.25), 500_000_000);
        let _ = drain_dsp_frames_into_asr(&mut dsp, &mut asr2, |_| {});
        let t2 = asr2.finalize()?;
        assert_eq!(t2.full_text().expose(), "utterance2");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }
}
