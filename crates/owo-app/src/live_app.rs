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
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2::runtime::NSObject;
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::NSApplication;
use objc2_foundation::{NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSTimer};
use owo_asr::{
    AppleSpeechBackend, AppleSpeechConfig, ApprovedModelRoot, AsrBackend, AsrRequest,
    CoreMlParakeetBackend, CoreMlParakeetConfig, FixtureAsrBackend, ProgressiveAsrSession,
    ProgressiveConfig,
};
use owo_audio::{
    AudioConfig, AudioSupervisor, AudioTransferConsumer, AuhalCaptureFactory, CaptureMode,
    CoreAudioHardware, DspWorker, EarshotVad, HostTimeBase, VadDecision,
};
use owo_core::{AppContext, KeychainKeyProvider, ToneProfile, disable_core_dumps};
use owo_core_xpc::{CoreEngine, CoreRequest, CoreResponse, CoreTransport, InProcessCoreTransport};
use owo_llm::DeterministicCleanupBackend;
use owo_macos::{
    AccessibilityStatus, AudioCaptureTccStatus, CarbonHotKeyHandle, ContextExtractError,
    ContextExtractor, ContextExtractorConfig, ContextWorker, DictationDisplayState, EventTapHandle,
    ExtractedContext, FocusMismatch, FocusProbeBackend, FocusSnapshot, HotkeyAction,
    HotkeyStateMachine, HotkeySummary, HudAction, HudEvent, HudState, HudStateMachine,
    InjectionConfig, InjectionResult, MenuBarAction, MenuBarPaths, MenuBarState,
    MetalWaveformRenderer, MicrophoneTccStatus, NativeMenuBarController, OwOPillWindow,
    PasteboardBackend, RawTapEvent, RealContextBackend, RealDirectAxBackend, RealFocusProbeBackend,
    RealKeyEventBackend, RealPasteboardBackend, Rect, ScreenGeometry, SharedMeterBuffer,
    SystemSettingsPane, TccPermissionsState, TextInjector, ThreadSleeper, TransientMarkers,
    TriggerKey, accessibility_status, active_screen_geometry, check_fn_conflict,
    configure_accessory_activation_policy, open_system_settings_pane,
};
use owo_meeting::{
    CoreAudioProcessTap, MeetingConfig, MeetingError, MeetingEvent, MeetingResult, MeetingSession,
    MicAudioSource, TapMode,
};
use owo_store::TranscriptStore;

use crate::commands::{AppPaths, build_dictation_pipeline};
use crate::error::{AppError, AppResult};
use crate::transcript_window::{
    TranscriptEntry, TranscriptFeedModel, TranscriptWindow, TranscriptWindowAction,
};
use crate::ui_host::UiHostConfig;

/// Main-thread UI poll cadence (`16 ms` ≈ 60 Hz polling of lock-free rings & worker replies).
const UI_TICK_INTERVAL_SECS: f64 = 0.016;
/// Retry interval when Accessibility TCC trust is not yet granted (`2 s`).
const ACCESSIBILITY_RETRY_INTERVAL_NS: u64 = 2_000_000_000;
/// Audio/DSP worker sleep between empty SPSC polls (`8 ms`).
const AUDIO_POLL_SLEEP: Duration = Duration::from_millis(8);
/// Pre-roll snapshot window captured at hotkey press (`350 ms`).
const DICTATION_PREROLL_MS: u16 = 350;

/// Explicit user-copy pasteboard markers (normal clipboard item, visible to Cmd+V and tools).
const USER_COPY_MARKERS: TransientMarkers = TransientMarkers {
    transient: false,
    auto_generated: false,
    concealed: false,
};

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
    /// Show and bring forward the native Live Transcripts & Status window.
    ShowTranscriptsWindow,
    /// Copy plain text directly to the macOS clipboard on the main thread.
    CopyTextNow(String),
    /// Copy the most recent encrypted transcript to the clipboard.
    CopyLastTranscript,
    /// Export the most recent transcript to a timestamped Markdown file.
    ExportLastTranscript,
    /// Cleanly terminate the `NSApplication` runloop.
    Quit,
}

/// Asynchronous events posted from the background pipeline worker back to the main-thread coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerEvent {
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
    /// Dictation finalized and pasted/copied cleanly.
    DictationCommitted {
        /// Session identifier that completed.
        session_id: u64,
        /// Encrypted `owo-store` record ID if persisted.
        record_id: Option<String>,
        /// Cleaned transcript text displayed in the Live Transcripts window.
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
}

/// Pure, clock-injected desktop coordinator testable headlessly without an AppKit window server.
pub struct LiveDesktopCoordinator {
    hotkey_sm: HotkeyStateMachine,
    hud_sm: HudStateMachine,
    menu_state: MenuBarState,
    feed: TranscriptFeedModel,
    paths: MenuBarPaths,
    config_path: PathBuf,
    tap_armed: bool,
    last_tap_retry_ns: u64,
    meeting_started_ns: Option<u64>,
    last_transcript_id: Option<String>,
    active_dictation_id: Option<u64>,
    next_dictation_id: u64,
}

impl LiveDesktopCoordinator {
    /// Creates a coordinator initialized with `config`, `paths`, and observed Accessibility trust.
    pub fn new(
        config: &UiHostConfig,
        paths: MenuBarPaths,
        config_path: PathBuf,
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
        let status_line = format_status_line(&menu_state);
        Ok(Self {
            hotkey_sm,
            hud_sm,
            menu_state,
            feed: TranscriptFeedModel::new(status_line),
            paths,
            config_path,
            tap_armed,
            last_tap_retry_ns: 0,
            meeting_started_ns: None,
            last_transcript_id: None,
            active_dictation_id: None,
            next_dictation_id: 1,
        })
    }

    /// Current live transcript feed model backing [`TranscriptWindow`].
    #[must_use]
    pub const fn feed_model(&self) -> &TranscriptFeedModel {
        &self.feed
    }

    /// Active physical trigger key (`Cmd+O`, `Fn`, or `RightOption`).
    #[must_use]
    pub fn trigger_key(&self) -> TriggerKey {
        self.hotkey_sm.config().trigger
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

    /// Handles a button click inside [`TranscriptWindow`].
    pub fn on_window_action(
        &mut self,
        action: TranscriptWindowAction,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        match action {
            TranscriptWindowAction::CopyLatest => {
                if let Some(text) = self.feed.latest_text() {
                    let owned = text.to_owned();
                    self.feed
                        .set_delivery("Copied latest transcript to clipboard.".to_owned());
                    vec![DesktopCommand::CopyTextNow(owned), DesktopCommand::SyncUi]
                } else {
                    vec![DesktopCommand::CopyLastTranscript]
                }
            }
            TranscriptWindowAction::ToggleDictation => {
                let menu_action = if self.active_dictation_id.is_some() {
                    MenuBarAction::StopDictation
                } else {
                    MenuBarAction::StartDictation
                };
                self.on_menu_action(menu_action, now_ns)
            }
        }
    }

    /// Feeds one raw `CGEventTap` event through [`HotkeyStateMachine`] and maps actions to commands.
    pub fn on_tap_event(&mut self, event: RawTapEvent) -> Vec<DesktopCommand> {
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
                    self.cancel_dictation_transition(timestamp_ns, &mut out);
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
            HudAction::Cancel => self.cancel_dictation_transition(now_ns, &mut out),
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
                    let _ = self.hud_sm.handle_event(HudEvent::Hide);
                    out.push(DesktopCommand::StopMeeting);
                    out.push(DesktopCommand::SyncUi);
                }
            }
            MenuBarAction::ShowTranscriptsWindow => {
                out.push(DesktopCommand::ShowTranscriptsWindow);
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
                out.push(DesktopCommand::SyncUi);
            }
            MenuBarAction::OpenSystemSettings(pane) => {
                out.push(DesktopCommand::OpenSystemSettings(pane));
            }
            MenuBarAction::OpenPreferences => {
                out.push(DesktopCommand::OpenLocalPath(self.config_path.clone()));
            }
            MenuBarAction::Quit => out.push(DesktopCommand::Quit),
        }
        out
    }

    /// Handles an asynchronous [`WorkerEvent`] reported by the background pipeline worker.
    pub fn on_worker_event(&mut self, event: WorkerEvent, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        match event {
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
                        "Listening to microphone… release hotkey to transcribe.".to_owned(),
                    );
                    self.refresh_feed_status();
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
                self.menu_state.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(
                    "Last: No speech recognized (check mic input / hold slightly longer)"
                        .to_owned(),
                );
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::Hide);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationAborted { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.menu_state.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(format!("Last: Aborted ({reason})"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::Hide);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationFailed { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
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
                let _ = self.hud_sm.handle_event(HudEvent::Hide);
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
            format_status_line(&self.menu_state),
            self.menu_state.dictation.is_active(),
        );
    }

    fn start_dictation_transition(
        &mut self,
        command_mode: bool,
        now_ns: u64,
        out: &mut Vec<DesktopCommand>,
    ) {
        if let Some(session_id) = self.active_dictation_id {
            if command_mode {
                self.feed
                    .set_delivery("Command Mode active — speak rewrite instruction…".to_owned());
                self.refresh_feed_status();
                out.push(DesktopCommand::UpgradeToCommandMode { session_id });
                out.push(DesktopCommand::SyncUi);
            }
            return;
        }
        let session_id = self.next_dictation_id;
        self.next_dictation_id = self.next_dictation_id.saturating_add(1);
        self.active_dictation_id = Some(session_id);
        self.menu_state.dictation = DictationDisplayState::Listening;
        self.feed.set_delivery("Opening microphone…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartListening {
            timestamp_ns: now_ns,
        });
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

    fn cancel_dictation_transition(&mut self, _now_ns: u64, out: &mut Vec<DesktopCommand>) {
        let Some(session_id) = self.active_dictation_id.take() else {
            return;
        };
        self.menu_state.dictation = DictationDisplayState::Idle;
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::Hide);
        out.push(DesktopCommand::CancelDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }
}

fn format_status_line(menu: &MenuBarState) -> String {
    let ax_label = match menu.permissions.accessibility {
        AccessibilityStatus::Trusted => "Granted",
        AccessibilityStatus::NotTrusted => "Not Granted",
        AccessibilityStatus::TapUnavailable => "Re-toggle in Settings",
    };
    format!(
        "Status: {}  •  {}  •  Accessibility: {ax_label}",
        menu.dictation.label(),
        menu.hotkey.label()
    )
}

/// Resolves the best available 100% local ASR backend with zero cloud calls:
/// 1. CoreML ANE Parakeet TDT `.mlmodelc` bundle if installed locally;
/// 2. Apple on-device Speech (`DictationTranscriber` on macOS 26+ or strict on-device
///    `SFSpeechRecognizer` with `requiresOnDeviceRecognition = true` on macOS 15+).
pub fn open_live_asr_backend(
    models_dir: Option<&Path>,
) -> AppResult<(Box<dyn AsrBackend>, LiveAsrFlavor)> {
    if let Some(dir) = models_dir
        && let Some(backend) = try_open_coreml_parakeet(dir)
    {
        return Ok((backend, LiveAsrFlavor::CoreMlParakeetAne));
    }

    let apple = AppleSpeechBackend::open(AppleSpeechConfig::default()).map_err(|err| {
        AppError::Config {
            context: "live ASR backend",
            message: format!(
                "no local ASR backend available (install Parakeet .mlmodelc via owo-fetch or enable Apple on-device Speech): {err}"
            ),
        }
    })?;
    Ok((Box::new(apple), LiveAsrFlavor::AppleOnDeviceSpeech))
}

fn try_open_coreml_parakeet(models_dir: &Path) -> Option<Box<dyn AsrBackend>> {
    let pre = models_dir.join("preprocessor.mlmodelc");
    let enc = models_dir.join("encoder.mlmodelc");
    let dec = models_dir.join("decoder_joint.mlmodelc");
    let vocab_path = models_dir.join("vocab.txt");
    if !pre.is_dir() || !enc.is_dir() || !dec.is_dir() || !vocab_path.is_file() {
        return None;
    }
    let vocab_text = std::fs::read_to_string(&vocab_path).ok()?;
    let vocab: Vec<String> = vocab_text.lines().map(ToOwned::to_owned).collect();
    if vocab.is_empty() {
        return None;
    }
    let cfg = CoreMlParakeetConfig::new(
        ApprovedModelRoot::AppBundle(models_dir.to_path_buf()),
        PathBuf::from("preprocessor.mlmodelc"),
        PathBuf::from("encoder.mlmodelc"),
        PathBuf::from("decoder_joint.mlmodelc"),
        vocab,
    );
    let backend = CoreMlParakeetBackend::open(cfg).ok()?;
    Some(Box::new(backend))
}

/// Discovers the local models directory from `OWO_SPEAK_MODELS_DIR` or Application Support.
#[must_use]
pub fn discover_models_dir() -> Option<PathBuf> {
    if let Some(override_dir) = std::env::var_os("OWO_SPEAK_MODELS_DIR") {
        let p = PathBuf::from(override_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME")?;
    let candidate = PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("owo-speak")
        .join("models");
    candidate.is_dir().then_some(candidate)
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
    Shutdown,
}

struct ActiveDictationRun {
    session_id: u64,
    supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    dsp: DspWorker,
    meter_consumer: owo_audio::MeterConsumer,
    asr_session: ProgressiveAsrSession,
    extracted_context: Option<ExtractedContext>,
    fallback_focus: Option<FocusSnapshot>,
    command_mode: bool,
    started_unix_ms: u64,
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

    let initial_entries = load_recent_transcript_entries(&paths, 20);
    if !initial_entries.is_empty() {
        let _ = event_tx.send(WorkerEvent::InitialTranscriptsLoaded {
            entries: initial_entries,
        });
    }

    let mut active_dictation: Option<ActiveDictationRun> = None;
    let mut active_meeting: Option<LiveMeetingSession> = None;
    let mut active_meeting_id: Option<String> = None;

    loop {
        let next_cmd = if active_dictation.is_some() || active_meeting.is_some() {
            match cmd_rx.try_recv() {
                Ok(cmd) => Some(cmd),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else {
            match cmd_rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        };

        if let Some(cmd) = next_cmd {
            match cmd {
                WorkerCommand::StartDictation {
                    session_id,
                    command_mode,
                } => {
                    if let Some(mut old) = active_dictation.take() {
                        let _ = old.supervisor.stop();
                        old.asr_session.cancel();
                    }
                    match begin_live_dictation(session_id, context_worker.as_ref(), command_mode) {
                        Ok(run) => {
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
                    }
                }
                WorkerCommand::CommitDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(run) = active_dictation.take()
                    {
                        shared_meter.clear();
                        let outcome = finish_live_dictation(run, &paths);
                        let _ = event_tx.send(outcome);
                    }
                }
                WorkerCommand::CancelDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(mut run) = active_dictation.take()
                    {
                        let _ = run.supervisor.stop();
                        run.asr_session.cancel();
                        shared_meter.clear();
                    }
                }
                WorkerCommand::StartMeeting => {
                    if active_meeting.is_none() {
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
                WorkerCommand::Shutdown => {
                    if let Some(mut run) = active_dictation.take() {
                        let _ = run.supervisor.stop();
                        run.asr_session.cancel();
                    }
                    if let Some(mut session) = active_meeting.take() {
                        let _ = session.stop();
                    }
                    break;
                }
            }
        }

        if let Some(run) = active_dictation.as_mut()
            && let Ok(report) = run.dsp.poll_once()
        {
            let _ = shared_meter.publish_latest_from_consumer(&mut run.meter_consumer);
            let out_16k = run.dsp.last_output_16k();
            if !out_16k.is_empty() {
                let decision = report.vad_decisions.last().copied().unwrap_or(VadDecision {
                    is_speech: true,
                    probability: 0.5,
                });
                let _ = run
                    .asr_session
                    .push_frame(out_16k, decision, run.dsp.last_host_time());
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
    command_mode: bool,
) -> Result<ActiveDictationRun, DictationStartError> {
    let now_ms = now_unix_ms();
    let extracted_context = if let Some(worker) = context_worker {
        match worker.extract_at(now_ms) {
            Ok(ctx) => Some(ctx),
            Err(ContextExtractError::Aborted(abort)) => {
                return Err(DictationStartError::Aborted(format!("{abort:?}")));
            }
            Err(ContextExtractError::Failed(_)) => None,
        }
    } else {
        None
    };
    let fallback_focus = if extracted_context.is_none() {
        RealFocusProbeBackend
            .probe_security_and_focus()
            .ok()
            .map(|live| live.focus)
    } else {
        None
    };

    let models_dir = discover_models_dir();
    let (asr_backend, _flavor) = open_live_asr_backend(models_dir.as_deref())
        .map_err(|err| DictationStartError::Failed(err.to_string()))?;

    let audio_cfg = AudioConfig {
        capture_mode: CaptureMode::OnDemand,
        ..AudioConfig::default()
    };
    let mut supervisor = AudioSupervisor::new(audio_cfg, CoreAudioHardware, AuhalCaptureFactory)
        .map_err(|err| DictationStartError::Failed(format!("microphone init failed: {err}")))?;
    let active_audio = supervisor
        .begin_dictation()
        .map_err(|err| DictationStartError::Failed(format!("microphone capture failed: {err}")))?
        .ok_or_else(|| {
            DictationStartError::Failed("microphone capture returned no session".to_owned())
        })?;

    let vad = EarshotVad::new();
    let dsp = DspWorker::new(
        active_audio.transfer_consumer,
        active_audio.granted_format.sample_rate_hz,
        Box::new(vad),
        active_audio.meter_producer,
    )
    .map_err(|err| DictationStartError::Failed(format!("DSP worker init failed: {err}")))?;

    let asr_session = ProgressiveAsrSession::start(asr_backend, ProgressiveConfig::default())
        .map_err(|err| DictationStartError::Failed(format!("ASR session init failed: {err}")))?;

    Ok(ActiveDictationRun {
        session_id,
        supervisor,
        dsp,
        meter_consumer: active_audio.meter_consumer,
        asr_session,
        extracted_context,
        fallback_focus,
        command_mode,
        started_unix_ms: now_ms,
    })
}

fn finish_live_dictation(mut run: ActiveDictationRun, paths: &AppPaths) -> WorkerEvent {
    let session_id = run.session_id;
    let _ = run.supervisor.end_dictation();
    let _ = run.supervisor.stop();

    if let Ok(report) = run.dsp.poll_once() {
        let out_16k = run.dsp.last_output_16k();
        if !out_16k.is_empty() {
            let decision = report.vad_decisions.last().copied().unwrap_or(VadDecision {
                is_speech: true,
                probability: 0.5,
            });
            let _ = run
                .asr_session
                .push_frame(out_16k, decision, run.dsp.last_host_time());
        }
    } else if let Ok(preroll) = run.dsp.snapshot_preroll(DICTATION_PREROLL_MS)
        && !preroll.samples.expose().is_empty()
    {
        let _ = run.asr_session.push_frame(
            preroll.samples.expose(),
            VadDecision {
                is_speech: true,
                probability: 0.5,
            },
            preroll.start_host_time,
        );
    }

    let transcript = match run.asr_session.finalize() {
        Ok(t) => t,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("ASR finalize failed: {err}"),
            };
        }
    };

    let raw_text = transcript.full_text().expose().trim().to_owned();
    if raw_text.is_empty() {
        return WorkerEvent::DictationEmpty { session_id };
    }

    let key_provider = KeychainKeyProvider::default_speak();
    let store = match TranscriptStore::open(&paths.store_dir, key_provider.clone()) {
        Ok(s) => s,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("encrypted transcript store open failed: {err}"),
            };
        }
    };
    let pipeline = match build_dictation_pipeline(paths, &key_provider) {
        Ok(p) => p,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("dictation pipeline init failed: {err}"),
            };
        }
    };

    let app_context = run
        .extracted_context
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

    let mut code_symbols: Vec<String> = Vec::new();
    if let Some(repo) = run
        .extracted_context
        .as_ref()
        .and_then(|ctx| ctx.repo_context.as_ref())
    {
        for sym in &repo.symbols {
            code_symbols.push(sym.canonical.clone());
        }
        for fname in &repo.filenames {
            code_symbols.push(fname.clone());
        }
    }

    let profile_signals = run
        .extracted_context
        .as_ref()
        .map(|ctx| owo_dictation::ProfileSignalsOwned {
            browser_host: ctx.browser_host.clone(),
            ax_subrole: ctx.subrole.clone(),
            ax_placeholder: ctx.placeholder.as_ref().map(|p| p.expose().to_owned()),
        })
        .unwrap_or_default();
    let cursor_before = run
        .extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_before.as_ref())
        .map(|s| s.expose().to_owned());
    let cursor_after = run
        .extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_after.as_ref())
        .map(|s| s.expose().to_owned());

    let record_id = format!("dict-{}", run.started_unix_ms);
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        DeterministicCleanupBackend::new(),
        pipeline,
        store,
        disable_core_dumps().is_ok(),
    );
    let mut transport = InProcessCoreTransport::new(engine);
    let response = match transport.call(&CoreRequest::DictateText {
        record_id: record_id.clone(),
        raw_asr: raw_text,
        app_context: app_context.clone(),
        code_symbols,
        profile_signals,
        cursor_before,
        cursor_after,
        is_command_mode: run.command_mode,
        persist: true,
    }) {
        Ok(resp) => resp,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("dictation cleanup failed: {err}"),
            };
        }
    };

    let final_text = match response {
        CoreResponse::Dictation(reply) => reply.clean_text.trim().to_owned(),
        CoreResponse::Error { message, .. } => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: message,
            };
        }
        _ => String::new(),
    };
    if final_text.is_empty() {
        return WorkerEvent::DictationEmpty { session_id };
    }

    // shortcut: keep dictated text on clipboard by default during live testing so Cmd+V always works
    // alongside cursor paste; restore prior clipboard when OWO_SPEAK_RESTORE_CLIPBOARD=1 or preferences toggle is set.
    let keep_on_clipboard =
        std::env::var("OWO_SPEAK_RESTORE_CLIPBOARD").ok().as_deref() != Some("1");
    let injection_cfg = InjectionConfig {
        restore_clipboard: !keep_on_clipboard,
        ..InjectionConfig::default()
    };

    let mut delivery = "Saved locally".to_owned();

    if let Ok(mut injector) = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    ) {
        let focus = run
            .extracted_context
            .as_ref()
            .map(|ctx| ctx.focus_snapshot.clone())
            .or(run.fallback_focus)
            .or_else(|| {
                RealFocusProbeBackend
                    .probe_security_and_focus()
                    .ok()
                    .map(|live| live.focus)
            });
        if let Some(focus) = focus {
            match injector.inject(&final_text, &focus) {
                Ok(InjectionResult::Aborted(abort)) => {
                    return WorkerEvent::DictationAborted {
                        session_id,
                        reason: format!("injection aborted: {abort:?}"),
                    };
                }
                Ok(InjectionResult::InsertedDirectAx) => {
                    if keep_on_clipboard {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                        delivery = "Pasted at cursor (AX) + copied to clipboard".to_owned();
                    } else {
                        delivery = "Pasted at cursor (AX)".to_owned();
                    }
                }
                Ok(InjectionResult::PastedAndRestored) => {
                    delivery = "Pasted at cursor (Cmd+V, clipboard restored)".to_owned();
                }
                Ok(InjectionResult::PastedWithoutRestore { .. }) => {
                    if keep_on_clipboard {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    }
                    delivery = "Pasted at cursor (Cmd+V) + copied to clipboard".to_owned();
                }
                Ok(InjectionResult::TypedUnicodeChunks { .. }) => {
                    if keep_on_clipboard {
                        let mut pb = RealPasteboardBackend;
                        let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    }
                    delivery = "Typed at cursor + copied to clipboard".to_owned();
                }
                Ok(InjectionResult::NothingToInject) => {
                    delivery = "Nothing to inject after sanitization".to_owned();
                }
                Ok(InjectionResult::FocusChanged(mismatch)) => {
                    match classify_focus_mismatch(&mismatch) {
                        FocusMismatchRecovery::RetrySameApp => {
                            if let Ok(live) = RealFocusProbeBackend.probe_security_and_focus() {
                                match injector.inject(&final_text, &live.focus) {
                                    Ok(InjectionResult::Aborted(abort)) => {
                                        return WorkerEvent::DictationAborted {
                                            session_id,
                                            reason: format!("injection aborted: {abort:?}"),
                                        };
                                    }
                                    Ok(InjectionResult::FocusChanged(_)) | Err(_) => {
                                        let mut pb = RealPasteboardBackend;
                                        let _ = pb
                                            .write_transient_string(&final_text, USER_COPY_MARKERS);
                                        delivery = "Copied to clipboard".to_owned();
                                    }
                                    Ok(_) => {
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
                                let mut pb = RealPasteboardBackend;
                                let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                                delivery = "Copied to clipboard".to_owned();
                            }
                        }
                        FocusMismatchRecovery::CopyToClipboard => {
                            let mut pb = RealPasteboardBackend;
                            let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                            delivery = "Copied to clipboard (focus changed)".to_owned();
                        }
                    }
                }
                Err(err) => {
                    let mut pb = RealPasteboardBackend;
                    let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
                    delivery = format!("Copied to clipboard (paste fallback: {err})");
                }
            }
        } else {
            let mut pb = RealPasteboardBackend;
            let _ = pb.write_transient_string(&final_text, USER_COPY_MARKERS);
            delivery = "Copied to clipboard (no focused window)".to_owned();
        }
    }

    WorkerEvent::DictationCommitted {
        session_id,
        record_id: Some(record_id),
        clean_text: final_text,
        delivery,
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

struct LiveLoopState {
    coordinator: LiveDesktopCoordinator,
    carbon_hotkey: Option<CarbonHotKeyHandle>,
    event_tap: Option<EventTapHandle>,
    hud_rx: mpsc::Receiver<HudAction>,
    menu_rx: mpsc::Receiver<MenuBarAction>,
    window_rx: mpsc::Receiver<TranscriptWindowAction>,
    pill: OwOPillWindow,
    transcript_window: TranscriptWindow,
    waveform: Option<MetalWaveformRenderer>,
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
            while let Ok(win_action) = state.window_rx.try_recv() {
                commands.extend(state.coordinator.on_window_action(win_action, now_ns));
            }
            while let Some(worker_ev) = state.worker.try_recv_event() {
                commands.extend(state.coordinator.on_worker_event(worker_ev, now_ns));
            }
            commands.extend(state.coordinator.on_tick(now_ns));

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
                            let tap_trigger = if state.carbon_hotkey.is_some() {
                                TriggerKey::Fn
                            } else {
                                state.coordinator.trigger_key()
                            };
                            match EventTapHandle::start_for_trigger(tap_trigger) {
                                Ok(handle) => {
                                    state.event_tap = Some(handle);
                                    if state
                                        .coordinator
                                        .set_tap_status(true, AccessibilityStatus::Trusted)
                                    {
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
                    DesktopCommand::ShowTranscriptsWindow => {
                        state.transcript_window.show(true);
                        NSApplication::sharedApplication(mtm).activate();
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
                    DesktopCommand::Quit => {
                        should_quit = true;
                    }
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
                    .transcript_window
                    .update(state.coordinator.feed_model());
            }

            if should_quit {
                state.shutting_down.store(true, Ordering::Relaxed);
                if let Some(hotkey) = state.carbon_hotkey.as_mut() {
                    hotkey.stop();
                }
                if let Some(tap) = state.event_tap.as_mut() {
                    tap.stop();
                }
                state.worker.shutdown();
                if let Some(wf) = state.waveform.as_ref() {
                    wf.invalidate();
                }
                state.menubar.shutdown();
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
    let menu_paths = MenuBarPaths {
        transcripts_dir: paths.store_dir.clone(),
        snippets_path: paths.vocab_dir.join("snippets.toml"),
        dictionary_path: paths.vocab_dir.join("dictionary.toml"),
        control_socket_path: paths.control_socket_path.clone(),
    };

    let carbon_hotkey = if config.hotkey.trigger == TriggerKey::CommandO {
        match CarbonHotKeyHandle::register_cmd_o(mtm) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("owo-ui: Carbon Cmd+O hotkey registration failed: {err}");
                None
            }
        }
    } else {
        None
    };

    // When Carbon handles Cmd+O directly, keep CGEventTap in non-Cmd+O mode so Escape cancel
    // works without duplicate Cmd+O events.
    let tap_trigger = if carbon_hotkey.is_some() {
        TriggerKey::Fn
    } else {
        config.hotkey.trigger
    };

    let (event_tap, tap_armed, ax_status) = match EventTapHandle::start_for_trigger(tap_trigger) {
        Ok(handle) => (Some(handle), true, AccessibilityStatus::Trusted),
        Err(_) => {
            let status = accessibility_status();
            let reported = if status == AccessibilityStatus::Trusted {
                AccessibilityStatus::TapUnavailable
            } else {
                status
            };
            (None, false, reported)
        }
    };

    let coordinator = LiveDesktopCoordinator::new(
        &config,
        menu_paths,
        paths.config_path.clone(),
        tap_armed,
        ax_status,
    )?;
    let (hud_tx, hud_rx) = mpsc::channel::<HudAction>();
    let (menu_tx, menu_rx) = mpsc::channel::<MenuBarAction>();
    let (window_tx, window_rx) = mpsc::channel::<TranscriptWindowAction>();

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

    let transcript_window = TranscriptWindow::new(
        coordinator.feed_model(),
        Arc::new(move |action| {
            let _ = window_tx.send(action);
        }),
        mtm,
    );
    transcript_window.show(false);

    let shared_meter = Arc::new(SharedMeterBuffer::new());
    let waveform = MetalWaveformRenderer::attach_to_view(
        pill.waveform_host_view(),
        Arc::clone(&shared_meter),
        initial_screen.scale_factor,
        mtm,
    )
    .ok();

    let menubar = NativeMenuBarController::new(
        coordinator.menu_state(),
        Arc::new(move |action| {
            let _ = menu_tx.send(action);
        }),
        mtm,
    );

    let worker = LivePipelineWorker::spawn(paths, shared_meter)?;
    let shutting_down = Arc::new(AtomicBool::new(false));

    let tick_target = LiveTickTarget::new(
        LiveLoopState {
            coordinator,
            carbon_hotkey,
            event_tap,
            hud_rx,
            menu_rx,
            window_rx,
            pill,
            transcript_window,
            waveform,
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
