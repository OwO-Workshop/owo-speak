//! Native Apple Silicon macOS `NSStatusItem` Menu Bar UI & pure menu model for OwO Speak.
//!
//! Exposes Dictation status + hotkey summary, `AppleFnUsageType` conflict banner, Meeting Mode
//! toggle with live tabular elapsed timer (`MM:SS` / `HH:MM:SS`) and silent-zero `AudioCapture`
//! trap alert, quick actions (Copy/Export Last Transcript, Transcripts Folder, Snippets,
//! Personal Dictionary, opt-in `OwO Mux` `control.sock` toggle defaulting OFF, Open Settings),
//! TCC permissions status with System Settings deep links, and clean Quit.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel,
};
use objc2_app_kit::{
    NSBezierPath, NSColor, NSControlStateValueOff, NSControlStateValueOn, NSImage, NSMenu,
    NSMenuItem, NSStatusBar, NSStatusItem, NSVariableStatusItemLength, NSWorkspace,
};
use objc2_foundation::{NSObject, NSPoint, NSRect, NSSize, NSString, NSURL};
use serde::{Deserialize, Serialize};

use crate::error::{AccessibilityStatus, FnConflictStatus, MacOsError, MacOsResult};
use crate::hotkey::TriggerKey;

/// Dictation status rendered in the menu bar header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictationDisplayState {
    /// Ready and waiting for push-to-talk or hands-free trigger.
    #[default]
    Idle,
    /// Actively capturing microphone audio.
    Listening,
    /// Running local ANE ASR / local Metal LLM cleanup.
    Transcribing,
    /// Active `Fn+Cmd` Command Mode voice edit.
    CommandMode,
}

impl DictationDisplayState {
    /// Returns the human-readable menu header label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Transcribing => "Transcribing",
            Self::CommandMode => "Command Mode",
        }
    }

    /// Returns `true` when dictation is actively running and can be stopped from the menu.
    pub const fn is_active(self) -> bool {
        matches!(
            self,
            Self::Listening | Self::Transcribing | Self::CommandMode
        )
    }
}

/// Active hotkey presentation shown beside the dictation status header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeySummary {
    /// Hold `Fn` / Globe push-to-talk.
    HoldFn,
    /// Double-tap `Fn` / Globe hands-free dictation.
    DoubleTapFn,
    /// Hold Right-Option fallback for third-party keyboards.
    RightOption,
    /// Hold / Double-tap `Cmd+O` temporary or custom chord.
    CommandO,
}

impl HotkeySummary {
    /// Derives a concise hotkey summary from [`TriggerKey`] and hands-free preference.
    pub const fn from_trigger(trigger: TriggerKey, hands_free_primary: bool) -> Self {
        match trigger {
            TriggerKey::Fn if hands_free_primary => Self::DoubleTapFn,
            TriggerKey::Fn => Self::HoldFn,
            TriggerKey::RightOption => Self::RightOption,
            TriggerKey::CommandO => Self::CommandO,
        }
    }

    /// Returns the compact display string shown in the menu header.
    pub const fn label(self) -> &'static str {
        match self {
            Self::HoldFn => "Hold Fn",
            Self::DoubleTapFn => "Double-tap Fn",
            Self::RightOption => "Right-Option",
            Self::CommandO => "Hold / Double-tap ⌘O",
        }
    }

    /// Returns `true` when this summary uses the macOS `Fn` / Globe key.
    pub const fn uses_fn_key(self) -> bool {
        matches!(self, Self::HoldFn | Self::DoubleTapFn)
    }
}

/// Live Meeting Mode (`Me` + `Others`) timer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct MeetingTimerState {
    /// Whether dual-channel Meeting Mode recording is currently active.
    pub active: bool,
    /// Elapsed recording duration in whole seconds.
    pub elapsed_secs: u64,
}

impl MeetingTimerState {
    /// Formats the live elapsed timer using zero-padded tabular numerals (`MM:SS` or `HH:MM:SS`).
    pub fn formatted_elapsed(self) -> String {
        format_elapsed_timer(self.elapsed_secs)
    }
}

/// Formats an elapsed second count as `MM:SS` under 1 hour and `HH:MM:SS` at or above 1 hour.
pub fn format_elapsed_timer(elapsed_secs: u64) -> String {
    let hours = elapsed_secs / 3_600;
    let minutes = (elapsed_secs % 3_600) / 60;
    let seconds = elapsed_secs % 60;
    if hours > 0 {
        format!("{hours:02}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes:02}:{seconds:02}")
    }
}

/// Microphone (`kTCCServiceMicrophone`) permission state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicrophoneTccStatus {
    /// Permission has not yet been requested.
    #[default]
    NotDetermined,
    /// Microphone access granted.
    Granted,
    /// Microphone access denied or restricted by macOS TCC.
    Denied,
}

impl MicrophoneTccStatus {
    /// Returns the concise status text shown in the TCC section.
    pub const fn label(self) -> &'static str {
        match self {
            Self::NotDetermined => "Not Requested",
            Self::Granted => "Granted",
            Self::Denied => "Denied",
        }
    }
}

/// Honest observed status for System Audio Recording Only (`kTCCServiceAudioCapture`).
///
/// macOS exposes no public preflight API for `kTCCServiceAudioCapture`, so OwO Speak reports
/// observed capture health rather than faking a preflight check, explicitly flagging the
/// silent-zero trap when CoreAudio delivers all-zero buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioCaptureTccStatus {
    /// No meeting tap capture has been observed yet in this session.
    #[default]
    UnverifiedUntilCapture,
    /// Non-zero system audio samples were observed from the CoreAudio process tap.
    ActiveAudioDetected,
    /// CoreAudio process tap delivered sustained all-zero samples (likely missing TCC grant).
    SilentZeroDetected,
}

impl AudioCaptureTccStatus {
    /// Returns the concise, honest status label for the TCC section.
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnverifiedUntilCapture => "Unverified until capture",
            Self::ActiveAudioDetected => "Active audio detected",
            Self::SilentZeroDetected => "Silent zero detected — check System Settings",
        }
    }

    /// Returns `true` when the silent-zero `AudioCapture` trap has been triggered.
    pub const fn is_silent_zero(self) -> bool {
        matches!(self, Self::SilentZeroDetected)
    }
}

/// Aggregated macOS TCC permission snapshot rendered in the menu bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TccPermissionsState {
    /// Microphone (`kTCCServiceMicrophone`) status.
    pub microphone: MicrophoneTccStatus,
    /// Accessibility (`kTCCServiceAccessibility` + dead-tap awareness) status.
    pub accessibility: AccessibilityStatus,
    /// Observed System Audio Recording Only (`kTCCServiceAudioCapture`) status.
    pub audio_capture: AudioCaptureTccStatus,
}

impl Default for TccPermissionsState {
    fn default() -> Self {
        Self {
            microphone: MicrophoneTccStatus::NotDetermined,
            accessibility: AccessibilityStatus::NotTrusted,
            audio_capture: AudioCaptureTccStatus::UnverifiedUntilCapture,
        }
    }
}

/// macOS System Settings privacy/keyboard panes reachable via one-click deep links.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemSettingsPane {
    /// Privacy & Security -> Microphone (`kTCCServiceMicrophone`).
    Microphone,
    /// Privacy & Security -> Accessibility (`kTCCServiceAccessibility`).
    Accessibility,
    /// Privacy & Security -> Screen & System Audio Recording (`kTCCServiceAudioCapture`).
    AudioCapture,
    /// Keyboard settings (`AppleFnUsageType` / Globe key action).
    Keyboard,
}

impl SystemSettingsPane {
    /// Returns the canonical macOS `x-apple.systempreferences:` deep-link URL.
    pub const fn url_str(self) -> &'static str {
        match self {
            Self::Microphone => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            Self::Accessibility => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            Self::AudioCapture => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture"
            }
            Self::Keyboard => "x-apple.systempreferences:com.apple.Keyboard-Settings.extension",
        }
    }
}

/// Canonical local paths referenced by Menu Bar quick actions (all under user-owned `0700` dirs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuBarPaths {
    /// Encrypted transcript store directory (`~/Library/Application Support/owo-speak/transcripts`).
    pub transcripts_dir: PathBuf,
    /// Snippets TOML path (`~/.config/owo/speak/snippets.toml`).
    pub snippets_path: PathBuf,
    /// Personal dictionary TOML path (`~/.config/owo/speak/dictionary.toml`).
    pub dictionary_path: PathBuf,
    /// Opt-in `OwO Mux` read-only control socket (`~/Library/Application Support/owo-speak/control.sock`).
    pub control_socket_path: PathBuf,
}

impl MenuBarPaths {
    /// Derives the canonical OwO Speak paths from a user home directory.
    pub fn from_home(home: &Path) -> Self {
        let app_support = home.join("Library/Application Support/owo-speak");
        let speak_cfg = home.join(".config/owo/speak");
        Self {
            transcripts_dir: app_support.join("transcripts"),
            snippets_path: speak_cfg.join("snippets.toml"),
            dictionary_path: speak_cfg.join("dictionary.toml"),
            control_socket_path: app_support.join("control.sock"),
        }
    }
}

/// Complete pure UI state for the native `NSStatusItem` menu bar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuBarState {
    /// Current dictation state.
    pub dictation: DictationDisplayState,
    /// Active hotkey summary.
    pub hotkey: HotkeySummary,
    /// `com.apple.HIToolbox` `AppleFnUsageType` conflict probe result.
    pub fn_conflict: FnConflictStatus,
    /// Dual-channel Meeting Mode timer state.
    pub meeting: MeetingTimerState,
    /// Whether at least one transcript exists to copy or export.
    pub has_last_transcript: bool,
    /// Opt-in `OwO Mux` local `control.sock` toggle (strictly `false` / OFF by default).
    pub control_socket_enabled: bool,
    /// Opt-in dogfood feedback vault enabled (`false` / OFF by default).
    #[serde(default)]
    pub feedback_enabled: bool,
    /// Live TCC permissions snapshot.
    pub permissions: TccPermissionsState,
    /// Onboarding notice shown under the status row (e.g. `Fn` unavailable until Accessibility is granted).
    #[serde(default)]
    pub notice: Option<String>,
}

impl Default for MenuBarState {
    fn default() -> Self {
        Self {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::HoldFn,
            fn_conflict: FnConflictStatus::None,
            meeting: MeetingTimerState::default(),
            has_last_transcript: false,
            control_socket_enabled: false,
            feedback_enabled: false,
            permissions: TccPermissionsState::default(),
            notice: None,
        }
    }
}

impl MenuBarState {
    /// Returns `true` when the `AppleFnUsageType` warning banner should appear in the menu.
    pub fn should_show_fn_conflict_warning(&self) -> bool {
        self.hotkey.uses_fn_key() && self.fn_conflict.has_conflict()
    }
}

/// User actions emitted from the native `NSStatusItem` menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MenuBarAction {
    /// Start hands-free dictation from the menu.
    StartDictation,
    /// Stop active dictation from the menu.
    StopDictation,
    /// Start dual-channel Meeting Mode (`Me` + `Others`).
    StartMeeting,
    /// Stop active Meeting Mode recording.
    StopMeeting,
    /// Explicitly copy the last transcript from the local encrypted store.
    CopyLastTranscript,
    /// Trigger explicit manual transcript export.
    ExportLastTranscript,
    /// Open `~/Library/Application Support/owo-speak/transcripts/` in Finder.
    OpenTranscriptsFolder,
    /// Open `~/.config/owo/speak/snippets.toml`.
    OpenSnippets,
    /// Open `~/.config/owo/speak/dictionary.toml`.
    OpenPersonalDictionary,
    /// Toggle opt-in `OwO Mux` read-only `control.sock` (default OFF).
    ToggleControlSocket,
    /// Open macOS System Settings for a specific TCC or Keyboard pane.
    OpenSystemSettings(SystemSettingsPane),
    /// Open the local settings web app (`owo ui speak`: OwO Mux `WKWebView` or default browser).
    OpenSettings,
    /// Flag the most recent dictation trace in the opt-in local feedback vault (`Cmd+Shift+B`).
    FlagLastDictation,
    /// Cleanly shut down OwO Speak (releasing event taps, display links, and XPC sessions).
    Quit,
}

impl MenuBarAction {
    /// Stable non-zero `NSMenuItem` tag identifying this action.
    pub const fn tag(self) -> isize {
        match self {
            Self::StartDictation => 101,
            Self::StopDictation => 102,
            Self::StartMeeting => 103,
            Self::StopMeeting => 104,
            Self::CopyLastTranscript => 105,
            Self::ExportLastTranscript => 106,
            Self::OpenTranscriptsFolder => 107,
            Self::OpenSnippets => 108,
            Self::OpenPersonalDictionary => 109,
            Self::ToggleControlSocket => 110,
            Self::OpenSystemSettings(SystemSettingsPane::Microphone) => 111,
            Self::OpenSystemSettings(SystemSettingsPane::Accessibility) => 112,
            Self::OpenSystemSettings(SystemSettingsPane::AudioCapture) => 113,
            Self::OpenSystemSettings(SystemSettingsPane::Keyboard) => 114,
            Self::OpenSettings => 115,
            Self::FlagLastDictation => 117,
            Self::Quit => 199,
        }
    }

    /// Decodes a [`MenuBarAction`] from an `NSMenuItem` integer tag.
    pub const fn from_tag(tag: isize) -> Option<Self> {
        match tag {
            101 => Some(Self::StartDictation),
            102 => Some(Self::StopDictation),
            103 => Some(Self::StartMeeting),
            104 => Some(Self::StopMeeting),
            105 => Some(Self::CopyLastTranscript),
            106 => Some(Self::ExportLastTranscript),
            107 => Some(Self::OpenTranscriptsFolder),
            108 => Some(Self::OpenSnippets),
            109 => Some(Self::OpenPersonalDictionary),
            110 => Some(Self::ToggleControlSocket),
            111 => Some(Self::OpenSystemSettings(SystemSettingsPane::Microphone)),
            112 => Some(Self::OpenSystemSettings(SystemSettingsPane::Accessibility)),
            113 => Some(Self::OpenSystemSettings(SystemSettingsPane::AudioCapture)),
            114 => Some(Self::OpenSystemSettings(SystemSettingsPane::Keyboard)),
            115 => Some(Self::OpenSettings),
            117 => Some(Self::FlagLastDictation),
            199 => Some(Self::Quit),
            _ => None,
        }
    }
}

/// Pure representation of a single row in the OwO Speak `NSMenu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuBarItem {
    /// Visual divider line.
    Separator,
    /// Non-interactive section header.
    SectionHeader(String),
    /// Non-interactive status or informational row.
    Info(String),
    /// Clickable menu row bound to a [`MenuBarAction`].
    Action {
        /// Display title shown in the menu.
        title: String,
        /// Action emitted when clicked.
        action: MenuBarAction,
        /// Whether the item is interactive (`true`) or disabled (`false`).
        enabled: bool,
        /// Optional checkmark state (`Some(true)` = ON, `Some(false)` = OFF).
        checked: Option<bool>,
        /// Optional macOS menu key equivalent (e.g., `"q"` for Quit).
        key_equivalent: &'static str,
    },
}

/// Computes the compact title displayed next to the monochrome template icon in the macOS menu bar.
///
/// Empty when idle so only the crisp template icon appears; displays a live recording indicator
/// (`● MM:SS` / `● HH:MM:SS`) whenever Meeting Mode is active.
pub fn status_bar_title(state: &MenuBarState) -> String {
    if state.meeting.active {
        format!(" ● {}", state.meeting.formatted_elapsed())
    } else {
        String::new()
    }
}

/// Builds the complete, deterministic OwO Speak menu bar item hierarchy from [`MenuBarState`].
pub fn build_menu_model(state: &MenuBarState) -> Vec<MenuBarItem> {
    let mut items = Vec::with_capacity(24);

    // 1. Dictation Status Header + Start/Stop Dictation + Fn conflict warning.
    items.push(MenuBarItem::SectionHeader("OwO Speak".to_owned()));
    items.push(MenuBarItem::Info(format!(
        "Status: {}  ({})",
        state.dictation.label(),
        state.hotkey.label()
    )));
    if let Some(notice) = &state.notice {
        items.push(MenuBarItem::Info(format!("Notice: {notice}")));
    }
    if state.dictation.is_active() {
        items.push(MenuBarItem::Action {
            title: "Stop Dictation".to_owned(),
            action: MenuBarAction::StopDictation,
            enabled: true,
            checked: None,
            key_equivalent: "",
        });
    } else {
        items.push(MenuBarItem::Action {
            title: "Start Dictation".to_owned(),
            action: MenuBarAction::StartDictation,
            enabled: true,
            checked: None,
            key_equivalent: "",
        });
    }

    if state.should_show_fn_conflict_warning() {
        let conflict_detail = match state.fn_conflict {
            FnConflictStatus::ChangeInputSource => "Change Input Source",
            FnConflictStatus::ShowEmojiAndSymbols => "Show Emoji & Symbols",
            FnConflictStatus::StartDictation => "Start Apple Dictation",
            FnConflictStatus::Unknown(_) => "Non-zero AppleFnUsageType",
            FnConflictStatus::None => "",
        };
        items.push(MenuBarItem::Action {
            title: format!(
                "Warning: Globe/Fn key set to {conflict_detail} — Open Keyboard Settings"
            ),
            action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::Keyboard),
            enabled: true,
            checked: None,
            key_equivalent: "",
        });
    }

    items.push(MenuBarItem::Separator);

    // 2. Meeting Mode Toggle + Live Elapsed Timer + Silent-Zero AudioCapture Alert.
    items.push(MenuBarItem::SectionHeader(
        "Meeting Mode (Me + Others)".to_owned(),
    ));
    if state.meeting.active {
        items.push(MenuBarItem::Action {
            title: format!("Stop Meeting  ({})", state.meeting.formatted_elapsed()),
            action: MenuBarAction::StopMeeting,
            enabled: true,
            checked: Some(true),
            key_equivalent: "",
        });
    } else {
        items.push(MenuBarItem::Action {
            title: "Start Meeting".to_owned(),
            action: MenuBarAction::StartMeeting,
            enabled: true,
            checked: Some(false),
            key_equivalent: "",
        });
    }

    if state.permissions.audio_capture.is_silent_zero() {
        items.push(MenuBarItem::Action {
            title: "Alert: Silent system audio detected — Check System Audio Recording".to_owned(),
            action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture),
            enabled: true,
            checked: None,
            key_equivalent: "",
        });
    }

    items.push(MenuBarItem::Separator);

    // 3. Quick Actions + Opt-in OwO Mux Control Socket Toggle (default OFF).
    items.push(MenuBarItem::SectionHeader("Quick Actions".to_owned()));
    items.push(MenuBarItem::Action {
        title: "Copy Last Transcript".to_owned(),
        action: MenuBarAction::CopyLastTranscript,
        enabled: state.has_last_transcript,
        checked: None,
        key_equivalent: "",
    });
    items.push(MenuBarItem::Action {
        title: "Export Last Transcript…".to_owned(),
        action: MenuBarAction::ExportLastTranscript,
        enabled: state.has_last_transcript,
        checked: None,
        key_equivalent: "",
    });
    if state.feedback_enabled {
        items.push(MenuBarItem::Action {
            title: "Flag Last Dictation (⇧⌘B)".to_owned(),
            action: MenuBarAction::FlagLastDictation,
            enabled: state.has_last_transcript,
            checked: None,
            key_equivalent: "",
        });
    }
    items.push(MenuBarItem::Action {
        title: "Open Transcripts Folder".to_owned(),
        action: MenuBarAction::OpenTranscriptsFolder,
        enabled: true,
        checked: None,
        key_equivalent: "",
    });
    items.push(MenuBarItem::Action {
        title: "Open Snippets".to_owned(),
        action: MenuBarAction::OpenSnippets,
        enabled: true,
        checked: None,
        key_equivalent: "",
    });
    items.push(MenuBarItem::Action {
        title: "Open Personal Dictionary".to_owned(),
        action: MenuBarAction::OpenPersonalDictionary,
        enabled: true,
        checked: None,
        key_equivalent: "",
    });
    items.push(MenuBarItem::Action {
        title: "Allow OwO Mux Local Query Socket (control.sock)".to_owned(),
        action: MenuBarAction::ToggleControlSocket,
        enabled: true,
        checked: Some(state.control_socket_enabled),
        key_equivalent: "",
    });

    items.push(MenuBarItem::Separator);

    // 4. TCC Permissions Status Section with System Settings deep links.
    items.push(MenuBarItem::SectionHeader("Permissions (TCC)".to_owned()));
    items.push(MenuBarItem::Action {
        title: format!("Microphone: {}", state.permissions.microphone.label()),
        action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::Microphone),
        enabled: true,
        checked: None,
        key_equivalent: "",
    });
    let ax_label = match state.permissions.accessibility {
        AccessibilityStatus::Trusted => "Granted",
        AccessibilityStatus::NotTrusted => "Not Granted",
        AccessibilityStatus::TapUnavailable => "Dead Tap — Re-toggle in System Settings",
    };
    items.push(MenuBarItem::Action {
        title: format!("Accessibility: {ax_label}"),
        action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::Accessibility),
        enabled: true,
        checked: None,
        key_equivalent: "",
    });
    items.push(MenuBarItem::Action {
        title: format!(
            "System Audio Recording Only: {}",
            state.permissions.audio_capture.label()
        ),
        action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture),
        enabled: true,
        checked: None,
        key_equivalent: "",
    });

    items.push(MenuBarItem::Separator);

    // 5. Settings web app & Clean Quit.
    items.push(MenuBarItem::Action {
        title: "Open Settings…".to_owned(),
        action: MenuBarAction::OpenSettings,
        enabled: true,
        checked: None,
        key_equivalent: ",",
    });
    items.push(MenuBarItem::Action {
        title: "Quit OwO Speak".to_owned(),
        action: MenuBarAction::Quit,
        enabled: true,
        checked: None,
        key_equivalent: "q",
    });

    items
}

/// Opens a macOS System Settings privacy/keyboard pane via `NSWorkspace::openURL`.
pub fn open_system_settings_pane(pane: SystemSettingsPane) -> MacOsResult<()> {
    let url_ns = NSString::from_str(pane.url_str());
    let url = NSURL::URLWithString(&url_ns).ok_or_else(|| MacOsError::PlatformApi {
        api: "NSURL.URLWithString",
        reason: format!("failed to parse System Settings URL `{}`", pane.url_str()),
    })?;
    let opened = NSWorkspace::sharedWorkspace().openURL(&url);
    if opened {
        Ok(())
    } else {
        Err(MacOsError::PlatformApi {
            api: "NSWorkspace.openURL",
            reason: format!("macOS refused to open `{}`", pane.url_str()),
        })
    }
}

/// Callback invoked when the user clicks any actionable item in the native `NSStatusItem` menu.
pub type MenuBarActionCallback = Arc<dyn Fn(MenuBarAction) + Send + Sync + 'static>;

struct MenuTargetIvars {
    callback: RefCell<Option<MenuBarActionCallback>>,
}

define_class!(
    /// Objective-C target routing `NSMenuItem` clicks by tag into [`MenuBarActionCallback`].
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = MenuTargetIvars]
    struct OwOMenuTarget;

    impl OwOMenuTarget {
        #[unsafe(method(onMenuItemSelected:))]
        fn on_menu_item_selected(&self, sender: Option<&NSMenuItem>) {
            let Some(item) = sender else {
                return;
            };
            let Some(action) = MenuBarAction::from_tag(item.tag()) else {
                return;
            };
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(action);
            }
        }
    }
);

impl OwOMenuTarget {
    fn new(callback: MenuBarActionCallback, mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(MenuTargetIvars {
            callback: RefCell::new(Some(callback)),
        });
        // SAFETY: `NSObject`'s `init` initializes the freshly allocated target instance.
        unsafe { msg_send![super(this), init] }
    }
}

/// Native AppKit `NSStatusItem` + `NSMenu` controller owning the monochrome template icon and
/// clean shutdown removal from `NSStatusBar::systemStatusBar()`.
pub struct NativeMenuBarController {
    status_item: Retained<NSStatusItem>,
    target: Retained<OwOMenuTarget>,
    removed: bool,
}

impl NativeMenuBarController {
    /// Installs the OwO Speak status item into the system menu bar and renders `initial_state`.
    pub fn new(
        initial_state: &MenuBarState,
        on_action: MenuBarActionCallback,
        mtm: MainThreadMarker,
    ) -> Self {
        let bar = NSStatusBar::systemStatusBar();
        let status_item = bar.statusItemWithLength(NSVariableStatusItemLength);
        let target = OwOMenuTarget::new(on_action, mtm);

        let icon = render_status_template_icon();
        if let Some(button) = status_item.button(mtm) {
            button.setImage(Some(&icon));
        }

        let ctrl = Self {
            status_item,
            target,
            removed: false,
        };
        ctrl.update(initial_state, mtm);
        ctrl
    }

    /// Rebuilds the `NSMenu` and updates the live menu bar recording indicator from `state`.
    pub fn update(&self, state: &MenuBarState, mtm: MainThreadMarker) {
        if let Some(button) = self.status_item.button(mtm) {
            let title = status_bar_title(state);
            button.setTitle(&NSString::from_str(&title));
        }

        let menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("OwO Speak"));
        menu.setAutoenablesItems(false);

        for row in build_menu_model(state) {
            match row {
                MenuBarItem::Separator => {
                    menu.addItem(&NSMenuItem::separatorItem(mtm));
                }
                MenuBarItem::SectionHeader(title) => {
                    let header =
                        NSMenuItem::sectionHeaderWithTitle(&NSString::from_str(&title), mtm);
                    menu.addItem(&header);
                }
                MenuBarItem::Info(title) => {
                    // SAFETY: `None` action selector is valid for a non-interactive info item.
                    let item = unsafe {
                        NSMenuItem::initWithTitle_action_keyEquivalent(
                            NSMenuItem::alloc(mtm),
                            &NSString::from_str(&title),
                            None,
                            &NSString::from_str(""),
                        )
                    };
                    item.setEnabled(false);
                    menu.addItem(&item);
                }
                MenuBarItem::Action {
                    title,
                    action,
                    enabled,
                    checked,
                    key_equivalent,
                } => {
                    // SAFETY: `onMenuItemSelected:` is implemented on `OwOMenuTarget`, which is
                    // retained for the full lifetime of `NativeMenuBarController`.
                    let item = unsafe {
                        NSMenuItem::initWithTitle_action_keyEquivalent(
                            NSMenuItem::alloc(mtm),
                            &NSString::from_str(&title),
                            Some(sel!(onMenuItemSelected:)),
                            &NSString::from_str(key_equivalent),
                        )
                    };
                    // SAFETY: `self.target` outlives the menu item while attached to `status_item`.
                    unsafe {
                        item.setTarget(Some(&self.target));
                    }
                    item.setTag(action.tag());
                    item.setEnabled(enabled);
                    if let Some(is_checked) = checked {
                        item.setState(if is_checked {
                            NSControlStateValueOn
                        } else {
                            NSControlStateValueOff
                        });
                    }
                    menu.addItem(&item);
                }
            }
        }

        self.status_item.setMenu(Some(&menu));
    }

    /// Removes the status item cleanly from the macOS system menu bar during shutdown.
    pub fn shutdown(&mut self) {
        if !self.removed {
            self.removed = true;
            NSStatusBar::systemStatusBar().removeStatusItem(&self.status_item);
        }
    }
}

impl Drop for NativeMenuBarController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Renders a crisp monochrome `o w o` template vector icon (`18x18` pt) via `NSBezierPath`.
///
/// Marking `setTemplate(true)` ensures macOS automatically adapts ink contrast for Light Mode,
/// Dark Mode, and tinted/translucent menu bar wallpapers with zero proprietary bitmap assets.
fn render_status_template_icon() -> Retained<NSImage> {
    let size = NSSize::new(18.0, 18.0);
    let image = NSImage::initWithSize(NSImage::alloc(), size);

    #[allow(deprecated)]
    {
        image.lockFocus();
        NSColor::blackColor().setStroke();

        // Left `o` ring
        let left_o = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
            NSPoint::new(1.5, 6.2),
            NSSize::new(4.4, 4.4),
        ));
        left_o.setLineWidth(1.4);
        left_o.stroke();

        // Center `w` cadence
        let w = NSBezierPath::bezierPath();
        w.setLineWidth(1.4);
        w.moveToPoint(NSPoint::new(6.8, 9.6));
        w.lineToPoint(NSPoint::new(7.9, 6.6));
        w.lineToPoint(NSPoint::new(9.0, 8.6));
        w.lineToPoint(NSPoint::new(10.1, 6.6));
        w.lineToPoint(NSPoint::new(11.2, 9.6));
        w.stroke();

        // Right `o` ring
        let right_o = NSBezierPath::bezierPathWithOvalInRect(NSRect::new(
            NSPoint::new(12.1, 6.2),
            NSSize::new(4.4, 4.4),
        ));
        right_o.setLineWidth(1.4);
        right_o.stroke();

        image.unlockFocus();
    }

    image.setTemplate(true);
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_timer_formats_mm_ss_and_hh_mm_ss_with_tabular_zero_padding() {
        assert_eq!(format_elapsed_timer(0), "00:00");
        assert_eq!(format_elapsed_timer(5), "00:05");
        assert_eq!(format_elapsed_timer(65), "01:05");
        assert_eq!(format_elapsed_timer(3_599), "59:59");
        assert_eq!(format_elapsed_timer(3_600), "01:00:00");
        assert_eq!(format_elapsed_timer(3_661), "01:01:01");
        assert_eq!(format_elapsed_timer(36_000), "10:00:00");
    }

    #[test]
    fn menu_opens_settings_web_app_and_has_no_native_window_row() {
        let mut state = MenuBarState::default();
        let items = build_menu_model(&state);

        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action {
                title,
                action: MenuBarAction::OpenSettings,
                key_equivalent: ",",
                enabled: true,
                ..
            } if title == "Open Settings…"
        )));
        assert!(!items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action { title, .. } if title.contains("Window")
        )));
        assert!(
            !items
                .iter()
                .any(|it| matches!(it, MenuBarItem::Info(t) if t.starts_with("Notice:")))
        );

        state.notice = Some("Fn unavailable until Accessibility is granted".to_owned());
        let items = build_menu_model(&state);
        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Info(t) if t == "Notice: Fn unavailable until Accessibility is granted"
        )));
    }

    #[test]
    fn default_menu_model_has_control_socket_off_and_honest_tcc_rows() {
        let state = MenuBarState::default();
        assert!(!state.control_socket_enabled);
        assert_eq!(status_bar_title(&state), "");
        assert!(!state.should_show_fn_conflict_warning());

        let items = build_menu_model(&state);

        // Control socket toggle defaults OFF (checked = Some(false)).
        let sock_item = items.iter().find(|it| {
            matches!(
                it,
                MenuBarItem::Action {
                    action: MenuBarAction::ToggleControlSocket,
                    checked: Some(false),
                    ..
                }
            )
        });
        assert!(sock_item.is_some());

        // Copy Last Transcript is disabled when no transcript exists yet.
        let copy_item = items.iter().find(|it| {
            matches!(
                it,
                MenuBarItem::Action {
                    action: MenuBarAction::CopyLastTranscript,
                    enabled: false,
                    ..
                }
            )
        });
        assert!(copy_item.is_some());

        // AudioCapture honestly reports "Unverified until capture" before any tap observation.
        let audio_tcc = items.iter().find(|it| {
            matches!(
                it,
                MenuBarItem::Action {
                    title,
                    action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture),
                    ..
                } if title.contains("Unverified until capture")
            )
        });
        assert!(audio_tcc.is_some());

        // Quit OwO Speak is present with "q" key equivalent.
        let quit = items.iter().find(|it| {
            matches!(
                it,
                MenuBarItem::Action {
                    action: MenuBarAction::Quit,
                    key_equivalent: "q",
                    enabled: true,
                    ..
                }
            )
        });
        assert!(quit.is_some());
    }

    #[test]
    fn fn_conflict_banner_meeting_timer_and_silent_zero_alert_render_accurately() {
        let state = MenuBarState {
            dictation: DictationDisplayState::Listening,
            hotkey: HotkeySummary::from_trigger(TriggerKey::Fn, false),
            fn_conflict: FnConflictStatus::ShowEmojiAndSymbols,
            meeting: MeetingTimerState {
                active: true,
                elapsed_secs: 125,
            },
            has_last_transcript: true,
            control_socket_enabled: true,
            feedback_enabled: true,
            permissions: TccPermissionsState {
                microphone: MicrophoneTccStatus::Granted,
                accessibility: AccessibilityStatus::TapUnavailable,
                audio_capture: AudioCaptureTccStatus::SilentZeroDetected,
            },
            notice: None,
        };

        assert!(state.should_show_fn_conflict_warning());
        assert_eq!(status_bar_title(&state), " ● 02:05");

        let items = build_menu_model(&state);

        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action {
                title,
                action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::Keyboard),
                ..
            } if title.contains("Show Emoji & Symbols")
        )));
        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action {
                title,
                action: MenuBarAction::StopMeeting,
                checked: Some(true),
                ..
            } if title.contains("02:05")
        )));
        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action {
                title,
                action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture),
                ..
            } if title.contains("Silent system audio detected")
        )));
        assert!(items.iter().any(|it| matches!(
            it,
            MenuBarItem::Action {
                title,
                action: MenuBarAction::OpenSystemSettings(SystemSettingsPane::Accessibility),
                ..
            } if title.contains("Dead Tap")
        )));

        // Switching to Right-Option suppresses the Fn conflict warning.
        let mut right_opt = state;
        right_opt.hotkey = HotkeySummary::from_trigger(TriggerKey::RightOption, false);
        assert!(!right_opt.should_show_fn_conflict_warning());
    }

    #[test]
    fn all_menu_bar_actions_round_trip_unique_tags_and_settings_urls() {
        let all_actions = [
            MenuBarAction::StartDictation,
            MenuBarAction::StopDictation,
            MenuBarAction::StartMeeting,
            MenuBarAction::StopMeeting,
            MenuBarAction::CopyLastTranscript,
            MenuBarAction::ExportLastTranscript,
            MenuBarAction::OpenTranscriptsFolder,
            MenuBarAction::OpenSnippets,
            MenuBarAction::OpenPersonalDictionary,
            MenuBarAction::ToggleControlSocket,
            MenuBarAction::OpenSystemSettings(SystemSettingsPane::Microphone),
            MenuBarAction::OpenSystemSettings(SystemSettingsPane::Accessibility),
            MenuBarAction::OpenSystemSettings(SystemSettingsPane::AudioCapture),
            MenuBarAction::OpenSystemSettings(SystemSettingsPane::Keyboard),
            MenuBarAction::OpenSettings,
            MenuBarAction::FlagLastDictation,
            MenuBarAction::Quit,
        ];

        let mut seen = std::collections::HashSet::new();
        for action in all_actions {
            let tag = action.tag();
            assert!(tag > 0);
            assert!(seen.insert(tag), "duplicate menu tag {tag}");
            assert_eq!(MenuBarAction::from_tag(tag), Some(action));
        }
        assert_eq!(MenuBarAction::from_tag(0), None);
        assert_eq!(MenuBarAction::from_tag(-1), None);

        for pane in [
            SystemSettingsPane::Microphone,
            SystemSettingsPane::Accessibility,
            SystemSettingsPane::AudioCapture,
            SystemSettingsPane::Keyboard,
        ] {
            assert!(pane.url_str().starts_with("x-apple.systempreferences:"));
        }

        let paths = MenuBarPaths::from_home(Path::new("/var/empty/demo-home"));
        assert!(
            paths
                .transcripts_dir
                .ends_with("Library/Application Support/owo-speak/transcripts")
        );
        assert!(
            paths
                .snippets_path
                .ends_with(".config/owo/speak/snippets.toml")
        );
        assert!(
            paths
                .dictionary_path
                .ends_with(".config/owo/speak/dictionary.toml")
        );
        assert!(
            paths
                .control_socket_path
                .ends_with("Library/Application Support/owo-speak/control.sock")
        );
    }
}
