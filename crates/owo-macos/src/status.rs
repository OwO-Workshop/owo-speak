//! Headless daemon status, TCC permission models, and System Settings deep-link helpers.

use objc2_app_kit::NSWorkspace;
use objc2_foundation::{NSString, NSURL};
use serde::{Deserialize, Serialize};

use crate::error::{AccessibilityStatus, FnConflictStatus, MacOsError, MacOsResult};
use crate::hotkey::TriggerKey;

/// Current dictation state tracked by the headless OwO Speak daemon.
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
    /// Returns the human-readable status label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Listening => "Listening",
            Self::Transcribing => "Transcribing",
            Self::CommandMode => "Command Mode",
        }
    }

    /// Returns `true` when dictation is actively running.
    pub const fn is_active(self) -> bool {
        matches!(
            self,
            Self::Listening | Self::Transcribing | Self::CommandMode
        )
    }
}

/// Active hotkey presentation tracked by the headless daemon.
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

    /// Returns the compact display string.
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
    /// Returns the concise status text.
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
    /// Returns the concise, honest status label.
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

/// Aggregated macOS TCC permission snapshot tracked by the daemon.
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

/// macOS System Settings privacy/keyboard panes reachable via deep links.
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

/// Complete pure runtime state snapshot for the headless OwO Speak daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonStatus {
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
    /// Local `control.sock` Service RPC & query socket toggle (`true` / ON by default).
    pub control_socket_enabled: bool,
    /// Opt-in dogfood feedback vault enabled (`false` / OFF by default).
    #[serde(default)]
    pub feedback_enabled: bool,
    /// Live TCC permissions snapshot.
    pub permissions: TccPermissionsState,
    /// Runtime onboarding notice (e.g. `Fn` unavailable until Accessibility is granted).
    #[serde(default)]
    pub notice: Option<String>,
}

impl Default for DaemonStatus {
    fn default() -> Self {
        Self {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::HoldFn,
            fn_conflict: FnConflictStatus::None,
            meeting: MeetingTimerState::default(),
            has_last_transcript: false,
            control_socket_enabled: true,
            feedback_enabled: false,
            permissions: TccPermissionsState::default(),
            notice: None,
        }
    }
}

impl DaemonStatus {
    /// Returns `true` when the `AppleFnUsageType` conflict warning applies to the active trigger.
    pub fn should_show_fn_conflict_warning(&self) -> bool {
        self.hotkey.uses_fn_key() && self.fn_conflict.has_conflict()
    }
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
    fn system_settings_panes_expose_expected_deep_link_urls() {
        for pane in [
            SystemSettingsPane::Microphone,
            SystemSettingsPane::Accessibility,
            SystemSettingsPane::AudioCapture,
            SystemSettingsPane::Keyboard,
        ] {
            assert!(pane.url_str().starts_with("x-apple.systempreferences:"));
        }
    }

    #[test]
    fn fn_conflict_warning_only_applies_to_fn_trigger() {
        let mut status = DaemonStatus {
            hotkey: HotkeySummary::from_trigger(TriggerKey::Fn, false),
            fn_conflict: FnConflictStatus::ShowEmojiAndSymbols,
            ..DaemonStatus::default()
        };
        assert!(status.should_show_fn_conflict_warning());

        status.hotkey = HotkeySummary::from_trigger(TriggerKey::RightOption, false);
        assert!(!status.should_show_fn_conflict_warning());
    }
}
