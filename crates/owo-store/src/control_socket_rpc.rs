//! Typed Service RPC request/response models and lifecycle parameter validators for `control.sock`.

use serde::{Deserialize, Serialize};

fn is_false(value: &bool) -> bool {
    !*value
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
        #[serde(default, skip_serializing_if = "is_false")]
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
    /// Dismiss/order-out floating HUD panels without terminating `OwO Speak.app`.
    #[serde(rename = "lifecycle.close_windows")]
    LifecycleCloseWindows {
        /// Optional target surface identifier (`"speak"`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        surface: Option<String>,
        /// When `true`, dismiss all Speak floating HUD panels.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        all: Option<bool>,
    },
    /// Flush active sessions and initiate clean `OwO Speak.app` teardown and exit.
    #[serde(rename = "lifecycle.quit")]
    LifecycleQuit {
        /// Optional human-readable shutdown reason.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        /// Optional shutdown deadline in milliseconds (`500..=60000`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deadline_ms: Option<u64>,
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

/// Response payload for `lifecycle.close_windows`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleCloseWindowsRpcResponse {
    /// Number of visible floating HUD panels ordered out.
    pub closed_count: u64,
    /// `true` when panels were hidden (`orderOut`) rather than destroyed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden: Option<bool>,
}

/// Response payload for `lifecycle.quit` (ACK-before-exit contract).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleQuitRpcResponse {
    /// Always `true` when the quit request was accepted.
    pub accepted: bool,
    /// Always `true` when teardown and process exit have been initiated.
    pub exiting: bool,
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
    /// Response for `lifecycle.close_windows`.
    LifecycleCloseWindows(LifecycleCloseWindowsRpcResponse),
    /// Response for `lifecycle.quit`.
    LifecycleQuit(LifecycleQuitRpcResponse),
}

/// Validates `lifecycle.close_windows` params against `lifecycle.schema.json`.
pub(crate) fn validate_lifecycle_close_windows(
    surface: Option<&str>,
    all: Option<bool>,
) -> Result<(), String> {
    match (surface, all) {
        (Some(s), None | Some(false)) => {
            let bytes = s.as_bytes();
            let valid = !bytes.is_empty()
                && bytes.len() <= 32
                && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
                && bytes[1..].iter().all(|&b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-'
                });
            if !valid {
                return Err(format!("lifecycle.close_windows: invalid surface id '{s}'"));
            }
            Ok(())
        }
        (None, Some(true)) => Ok(()),
        (Some(_), Some(true)) => {
            Err("lifecycle.close_windows: cannot specify both 'surface' and 'all: true'".to_owned())
        }
        (None, None | Some(false)) => {
            Err("lifecycle.close_windows: must specify either 'surface' or 'all: true'".to_owned())
        }
    }
}

/// Validates `lifecycle.quit` params against `lifecycle.schema.json`.
pub(crate) fn validate_lifecycle_quit(
    reason: Option<&str>,
    deadline_ms: Option<u64>,
) -> Result<(), String> {
    if let Some(r) = reason {
        let len = r.chars().count();
        if len == 0 || len > 128 {
            return Err(format!(
                "lifecycle.quit reason length {len} outside 1..=128"
            ));
        }
    }
    if let Some(d) = deadline_ms
        && !(500..=60_000).contains(&d)
    {
        return Err(format!(
            "lifecycle.quit deadline_ms {d} outside 500..=60000"
        ));
    }
    Ok(())
}
