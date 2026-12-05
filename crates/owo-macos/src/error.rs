//! Typed domain errors and status enums for native macOS integration (`PROG-069`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Convenience result alias for `owo-macos` operations.
pub type MacOsResult<T> = Result<T, MacOsError>;

/// Accessibility TCC and `CGEventTap` health state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessibilityStatus {
    /// Process is trusted by Accessibility TCC and can install an active `CGEventTap`.
    Trusted,
    /// Process does not hold `kTCCServiceAccessibility` trust.
    NotTrusted,
    /// `AXIsProcessTrusted()` returned `true`, yet `CGEventTapCreate` returned `NULL`
    /// (commonly caused by stale TCC trust after an ad-hoc code-signature change on macOS 15/26).
    TapUnavailable,
}

/// Hard fail-closed abort reason from the pre-read / pre-injection security gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextAbort {
    /// macOS `IsSecureEventInputEnabled()` returned `true` (password prompt, Terminal Secure
    /// Keyboard Entry, or password-manager secure input).
    SecureEventInput,
    /// Focused Accessibility element reported `kAXSubroleAttribute == "AXSecureTextField"`.
    SecureTextField,
    /// Frontmost bundle identifier matched the password-manager denylist.
    PasswordManager,
}

/// Conflict status reported from `com.apple.HIToolbox` → `AppleFnUsageType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FnConflictStatus {
    /// `AppleFnUsageType` is explicitly `0` (Do Nothing) — safe for `Fn` hold/double-tap.
    None,
    /// `AppleFnUsageType == 1` (Change Input Source).
    ChangeInputSource,
    /// `AppleFnUsageType == 2` or unset (Show Emoji & Symbols, the macOS default).
    ShowEmojiAndSymbols,
    /// `AppleFnUsageType == 3` (Start Apple Dictation).
    StartDictation,
    /// Unrecognized macOS preference integer value.
    Unknown(i64),
}

impl FnConflictStatus {
    /// Returns `true` when macOS will intercept `Fn`/Globe taps below `CGEventTap`.
    pub fn has_conflict(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Menu bar / settings page warning naming the Globe key action, or `None` without a conflict.
    pub fn warning(self) -> Option<String> {
        let action = match self {
            Self::None => return None,
            Self::ChangeInputSource => "Change Input Source",
            Self::ShowEmojiAndSymbols => "Show Emoji & Symbols",
            Self::StartDictation => "Start Apple Dictation",
            Self::Unknown(_) => "Non-zero AppleFnUsageType",
        };
        Some(format!(
            "Warning: Globe/Fn key set to {action} — Open Keyboard Settings"
        ))
    }
}

/// Focus target change detected between dictation start and text injection (TOCTOU guard).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusMismatch {
    /// Bundle identifier captured when dictation began.
    pub expected_bundle_id: String,
    /// Frontmost bundle identifier observed right before injection.
    pub actual_bundle_id: String,
    /// Process identifier captured when dictation began.
    pub expected_pid: i32,
    /// Frontmost process identifier observed right before injection.
    pub actual_pid: i32,
    /// Whether the focused `AXUIElement` identity hash diverged within the same app.
    pub element_changed: bool,
}

/// Typed error enum for all `owo-macos` operations.
#[derive(Debug, Error)]
pub enum MacOsError {
    /// Configuration failed validation before opening any OS resource (`PROG-075`).
    #[error("invalid configuration for `{field}`: {reason}")]
    InvalidConfig {
        /// Dotted configuration field name.
        field: &'static str,
        /// Human-readable validation failure reason.
        reason: String,
    },

    /// Accessibility permission or event tap creation failed.
    #[error("accessibility tap unavailable: {status:?}")]
    Accessibility {
        /// Detailed Accessibility / dead-tap status.
        status: AccessibilityStatus,
    },

    /// Dedicated `CGEventTap` or AX background thread could not be spawned or joined.
    #[error("failed to start or communicate with `{worker}` thread: {reason}")]
    Worker {
        /// Worker thread role name.
        worker: &'static str,
        /// Failure detail.
        reason: String,
    },

    /// `NSWorkspace` reported no frontmost application or missing bundle metadata.
    #[error("frontmost macOS application unavailable: {reason}")]
    FrontmostAppUnavailable {
        /// Reason the frontmost application could not be inspected.
        reason: String,
    },

    /// CoreGraphics / HIToolbox / AppKit system API returned a null handle or failure.
    #[error("macOS `{api}` call failed: {reason}")]
    PlatformApi {
        /// Apple framework API name.
        api: &'static str,
        /// Failure detail.
        reason: String,
    },

    /// Untrusted `file://` URL, symlink, or path failed canonical safety checks.
    #[error("unsafe path `{context}`: {reason}")]
    UnsafePath {
        /// Operation context.
        context: &'static str,
        /// Security rejection reason.
        reason: String,
    },

    /// Standard I/O error while reading bounded local repository metadata.
    #[error("I/O error during `{context}`: {source}")]
    Io {
        /// Operation context.
        context: &'static str,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// Core domain validation error propagated from `owo-core`.
    #[error(transparent)]
    Core(#[from] owo_core::OwoError),
}
