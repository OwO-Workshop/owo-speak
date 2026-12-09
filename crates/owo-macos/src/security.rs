//! Critical-path (`PROG-099`) pure security policy, TOCTOU focus verification,
//! terminal sanitization, bounded UTF-16 slicing/chunking, and keycode resolution.
//!
//! This module contains zero OS FFI, zero I/O, zero clocks, and zero logging so every
//! fail-closed invariant is pure, deterministic, and isolated.

use owo_core::{AppContext, MAX_CONTEXT_CHARS, SensitiveText, ToneProfile};
use owo_dictation::strip_ansi_and_control_output;
use serde::{Deserialize, Serialize};
use zeroize::Zeroize;

use crate::error::{
    AccessibilityStatus, ContextAbort, FnConflictStatus, FocusMismatch, MacOsError, MacOsResult,
};
use crate::hotkey::ModifierFlags;

/// Accessibility subrole value identifying macOS password / secure text inputs.
pub const AX_SECURE_TEXT_FIELD_SUBROLE: &str = "AXSecureTextField";
/// Apple Universal Clipboard / Handoff remote pasteboard item marker UTI.
pub const NSPB_TYPE_REMOTE_CLIPBOARD: &str = "com.apple.is-remote-clipboard";
/// Default number of characters fetched before the caret for surrounding context.
pub const DEFAULT_SURROUNDING_BEFORE_CHARS: usize = 500;
/// Default number of characters fetched after the selection for surrounding context.
pub const DEFAULT_SURROUNDING_AFTER_CHARS: usize = 200;
/// Default maximum UTF-16 code units sent in a single `CGEventKeyboardSetUnicodeString` event.
pub const MAX_UNICODE_CHUNK_UTF16_UNITS: usize = 10;
/// Hard Apple CoreGraphics truncation ceiling for `CGEventKeyboardSetUnicodeString`.
pub const HARD_MAX_UNICODE_CHUNK_UTF16_UNITS: usize = 20;
/// Physical ANSI virtual keycode for `'v'` on QWERTY/Colemak layouts (`kVK_ANSI_V`).
pub const KVK_ANSI_V: u16 = 0x09;
/// Physical ANSI virtual keycode for `'z'` on QWERTY layouts (`kVK_ANSI_Z`).
pub const KVK_ANSI_Z: u16 = 0x06;
/// Physical ANSI virtual keycode for `'.'` on QWERTY (`'v'` on Dvorak; `kVK_ANSI_Period`).
pub const KVK_ANSI_PERIOD: u16 = 0x2F;
/// Physical virtual keycode for Backspace / Delete (`kVK_Delete = 51`).
pub const KVK_DELETE: u16 = 0x33;
/// Physical virtual keycode for Return (`kVK_Return = 36`).
pub const KVK_RETURN: u16 = 0x24;
/// Physical virtual keycode for Left Command (`kVK_Command = 55`).
pub const KVK_COMMAND_LEFT: u16 = 0x37;
/// Physical virtual keycode for Left Shift (`kVK_Shift = 56`).
pub const KVK_SHIFT_LEFT: u16 = 0x38;
/// macOS device-dependent Left Shift flag (`NX_DEVICELSHIFTKEYMASK`, `IOKit/hidsystem/IOLLEvent.h`).
const NX_DEVICELSHIFTKEYMASK: u64 = 0x0000_0002;
/// macOS device-dependent Left Command flag (`NX_DEVICELCMDKEYMASK`, `IOKit/hidsystem/IOLLEvent.h`).
const NX_DEVICELCMDKEYMASK: u64 = 0x0000_0008;
/// Maximum virtual keycode scanned during layout-aware `UCKeyTranslate` lookup (0..128).
pub const MAX_VIRTUAL_KEYCODE_SCAN: u16 = 128;
/// Maximum terminal Backspace count emitted during `"scratch that"` undo (`<= 240` chars).
pub const MAX_TERMINAL_BACKSPACE_CHARS: usize = 240;

/// Known Electron and Chromium bundle identifiers that require `AXManualAccessibility` wake.
const ELECTRON_CHROMIUM_BUNDLE_IDS: &[&str] = &[
    "com.microsoft.VSCode",
    "com.microsoft.VSCodeInsiders",
    "com.todesktop.230313mzl4w4u92",
    "com.exafunction.windsurf",
    "dev.antigravity.ide",
    "com.anthropic.claudefordesktop",
    "com.openai.chat",
    "com.tinyspeck.slackmacgap",
    "com.google.Chrome",
    "com.google.Chrome.canary",
    "company.thebrowser.Browser",
    "com.brave.Browser",
    "org.chromium.Chromium",
    "com.microsoft.edgemac",
    "notion.id",
    "com.hnc.Discord",
    "md.obsidian",
    "com.linear",
    "com.superhuman.electron",
];

/// Conservative allowlist of native AppKit applications where verified Direct-AX
/// `kAXSelectedTextAttribute` writes are attempted before clipboard fallback.
const DIRECT_AX_NATIVE_ALLOWLIST: &[&str] = &[
    "com.apple.Notes",
    "com.apple.TextEdit",
    "com.apple.mail",
    "com.apple.MobileSMS",
    "com.apple.reminders",
    "com.apple.Stickies",
];

/// Inputs evaluated by the mandatory fail-closed security abort gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecuritySignals {
    /// Result of macOS `IsSecureEventInputEnabled()`.
    pub secure_event_input_enabled: bool,
    /// Focused element's `kAXSubroleAttribute` when available.
    pub focused_subrole: Option<String>,
    /// Frontmost application's bundle identifier.
    pub bundle_id: String,
}

/// Target identity captured at dictation start and re-verified before injection (TOCTOU guard).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FocusSnapshot {
    /// Frontmost application bundle identifier.
    pub bundle_id: String,
    /// Frontmost application process identifier.
    pub pid: i32,
    /// Optional `CFHash` of the focused `AXUIElement`.
    pub focused_element_hash: Option<u64>,
    /// Optional `CFHash` of the focused `kAXFocusedWindowAttribute` `AXUIElement`.
    pub focused_window_hash: Option<u64>,
}

/// One synthetic keyboard event in the 4-event `Cmd+V` paste sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyntheticKeyEvent {
    /// macOS virtual keycode.
    pub keycode: u16,
    /// `true` for key-down, `false` for key-up.
    pub key_down: bool,
    /// Explicit modifier flags applied to this event.
    pub flags: ModifierFlags,
}

/// Clamped character range `(location, length)` for bounded surrounding-text queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextWindowRange {
    /// Start offset in UTF-16 code units / AX character indices.
    pub location: usize,
    /// Length in UTF-16 code units / AX character indices (strictly `<= MAX_CONTEXT_CHARS`).
    pub length: usize,
}

/// Evaluates the mandatory 3-check fail-closed security abort gate before any context read
/// or text injection (`IsSecureEventInputEnabled`, `AXSecureTextField`, password managers).
pub fn evaluate_security_gate(
    signals: &SecuritySignals,
    extra_denied_bundles: &[String],
) -> Result<(), ContextAbort> {
    if signals.secure_event_input_enabled {
        return Err(ContextAbort::SecureEventInput);
    }
    if signals
        .focused_subrole
        .as_deref()
        .is_some_and(|subrole| subrole == AX_SECURE_TEXT_FIELD_SUBROLE)
    {
        return Err(ContextAbort::SecureTextField);
    }
    if is_password_manager_bundle(&signals.bundle_id, extra_denied_bundles) {
        return Err(ContextAbort::PasswordManager);
    }
    Ok(())
}

/// Returns `true` when `bundle_id` matches `owo-core`'s canonical password-manager denylist
/// (`RULE-027`) or any user-configured denied bundle identifier.
pub fn is_password_manager_bundle(bundle_id: &str, extra_denied_bundles: &[String]) -> bool {
    let trimmed = bundle_id.trim();
    if trimmed.is_empty() {
        return false;
    }
    let probe = AppContext {
        bundle_id: trimmed.to_owned(),
        app_name: String::new(),
        tone: ToneProfile::default(),
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };
    probe.is_password_manager()
        || extra_denied_bundles
            .iter()
            .any(|denied| denied.trim().eq_ignore_ascii_case(trimmed))
}

/// Returns `true` when `bundle_id` matches `owo-core`'s canonical terminal emulator list (`RULE-027`).
pub fn is_terminal_bundle(bundle_id: &str) -> bool {
    let trimmed = bundle_id.trim();
    if trimmed.is_empty() {
        return false;
    }
    let probe = AppContext {
        bundle_id: trimmed.to_owned(),
        app_name: String::new(),
        tone: ToneProfile::default(),
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };
    probe.is_terminal_app()
}

/// Returns `true` when `bundle_id` is a known Electron or Chromium app needing AX tree wake.
pub fn is_electron_or_chromium_bundle(bundle_id: &str) -> bool {
    let trimmed = bundle_id.trim();
    ELECTRON_CHROMIUM_BUNDLE_IDS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(trimmed))
}

/// Returns `true` when `bundle_id` is in the conservative native AppKit Direct-AX allowlist.
pub fn is_direct_ax_allowlisted_bundle(bundle_id: &str) -> bool {
    let trimmed = bundle_id.trim();
    DIRECT_AX_NATIVE_ALLOWLIST
        .iter()
        .any(|known| known.eq_ignore_ascii_case(trimmed))
}

/// Verifies that the active application, PID, window, and focused element did not change
/// between dictation start and text injection (TOCTOU focus-switch guard).
pub fn verify_focus_unchanged(
    expected: &FocusSnapshot,
    actual: &FocusSnapshot,
) -> Result<(), FocusMismatch> {
    let bundle_changed = !expected.bundle_id.eq_ignore_ascii_case(&actual.bundle_id);
    let pid_changed = expected.pid != actual.pid;
    let element_changed = expected.focused_element_hash != actual.focused_element_hash;
    let window_changed = expected.focused_window_hash != actual.focused_window_hash;

    if bundle_changed || pid_changed || element_changed || window_changed {
        return Err(FocusMismatch {
            expected_bundle_id: expected.bundle_id.clone(),
            actual_bundle_id: actual.bundle_id.clone(),
            expected_pid: expected.pid,
            actual_pid: actual.pid,
            element_changed: element_changed || window_changed,
        });
    }
    Ok(())
}

/// Verifies that the same application bundle and positive PID remain frontmost, tolerating
/// dynamic `AXFocusedUIElement` / `AXFocusedWindow` hash churn during same-app injection retries.
pub fn verify_focus_same_app(
    expected: &FocusSnapshot,
    actual: &FocusSnapshot,
) -> Result<(), FocusMismatch> {
    let bundle_changed = expected.bundle_id.trim().is_empty()
        || !expected.bundle_id.eq_ignore_ascii_case(&actual.bundle_id);
    let pid_changed = expected.pid <= 0 || expected.pid != actual.pid;

    if bundle_changed || pid_changed {
        return Err(FocusMismatch {
            expected_bundle_id: expected.bundle_id.clone(),
            actual_bundle_id: actual.bundle_id.clone(),
            expected_pid: expected.pid,
            actual_pid: actual.pid,
            element_changed: false,
        });
    }
    Ok(())
}

/// Fail-closed gate verifying both Accessibility trust (`AXIsProcessTrusted`) and CoreGraphics
/// event-posting access (`CGPreflightPostEventAccess`) before posting synthetic keyboard events.
pub fn verify_post_event_access(
    ax_status: AccessibilityStatus,
    post_event_granted: bool,
) -> MacOsResult<()> {
    if ax_status != AccessibilityStatus::Trusted {
        return Err(MacOsError::Accessibility { status: ax_status });
    }
    if !post_event_granted {
        return Err(MacOsError::Accessibility {
            status: AccessibilityStatus::TapUnavailable,
        });
    }
    Ok(())
}

/// Returns `true` when `keycode` is a modifier key that must be posted as `kCGEventFlagsChanged`
/// rather than `kCGEventKeyDown` / `kCGEventKeyUp`.
pub const fn is_modifier_keycode(keycode: u16) -> bool {
    matches!(keycode, KVK_COMMAND_LEFT | KVK_SHIFT_LEFT)
}

/// Computes the raw `CGEventFlags` bitmask for a [`SyntheticKeyEvent`], pairing device-independent
/// modifier flags with their left-side device-dependent HID masks (`NX_DEVICELCMDKEYMASK`,
/// `NX_DEVICELSHIFTKEYMASK`) while clearing to `0` on release.
pub const fn cg_event_flags_for_step(step: SyntheticKeyEvent) -> u64 {
    let mut raw = step.flags.bits();
    if step.flags.contains(ModifierFlags::COMMAND) {
        raw |= NX_DEVICELCMDKEYMASK;
    }
    if step.flags.contains(ModifierFlags::SHIFT) {
        raw |= NX_DEVICELSHIFTKEYMASK;
    }
    raw
}

/// Returns `true` when an `NSPasteboardItem`'s UTI list indicates a remote Universal Clipboard /
/// Handoff promise that could stall on Continuity network transfer if materialized.
pub fn is_remote_handoff_pasteboard_item(utis: &[&str]) -> bool {
    utis.iter()
        .any(|uti| uti.eq_ignore_ascii_case(NSPB_TYPE_REMOTE_CLIPBOARD))
}

/// Builds the clean 4-event synthetic `Cmd+V` sequence for layout-resolved `v_keycode`,
/// explicitly ending with `Cmd` up (`flags = 0`) so Command never sticks.
pub const fn build_cmd_v_event_sequence(v_keycode: u16) -> [SyntheticKeyEvent; 4] {
    [
        SyntheticKeyEvent {
            keycode: KVK_COMMAND_LEFT,
            key_down: true,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: v_keycode,
            key_down: true,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: v_keycode,
            key_down: false,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: KVK_COMMAND_LEFT,
            key_down: false,
            flags: ModifierFlags::empty(),
        },
    ]
}

/// Builds the clean 4-event synthetic `Cmd+Z` undo sequence for layout-resolved `z_keycode`,
/// explicitly ending with `Cmd` up (`flags = 0`) so Command never sticks.
pub const fn build_cmd_z_event_sequence(z_keycode: u16) -> [SyntheticKeyEvent; 4] {
    [
        SyntheticKeyEvent {
            keycode: KVK_COMMAND_LEFT,
            key_down: true,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: z_keycode,
            key_down: true,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: z_keycode,
            key_down: false,
            flags: ModifierFlags::COMMAND,
        },
        SyntheticKeyEvent {
            keycode: KVK_COMMAND_LEFT,
            key_down: false,
            flags: ModifierFlags::empty(),
        },
    ]
}

/// Builds the clean 4-event synthetic `Shift+Return` soft-newline sequence for opt-in
/// multiline TUI paste inside coding-agent terminals, explicitly ending with `Shift` up (`flags = 0`).
pub const fn build_shift_return_event_sequence() -> [SyntheticKeyEvent; 4] {
    [
        SyntheticKeyEvent {
            keycode: KVK_SHIFT_LEFT,
            key_down: true,
            flags: ModifierFlags::SHIFT,
        },
        SyntheticKeyEvent {
            keycode: KVK_RETURN,
            key_down: true,
            flags: ModifierFlags::SHIFT,
        },
        SyntheticKeyEvent {
            keycode: KVK_RETURN,
            key_down: false,
            flags: ModifierFlags::SHIFT,
        },
        SyntheticKeyEvent {
            keycode: KVK_SHIFT_LEFT,
            key_down: false,
            flags: ModifierFlags::empty(),
        },
    ]
}

/// Builds a bounded synthetic Backspace (`kVK_Delete`) key-down/key-up sequence capped at
/// [`MAX_TERMINAL_BACKSPACE_CHARS`] (`240`).
#[must_use]
pub fn build_backspace_event_sequence(count: usize) -> Vec<SyntheticKeyEvent> {
    let capped = count.min(MAX_TERMINAL_BACKSPACE_CHARS);
    let mut events = Vec::with_capacity(capped * 2);
    for _ in 0..capped {
        events.push(SyntheticKeyEvent {
            keycode: KVK_DELETE,
            key_down: true,
            flags: ModifierFlags::empty(),
        });
        events.push(SyntheticKeyEvent {
            keycode: KVK_DELETE,
            key_down: false,
            flags: ModifierFlags::empty(),
        });
    }
    events
}

/// Sanitizes multiline text for opt-in `Shift+Return` TUI paste inside coding-agent terminals:
/// strips ANSI/CSI/OSC and C0/C1 control characters while normalizing line breaks to `\n` so
/// the injector can split lines and emit `Shift+Return` between them without ever placing `\n`
/// or `\r` onto a terminal clipboard.
pub fn sanitize_for_terminal_multiline(text: &str) -> SensitiveText {
    let mut ansi_stripped = strip_ansi_and_control_output(text);
    let mut cleaned = String::with_capacity(ansi_stripped.len());
    let mut prev_was_cr = false;
    for ch in ansi_stripped.chars() {
        if ch == '\r' {
            cleaned.push('\n');
            prev_was_cr = true;
            continue;
        }
        if ch == '\n' {
            if !prev_was_cr {
                cleaned.push('\n');
            }
            prev_was_cr = false;
            continue;
        }
        prev_was_cr = false;
        if matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}') {
            cleaned.push('\n');
            continue;
        }
        if ch.is_control() && ch != '\t' {
            continue;
        }
        cleaned.push(ch);
    }
    ansi_stripped.zeroize();
    let trimmed = cleaned.trim().to_owned();
    cleaned.zeroize();
    SensitiveText::new(trimmed)
}

/// Unconditionally strips all `\n`, `\r`, C0/C1 control characters, invisible Unicode,
/// and ANSI/CSI/OSC escape sequences so text injected into a terminal can never auto-execute
/// a shell command.
pub fn sanitize_for_terminal(text: &str) -> SensitiveText {
    let mut ansi_stripped = strip_ansi_and_control_output(text);
    let mut cleaned = String::with_capacity(ansi_stripped.len());
    for ch in ansi_stripped.chars() {
        if matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}') {
            // Collapse line breaks into a single ASCII space so adjacent tokens do not fuse
            // while guaranteeing zero command execution.
            if !cleaned.ends_with(' ') && !cleaned.is_empty() {
                cleaned.push(' ');
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        cleaned.push(ch);
    }
    ansi_stripped.zeroize();
    let trimmed = cleaned.trim().to_owned();
    cleaned.zeroize();
    SensitiveText::new(trimmed)
}

/// Sanitizes output for the active target bundle: strips ANSI/CSI/OSC and control characters
/// for all targets, and additionally strips `\n` / `\r` for terminal emulators.
pub fn sanitize_for_target(text: &str, bundle_id: &str) -> SensitiveText {
    if is_terminal_bundle(bundle_id) {
        sanitize_for_terminal(text)
    } else {
        SensitiveText::new(strip_ansi_and_control_output(text))
    }
}

/// Computes a bounded surrounding-text query range clamped to `[0, total_chars]` and capped
/// strictly at `<= min(max_chars, MAX_CONTEXT_CHARS)`.
pub fn clamp_surrounding_range(
    selection_location: usize,
    selection_length: usize,
    total_chars: usize,
    chars_before: usize,
    chars_after: usize,
    max_chars: usize,
) -> TextWindowRange {
    let hard_cap = max_chars.min(MAX_CONTEXT_CHARS);
    if total_chars == 0 || hard_cap == 0 {
        return TextWindowRange {
            location: 0,
            length: 0,
        };
    }

    let clamped_loc = selection_location.min(total_chars);
    // saturating_add - clamping indices into [0, total_chars] is the intended behavior.
    let sel_end = clamped_loc
        .saturating_add(selection_length)
        .min(total_chars);
    // saturating_sub - clamping window start at 0 is the intended behavior.
    let start = clamped_loc.saturating_sub(chars_before);
    // saturating_add - clamping window end at total_chars is the intended behavior.
    let end = sel_end.saturating_add(chars_after).min(total_chars);
    let raw_len = end.saturating_sub(start);
    let length = raw_len.min(hard_cap);

    TextWindowRange {
        location: start,
        length,
    }
}

/// Safely slices a UTF-8 string using a UTF-16 offset/length window without ever splitting
/// a UTF-16 surrogate pair, capping output strictly to `<= min(max_chars, MAX_CONTEXT_CHARS)`.
pub fn slice_utf16_window(text: &str, range: TextWindowRange, max_chars: usize) -> SensitiveText {
    let hard_cap = max_chars.min(MAX_CONTEXT_CHARS);
    if range.length == 0 || hard_cap == 0 || text.is_empty() {
        return SensitiveText::new(String::new());
    }

    // saturating_add - clamping end offset against the UTF-16 length is intended.
    let end_u16 = range.location.saturating_add(range.length);
    let mut out = String::with_capacity(range.length.min(hard_cap));
    let mut u16_pos = 0usize;
    let mut emitted_chars = 0usize;

    for ch in text.chars() {
        let ch_u16_len = ch.len_utf16();
        let next_u16 = u16_pos.saturating_add(ch_u16_len);
        if next_u16 > range.location && u16_pos < end_u16 {
            if emitted_chars >= hard_cap {
                break;
            }
            out.push(ch);
            emitted_chars += 1;
        }
        u16_pos = next_u16;
        if u16_pos >= end_u16 {
            break;
        }
    }

    SensitiveText::new(out)
}

/// Splits `text` into UTF-16 chunks of at most `max_units_per_chunk` code units without ever
/// splitting a UTF-16 surrogate pair across chunk boundaries.
///
/// Rejects `max_units_per_chunk < 2` (cannot hold a surrogate pair) or `> 20` (exceeds
/// CoreGraphics `CGEventKeyboardSetUnicodeString` truncation ceiling).
pub fn chunk_utf16_surrogate_safe(
    text: &str,
    max_units_per_chunk: usize,
) -> MacOsResult<Vec<Vec<u16>>> {
    if !(2..=HARD_MAX_UNICODE_CHUNK_UTF16_UNITS).contains(&max_units_per_chunk) {
        return Err(MacOsError::InvalidConfig {
            field: "unicode_chunk_max_units",
            reason: format!(
                "value {max_units_per_chunk} must be in 2..={HARD_MAX_UNICODE_CHUNK_UTF16_UNITS}"
            ),
        });
    }

    let mut chunks: Vec<Vec<u16>> = Vec::new();
    let mut current: Vec<u16> = Vec::with_capacity(max_units_per_chunk);
    let mut scratch = [0u16; 2];

    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut scratch);
        if current.len() + encoded.len() > max_units_per_chunk && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current = Vec::with_capacity(max_units_per_chunk);
        }
        current.extend_from_slice(encoded);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    Ok(chunks)
}

/// Parses the `com.apple.HIToolbox` → `AppleFnUsageType` preference integer into a typed
/// [`FnConflictStatus`]. Unset is the macOS default, Show Emoji & Symbols, so only `0` is safe.
pub fn parse_apple_fn_usage_type(raw: Option<i64>) -> FnConflictStatus {
    match raw {
        Some(0) => FnConflictStatus::None,
        None => FnConflictStatus::ShowEmojiAndSymbols,
        Some(1) => FnConflictStatus::ChangeInputSource,
        Some(2) => FnConflictStatus::ShowEmojiAndSymbols,
        Some(3) => FnConflictStatus::StartDictation,
        Some(other) => FnConflictStatus::Unknown(other),
    }
}

/// Resolves the physical virtual keycode that produces `target` (ASCII case-insensitive) on
/// the active keyboard layout by scanning keycodes `0..128` via `translate`.
pub fn resolve_char_keycode_with<F>(target: char, mut translate: F) -> Option<u16>
where
    F: FnMut(u16) -> Option<char>,
{
    let target_lower = target.to_ascii_lowercase();
    for keycode in 0..MAX_VIRTUAL_KEYCODE_SCAN {
        if let Some(ch) = translate(keycode)
            && ch.to_ascii_lowercase() == target_lower
        {
            return Some(keycode);
        }
    }
    None
}
