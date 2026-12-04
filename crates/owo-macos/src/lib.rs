//! Apple Silicon-native macOS system integration for OwO Speak (`crates/owo-macos`):
//!
//! - Pure, clock-injected [`hotkey::HotkeyStateMachine`] (`Fn` hold/double-tap, Right-Option
//!   fallback, `Fn+Cmd` Command Mode, `Escape` cancel, tap-disable recovery)
//! - Dedicated-thread `CGEventTap` (`kCGEventTapOptionDefault`, Accessibility-only) with
//!   wait-free `rtrb` event transport and `AppleFnUsageType` conflict detection
//! - Screenshot-free `AXUIElement` context extractor (`NSWorkspace` + `AXUIElement`, zero
//!   Screen Recording TCC) with 250 ms timeout, per-PID backoff, Electron wake, mandatory
//!   fail-closed security abort gate, and active repo / `libproc` shell CWD symbol extraction
//! - Universal text injection pipeline with TOCTOU focus guard, terminal newline/ANSI
//!   sanitizer, conservative verified Direct-AX fast path, rich multi-UTI `NSPasteboard`
//!   transient paste with `changeCount`-guarded restore, layout-aware `UCKeyTranslate`
//!   4-event `Cmd+V`, and surrogate-pair-safe UTF-16 fallback chunking

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Screenshot-free `AXUIElement` context extractor and background worker.
pub mod context;
/// Typed domain errors and Accessibility/conflict status enums.
pub mod error;
/// Dedicated-thread `CGEventTap`, dead-tap detection, and `AppleFnUsageType` reader.
pub mod event_tap;
/// Pure, deterministic, clock-injected `HotkeyStateMachine`.
pub mod hotkey;
/// Universal text injection pipeline (Direct-AX, transient `NSPasteboard` + `Cmd+V`, UTF-16 fallback).
pub mod injection;
/// Audited native Apple Silicon macOS FFI adapters (`objc2-*`, Carbon HIToolbox, `libproc`).
pub mod macos_sys;
/// Safe local repository discovery and de-compounded declaration symbol extraction.
pub mod repo;
/// Critical-path (`PROG-099`) pure security policy, TOCTOU focus verification, and sanitizers.
pub mod security;

pub use context::{
    AX_MESSAGING_TIMEOUT_SECS, AxQueryError, ContextExtractError, ContextExtractor,
    ContextExtractorConfig, ContextWorker, ExtractedContext, FrontmostApp, RawAxSnapshot,
    SystemContextBackend,
};
pub use error::{
    AccessibilityStatus, ContextAbort, FnConflictStatus, FocusMismatch, MacOsError, MacOsResult,
};
pub use event_tap::{
    EVENT_TAP_RING_CAPACITY, EventTapHandle, EventTapStats, accessibility_status,
    check_fn_conflict, read_apple_fn_usage_type,
};
pub use hotkey::{
    CG_EVENT_TAP_DISABLED_BY_TIMEOUT, CG_EVENT_TAP_DISABLED_BY_USER_INPUT,
    DEFAULT_DOUBLE_TAP_WINDOW_NS, DEFAULT_HOLD_THRESHOLD_NS, HotkeyAction, HotkeyConfig,
    HotkeyState, HotkeyStateMachine, KVK_ESCAPE, KVK_FUNCTION, KVK_RIGHT_OPTION, ModifierFlags,
    RawTapEvent, TapDisableReason, TriggerKey,
};
pub use injection::{
    DEFAULT_MODIFIER_SETTLE_MS, DEFAULT_RESTORE_DELAY_MS, DEFAULT_UNICODE_PACE_MS, DirectAxBackend,
    DirectAxOutcome, FocusProbeBackend, InjectionConfig, InjectionMode, InjectionResult,
    KeyEventBackend, LiveFocusState, NSPB_TYPE_AUTO_GENERATED, NSPB_TYPE_CONCEALED,
    NSPB_TYPE_STRING, NSPB_TYPE_TRANSIENT, PasteboardAccessBehavior, PasteboardBackend,
    PasteboardItemSnapshot, PasteboardSnapshot, RestoreSkipReason, Sleeper, TextInjector,
    ThreadSleeper, TransientMarkers,
};
pub use macos_sys::{
    RealContextBackend, RealDirectAxBackend, RealFocusProbeBackend, RealKeyEventBackend,
    RealPasteboardBackend, invalidate_cached_v_keycode, is_secure_event_input_enabled,
    query_frontmost_app, resolve_active_v_keycode, resolve_terminal_shell_cwd,
};
pub use repo::{
    RepoContext, RepoSymbol, collect_repo_context, decode_file_url, extract_declaration_symbols,
    find_git_repo_root, validate_clean_absolute_path,
};
pub use security::{
    AX_SECURE_TEXT_FIELD_SUBROLE, DEFAULT_SURROUNDING_AFTER_CHARS,
    DEFAULT_SURROUNDING_BEFORE_CHARS, FocusSnapshot, HARD_MAX_UNICODE_CHUNK_UTF16_UNITS,
    KVK_ANSI_PERIOD, KVK_ANSI_V, KVK_COMMAND_LEFT, MAX_UNICODE_CHUNK_UTF16_UNITS,
    NSPB_TYPE_REMOTE_CLIPBOARD, SecuritySignals, SyntheticKeyEvent, TextWindowRange,
    build_cmd_v_event_sequence, chunk_utf16_surrogate_safe, clamp_surrounding_range,
    evaluate_security_gate, is_direct_ax_allowlisted_bundle, is_electron_or_chromium_bundle,
    is_password_manager_bundle, is_remote_handoff_pasteboard_item, is_terminal_bundle,
    parse_apple_fn_usage_type, resolve_char_keycode_with, sanitize_for_target,
    sanitize_for_terminal, slice_utf16_window, verify_focus_unchanged,
};
