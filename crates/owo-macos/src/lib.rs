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
//! - Zero-focus-stealing floating OwO Pill HUD (`NSPanel` subclass, macOS 26
//!   `NSGlassEffectView` / macOS 15 `NSVisualEffectView` capsule, exact `.owo-spec` tokens,
//!   120 Hz Metal procedural SDF `o w o` waveform with `0 Hz` idle `CAMetalDisplayLink` pause)
//! - Headless daemon status, TCC permission snapshots, and System Settings deep links

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Fail-closed, status-only disclosure state publisher for the OwO Speak virtual camera extension.
pub mod camera_disclosure;
/// Screenshot-free `AXUIElement` context extractor and background worker.
pub mod context;
/// Wispr-style local post-paste macOS Accessibility edit watcher state machine.
pub mod edit_watch;
/// Typed domain errors and Accessibility/conflict status enums.
pub mod error;
/// Dedicated-thread `CGEventTap`, dead-tap detection, and `AppleFnUsageType` reader.
pub mod event_tap;
/// Pure, deterministic, clock-injected `HotkeyStateMachine`.
pub mod hotkey;
/// Floating OwO Pill HUD state machine, `.owo-spec` palette, capsule geometry, and `NSPanel` shell.
pub mod hud;
/// Universal text injection pipeline (Direct-AX, transient `NSPasteboard` + `Cmd+V`, UTF-16 fallback).
pub mod injection;
/// Audited native Apple Silicon macOS FFI adapters (`objc2-*`, Carbon HIToolbox, `libproc`).
pub mod macos_sys;
/// 120 Hz `CAMetalDisplayLink` procedural Metal SDF `o w o` waveform renderer and shader verifier.
pub mod metal_waveform;
/// Safe local repository discovery and de-compounded declaration symbol extraction.
pub mod repo;
/// Critical-path (`PROG-099`) pure security policy, TOCTOU focus verification, and sanitizers.
pub mod security;
/// Headless daemon status, elapsed timer, TCC permission models, and System Settings deep links.
pub mod status;
/// Native macOS top menu bar `NSStatusItem` with Restart and Quit actions and `.app` relaunch helpers.
pub mod status_bar;
/// Standalone-first Unified OwO Theme Loader (`owo.toml` + `themes.json` + hot-reload).
pub mod theme;

pub use camera_disclosure::{
    CAMERA_STATE_DARWIN_NOTIFICATION, CAMERA_STATE_ENV_VAR, CAMERA_STATE_FILENAME,
    CAMERA_STATE_SCHEMA_VERSION, CameraDisclosurePayload, CameraDisclosurePublisher,
    CameraDisclosureState, DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS, DEFAULT_CAMERA_STATE_TTL_MS,
    DarwinNotifier, SystemDarwinNotifier, current_unix_ms, resolve_camera_state_path,
    resolve_disclosure_state,
};
pub use context::{
    AX_MESSAGING_TIMEOUT_SECS, AxQueryError, ContextExtractError, ContextExtractor,
    ContextExtractorConfig, ContextWorker, ExtractedContext, FrontmostApp, RawAxSnapshot,
    SystemContextBackend,
};
pub use edit_watch::{
    AxEditProbeBackend, AxEditProbeSnapshot, DEFAULT_ANCHOR_DELAY_MS, EditOutcome, EditWatchConfig,
    EditWatchSkipReason, MAX_ANCHOR_CONTEXT_CHARS, MAX_OBSERVED_EDIT_CHARS, PostPasteEditWatcher,
    is_chat_composer_bundle,
};
pub use error::{
    AccessibilityStatus, ContextAbort, FnConflictStatus, FocusMismatch, MacOsError, MacOsResult,
};
pub use event_tap::{
    CarbonHotKeyHandle, EVENT_TAP_RING_CAPACITY, EventTapHandle, EventTapStats,
    accessibility_status, check_fn_conflict, post_event_access_granted, read_apple_fn_usage_type,
    request_accessibility_trust_prompt, request_post_event_access_prompt,
};
pub use hotkey::{
    CG_EVENT_TAP_DISABLED_BY_TIMEOUT, CG_EVENT_TAP_DISABLED_BY_USER_INPUT,
    DEFAULT_DOUBLE_TAP_WINDOW_NS, DEFAULT_HOLD_THRESHOLD_NS, HotkeyAction, HotkeyConfig,
    HotkeyState, HotkeyStateMachine, KVK_ANSI_B, KVK_ANSI_O, KVK_ESCAPE, KVK_FUNCTION,
    KVK_RIGHT_OPTION, ModifierFlags, RawTapEvent, TapDisableReason, TriggerKey,
    is_command_o_modifiers,
};
pub use hud::{
    BackdropKind, DEFAULT_COMMIT_FLASH_NS, DEFAULT_ERROR_DISPLAY_NS, DEFAULT_PILL_BOTTOM_MARGIN_PT,
    DEFAULT_PILL_EDGE_INSET_PT, DEFAULT_PILL_HEIGHT_PT, DEFAULT_PILL_INNER_PADDING_PT,
    DEFAULT_PILL_RESIZE_DURATION_SECS, DEFAULT_PILL_SEGMENT_GAP_PT, DEFAULT_PILL_WIDTH_PT,
    DEFAULT_PREFERRED_FRAME_LATENCY, DEFAULT_RESTING_PILL_HEIGHT_PT, DEFAULT_RESTING_PILL_WIDTH_PT,
    DEFAULT_SPIN_UP_MIN_NS, DEFAULT_WAVEFORM_ATTACK_ALPHA, DEFAULT_WAVEFORM_RELEASE_ALPHA,
    DisplayLinkBackend, DisplayRefreshProfile, HudAction, HudConfig, HudDisplayLinkController,
    HudEvent, HudState, HudStateMachine, HudTheme, HudTransition, OwOColor, OwOPillPanel,
    OwOPillWindow, OwOTokens, PROMOTION_MAX_FPS, PROMOTION_MIN_FPS, PROMOTION_PREFERRED_FPS,
    PillActionCallback, PillLayout, Point, Rect, ScreenCandidate, ScreenGeometry,
    SharedMeterBuffer, Size, WaveformSmoother, WaveformSnapshot, active_screen_geometry,
    anchor_pill_frame, anchor_pill_frame_for_state, clamp_unit,
    configure_accessory_activation_policy, detect_preferred_backdrop, pill_size_for_state,
    pixel_align, select_active_screen,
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
    RealAxEditProbeBackend, RealContextBackend, RealDirectAxBackend, RealFocusProbeBackend,
    RealKeyEventBackend, RealPasteboardBackend, detect_terminal_coding_agent,
    invalidate_cached_v_keycode, is_secure_event_input_enabled, match_coding_agent_process_name,
    microphone_authorization_status, query_frontmost_app, request_microphone_access_prompt,
    resolve_active_v_keycode, resolve_active_z_keycode, resolve_terminal_shell_cwd,
};
pub use metal_waveform::{
    MetalWaveformRenderer, OWO_PILL_FRAGMENT_FN, OWO_PILL_MSL_SOURCE, OWO_PILL_VERTEX_FN,
    OwoPillUniforms, ShaderCompileOutcome, SharedHudRenderState, UNIFORM_RING_SLOTS,
    UNIFORM_SLOT_STRIDE_BYTES, to_ca_frame_rate_range, verify_shader_runtime_compilation,
    verify_shader_xcrun_compilation,
};
pub use repo::{
    ACTIVE_PANE_MAX_AGE_SECS, ActivePaneBeacon, MAX_ACTIVE_PANE_BYTES, MAX_REPO_SLASH_COMMANDS,
    MAX_WORKSPACE_PACKAGES, RepoContext, RepoSymbol, collect_repo_context, decode_file_url,
    default_active_pane_beacon_paths, extract_declaration_symbols, find_git_repo_root,
    parse_git_head, read_active_pane_beacon, validate_clean_absolute_path,
};
pub use security::{
    AX_SECURE_TEXT_FIELD_SUBROLE, DEFAULT_SURROUNDING_AFTER_CHARS,
    DEFAULT_SURROUNDING_BEFORE_CHARS, FocusSnapshot, HARD_MAX_UNICODE_CHUNK_UTF16_UNITS,
    KVK_ANSI_PERIOD, KVK_ANSI_V, KVK_ANSI_Z, KVK_COMMAND_LEFT, KVK_DELETE, KVK_RETURN,
    KVK_SHIFT_LEFT, MAX_TERMINAL_BACKSPACE_CHARS, MAX_UNICODE_CHUNK_UTF16_UNITS,
    NSPB_TYPE_REMOTE_CLIPBOARD, SecuritySignals, SyntheticKeyEvent, TextWindowRange,
    build_backspace_event_sequence, build_cmd_v_event_sequence, build_cmd_z_event_sequence,
    build_shift_return_event_sequence, cg_event_flags_for_step, chunk_utf16_surrogate_safe,
    clamp_surrounding_range, evaluate_security_gate, is_direct_ax_allowlisted_bundle,
    is_electron_or_chromium_bundle, is_modifier_keycode, is_password_manager_bundle,
    is_remote_handoff_pasteboard_item, is_terminal_bundle, parse_apple_fn_usage_type,
    resolve_char_keycode_with, sanitize_for_target, sanitize_for_terminal,
    sanitize_for_terminal_multiline, slice_utf16_window, verify_focus_same_app,
    verify_focus_unchanged, verify_post_event_access,
};
pub use status::{
    AudioCaptureTccStatus, DaemonStatus, DictationDisplayState, HotkeySummary, MeetingTimerState,
    MicrophoneTccStatus, SystemSettingsPane, TccPermissionsState, format_elapsed_timer,
    open_system_settings_pane,
};
pub use status_bar::{
    MenuBarAction, MenuBarActionCallback, OwOStatusBarItem, resolve_app_bundle_from_exe,
    resolve_current_app_bundle, spawn_app_relaunch, validate_app_bundle_path,
};
pub use theme::{
    DEFAULT_THEME_PRESET, EMBEDDED_THEMES_JSON, MAX_THEME_CATALOG_BYTES, MAX_THEME_CONFIG_BYTES,
    SHARED_THEME_PRESETS, ThemePaths, ThemeWatcher, UnifiedTheme, load_unified_theme,
    parse_color_spec, resolve_theme_for_preset,
};
