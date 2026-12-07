//! Audited native Apple Silicon macOS adapters (`objc2-*`, Carbon HIToolbox, `libproc`).
//!
//! Every `unsafe` FFI call carries an explicit `// SAFETY:` proof, never calls
//! `CGWindowListCopyWindowInfo` (zero Screen Recording TCC), and executes AppKit / HIToolbox
//! main-thread APIs safely via `MainThreadMarker` or `dispatch2::DispatchQueue::main()`.

use std::collections::{HashSet, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::Mutex;
use std::time::Duration;

use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, Bool, ProtocolObject};
use objc2::{MainThreadMarker, msg_send, sel};
use objc2_app_kit::{
    NSPasteboard, NSPasteboardAccessBehavior, NSPasteboardItem, NSPasteboardWriting, NSWorkspace,
};
use objc2_application_services::{AXError, AXUIElement, AXValue, AXValueType};
use objc2_core_foundation::{
    CFBoolean, CFData, CFNumber, CFRange, CFRetained, CFString, CFType, CFURL,
};
use objc2_core_graphics::{
    CGEvent, CGEventFlags, CGEventSource, CGEventSourceStateID, CGEventTapLocation,
};
use objc2_foundation::{NSArray, NSData, NSObjectProtocol, NSString};
use owo_core::{MAX_CONTEXT_CHARS, SensitiveBytes, SensitiveText};
use zeroize::Zeroizing;

use crate::context::{AxQueryError, FrontmostApp, RawAxSnapshot, SystemContextBackend};
use crate::edit_watch::{AxEditProbeBackend, AxEditProbeSnapshot};
use crate::error::{AccessibilityStatus, MacOsError, MacOsResult};
use crate::event_tap::accessibility_status;
use crate::injection::{
    DirectAxBackend, DirectAxOutcome, FocusProbeBackend, KeyEventBackend, LiveFocusState,
    NSPB_TYPE_AUTO_GENERATED, NSPB_TYPE_CONCEALED, NSPB_TYPE_STRING, NSPB_TYPE_TRANSIENT,
    PasteboardAccessBehavior, PasteboardBackend, PasteboardItemSnapshot, PasteboardSnapshot,
    TransientMarkers,
};
use crate::repo::validate_clean_absolute_path;
use crate::security::{
    DEFAULT_SURROUNDING_AFTER_CHARS, DEFAULT_SURROUNDING_BEFORE_CHARS, FocusSnapshot, KVK_ANSI_V,
    KVK_ANSI_Z, SecuritySignals, SyntheticKeyEvent, build_backspace_event_sequence,
    build_cmd_v_event_sequence, build_cmd_z_event_sequence, build_shift_return_event_sequence,
    clamp_surrounding_range, is_direct_ax_allowlisted_bundle, is_remote_handoff_pasteboard_item,
    resolve_char_keycode_with,
};
use crate::status::MicrophoneTccStatus;

/// Maximum number of child PIDs inspected when walking a terminal's process subtree.
const MAX_CHILD_PIDS: usize = 64;
/// Maximum process-tree depth walked when resolving a terminal's foreground shell CWD.
const MAX_CHILD_WALK_DEPTH: usize = 4;
/// Brief pause after setting `AXManualAccessibility` on an Electron/Chromium app (`15 ms`).
const ELECTRON_WAKE_RETRY_DELAY: Duration = Duration::from_millis(15);
/// Brief pause between synthetic `Cmd+V` CGEvent steps (`8 ms`) so Chromium/Electron/terminal
/// targets reliably observe modifier + key transitions and replace highlighted selections.
const CMD_V_INTER_EVENT_PACE: Duration = Duration::from_millis(8);
/// Maximum UTF-16 code units returned by one `UCKeyTranslate` probe.
const UC_KEY_TRANSLATE_BUF_LEN: usize = 4;
/// Carbon `kUCKeyActionDisplay` constant (`3`).
const K_UC_KEY_ACTION_DISPLAY: u16 = 3;
/// Carbon `kUCKeyTranslateNoDeadKeysMask` constant (`1 << 0`).
const K_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK: u32 = 1;
/// Maximum sanitized length for synthetic `unbundled.<name>` bundle identifiers.
const MAX_UNBUNDLED_NAME_LEN: usize = 64;
/// Canonical bundle identifier used by `OwO Mux` (and matched by terminal/agent profiles).
const OWO_MUX_BUNDLE_ID: &str = "dev.constdecimalserrno.owo-mux";

/// Process-wide cache of `(TIS input source ID, resolved 'v' keycode, resolved 'z' keycode)`.
static CACHED_LAYOUT_KEYCODES: Mutex<Option<(String, u16, u16)>> = Mutex::new(None);

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn IsSecureEventInputEnabled() -> u8;
    fn TISCopyCurrentKeyboardLayoutInputSource() -> *const c_void;
    fn TISGetInputSourceProperty(
        input_source: *const c_void,
        property_key: *const CFString,
    ) -> *const c_void;
    static kTISPropertyInputSourceID: *const CFString;
    static kTISPropertyUnicodeKeyLayoutData: *const CFString;
    fn LMGetKbdType() -> u8;
    fn UCKeyTranslate(
        key_layout_ptr: *const c_void,
        virtual_key_code: u16,
        key_action: u16,
        modifier_key_state: u32,
        keyboard_type: u32,
        key_translate_options: u32,
        dead_key_state: *mut u32,
        max_string_length: usize,
        actual_string_length: *mut usize,
        unicode_string: *mut u16,
    ) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFHash(cf: *const CFType) -> usize;
    fn CFRelease(cf: *const c_void);
}

#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {
    static AVMediaTypeAudio: *const NSString;
}

/// Maps `AVAuthorizationStatus` (`0 = NotDetermined`, `1 = Restricted`, `2 = Denied`, `3 = Authorized`)
/// to [`MicrophoneTccStatus`]. Unknown values fail closed to [`MicrophoneTccStatus::NotDetermined`].
fn parse_av_authorization_status(raw: isize) -> MicrophoneTccStatus {
    match raw {
        3 => MicrophoneTccStatus::Granted,
        1 | 2 => MicrophoneTccStatus::Denied,
        _ => MicrophoneTccStatus::NotDetermined,
    }
}

/// Queries current Microphone (`kTCCServiceMicrophone`) TCC authorization via
/// `+[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]` without prompting.
pub fn microphone_authorization_status() -> MicrophoneTccStatus {
    let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
        return MicrophoneTccStatus::NotDetermined;
    };
    // SAFETY: `AVMediaTypeAudio` is an immutable `AVFoundation` constant initialized before `main`,
    // and `+[AVCaptureDevice authorizationStatusForMediaType:]` is thread-safe and returns `NSInteger`.
    let raw: isize = unsafe {
        let media_type = AVMediaTypeAudio;
        if media_type.is_null() {
            return MicrophoneTccStatus::NotDetermined;
        }
        msg_send![cls, authorizationStatusForMediaType: media_type]
    };
    parse_av_authorization_status(raw)
}

/// Requests Microphone (`kTCCServiceMicrophone`) TCC authorization in-process via
/// `+[AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:]`
/// when status is `NotDetermined`, returning the current status immediately without blocking.
pub fn request_microphone_access_prompt() -> MicrophoneTccStatus {
    let status = microphone_authorization_status();
    if status != MicrophoneTccStatus::NotDetermined {
        return status;
    }
    let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
        return MicrophoneTccStatus::NotDetermined;
    };
    let handler = RcBlock::new(|_granted: Bool| {});
    // SAFETY: `AVMediaTypeAudio` is an immutable `AVFoundation` constant; `RcBlock` provides a
    // heap-copied Objective-C block matching `void (^)(BOOL)` retained by `AVFoundation` until invoked.
    unsafe {
        let media_type = AVMediaTypeAudio;
        if !media_type.is_null() {
            let _: () = msg_send![
                cls,
                requestAccessForMediaType: media_type,
                completionHandler: &*handler
            ];
        }
    }
    MicrophoneTccStatus::NotDetermined
}

/// Runs a fallible closure synchronously on the macOS main thread, avoiding deadlock if already on main.
fn run_on_main_thread_result<R, F>(api: &'static str, f: F) -> MacOsResult<R>
where
    R: Send,
    F: FnOnce() -> MacOsResult<R> + Send,
{
    if MainThreadMarker::new().is_some() {
        f()
    } else {
        let mut slot: Option<MacOsResult<R>> = None;
        DispatchQueue::main().exec_sync(|| {
            slot = Some(f());
        });
        slot.unwrap_or_else(|| {
            Err(MacOsError::PlatformApi {
                api,
                reason: "main-thread dispatch completed without a result".to_owned(),
            })
        })
    }
}

/// Runs an infallible closure synchronously on the macOS main thread, returning `fallback` only
/// if dispatch somehow failed to populate the slot.
fn run_on_main_thread_or<R, F>(fallback: R, f: F) -> R
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    if MainThreadMarker::new().is_some() {
        f()
    } else {
        let mut slot: Option<R> = None;
        DispatchQueue::main().exec_sync(|| {
            slot = Some(f());
        });
        slot.unwrap_or(fallback)
    }
}

/// Calls macOS HIToolbox `IsSecureEventInputEnabled()`.
pub fn is_secure_event_input_enabled() -> bool {
    // SAFETY: `IsSecureEventInputEnabled` is a thread-safe Carbon HIToolbox C function with no arguments.
    unsafe { IsSecureEventInputEnabled() != 0 }
}

fn sanitize_unbundled_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_UNBUNDLED_NAME_LEN));
    let mut pending_dash = false;
    for ch in raw.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if matches!(lower, 'a'..='z' | '0'..='9' | '.' | '_' | '-') {
            if out.is_empty() && matches!(lower, '-' | '.') {
                pending_dash = false;
                continue;
            }
            if pending_dash {
                if lower != '-' && !out.ends_with('-') {
                    if out.len() >= MAX_UNBUNDLED_NAME_LEN {
                        break;
                    }
                    out.push('-');
                }
                pending_dash = false;
            }
            if out.len() >= MAX_UNBUNDLED_NAME_LEN {
                break;
            }
            out.push(lower);
        } else if !out.is_empty() {
            pending_dash = true;
        }
    }
    out.trim_matches(['-', '.']).to_owned()
}

/// Resolves a stable bundle identifier for the frontmost macOS application,
/// synthesizing one for standalone unbundled binaries (such as `owo-mux`) when
/// `NSRunningApplication.bundleIdentifier()` is `nil`.
pub(crate) fn resolve_frontmost_bundle_id(
    bundle_id: Option<&str>,
    localized_name: Option<&str>,
    executable_name: Option<&str>,
    pid: i32,
) -> String {
    if let Some(trimmed) = bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
        return trimmed.to_owned();
    }
    if let Some(sanitized) = [executable_name, localized_name]
        .into_iter()
        .flatten()
        .map(sanitize_unbundled_name)
        .find(|s| !s.is_empty())
    {
        if sanitized == "owo-mux" {
            return OWO_MUX_BUNDLE_ID.to_owned();
        }
        return format!("unbundled.{sanitized}");
    }
    format!("unbundled.pid-{pid}")
}

/// Queries `NSWorkspace::sharedWorkspace().frontmostApplication()` without Screen Recording TCC.
pub fn query_frontmost_app() -> MacOsResult<FrontmostApp> {
    run_on_main_thread_result("NSWorkspace.frontmostApplication", || {
        let workspace = NSWorkspace::sharedWorkspace();
        let Some(app) = workspace.frontmostApplication() else {
            return Err(MacOsError::FrontmostAppUnavailable {
                reason: "NSWorkspace.frontmostApplication returned nil".to_owned(),
            });
        };
        let raw_bundle_id = app.bundleIdentifier().map(|s| s.to_string());
        let localized_name = app
            .localizedName()
            .map(|s| s.to_string())
            .filter(|s| !s.trim().is_empty());
        let executable_name = app
            .executableURL()
            .and_then(|url| url.lastPathComponent())
            .map(|s| s.to_string())
            .filter(|s| !s.trim().is_empty());
        let pid = app.processIdentifier();
        let bundle_id = resolve_frontmost_bundle_id(
            raw_bundle_id.as_deref(),
            localized_name.as_deref(),
            executable_name.as_deref(),
            pid,
        );
        let app_name = localized_name
            .or(executable_name)
            .unwrap_or_else(|| bundle_id.clone());
        Ok(FrontmostApp {
            bundle_id,
            app_name,
            pid,
        })
    })
}

/// Clears the cached layout-aware `'v'` / `'z'` keycodes (call from a
/// `kTISNotifySelectedKeyboardInputSourceChanged` observer on the main thread).
pub fn invalidate_cached_v_keycode() {
    if let Ok(mut guard) = CACHED_LAYOUT_KEYCODES.lock() {
        *guard = None;
    }
}

/// Resolves the physical virtual keycode for `'v'` on the active macOS keyboard layout using
/// `TISCopyCurrentKeyboardLayoutInputSource` + `UCKeyTranslate` on the main thread, caching
/// the result per `kTISPropertyInputSourceID`.
pub fn resolve_active_v_keycode() -> MacOsResult<u16> {
    resolve_active_layout_keycodes().map(|(v, _)| v)
}

/// Resolves the physical virtual keycode for `'z'` on the active macOS keyboard layout using
/// `TISCopyCurrentKeyboardLayoutInputSource` + `UCKeyTranslate` on the main thread (handles
/// QWERTY, QWERTZ, AZERTY, Dvorak, and Colemak layouts cleanly for `"scratch that"` `Cmd+Z`).
pub fn resolve_active_z_keycode() -> MacOsResult<u16> {
    resolve_active_layout_keycodes().map(|(_, z)| z)
}

fn resolve_active_layout_keycodes() -> MacOsResult<(u16, u16)> {
    run_on_main_thread_result("TISCopyCurrentKeyboardLayoutInputSource", || {
        // SAFETY: Called on the macOS main thread as required by HIToolbox TIS APIs.
        let source = unsafe { TISCopyCurrentKeyboardLayoutInputSource() };
        if source.is_null() {
            return Ok((KVK_ANSI_V, KVK_ANSI_Z));
        }

        // SAFETY: `source` is a non-null owned `TISInputSourceRef` and
        // `kTISPropertyInputSourceID` is a system constant CFString pointer.
        let source_id = unsafe {
            let id_key = kTISPropertyInputSourceID;
            if id_key.is_null() {
                None
            } else {
                let raw = TISGetInputSourceProperty(source, id_key);
                if raw.is_null() {
                    None
                } else {
                    Some((&*(raw.cast::<CFString>())).to_string())
                }
            }
        };

        if let Some(ref current_id) = source_id
            && let Ok(guard) = CACHED_LAYOUT_KEYCODES.lock()
            && let Some((cached_id, cached_v, cached_z)) = guard.as_ref()
            && cached_id == current_id
        {
            // SAFETY: `source` was acquired via `TISCopyCurrentKeyboardLayoutInputSource` (Copy rule).
            unsafe { CFRelease(source) };
            return Ok((*cached_v, *cached_z));
        }

        // SAFETY: `source` is a non-null owned `TISInputSourceRef` and
        // `kTISPropertyUnicodeKeyLayoutData` is a system constant CFString pointer.
        let layout_data_ptr = unsafe {
            let prop_key = kTISPropertyUnicodeKeyLayoutData;
            if prop_key.is_null() {
                ptr::null()
            } else {
                TISGetInputSourceProperty(source, prop_key)
            }
        };

        let (resolved_v, resolved_z) = if layout_data_ptr.is_null() {
            (None, None)
        } else {
            // SAFETY: `kTISPropertyUnicodeKeyLayoutData` returns a borrowed `CFDataRef`
            // containing the `UCKeyboardLayout` table, valid while `source` is retained.
            let cf_data = unsafe { &*(layout_data_ptr.cast::<CFData>()) };
            let layout_bytes = cf_data.to_vec();
            if layout_bytes.is_empty() {
                (None, None)
            } else {
                // SAFETY: `LMGetKbdType()` takes no arguments and returns the current hardware keyboard type.
                let kbd_type = u32::from(unsafe { LMGetKbdType() });
                let v_kc = resolve_char_keycode_with('v', |keycode| {
                    translate_keycode_uc(layout_bytes.as_ptr().cast(), keycode, kbd_type)
                });
                let z_kc = resolve_char_keycode_with('z', |keycode| {
                    translate_keycode_uc(layout_bytes.as_ptr().cast(), keycode, kbd_type)
                });
                (v_kc, z_kc)
            }
        };

        // SAFETY: `source` was acquired via `TISCopyCurrentKeyboardLayoutInputSource` (Create/Copy rule)
        // and is non-null; release exactly once.
        unsafe { CFRelease(source) };

        let v_keycode = resolved_v.unwrap_or(KVK_ANSI_V);
        let z_keycode = resolved_z.unwrap_or(KVK_ANSI_Z);
        if let Some(current_id) = source_id
            && let Ok(mut guard) = CACHED_LAYOUT_KEYCODES.lock()
        {
            *guard = Some((current_id, v_keycode, z_keycode));
        }
        Ok((v_keycode, z_keycode))
    })
}

fn translate_keycode_uc(layout_ptr: *const c_void, keycode: u16, kbd_type: u32) -> Option<char> {
    let mut dead_key_state: u32 = 0;
    let mut actual_len: usize = 0;
    let mut buf = [0u16; UC_KEY_TRANSLATE_BUF_LEN];

    // SAFETY: `layout_ptr` points to the copied `UCKeyboardLayout` bytes for the duration of this call;
    // `dead_key_state`, `actual_len`, and `buf` are valid initialized stack destinations bounded by
    // `UC_KEY_TRANSLATE_BUF_LEN`.
    let status = unsafe {
        UCKeyTranslate(
            layout_ptr,
            keycode,
            K_UC_KEY_ACTION_DISPLAY,
            0,
            kbd_type,
            K_UC_KEY_TRANSLATE_NO_DEAD_KEYS_MASK,
            &mut dead_key_state,
            UC_KEY_TRANSLATE_BUF_LEN,
            &mut actual_len,
            buf.as_mut_ptr(),
        )
    };
    if status != 0 || actual_len == 0 || actual_len > UC_KEY_TRANSLATE_BUF_LEN {
        return None;
    }
    char::decode_utf16(buf[..actual_len].iter().copied())
        .next()
        .and_then(Result::ok)
}

/// Walks child processes of `terminal_pid` via Darwin `libproc` and returns the deepest child's
/// validated current working directory (`PROC_PIDVNODEPATHINFO`).
pub fn resolve_terminal_shell_cwd(terminal_pid: i32) -> MacOsResult<Option<PathBuf>> {
    if terminal_pid <= 0 {
        return Ok(None);
    }

    let mut current_pid = terminal_pid;
    for _ in 0..MAX_CHILD_WALK_DEPTH {
        let children = list_child_pids(current_pid);
        match children.last().copied() {
            Some(child) if child > 0 && child != current_pid => current_pid = child,
            _ => break,
        }
    }

    let Some(raw_cwd) = read_pid_cwd(current_pid)? else {
        return Ok(None);
    };
    let clean = validate_clean_absolute_path(&raw_cwd, "resolve_terminal_shell_cwd")?;
    Ok(Some(clean))
}

/// Matches a process name or executable path basename against known terminal-hosted coding agents
/// (`claude`, `codex`, `opencode`, `aider`, `gemini`, `goose`, `amp`, `antigravity-cli`).
#[must_use]
pub fn match_coding_agent_process_name(raw_name_or_path: &str) -> Option<&'static str> {
    let trimmed = raw_name_or_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let basename = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .trim_start_matches('-');
    owo_dictation::CODING_AGENT_PROCESS_NAMES
        .iter()
        .copied()
        .find(|known| known.eq_ignore_ascii_case(basename))
}

/// Maximum byte size queried from `KERN_PROCARGS2` when inspecting a descendant process's `argv`.
const MAX_PROCARGS_BYTES: usize = 65_536;
/// Maximum number of `argv` tokens parsed per child process.
const MAX_ARGV_SCAN: usize = 32;
/// Wrapper/runtime executables whose `argv[1..]` may host a coding-agent CLI script or module.
const AGENT_HOST_RUNTIMES: &[&str] = &[
    "node", "bun", "deno", "python", "python3", "uv", "npx", "pnpm", "yarn", "tmux", "screen",
    "env", "ssh", "sh", "zsh", "bash",
];

/// Parses the `argv` vector from a Darwin `KERN_PROCARGS2` byte buffer, stopping strictly before
/// `envp` so environment variables are never inspected.
#[must_use]
pub fn parse_procargs2_argv(buf: &[u8]) -> Vec<String> {
    if buf.len() < 4 {
        return Vec::new();
    }
    let argc = i32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if argc <= 0 {
        return Vec::new();
    }
    let target_argc = usize::try_from(argc).unwrap_or(0).min(MAX_ARGV_SCAN);
    let mut idx = 4usize;
    while idx < buf.len() && buf[idx] != 0 {
        idx += 1;
    }
    while idx < buf.len() && buf[idx] == 0 {
        idx += 1;
    }
    let mut argv = Vec::with_capacity(target_argc);
    while argv.len() < target_argc && idx < buf.len() {
        let start = idx;
        while idx < buf.len() && buf[idx] != 0 {
            idx += 1;
        }
        if let Ok(arg) = std::str::from_utf8(&buf[start..idx]) {
            argv.push(arg.to_owned());
        }
        idx = idx.saturating_add(1);
    }
    argv
}

/// Matches a child process `argv` slice against known coding agents, including scripts/modules
/// hosted under `node`, `bun`, `python`, `tmux`, or `ssh`.
#[must_use]
pub fn match_coding_agent_in_argv(argv: &[String]) -> Option<&'static str> {
    let first = argv.first()?;
    if let Some(matched) = match_coding_agent_process_name(first) {
        return Some(matched);
    }
    let first_base = first
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(first)
        .trim_start_matches('-');
    let is_host_runtime = AGENT_HOST_RUNTIMES
        .iter()
        .any(|rt| first_base.eq_ignore_ascii_case(rt))
        || first_base.to_ascii_lowercase().starts_with("python3.");
    if !is_host_runtime {
        return None;
    }
    for arg in argv.iter().skip(1).take(MAX_ARGV_SCAN) {
        if let Some(matched) = match_coding_agent_arg_token(arg) {
            return Some(matched);
        }
    }
    None
}

fn match_coding_agent_arg_token(arg: &str) -> Option<&'static str> {
    let trimmed = arg.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    if let Some(matched) = match_coding_agent_process_name(trimmed) {
        return Some(matched);
    }
    let basename = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    for ext in [".js", ".mjs", ".cjs", ".ts", ".py"] {
        if let Some(stem) = basename.strip_suffix(ext)
            && let Some(matched) = match_coding_agent_process_name(stem)
        {
            return Some(matched);
        }
    }
    for segment in trimmed.split(['/', '\\']) {
        if let Some(matched) = match_coding_agent_process_name(segment) {
            return Some(matched);
        }
        let seg_lower = segment.to_ascii_lowercase();
        for &known in owo_dictation::CODING_AGENT_PROCESS_NAMES {
            if seg_lower == format!("{known}-cli") || seg_lower == format!("{known}-code") {
                return Some(known);
            }
        }
    }
    None
}

/// Matches a terminal window title against known coding-agent names on whole-word boundaries
/// so substrings inside unrelated words (e.g. `amp` inside `example`) never false-positive.
#[must_use]
pub fn match_coding_agent_in_window_title(title: &str) -> Option<&'static str> {
    for raw_token in title.split(|c: char| !c.is_ascii_alphanumeric() && c != '-') {
        let token = raw_token.trim_matches('-');
        if token.is_empty() {
            continue;
        }
        if let Some(matched) = owo_dictation::CODING_AGENT_PROCESS_NAMES
            .iter()
            .copied()
            .find(|known| known.eq_ignore_ascii_case(token))
        {
            return Some(matched);
        }
    }
    None
}

/// Walks descendant processes of `terminal_pid` via Darwin `libproc` and `KERN_PROCARGS2`
/// (zero subprocess spawning), falling back to the terminal's focused window title, and returns
/// the canonical name of any active coding agent (`claude`, `codex`, `opencode`, `aider`,
/// `gemini`, `goose`, `amp`, `antigravity-cli`).
pub fn detect_terminal_coding_agent(terminal_pid: i32) -> MacOsResult<Option<String>> {
    if terminal_pid <= 0 {
        return Ok(None);
    }

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(terminal_pid);
    queue.push_back((terminal_pid, 0usize));

    while let Some((pid, depth)) = queue.pop_front() {
        if depth > 0 {
            if let Some(name) = read_pid_name(pid)
                && let Some(matched) = match_coding_agent_process_name(&name)
            {
                return Ok(Some(matched.to_owned()));
            }
            if let Some(path) = read_pid_path(pid)
                && let Some(matched) = match_coding_agent_process_name(&path)
            {
                return Ok(Some(matched.to_owned()));
            }
            if let Some(argv) = read_pid_argv(pid)
                && let Some(matched) = match_coding_agent_in_argv(&argv)
            {
                return Ok(Some(matched.to_owned()));
            }
        }
        if depth >= MAX_CHILD_WALK_DEPTH || visited.len() >= MAX_CHILD_PIDS {
            continue;
        }
        for child in list_child_pids(pid) {
            if child > 0 && visited.len() < MAX_CHILD_PIDS && visited.insert(child) {
                queue.push_back((child, depth + 1));
            }
        }
    }

    if let Some(title) = read_focused_window_title(terminal_pid)
        && let Some(matched) = match_coding_agent_in_window_title(&title)
    {
        return Ok(Some(matched.to_owned()));
    }

    Ok(None)
}

fn read_pid_argv(pid: i32) -> Option<Vec<String>> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut size: libc::size_t = 0;
    // SAFETY: `mib` is a valid 3-element `sysctl` MIB and `size` is a valid out-pointer;
    // passing a null output buffer queries the required byte length without writing memory.
    let probe_rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if probe_rc != 0 || !(4..=MAX_PROCARGS_BYTES).contains(&size) {
        return None;
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` has capacity and length `size` bytes; `sysctl` writes at most `size` bytes
    // into `buf` and updates `size` with the actual bytes written.
    let read_rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            buf.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if read_rc != 0 || size < 4 {
        return None;
    }
    buf.truncate(size);
    Some(parse_procargs2_argv(&buf))
}

fn read_focused_window_title(app_pid: i32) -> Option<String> {
    // SAFETY: `AXUIElement::new_application` takes a valid `pid_t` and returns a retained handle.
    let app_elem = unsafe { AXUIElement::new_application(app_pid) };
    // SAFETY: `app_elem` is a valid retained handle; sets a bounded 250 ms AX timeout.
    let _ = unsafe { app_elem.set_messaging_timeout(crate::context::AX_MESSAGING_TIMEOUT_SECS) };
    let focused_window = copy_ax_element(&app_elem, "AXFocusedWindow").ok()?;
    copy_ax_string(&focused_window, "AXTitle").ok()
}

fn read_pid_name(pid: i32) -> Option<String> {
    let mut buf = [0u8; 256];
    // SAFETY: `buf` is a valid writable 256-byte buffer; `proc_name` writes at most `buf.len()`
    // NUL-terminated bytes and returns the byte count (or <= 0 on failure).
    let written = unsafe { libc::proc_name(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if written <= 0 {
        return None;
    }
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    std::str::from_utf8(&buf[..nul_pos])
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn read_pid_path(pid: i32) -> Option<String> {
    let mut buf = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: `buf` is a valid writable `PROC_PIDPATHINFO_MAXSIZE`-byte buffer; `proc_pidpath`
    // writes at most `buf.len()` NUL-terminated bytes and returns the byte count (or <= 0 on failure).
    let written = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if written <= 0 {
        return None;
    }
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    std::str::from_utf8(&buf[..nul_pos])
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn list_child_pids(parent_pid: i32) -> Vec<i32> {
    let mut pids = vec![0i32; MAX_CHILD_PIDS];
    let buf_bytes = (pids.len() * std::mem::size_of::<i32>()) as i32;
    // SAFETY: `pids` is a valid writable buffer of `buf_bytes` bytes; `proc_listchildpids`
    // writes at most `buf_bytes` bytes and returns the number of child PIDs written (or <= 0 on error).
    let count =
        unsafe { libc::proc_listchildpids(parent_pid, pids.as_mut_ptr().cast(), buf_bytes) };
    if count <= 0 {
        return Vec::new();
    }
    let count_usize = (count as usize).min(pids.len());
    pids.truncate(count_usize);
    pids
}

fn read_pid_cwd(pid: i32) -> MacOsResult<Option<String>> {
    let mut info = MaybeUninit::<libc::proc_vnodepathinfo>::zeroed();
    let expected_size = std::mem::size_of::<libc::proc_vnodepathinfo>() as i32;
    // SAFETY: `info` is a zero-initialized `proc_vnodepathinfo` buffer of `expected_size` bytes;
    // `proc_pidinfo(pid, PROC_PIDVNODEPATHINFO, 0, ...)` writes at most `expected_size` bytes and
    // returns `expected_size` when populated.
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDVNODEPATHINFO,
            0,
            info.as_mut_ptr().cast(),
            expected_size,
        )
    };
    if written < expected_size {
        return Ok(None);
    }

    // SAFETY: `proc_pidinfo` returned `written >= expected_size`, initializing `info`.
    let info = unsafe { info.assume_init() };
    let path_bytes: &[c_char] = info.pvi_cdir.vip_path.as_flattened();
    let Some(nul_pos) = path_bytes.iter().position(|&b| b == 0) else {
        return Ok(None);
    };
    if nul_pos == 0 {
        return Ok(None);
    }
    // SAFETY: `path_bytes[..=nul_pos]` is a valid NUL-terminated C string inside `info`.
    let cstr = unsafe { CStr::from_ptr(path_bytes.as_ptr()) };
    let Ok(path_str) = cstr.to_str() else {
        return Ok(None);
    };
    Ok(Some(path_str.to_owned()))
}

/// Real macOS [`SystemContextBackend`] using `NSWorkspace`, `AXUIElement`, `IsSecureEventInputEnabled`,
/// and `libproc` (zero Screen Recording permission, zero `CGWindowListCopyWindowInfo`).
#[derive(Debug, Default, Clone, Copy)]
pub struct RealContextBackend;

impl SystemContextBackend for RealContextBackend {
    fn is_secure_event_input_enabled(&self) -> bool {
        is_secure_event_input_enabled()
    }

    fn frontmost_app(&self) -> MacOsResult<FrontmostApp> {
        query_frontmost_app()
    }

    fn query_ax_state(
        &mut self,
        pid: i32,
        wake_electron: bool,
        timeout_secs: f32,
    ) -> Result<RawAxSnapshot, AxQueryError> {
        // SAFETY: `AXUIElement::new_application` takes a `pid_t` and returns an owned retained handle.
        let app_elem = unsafe { AXUIElement::new_application(pid) };
        // SAFETY: `app_elem` is a valid retained `AXUIElement`; sets per-app 250 ms IPC timeout.
        let timeout_err = unsafe { app_elem.set_messaging_timeout(timeout_secs) };
        if timeout_err == AXError::APIDisabled {
            return Err(AxQueryError::ApiDisabled);
        }

        let mut electron_wake_applied = false;
        if wake_electron {
            set_ax_bool(&app_elem, "AXManualAccessibility", true);
            electron_wake_applied = true;
        }

        let mut focused = match copy_ax_element(&app_elem, "AXFocusedUIElement") {
            Ok(elem) => Some(elem),
            Err(AXError::CannotComplete) => return Err(AxQueryError::CannotComplete),
            Err(AXError::APIDisabled) => return Err(AxQueryError::ApiDisabled),
            Err(_) => None,
        };

        // If Electron/Chromium lazy AX tree hasn't populated yet, set AXEnhancedUserInterface
        // and perform a single bounded retry.
        if wake_electron && focused.is_none() {
            set_ax_bool(&app_elem, "AXEnhancedUserInterface", true);
            std::thread::sleep(ELECTRON_WAKE_RETRY_DELAY);
            focused = copy_ax_element(&app_elem, "AXFocusedUIElement").ok();
        }

        let focused_window = copy_ax_element(&app_elem, "AXFocusedWindow").ok();
        let focused_window_hash = focused_window.as_deref().map(cf_hash_element);
        let window_title = focused_window
            .as_deref()
            .and_then(|win| copy_ax_string(win, "AXTitle").ok())
            .map(SensitiveText::new);
        let document_url = focused_window
            .as_deref()
            .and_then(|win| copy_ax_string(win, "AXDocument").ok());

        let mut snapshot = RawAxSnapshot {
            window_title,
            document_url,
            focused_window_hash,
            electron_wake_applied,
            ..RawAxSnapshot::default()
        };

        if let Some(elem) = focused.as_deref() {
            snapshot.focused_element_hash = Some(cf_hash_element(elem));
            snapshot.role = copy_ax_string(elem, "AXRole").ok();
            snapshot.subrole = copy_ax_string(elem, "AXSubrole").ok();
            snapshot.placeholder = copy_ax_string(elem, "AXPlaceholderValue")
                .ok()
                .or_else(|| copy_ax_string(elem, "AXDescription").ok())
                .map(SensitiveText::new);
            snapshot.browser_host = extract_browser_host_from_ancestors(elem);
            snapshot.selected_text = copy_ax_string(elem, "AXSelectedText")
                .ok()
                .map(SensitiveText::new);
            snapshot.selected_range = copy_ax_range(elem, "AXSelectedTextRange").ok();
            snapshot.total_chars = copy_ax_usize(elem, "AXNumberOfCharacters").ok();

            if let (Some((sel_loc, sel_len)), Some(total)) =
                (snapshot.selected_range, snapshot.total_chars)
            {
                let clamped = clamp_surrounding_range(
                    sel_loc,
                    sel_len,
                    total,
                    DEFAULT_SURROUNDING_BEFORE_CHARS,
                    DEFAULT_SURROUNDING_AFTER_CHARS,
                    MAX_CONTEXT_CHARS,
                );
                match copy_ax_string_for_range(elem, clamped.location, clamped.length) {
                    Ok(text) => snapshot.parameterized_surrounding = Some(SensitiveText::new(text)),
                    Err(
                        AXError::AttributeUnsupported | AXError::ParameterizedAttributeUnsupported,
                    ) => {
                        if let Ok(full_val) = copy_ax_string(elem, "AXValue") {
                            snapshot.full_value_fallback = Some(SensitiveText::new(full_val));
                        }
                    }
                    Err(_) => {}
                }
            }
        }

        Ok(snapshot)
    }

    fn terminal_shell_cwd(&self, terminal_pid: i32) -> MacOsResult<Option<PathBuf>> {
        resolve_terminal_shell_cwd(terminal_pid)
    }

    fn terminal_coding_agent(&self, terminal_pid: i32) -> MacOsResult<Option<String>> {
        detect_terminal_coding_agent(terminal_pid)
    }
}

/// Real macOS [`AxEditProbeBackend`] reading bounded focused field text via `AXUIElement`
/// with a strict 250 ms messaging timeout (never called on terminals or secure fields).
#[derive(Debug, Default, Clone, Copy)]
pub struct RealAxEditProbeBackend;

impl AxEditProbeBackend for RealAxEditProbeBackend {
    fn probe_focused_text(
        &mut self,
        expected_pid: i32,
    ) -> Result<AxEditProbeSnapshot, AxQueryError> {
        let secure_event_input_enabled = is_secure_event_input_enabled();
        let app = query_frontmost_app().map_err(|_| AxQueryError::CannotComplete)?;
        if app.pid != expected_pid {
            return Ok(AxEditProbeSnapshot {
                secure_event_input_enabled,
                bundle_id: app.bundle_id,
                pid: app.pid,
                focused_element_hash: None,
                focused_subrole: None,
                field_value: None,
            });
        }

        // SAFETY: `AXUIElement::new_application` takes a `pid_t` and returns a retained handle.
        let app_elem = unsafe { AXUIElement::new_application(app.pid) };
        // SAFETY: `app_elem` is valid; sets 250 ms timeout so post-paste reads never stall.
        let timeout_err =
            unsafe { app_elem.set_messaging_timeout(crate::context::AX_MESSAGING_TIMEOUT_SECS) };
        if timeout_err == AXError::APIDisabled {
            return Err(AxQueryError::ApiDisabled);
        }

        let focused = match copy_ax_element(&app_elem, "AXFocusedUIElement") {
            Ok(elem) => Some(elem),
            Err(AXError::CannotComplete) => return Err(AxQueryError::CannotComplete),
            Err(AXError::APIDisabled) => return Err(AxQueryError::ApiDisabled),
            Err(_) => None,
        };
        let focused_element_hash = focused.as_deref().map(cf_hash_element);
        let focused_subrole = focused
            .as_deref()
            .and_then(|elem| copy_ax_string(elem, "AXSubrole").ok());

        // Fail closed before reading any field text if secure input or AXSecureTextField is active.
        let field_value = if secure_event_input_enabled
            || focused_subrole.as_deref() == Some(crate::security::AX_SECURE_TEXT_FIELD_SUBROLE)
        {
            None
        } else {
            focused
                .as_deref()
                .and_then(|elem| copy_ax_string(elem, "AXValue").ok())
                .map(SensitiveText::new)
        };

        Ok(AxEditProbeSnapshot {
            secure_event_input_enabled,
            bundle_id: app.bundle_id,
            pid: app.pid,
            focused_element_hash,
            focused_subrole,
            field_value,
        })
    }
}

/// Real macOS [`FocusProbeBackend`] querying live security state and frontmost focus identity.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealFocusProbeBackend;

impl FocusProbeBackend for RealFocusProbeBackend {
    fn probe_security_and_focus(&self) -> MacOsResult<LiveFocusState> {
        let secure_event_input_enabled = is_secure_event_input_enabled();
        let app = query_frontmost_app()?;

        // SAFETY: `AXUIElement::new_application` takes a `pid_t` and returns a retained handle.
        let app_elem = unsafe { AXUIElement::new_application(app.pid) };
        // SAFETY: `app_elem` is valid; sets 250 ms timeout so probing never stalls injection.
        let _ =
            unsafe { app_elem.set_messaging_timeout(crate::context::AX_MESSAGING_TIMEOUT_SECS) };

        let focused = copy_ax_element(&app_elem, "AXFocusedUIElement").ok();
        let focused_subrole = focused
            .as_deref()
            .and_then(|elem| copy_ax_string(elem, "AXSubrole").ok());
        let focused_element_hash = focused.as_deref().map(cf_hash_element);
        let focused_window_hash = copy_ax_element(&app_elem, "AXFocusedWindow")
            .ok()
            .as_deref()
            .map(cf_hash_element);

        Ok(LiveFocusState {
            security: SecuritySignals {
                secure_event_input_enabled,
                focused_subrole,
                bundle_id: app.bundle_id.clone(),
            },
            focus: FocusSnapshot {
                bundle_id: app.bundle_id,
                pid: app.pid,
                focused_element_hash,
                focused_window_hash,
            },
        })
    }
}

/// Real macOS [`PasteboardBackend`] operating directly on `NSPasteboard` on the main thread
/// (bypassing `arboard` to preserve rich multi-UTI items and `nspasteboard.org` markers).
#[derive(Debug, Default, Clone, Copy)]
pub struct RealPasteboardBackend;

impl PasteboardBackend for RealPasteboardBackend {
    fn access_behavior(&self) -> PasteboardAccessBehavior {
        run_on_main_thread_or(PasteboardAccessBehavior::Unavailable, || {
            let pboard = NSPasteboard::generalPasteboard();
            // Runtime availability check: `accessBehavior` was added in macOS 15.4.
            if !pboard.respondsToSelector(sel!(accessBehavior)) {
                return PasteboardAccessBehavior::Unavailable;
            }
            match pboard.accessBehavior() {
                NSPasteboardAccessBehavior::Default => PasteboardAccessBehavior::Default,
                NSPasteboardAccessBehavior::Ask => PasteboardAccessBehavior::Ask,
                NSPasteboardAccessBehavior::AlwaysAllow => PasteboardAccessBehavior::AlwaysAllow,
                NSPasteboardAccessBehavior::AlwaysDeny => PasteboardAccessBehavior::AlwaysDeny,
                other => PasteboardAccessBehavior::Unknown(other.0),
            }
        })
    }

    fn change_count(&self) -> isize {
        run_on_main_thread_or(-1, || NSPasteboard::generalPasteboard().changeCount())
    }

    fn snapshot_items(&mut self) -> MacOsResult<PasteboardSnapshot> {
        run_on_main_thread_result("NSPasteboard.pasteboardItems", || {
            let pboard = NSPasteboard::generalPasteboard();
            let mut snapshot = PasteboardSnapshot::default();
            let Some(items) = pboard.pasteboardItems() else {
                return Ok(snapshot);
            };
            for item in items.iter() {
                let types = item.types();
                let uti_strings: Vec<String> = types.iter().map(|uti| uti.to_string()).collect();
                let uti_refs: Vec<&str> = uti_strings.iter().map(String::as_str).collect();
                // Skip remote Universal Clipboard / Handoff promises so Continuity network fetches
                // never block pasteboard snapshotting.
                if is_remote_handoff_pasteboard_item(&uti_refs) {
                    continue;
                }
                let mut representations = Vec::new();
                for (uti, uti_str) in types.iter().zip(uti_strings) {
                    if let Some(data) = item.dataForType(&uti) {
                        representations.push((uti_str, SensitiveBytes::new(data.to_vec())));
                    }
                }
                if !representations.is_empty() {
                    snapshot
                        .items
                        .push(PasteboardItemSnapshot { representations });
                }
            }
            Ok(snapshot)
        })
    }

    fn write_transient_string(
        &mut self,
        text: &str,
        markers: TransientMarkers,
    ) -> MacOsResult<isize> {
        let owned = Zeroizing::new(text.to_owned());
        run_on_main_thread_result("NSPasteboard.writeObjects", move || {
            let pboard = NSPasteboard::generalPasteboard();
            pboard.clearContents();

            let ns_text = NSString::from_str(&owned);
            let string_uti = NSString::from_str(NSPB_TYPE_STRING);

            if !markers.transient && !markers.auto_generated && !markers.concealed {
                let ok = pboard.setString_forType(&ns_text, &string_uti);
                drop(owned);
                if !ok {
                    return Err(MacOsError::PlatformApi {
                        api: "NSPasteboard::setString_forType",
                        reason: "failed to write plain UTF-8 clipboard string".to_owned(),
                    });
                }
                return Ok(pboard.changeCount());
            }

            let item = NSPasteboardItem::new();
            let ok = item.setString_forType(&ns_text, &string_uti);
            drop(owned);
            if !ok {
                return Err(MacOsError::PlatformApi {
                    api: "NSPasteboardItem::setString_forType",
                    reason: "failed to set UTF-8 string payload".to_owned(),
                });
            }
            attach_transient_markers(&item, markers);

            let writable: Retained<ProtocolObject<dyn NSPasteboardWriting>> =
                ProtocolObject::from_retained(item);
            let array = NSArray::from_retained_slice(&[writable]);
            if !pboard.writeObjects(&array) {
                return Err(MacOsError::PlatformApi {
                    api: "NSPasteboard::writeObjects",
                    reason: "failed to write transient pasteboard item".to_owned(),
                });
            }
            Ok(pboard.changeCount())
        })
    }

    fn restore_snapshot(
        &mut self,
        snapshot: &PasteboardSnapshot,
        markers: TransientMarkers,
    ) -> MacOsResult<()> {
        let cloned_items: Vec<Vec<(String, Zeroizing<Vec<u8>>)>> = snapshot
            .items
            .iter()
            .map(|item| {
                item.representations
                    .iter()
                    .map(|(uti, bytes)| (uti.clone(), Zeroizing::new(bytes.expose().to_vec())))
                    .collect()
            })
            .collect();

        run_on_main_thread_result("NSPasteboard.restore_snapshot", move || {
            let pboard = NSPasteboard::generalPasteboard();
            pboard.clearContents();

            let mut objects: Vec<Retained<ProtocolObject<dyn NSPasteboardWriting>>> =
                Vec::with_capacity(cloned_items.len());
            for reps in &cloned_items {
                let item = NSPasteboardItem::new();
                for (uti, bytes) in reps {
                    let ns_uti = NSString::from_str(uti);
                    let ns_data = NSData::with_bytes(bytes);
                    let _ = item.setData_forType(&ns_data, &ns_uti);
                }
                attach_transient_markers(&item, markers);
                objects.push(ProtocolObject::from_retained(item));
            }
            drop(cloned_items);
            if objects.is_empty() {
                return Ok(());
            }
            let array = NSArray::from_retained_slice(&objects);
            if !pboard.writeObjects(&array) {
                return Err(MacOsError::PlatformApi {
                    api: "NSPasteboard::writeObjects",
                    reason: "failed to restore multi-UTI pasteboard snapshot".to_owned(),
                });
            }
            Ok(())
        })
    }
}

fn attach_transient_markers(item: &NSPasteboardItem, markers: TransientMarkers) {
    let empty_data = NSData::with_bytes(&[]);
    if markers.transient {
        let uti = NSString::from_str(NSPB_TYPE_TRANSIENT);
        let _ = item.setData_forType(&empty_data, &uti);
    }
    if markers.auto_generated {
        let uti = NSString::from_str(NSPB_TYPE_AUTO_GENERATED);
        let _ = item.setData_forType(&empty_data, &uti);
    }
    if markers.concealed {
        let uti = NSString::from_str(NSPB_TYPE_CONCEALED);
        let _ = item.setData_forType(&empty_data, &uti);
    }
}

/// Real macOS [`KeyEventBackend`] using `UCKeyTranslate` and private `CGEventSource` synthetic events.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealKeyEventBackend;

fn post_synthetic_key_sequence(
    sequence: &[SyntheticKeyEvent],
    settle_delay: Duration,
    inter_event_pace: Duration,
) -> MacOsResult<()> {
    let ax_status = accessibility_status();
    if ax_status != AccessibilityStatus::Trusted {
        return Err(MacOsError::Accessibility { status: ax_status });
    }
    if !settle_delay.is_zero() {
        std::thread::sleep(settle_delay);
    }
    let source = CGEventSource::new(CGEventSourceStateID::Private).ok_or_else(|| {
        MacOsError::PlatformApi {
            api: "CGEventSourceCreate",
            reason: "failed to create private CGEventSource".to_owned(),
        }
    })?;

    for (idx, step) in sequence.iter().enumerate() {
        let event = CGEvent::new_keyboard_event(Some(&source), step.keycode, step.key_down)
            .ok_or_else(|| MacOsError::PlatformApi {
                api: "CGEventCreateKeyboardEvent",
                reason: format!(
                    "failed to create keyboard event for keycode {}",
                    step.keycode
                ),
            })?;
        CGEvent::set_flags(Some(&event), CGEventFlags(step.flags.bits()));
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&event));
        if !inter_event_pace.is_zero() && idx + 1 < sequence.len() {
            std::thread::sleep(inter_event_pace);
        }
    }
    Ok(())
}

impl KeyEventBackend for RealKeyEventBackend {
    fn resolve_v_keycode(&self) -> MacOsResult<u16> {
        resolve_active_v_keycode()
    }

    fn resolve_z_keycode(&self) -> MacOsResult<u16> {
        resolve_active_z_keycode()
    }

    fn post_cmd_v(&mut self, v_keycode: u16, settle_delay: Duration) -> MacOsResult<()> {
        let sequence = build_cmd_v_event_sequence(v_keycode);
        post_synthetic_key_sequence(&sequence, settle_delay, CMD_V_INTER_EVENT_PACE)
    }

    fn post_cmd_z(&mut self, z_keycode: u16, settle_delay: Duration) -> MacOsResult<()> {
        let sequence = build_cmd_z_event_sequence(z_keycode);
        post_synthetic_key_sequence(&sequence, settle_delay, CMD_V_INTER_EVENT_PACE)
    }

    fn post_backspaces(&mut self, count: usize, pace_delay: Duration) -> MacOsResult<()> {
        let sequence = build_backspace_event_sequence(count);
        if sequence.is_empty() {
            return Ok(());
        }
        post_synthetic_key_sequence(&sequence, Duration::ZERO, pace_delay)
    }

    fn post_shift_return(&mut self, settle_delay: Duration) -> MacOsResult<()> {
        let sequence = build_shift_return_event_sequence();
        post_synthetic_key_sequence(&sequence, settle_delay, CMD_V_INTER_EVENT_PACE)
    }

    fn post_unicode_chunks(
        &mut self,
        chunks: &[Vec<u16>],
        pace_delay: Duration,
    ) -> MacOsResult<()> {
        let ax_status = accessibility_status();
        if ax_status != AccessibilityStatus::Trusted {
            return Err(MacOsError::Accessibility { status: ax_status });
        }
        let source = CGEventSource::new(CGEventSourceStateID::Private).ok_or_else(|| {
            MacOsError::PlatformApi {
                api: "CGEventSourceCreate",
                reason: "failed to create private CGEventSource".to_owned(),
            }
        })?;

        for (idx, chunk) in chunks.iter().enumerate() {
            if chunk.is_empty() {
                continue;
            }
            for key_down in [true, false] {
                let event =
                    CGEvent::new_keyboard_event(Some(&source), 0, key_down).ok_or_else(|| {
                        MacOsError::PlatformApi {
                            api: "CGEventCreateKeyboardEvent",
                            reason: "failed to create Unicode keyboard event".to_owned(),
                        }
                    })?;
                // SAFETY: `chunk` is a valid non-empty UTF-16 slice whose length matches
                // `chunk.len()`; CoreGraphics copies the UTF-16 buffer immediately during the call.
                unsafe {
                    CGEvent::keyboard_set_unicode_string(
                        Some(&event),
                        chunk.len() as _,
                        chunk.as_ptr(),
                    );
                }
                CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&event));
            }
            if !pace_delay.is_zero() && idx + 1 < chunks.len() {
                std::thread::sleep(pace_delay);
            }
        }
        Ok(())
    }
}

/// Real macOS [`DirectAxBackend`] implementing conservative verified Direct-AX insertion for
/// allowlisted native AppKit targets only.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealDirectAxBackend;

impl DirectAxBackend for RealDirectAxBackend {
    fn try_direct_ax_insert(
        &mut self,
        bundle_id: &str,
        text: &str,
    ) -> MacOsResult<DirectAxOutcome> {
        if !is_direct_ax_allowlisted_bundle(bundle_id) {
            return Ok(DirectAxOutcome::FallbackRequired);
        }
        let app = query_frontmost_app()?;
        if !app.bundle_id.eq_ignore_ascii_case(bundle_id) {
            return Ok(DirectAxOutcome::FallbackRequired);
        }

        // SAFETY: `AXUIElement::new_application` takes a valid `pid_t` and returns a retained handle.
        let app_elem = unsafe { AXUIElement::new_application(app.pid) };
        // SAFETY: Sets 250 ms IPC timeout on valid `app_elem`.
        let _ =
            unsafe { app_elem.set_messaging_timeout(crate::context::AX_MESSAGING_TIMEOUT_SECS) };

        let Ok(focused) = copy_ax_element(&app_elem, "AXFocusedUIElement") else {
            return Ok(DirectAxOutcome::FallbackRequired);
        };

        let attr = CFString::from_static_str("AXSelectedText");
        let mut settable: u8 = 0;
        // SAFETY: `settable` is a valid initialized stack `Boolean` out-parameter.
        let check_err =
            unsafe { focused.is_attribute_settable(&attr, NonNull::from(&mut settable)) };
        if check_err != AXError::Success || settable == 0 {
            return Ok(DirectAxOutcome::FallbackRequired);
        }

        let before_range = copy_ax_range(&focused, "AXSelectedTextRange").ok();
        let before_chars = copy_ax_usize(&focused, "AXNumberOfCharacters").ok();
        let before_selected = copy_ax_string(&focused, "AXSelectedText").ok();

        let cf_text = CFString::from_str(text);
        // SAFETY: `focused` is a valid retained `AXUIElement` and `cf_text` is a valid `CFType`.
        let write_err = unsafe { focused.set_attribute_value(&attr, cf_text.as_ref()) };
        if write_err != AXError::Success {
            return Ok(DirectAxOutcome::FallbackRequired);
        }

        // Verify actual mutation by re-reading AX range, character count, or replaced selection
        // text (never trust Success blindly, and avoid double-pasting on same-length replacements).
        let after_range = copy_ax_range(&focused, "AXSelectedTextRange").ok();
        let after_chars = copy_ax_usize(&focused, "AXNumberOfCharacters").ok();
        let after_selected = copy_ax_string(&focused, "AXSelectedText").ok();

        let range_moved = match (before_range, after_range) {
            (Some((b_loc, b_len)), Some((a_loc, a_len))) => a_loc != b_loc || a_len != b_len,
            _ => false,
        };
        let chars_changed = match (before_chars, after_chars) {
            (Some(b), Some(a)) => a != b,
            _ => false,
        };
        let selection_replaced = match (before_selected.as_deref(), after_selected.as_deref()) {
            (Some(before), Some(after)) => before != after && after == text,
            _ => false,
        };

        if range_moved || chars_changed || selection_replaced {
            Ok(DirectAxOutcome::Verified)
        } else {
            Ok(DirectAxOutcome::FallbackRequired)
        }
    }
}

fn set_ax_bool(elem: &AXUIElement, attr_name: &str, value: bool) {
    let attr = CFString::from_str(attr_name);
    let cf_bool = CFBoolean::new(value);
    // SAFETY: `elem` is a valid retained `AXUIElement` and `cf_bool` is a static `CFBoolean`.
    let _ = unsafe { elem.set_attribute_value(&attr, cf_bool.as_ref()) };
}

fn copy_ax_value(elem: &AXUIElement, attr_name: &str) -> Result<CFRetained<CFType>, AXError> {
    let attr = CFString::from_str(attr_name);
    let mut raw: *const CFType = ptr::null();
    // SAFETY: `raw` is a valid stack out-pointer; on `AXError::Success`, `AXUIElementCopyAttributeValue`
    // returns an owned (+1 retained) `CFTypeRef`.
    let err = unsafe { elem.copy_attribute_value(&attr, NonNull::from(&mut raw)) };
    if err != AXError::Success {
        return Err(err);
    }
    let Some(non_null) = NonNull::new(raw as *mut CFType) else {
        return Err(AXError::NoValue);
    };
    // SAFETY: `non_null` is owned (+1) per CoreFoundation Copy rule.
    Ok(unsafe { CFRetained::from_raw(non_null) })
}

fn copy_ax_element(
    elem: &AXUIElement,
    attr_name: &str,
) -> Result<CFRetained<AXUIElement>, AXError> {
    let val = copy_ax_value(elem, attr_name)?;
    val.downcast::<AXUIElement>()
        .map_err(|_| AXError::IllegalArgument)
}

fn copy_ax_string(elem: &AXUIElement, attr_name: &str) -> Result<String, AXError> {
    let val = copy_ax_value(elem, attr_name)?;
    let cf_str = val
        .downcast_ref::<CFString>()
        .ok_or(AXError::IllegalArgument)?;
    Ok(cf_str.to_string())
}

fn copy_ax_usize(elem: &AXUIElement, attr_name: &str) -> Result<usize, AXError> {
    let val = copy_ax_value(elem, attr_name)?;
    let cf_num = val
        .downcast_ref::<CFNumber>()
        .ok_or(AXError::IllegalArgument)?;
    let signed = cf_num.as_i64().ok_or(AXError::IllegalArgument)?;
    usize::try_from(signed).map_err(|_| AXError::IllegalArgument)
}

fn copy_ax_range(elem: &AXUIElement, attr_name: &str) -> Result<(usize, usize), AXError> {
    let val = copy_ax_value(elem, attr_name)?;
    let ax_val = val
        .downcast_ref::<AXValue>()
        .ok_or(AXError::IllegalArgument)?;
    let mut range = CFRange {
        location: 0,
        length: 0,
    };
    // SAFETY: `range` is a valid stack `CFRange` matching `AXValueType::CFRange`.
    let ok = unsafe {
        ax_val.value(
            AXValueType::CFRange,
            NonNull::from(&mut range).cast::<c_void>(),
        )
    };
    if !ok {
        return Err(AXError::IllegalArgument);
    }
    let loc = usize::try_from(range.location).map_err(|_| AXError::IllegalArgument)?;
    let len = usize::try_from(range.length).map_err(|_| AXError::IllegalArgument)?;
    Ok((loc, len))
}

fn copy_ax_string_for_range(
    elem: &AXUIElement,
    location: usize,
    length: usize,
) -> Result<String, AXError> {
    let cf_loc = isize::try_from(location).map_err(|_| AXError::IllegalArgument)?;
    let cf_len = isize::try_from(length).map_err(|_| AXError::IllegalArgument)?;
    let range = CFRange {
        location: cf_loc,
        length: cf_len,
    };
    // SAFETY: `range` is a valid initialized `CFRange` passed to `AXValueCreate(kAXValueTypeCFRange, ...)`.
    let ax_range =
        unsafe { AXValue::new(AXValueType::CFRange, NonNull::from(&range).cast::<c_void>()) }
            .ok_or(AXError::Failure)?;

    let attr = CFString::from_static_str("AXStringForRange");
    let mut raw: *const CFType = ptr::null();
    // SAFETY: `raw` is a valid stack out-pointer; on `AXError::Success`,
    // `AXUIElementCopyParameterizedAttributeValue` returns an owned (+1) `CFTypeRef`.
    let err = unsafe {
        elem.copy_parameterized_attribute_value(&attr, ax_range.as_ref(), NonNull::from(&mut raw))
    };
    if err != AXError::Success {
        return Err(err);
    }
    let Some(non_null) = NonNull::new(raw as *mut CFType) else {
        return Err(AXError::NoValue);
    };
    // SAFETY: `non_null` is owned (+1) per CoreFoundation Copy rule.
    let val = unsafe { CFRetained::from_raw(non_null) };
    let cf_str = val
        .downcast_ref::<CFString>()
        .ok_or(AXError::IllegalArgument)?;
    Ok(cf_str.to_string())
}

fn cf_hash_element(elem: &AXUIElement) -> u64 {
    let cf_ref: &CFType = elem.as_ref();
    // SAFETY: `cf_ref` is a valid non-null `CFType` reference.
    (unsafe { CFHash(cf_ref as *const CFType) }) as u64
}

/// Walks up at most 16 `AXParent` ancestors from `focused` looking for an `AXWebArea` and
/// extracts ONLY its lowercase hostname from `AXURL` (never path, query, or fragment).
fn extract_browser_host_from_ancestors(focused: &AXUIElement) -> Option<String> {
    let mut current: Option<CFRetained<AXUIElement>> = None;
    for depth in 0..16 {
        let elem: &AXUIElement = if depth == 0 {
            focused
        } else {
            current.as_deref()?
        };
        if let Ok(role) = copy_ax_string(elem, "AXRole")
            && role == "AXWebArea"
            && let Some(raw_url) = copy_ax_url_string(elem, "AXURL")
        {
            return extract_hostname_only(&raw_url);
        }
        current = copy_ax_element(elem, "AXParent").ok();
    }
    None
}

fn copy_ax_url_string(elem: &AXUIElement, attr_name: &str) -> Option<String> {
    let val = copy_ax_value(elem, attr_name).ok()?;
    if let Some(cf_url) = val.downcast_ref::<CFURL>() {
        return Some(cf_url.string().to_string());
    }
    if let Some(cf_str) = val.downcast_ref::<CFString>() {
        return Some(cf_str.to_string());
    }
    None
}

/// Extracts ONLY the lowercase hostname from an HTTP(S) URL string, stripping scheme, userinfo,
/// port, path, query, and fragment so sensitive URL paths never leave the AX extractor.
pub(crate) fn extract_hostname_only(raw_url: &str) -> Option<String> {
    let trimmed = raw_url.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let host = host_port.split(':').next().unwrap_or("").trim();
    if host.is_empty()
        || host.len() > 253
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    {
        return None;
    }
    Some(host.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use crate::security::is_terminal_bundle;

    use super::{
        MAX_UNBUNDLED_NAME_LEN, MicrophoneTccStatus, extract_hostname_only,
        parse_av_authorization_status, resolve_frontmost_bundle_id,
    };

    #[test]
    fn extract_hostname_only_strips_paths_queries_ports_and_userinfo() {
        assert_eq!(
            extract_hostname_only("https://Mail.Google.com:443/mail/u/0/#inbox?secret=123"),
            Some("mail.google.com".to_owned())
        );
        assert_eq!(
            extract_hostname_only("http://user:pass@github.com/org/repo"),
            Some("github.com".to_owned())
        );
        assert_eq!(extract_hostname_only("file:///etc/passwd"), None);
    }

    #[test]
    fn resolve_frontmost_bundle_id_keeps_trimmed_bundled_identifier() {
        assert_eq!(
            resolve_frontmost_bundle_id(
                Some("  com.apple.Notes  "),
                Some("Notes"),
                Some("owo-mux"),
                1234,
            ),
            "com.apple.Notes"
        );
    }

    #[test]
    fn resolve_frontmost_bundle_id_maps_unbundled_owo_mux_to_canonical_terminal_bundle() {
        let from_exec = resolve_frontmost_bundle_id(None, Some("Terminal"), Some("owo-mux"), 100);
        assert_eq!(from_exec, "dev.constdecimalserrno.owo-mux");
        assert!(is_terminal_bundle(&from_exec));

        let from_localized = resolve_frontmost_bundle_id(Some("   "), Some("OwO Mux"), None, 101);
        assert_eq!(from_localized, "dev.constdecimalserrno.owo-mux");
        assert!(is_terminal_bundle(&from_localized));
    }

    #[test]
    fn resolve_frontmost_bundle_id_sanitizes_unbundled_binary_names() {
        assert_eq!(
            resolve_frontmost_bundle_id(None, Some("Ignored Name"), Some("My Cool App!"), 7),
            "unbundled.my-cool-app"
        );
        assert_eq!(
            resolve_frontmost_bundle_id(None, Some("..Custom_Tool 2.0--"), None, 8),
            "unbundled.custom_tool-2.0"
        );
        assert_eq!(
            resolve_frontmost_bundle_id(None, Some("Fallback App"), Some("!!!"), 9),
            "unbundled.fallback-app"
        );
    }

    #[test]
    fn resolve_frontmost_bundle_id_falls_back_to_pid_when_names_missing_or_empty() {
        assert_eq!(
            resolve_frontmost_bundle_id(None, None, None, 42),
            "unbundled.pid-42"
        );
        assert_eq!(
            resolve_frontmost_bundle_id(Some(""), Some("   "), Some("!!!"), 42),
            "unbundled.pid-42"
        );
    }

    #[test]
    fn resolve_frontmost_bundle_id_bounds_long_unbundled_names() {
        let long_name = format!("{}suffix", "a".repeat(80));
        let resolved = resolve_frontmost_bundle_id(None, None, Some(&long_name), 99);
        let Some(suffix) = resolved.strip_prefix("unbundled.") else {
            assert_eq!(resolved, "unbundled.<bounded>");
            return;
        };
        assert_eq!(suffix.len(), MAX_UNBUNDLED_NAME_LEN);
        assert!(suffix.chars().all(|c| c == 'a'));

        let trailing_dash_at_cap = format!("{} b", "a".repeat(MAX_UNBUNDLED_NAME_LEN - 1));
        let resolved_cap = resolve_frontmost_bundle_id(None, None, Some(&trailing_dash_at_cap), 99);
        let Some(cap_suffix) = resolved_cap.strip_prefix("unbundled.") else {
            assert_eq!(resolved_cap, "unbundled.<bounded>");
            return;
        };
        assert!(cap_suffix.len() <= MAX_UNBUNDLED_NAME_LEN);
        assert!(!cap_suffix.ends_with('-'));
    }

    #[test]
    fn parse_av_authorization_status_maps_all_cases() {
        assert_eq!(
            parse_av_authorization_status(0),
            MicrophoneTccStatus::NotDetermined
        );
        assert_eq!(
            parse_av_authorization_status(1),
            MicrophoneTccStatus::Denied
        );
        assert_eq!(
            parse_av_authorization_status(2),
            MicrophoneTccStatus::Denied
        );
        assert_eq!(
            parse_av_authorization_status(3),
            MicrophoneTccStatus::Granted
        );
        assert_eq!(
            parse_av_authorization_status(99),
            MicrophoneTccStatus::NotDetermined
        );
    }
}
