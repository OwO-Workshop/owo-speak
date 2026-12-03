# OS-Level System Integration Research: Native Rust Local Dictation App

**Target:** macOS 15 (Sequoia) / macOS 26 (Tahoe) primary; Linux (Wayland/X11) and Windows cross-platform notes.  
**Core Rust Apple Stack Recommendation:** Standardize on the **`objc2`** crate family (`objc2 0.6` + `objc2-foundation`, `objc2-core-foundation`, `objc2-app-kit`, `objc2-core-graphics`, `objc2-application-services`, `objc2-quartz-core`, `objc2-io-kit` `0.3.x`) rather than legacy `cocoa`/`core-graphics`/`accessibility-sys`, plus `enigo` / `arboard` only on non-macOS targets (or bypassed on macOS where they hit hard limitations).

---

## 1. Global Low-Latency Hotkeys (Hold-to-Talk, `Fn`/Globe & Modifier-Only Keys)

### API Comparison on macOS

| Mechanism | Hold-to-Talk (`Fn`/Globe & Modifiers) | Can Swallow Events? | Latency | TCC Permission Required | Verdict |
|---|---|---|---|---|---|
| **`CGEventTap` (`kCGEventTapOptionDefault`)** | Yes via `kCGEventFlagsChanged` (`keyCode == 63` / `0x3F`, `kCGEventFlagMaskSecondaryFn`) | **Yes** (return `NULL` from callback) | Sub-ms (in WindowServer path) | **Accessibility** (`kTCCServiceAccessibility`); `AXIsProcessTrustedWithOptions` | **Primary recommendation** (needed anyway for AX context + synthetic Cmd+V) |
| **`CGEventTap` (`kCGEventTapOptionListenOnly`)** | Yes via `kCGEventFlagsChanged` | **No** (read-only) | Sub-ms | **Input Monitoring** (`kTCCServiceListenEvent`); `CGPreflightListenEventAccess` / `CGRequestListenEventAccess` | Good only if you never swallow keys and never use AX/event posting |
| **`NSEvent::addGlobalMonitorForEventsMatchingMask`** | Modifiers/Fn partially visible via `FlagsChanged` | **No** (async copy only; return value ignored) | Low (async AppKit dispatch) | Accessibility / Input Monitoring | **Avoid** for hold-to-talk; cannot swallow events, misses events when own app is active unless paired with `addLocalMonitorForEvents` |
| **`IOHIDManager` (`objc2-io-kit`)** | Raw hardware `Fn` on Apple keyboards: `kHIDPage_AppleVendorTopCase` (`0x00FF`), `kHIDUsage_AV_TopCase_KeyboardFn` (`0x0003`); value `1`/`0` | **No** (observe-only unless using `kIOHIDOptionsTypeSeizeDevice`, which hijacks the whole keyboard) | Lowest (kernel HID) | **Input Monitoring** | **Secondary/fallback** only for distinguishing physical Apple `Fn` vs synthetic/Fn-remapped chords; breaks on 3rd-party keyboards whose `Fn` is firmware-internal |
| **Carbon `RegisterEventHotKey`** (`global-hotkey` crate) | **No** — cannot bind standalone modifiers or `Fn`/Globe | Yes (for chorded hotkeys) | Low | None (works even in sandbox) | **Not viable** for `Fn`/modifier-only hold-to-talk |

### Critical macOS `Fn` / Globe Key Gotchas
1. **macOS intercepts `Fn`/Globe below `CGEventTap`:** Even when a `CGEventTap` returns `NULL` for `keyCode == 63` (`kVK_Function`), WindowServer/IOHID still fires macOS's native Globe action (Emoji & Symbols, Input Source switcher, or Apple Dictation) on quick taps or holds.
   - **Fix:** Inspect `com.apple.HIToolbox` -> `AppleFnUsageType` (`0` = Do Nothing, `1` = Change Input Source, `2` = Show Emoji & Symbols, `3` = Start Dictation). Surface a clear onboarding banner when the user picks `Fn`/Globe and `AppleFnUsageType != 0`, offering to link to System Settings or set `AppleFnUsageType = 0` via `CFPreferencesSetAppValue` + `CFPreferencesAppSynchronize` (with explicit user consent).
2. **Third-party keyboards:** External mechanical/Bluetooth keyboards (Keychron, Logitech, etc.) typically handle `Fn` purely in keyboard firmware and never emit `kHIDUsage_AV_TopCase_KeyboardFn` (`0x00FF`/`0x0003`) or `keyCode 63`. Always support alternative modifier-only defaults (e.g., Right Option `kVK_RightOption = 61`, Right Command `54`, or double-tap/chord).
3. **Tap auto-disable timeout:** If your `CGEventTap` callback blocks (locks, allocation stalls, audio init), macOS sends `kCGEventTapDisabledByTimeout` (`0xFFFFFFFE`) or `kCGEventTapDisabledByUserInput` (`0xFFFFFFFF`) and silently stops delivering events.
   - **Rule:** Run the tap on a dedicated thread with its own `CFRunLoop`, do zero blocking work in the callback (push a tiny enum over a lock-free channel like `crossbeam-channel`), and immediately call `CGEventTapEnable(tap, true)` on `TapDisabledByTimeout`.
4. **macOS 15 Sequoia / 26 Tahoe TCC quirks:**
   - **App Sandbox must be disabled** for `CGEventTap` + `AXUIElement` + synthetic `CGEventPost`.
   - **Code-signature invalidation:** Rebuilding with an ad-hoc signature (`-`) invalidates TCC entries even though System Settings still displays the toggle as ON. Sign dev builds with a stable local certificate or Apple Development cert, and detect dead taps (e.g., `CGEventTapCreate` returning `NULL` despite stale `AXIsProcessTrusted() == true`, which lags after revocation on Sequoia).
   - If you request Accessibility (required for active tap, AX context, and synthetic Cmd+V), **Accessibility covers `CGEventTapCreate` with `DefaultTap`**, avoiding a double permission wall with Input Monitoring—*unless* you also open `IOHIDManager`, which forces a separate Input Monitoring grant.

### Rust Crates & Open-Source Reference Implementations
- **Recommended on macOS:** Direct **`objc2-core-graphics`** (`CGEventTapCreate`, `CGEventTapEnable`, `CGEventType::FlagsChanged`, `CGEventFlags::MaskSecondaryFn`, `CGEventField::KeyboardEventKeycode`) + **`objc2-core-foundation`** (`CFMachPortCreateRunLoopSource`, `CFRunLoopAddSource`, `CFRunLoopRun`).
- **Avoid `rdev` on macOS GUI apps:** Known issues with missing/inconsistent `flagsChanged` & `Fn` mapping, silent permission failures, and main-thread/AppKit segfaults in GUI/Tauri runtimes.
- **Reference crate:** [`handy-keys`](https://crates.io/crates/handy-keys) (extracted from [`cjpais/Handy`](https://github.com/cjpais/Handy)) implements cross-platform modifier-only hotkeys (macOS `CGEventTap`, Windows `WH_KEYBOARD_LL`, Linux `evdev`).

### Cross-Platform Notes (Hotkeys)
- **Linux Wayland:** Compositors intentionally forbid global grabs. Two options:
  1. **Standard/sandboxed:** `xdg-desktop-portal` `org.freedesktop.portal.GlobalShortcuts` via **`ashpd`** / **`zbus`** (compositor-managed; note: hold-to-talk release events (`Deactivated` signal) vary by portal/compositor support, and modifier-only binds are often disallowed by GNOME/KDE UI).
  2. **Reliable push-to-talk (used by `handy-keys`):** Read `/dev/input/event*` via **`evdev`** crate (works identically on Wayland, X11, TTY; requires user in `input` group; observe-only, cannot swallow).
- **Linux X11:** `XGrabKey` / XInput2 (`x11rb` crate).
- **Windows:** `SetWindowsHookExW(WH_KEYBOARD_LL, ...)` via **`windows`** / **`windows-sys`** on a dedicated thread running a Win32 `GetMessageW` loop. Supports modifier-only hold-to-talk and swallowing (return non-zero instead of `CallNextHookEx`). Must return fast or Windows silently unhooks it (`LowLevelHooksTimeout`).

---

## 2. Safe, Local-Only Context Awareness (No Screenshots / No Screen Recording Permission)

### Core macOS Architecture (Accessibility-Only)
Never use `CGWindowListCopyWindowInfo` for `kCGWindowName` — since macOS 10.15 it returns `nil` for other apps without **Screen Recording** (`kTCCServiceScreenCapture`) permission. Everything needed is available via `NSWorkspace` + `AXUIElement` under the **Accessibility** permission you already have:

1. **Active App Metadata (zero permissions needed):**
   - `NSWorkspace::sharedWorkspace().frontmostApplication()` -> `bundleIdentifier()`, `localizedName()`, `processIdentifier()` (`pid_t`).
2. **App & Focused Element Handles (`objc2-application-services`):**
   - Create app handle: `AXUIElementCreateApplication(pid)` (or `AXUIElementCreateSystemWide()` -> `kAXFocusedApplicationAttribute`).
   - **Mandatory hang protection:** Call `AXUIElementSetMessagingTimeout(app_elem, 0.25)` (250ms) and execute all AX IPC on a dedicated background worker thread/queue (never the UI/hotkey thread). Track `kAXErrorCannotComplete` per-PID with a short backoff cache so a beachballing app never stalls dictation start.
3. **Attributes to Query:**
   - **Window title:** `app_elem` -> `kAXFocusedWindowAttribute` -> `kAXTitleAttribute` (plus `kAXDocumentAttribute` for file URL/path in Xcode, Finder, native editors).
   - **Focused UI element:** `app_elem` -> `kAXFocusedUIElementAttribute` (returns focused text field/area/web area).
   - **Role / Subrole / Placeholder:** `kAXRoleAttribute` (e.g., `AXTextField`, `AXTextArea`, `AXWebArea`, `AXComboBox`), `kAXSubroleAttribute` (**critical safety check:** `AXSecureTextField` -> skip reading/logging context for password fields!), `kAXPlaceholderValueAttribute`, `kAXDescriptionAttribute`.
   - **Selected text:** `kAXSelectedTextAttribute`.
   - **Surrounding cursor text (bounded, safe, fast):**
     1. Read `kAXSelectedTextRangeAttribute` -> `AXValue` of type `kAXValueTypeCFRange` (`location`, `length`).
     2. Compute a clamped window around `location` (e.g., `[location.saturating_sub(500), min(num_chars, location + length + 200)]`, checking `kAXNumberOfCharactersAttribute`).
     3. Query **`kAXStringForRangeParameterizedAttribute`** with that `CFRange` via `AXUIElementCopyParameterizedAttributeValue`. **Prefer this over `kAXValueAttribute`**, which copies the entire document buffer and can stall on large files/emails. Fall back to `kAXValueAttribute` + UTF-16 slicing only if the parameterized attribute returns `kAXErrorAttributeUnsupported`.

### Electron, Chromium, Chrome & VS Code Limitations
- **Lazy AX trees:** Chromium/Electron apps do not populate their Blink->NSAccessibility tree until VoiceOver or an explicit trigger activates it.
  - **Trigger attributes (set `kCFBooleanTrue` on `app_elem`):**
    - `AXManualAccessibility` — Electron's dedicated trigger (`app.accessibilitySupportEnabled` bridge).
    - `AXEnhancedUserInterface` — Chromium/Chrome/Firefox/VoiceOver compatibility flag.
  - **Caveats:** Enabling these incurs a brief async delay before the tree populates (first query may need a short retry), and leaving `AXEnhancedUserInterface` enabled can occasionally introduce scroll/animation overhead in large Electron apps; some apps (like window managers) only set it on-demand.
- **VS Code (Monaco) & Web Rich-Text Editors (Notion, Slack, Google Docs):**
  - Monaco virtualizes lines and renders via custom DOM layers; `kAXSelectedTextRangeAttribute` and `kAXStringForRangeParameterizedAttribute` frequently report only visible lines, drift by ±1 char around leading whitespace/newlines, or return `kAXErrorAttributeUnsupported`.
  - Google Docs (Canvas rendering) and complex `contentEditable` editors (ProseMirror/Draft.js/Lexical) often expose partial or stale AX text ranges. Treat AX text extraction as **best-effort enrichment** with graceful fallback to `(bundle_id, window_title, role)` only.

### Terminal Emulator Support Matrix (macOS)

| Terminal | Rendering Engine | `kAXValue` | `kAXSelectedText` | Caret / `AXSelectedTextRange` | Notes |
|---|---|---|---|---|---|
| **Terminal.app** | AppKit (`NSTextView`) | Yes | Yes | Yes | Full native AX support |
| **iTerm2** | Custom Cocoa + `NSAccessibility` | Yes | Yes | Yes (mostly reliable) | Explicitly implements `NSAccessibilityProtocol` for grid/selection |
| **Ghostty** | Native SwiftUI/AppKit chrome + Zig GPU surface | Partial/Yes (v1.2+) | Partial / evolving | Limited (`AXSelectedTextRange` gaps) | Active upstream work; basic text value works, fine-grained range/caret inconsistent across builds |
| **Alacritty** | Pure Rust OpenGL/Metal (`winit`) | No | No | No | Intentionally omits AX text grid; Vi-mode selection is purely internal |

*Security note:* Never use simulated `Cmd+C` as a silent background context scraper in terminals — in terminals `Cmd+C` can copy or (if mis-mapped) disrupt selection, and reading the clipboard triggers macOS 15.4+/26 Pasteboard Privacy alerts.

### Rust Crates & Cross-Platform Notes (Context Awareness)
- **macOS:** **`objc2-application-services`** (includes `AXUIElement`, `AXValue`, `AXError`, `AXUIElementCreateApplication`, `AXUIElementCopyAttributeValue`, `AXUIElementCopyParameterizedAttributeValue`, `AXUIElementSetMessagingTimeout`, `AXIsProcessTrustedWithOptions`) + **`objc2-app-kit`** (`NSWorkspace`, `NSRunningApplication`).
- **Linux:** **`atspi`** crate (pure Rust over `zbus` D-Bus AT-SPI2). Subscribe to focus events or traverse desktop -> active app -> focused accessible -> `org.a11y.atspi.Text` (`get_text`, `get_selection`, `caret_offset`). Requires AT-SPI2 enabled in session; Wayland compositors restrict arbitrary active-window queries outside AT-SPI2.
- **Windows:** **`uiautomation`** crate (or raw `windows::Win32::UI::Accessibility`). Call `GetFocusedElement()` -> query `IUIAutomationTextPattern` / `TextPattern2` (`GetSelection()`, `GetCaretRange()`, `ExpandToEnclosingUnit()`) with fallback to `ValuePattern`. Also get foreground HWND via `GetForegroundWindow()` + `GetWindowTextW` + `QueryFullProcessImageNameW`.

---

## 3. Universal Text Injection Reliability

### Strategy Comparison (macOS)

| Method | Compatibility | Speed (long text) | Undo (`Cmd+Z`) | Clipboard Side Effects | Failure Modes |
|---|---|---|---|---|---|
| **1. Direct AX (`AXUIElementSetAttributeValue` on `kAXSelectedTextAttribute`)** | Native AppKit (`NSTextView`, Notes, Mail, Safari inputs, Terminal.app? No—read-only) | Instant | Native atomic undo | **Zero** (no clipboard touch, no Pasteboard Privacy prompt!) | Fails or silently no-ops (`kAXErrorSuccess` with no visual update!) in Chrome, Electron (VS Code/Slack/Notion), terminals, JetBrains/Java, games |
| **2. Clipboard Save -> Write -> Synthetic `Cmd+V` -> Delayed Restore** | **~98%+ of all macOS apps** (native, Electron, Chrome, terminals, JetBrains) | Instant (single paste op) | Single atomic undo | Touches `NSPasteboard` (requires careful rich-type preservation + transient flags + macOS 15.4+/26 privacy handling) | Timing race if restore runs before target app reads pasteboard; Dvorak/non-QWERTY keycode mismatch; stuck `Cmd` modifier if `CGEvent` sequence is sloppy |
| **3. `CGEventKeyboardSetUnicodeString`** | Broad (no clipboard needed), works in many terminals | Slow for long text (needs per-char pacing) | Per-character undo (awful UX) | Zero | **~20 UTF-16 code unit truncation limit** per event; Electron/Chromium drops or duplicates multi-char payloads; breaks on surrogate pairs (emoji) if split naively; drops chars under fast burst without ~2–5ms sleep |

### Recommended Hybrid Injection Pipeline (macOS)
Open-source leaders (`VoiceInk`, `Handy`, `Hex`) converge on **Clipboard + Synthetic `Cmd+V`** as the primary universal path, optionally with a fast-path or fallback:
1. **Optional Direct-AX Fast Path (conservative allowlist only):** Only attempt `AXUIElementSetAttributeValue(focused, kAXSelectedTextAttribute, text)` when `AXUIElementIsAttributeSettable` returns `true` **and** the app is known-reliable native AppKit (or verify insertion by re-reading `kAXSelectedTextRangeAttribute` / `kAXNumberOfCharactersAttribute`). Never trust `kAXErrorSuccess` blindly in Electron/Chromium.
2. **Primary Universal Path — Bulletproof Pasteboard + `Cmd+V`:**
   - **Bypass `arboard` on macOS:** `arboard` only preserves plain text/image (destroys rich HTML/RTF/file-URL/Figma/Keynote clipboard items) and cannot attach custom UTI markers like `org.nspasteboard.TransientType`. Use **`objc2-app-kit`** `NSPasteboard` directly on the **main thread** (or serialized queue; `NSPasteboard` is not thread-safe).
   - **Rich pasteboard snapshot:** Iterate `pboard.pasteboardItems()` and for each `NSPasteboardItem`, copy `(type_uti, item.dataForType(type))` for all `item.types()`. Watch out for Universal Clipboard / Handoff lazy-promised items — guard against `nil` data and consider a timeout/skip if a remote Handoff fetch would block.
   - **macOS 15.4+ / 26 Tahoe Pasteboard Privacy (`NSPasteboard.AccessBehavior`):** Reading `pasteboardItems()` to save the user's previous clipboard counts as a programmatic read and will trigger macOS's pasteboard permission prompt unless the user sets your app to "Always Allow" in System Settings!
     - Inspect `pboard.accessBehavior()` on macOS 15.4+; during onboarding (or when `accessBehavior == .ask`), explain why clipboard-restore needs "Always Allow" (and offer a "Don't restore clipboard" privacy toggle that only *writes* without reading).
   - **Suppress clipboard managers (Raycast, Maccy, Paste, Alfred):** When writing the dictated text *and* when restoring the old clipboard, write an `NSPasteboardItem` containing both `NSPasteboardTypeString` and empty `NSData` for:
     - `org.nspasteboard.TransientType`
     - `org.nspasteboard.AutoGeneratedType`
     - *(Optionally `com.agilebits.onepassword` / `org.nspasteboard.ConcealedType` only if strictly needed, though `TransientType` + `AutoGeneratedType` is the standard `nspasteboard.org` contract honored by Raycast & Maccy.)*
   - **Record `written_change_count = pboard.changeCount()`** immediately after writing.
   - **Post clean, layout-aware synthetic `Cmd+V`:**
     - **Layout-aware keycode:** `kVK_ANSI_V` (`0x09`) is physical position-based. It works on QWERTY and Colemak (Colemak keeps `V` on `0x09`), **but sends `Cmd+K` on Dvorak** (where `V` is on `kVK_ANSI_Period`). Dynamically resolve the virtual keycode for `'v'` via `TISCopyCurrentKeyboardLayoutInputSource` + `UCKeyTranslate` (cached per input-source change notification, on the main thread!).
     - **Avoid stuck modifiers & modifier leakage:** Wait briefly (~15–30ms) after the user releases the hold-to-talk modifier key, or use `CGEventSourceCreate(kCGEventSourceStatePrivate)` **and** explicitly post all 4 events in order with explicit flags:
       1. `Cmd` down (`keyCode = 55`, `flags = MaskCommand`)
       2. `V` down (`v_keycode`, `flags = MaskCommand`)
       3. `V` up (`v_keycode`, `flags = MaskCommand`)
       4. `Cmd` up (`keyCode = 55`, `flags = 0` — **critical** to prevent stuck Command!)
     - Alternative fallback (used by `VoiceInk` in tricky apps): trigger menu bar `"Edit" -> "Paste"` via `AXUIElementPerformAction(paste_menu_item, kAXPressAction)`.
   - **Delayed, guarded restore:** Wait **150–300ms** (Electron/Chromium/Java apps read the pasteboard asynchronously after receiving `Cmd+V`; 50ms is too short under load). Before restoring, verify `pboard.changeCount() == written_change_count`. If it changed (user copied something or Universal Clipboard synced), **abort restore** so you never clobber new user data.
3. **Fallback Mode (Short text / Clipboard-disabled mode):** Chunked `CGEventKeyboardSetUnicodeString` — split by UTF-16 code units keeping surrogate pairs intact, **1 grapheme / ≤10 UTF-16 units per event** (never >20), `keyDown` + `keyUp` with `2–5ms` sleep between events.

### Cross-Platform Notes (Text Injection)
- **Linux Wayland:**
  - Modern standard: **`libei`** / **`reis`** crate (via XDG `RemoteDesktop` portal or compositor `eis` socket) or **`eitype`**.
  - wlroots/Hyprland/Sway: `zwp_virtual_keyboard_v1` (`wtype`).
  - Universal fallback: `uinput` daemon (`ydotool` / `evdev` virtual device).
  - Clipboard: `wl-clipboard-rs` (note: Wayland clipboard requires the app to stay alive or own a focused/data-control surface like `zwlr_data_control_v1` to serve paste requests). Also note Linux terminals use **`Ctrl+Shift+V`** rather than `Ctrl+V`!
- **Linux X11:** `enigo` (XTest) or `x11rb` XTest + `arboard` / `x11-clipboard`.
- **Windows:**
  - Short/medium text: `SendInput` with `KEYEVENTF_UNICODE` (`INPUT_KEYBOARD`, UTF-16 code units in `wScan` — works reliably in almost all Win32/UWP/Electron apps without touching the clipboard, though slow for multi-paragraph paste).
  - Long text / clipboard paste: Save/write/restore via Win32 clipboard + `SendInput` `Ctrl+V`. Prevent polluting Windows Clipboard History & Cloud Clipboard by registering and writing:
    - `ExcludeClipboardContentFromMonitorProcessing` (any data)
    - `CanIncludeInClipboardHistory` (`DWORD(0)`)
    - `CanUploadToCloudClipboard` (`DWORD(0)`)

---

## 4. Non-Activating Floating HUD Overlay in Rust (Wispr-Style Pill/Waveform)

### The Exact AppKit Contract for a Zero-Focus-Stealing macOS HUD
To float over full-screen apps, across all Mission Control Spaces, and never deactivate the user's target app or steal cursor focus:
1. **App activation policy:** `NSApplicationActivationPolicy::Accessory` (menu-bar/agent app — no Dock icon, no menu bar takeover, `LSUIElement = true` in `Info.plist`).
2. **Window class:** Must be **`NSPanel`** (not `NSWindow` — Apple ignores `NonactivatingPanel` on plain `NSWindow`).
3. **Style mask:** `NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel`.
4. **Window level:** `NSFloatingWindowLevel` (above normal windows) or `NSStatusWindowLevel` / `NSPopUpMenuWindowLevel` (above menu bar / Spotlight / full-screen apps).
5. **Collection behavior:**
   `NSWindowCollectionBehavior::CanJoinAllSpaces | NSWindowCollectionBehavior::FullScreenAuxiliary | NSWindowCollectionBehavior::Stationary | NSWindowCollectionBehavior::IgnoresCycle` (and remove `FullScreenPrimary`).
6. **Non-activating properties:**
   - `panel.setHidesOnDeactivate(false)`
   - `panel.setFloatingPanel(true)`
   - `panel.setWorksWhenModal(true)`
   - `panel.setBecomesKeyOnlyIfNeeded(true)` (or subclass `NSPanel` via `objc2::define_class!` overriding `canBecomeKeyWindow() -> false` and `canBecomeMainWindow() -> false` if the pill is pure display/click-through, or `true` only if it has interactive buttons).
   - `panel.setIgnoresMouseEvents(true)` if non-interactive (or toggle on hover).
   - `panel.setOpaque(false)` + `panel.setBackgroundColor(NSColor::clearColor())` + `panel.setHasShadow(true)`.
   - Show with **`panel.orderFrontRegardless()`** — **never** `makeKeyAndOrderFront` or `NSApp.activateIgnoringOtherApps`.
7. **Visual styling (macOS 15 vs 26 Tahoe):**
   - macOS 15 Sequoia: `NSVisualEffectView` (`NSVisualEffectMaterial::HUDWindow` / `Popover`, `blendingMode = BehindWindow`, `state = Active`, `layer.cornerRadius = pill_height / 2.0`).
   - macOS 26 Tahoe: Runtime check (`NSClassFromString("NSGlassEffectView")`) to opt into native Liquid Glass while falling back cleanly to `NSVisualEffectView` on macOS 15.

### Framework Tradeoff Matrix (Rust)

| Stack | Non-Activating `NSPanel` Support | Idle RAM / Binary Size | Waveform FPS & Rendering | Complexity & Maintenance | Verdict |
|---|---|---|---|---|---|
| **Native `objc2-app-kit` + `objc2-quartz-core` (`NSPanel` + `CALayer`/`CAShapeLayer` or `wgpu`/`CAMetalLayer`)** | **100% first-class**, zero hacks | **~15–30 MB** / tiny binary | Native 60/120Hz ProMotion via `CVDisplayLink` / `CADisplayLink` + CoreAnimation or Metal | Medium upfront (safe `objc2` bindings), zero framework fighting | **Best choice for the HUD pill** (and ideal if settings UI is separate or simple native/SwiftUI/HTML) |
| **Tauri v2 + `tauri-nspanel`** | Requires `object_setClass` swizzling `NSWindow` -> `NSPanel` via `tauri-nspanel` | **~80–180 MB+** (WKWebView process per window) | 60fps CSS/Canvas (extra IPC latency for audio RMS levels) | Easy web UI for Settings/History; fragile AppKit swizzling across macOS/Tauri updates | Good only if you strongly want React/Svelte for a rich Settings/History app; heavy for a pure HUD |
| **`gpui` (Zed's UI crate)** | Has `WindowKind::PopUp` / `AnchoredPopup`; custom non-activating `NSPanel` still needs platform patches or upstream checks (IME/focus delegate issues tracked in Zed) | ~40–80 MB | Native Metal 120Hz | High churn (pre-1.0, tightly coupled to Zed's workspace/release cadence) | Promising if building the whole app UI in pure Rust, but verify `NonactivatingPanel` behavior before committing |
| **`egui` / `eframe` (`winit`)** | **Poor out-of-the-box:** `winit` creates `NSWindow`, not `NSPanel`. Requires `raw-window-handle` -> `object_setClass` hack + fights `winit`'s focus/activation assumptions | ~35–60 MB | Immediate-mode GPU (wasteful continuous repaint unless carefully throttled) | Brittle macOS focus bugs on `winit` upgrades | **Not recommended** for the floating macOS HUD pill (fine for a normal Settings window if desired) |

**Recommended hybrid UI architecture:** Render the always-resident floating pill directly with **`objc2-app-kit` + `objc2-quartz-core`** (an `NSPanel` with `NSVisualEffectView`/`NSGlassEffectView` and `CAShapeLayer` / `CALayer` waveform bars driven by an atomic ring buffer of mic RMS levels — ~200 lines of Rust, ~15 MB RAM, instant show/hide, zero focus stealing). If you need a complex Settings/Dictionary/History window, spawn it lazily on demand (either native AppKit, `gpui`, `egui`, or Tauri) and tear it down when closed.

### Cross-Platform Notes (Floating Non-Activating HUD)
- **Linux Wayland:** **`zwlr_layer_shell_v1`** (`smithay-client-toolkit` + `wayland-protocols-wlr`) with layer `Overlay`, `keyboard_interactivity = None`, anchored to bottom-center (note: supported on wlroots/Sway/Hyprland/KDE Plasma/COSMIC, **not** GNOME Mutter — on GNOME fall back to a transient notification/top-bar indicator or GNOME Shell extension).
- **Linux X11:** `override_redirect = true` or EWMH `_NET_WM_WINDOW_TYPE_NOTIFICATION` + `_NET_WM_STATE_ABOVE` + `_NET_WM_STATE_SKIP_TASKBAR` + `WM_HINTS.input = false`.
- **Windows:** Win32 `CreateWindowExW` with `WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED | WS_EX_TRANSPARENT` (remove `WS_EX_TRANSPARENT` if clickable), shown with `ShowWindow(hwnd, SW_SHOWNOACTIVATE)`. Render with Direct2D/DirectComposition (`windows` crate) or `UpdateLayeredWindow` for per-pixel alpha transparency.

---

## Primary Sources & References

### Apple Developer Documentation
- `CGEventTapCreate`: https://developer.apple.com/documentation/coregraphics/1454426-cgeventtapcreate
- `CGEventFlags` (`maskSecondaryFn`): https://developer.apple.com/documentation/coregraphics/cgeventflags
- `CGPreflightListenEventAccess` / `CGRequestListenEventAccess`: https://developer.apple.com/documentation/coregraphics/3042649-cgpreflightlisteneventaccess
- `CGEventKeyboardSetUnicodeString`: https://developer.apple.com/documentation/coregraphics/1456028-cgeventkeyboardsetunicodestring
- `AXUIElement` / `AXIsProcessTrustedWithOptions`: https://developer.apple.com/documentation/applicationservices/1459186-axisprocesstrustedwithoptions
- `AXUIElementSetMessagingTimeout`: https://developer.apple.com/documentation/applicationservices/1462052-axuielementsetmessagingtimeout
- `NSPanel` & `NSWindowStyleMask.nonactivatingPanel`: https://developer.apple.com/documentation/appkit/nspanel
- `NSWindow.CollectionBehavior`: https://developer.apple.com/documentation/appkit/nswindow/collectionbehavior
- `NSPasteboard` & `NSPasteboard.AccessBehavior` (macOS 15.4+): https://developer.apple.com/documentation/appkit/nspasteboard/accessbehavior

### Standards, Platform Docs & Upstream Trackers
- NSPasteboard.org Transient/AutoGenerated/Concealed convention: http://nspasteboard.org/
- Electron macOS Accessibility (`AXManualAccessibility`): https://www.electronjs.org/docs/latest/tutorial/accessibility
- Ghostty macOS Accessibility / AX text support: https://github.com/ghostty-org/ghostty
- Microsoft Learn — Clipboard Formats (`ExcludeClipboardContentFromMonitorProcessing`, `CanIncludeInClipboardHistory`): https://learn.microsoft.com/en-us/windows/win32/dataxchg/clipboard-formats
- Microsoft Learn — `SetWindowsHookExW` / `SendInput`: https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput
- XDG Desktop Portal `GlobalShortcuts`: https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.GlobalShortcuts.html
- `libei` (Wayland Emulated Input): https://gitlab.freedesktop.org/libinput/libei

### Rust Crates & Open-Source Dictation Codebases
- `objc2` ecosystem: https://docs.rs/objc2-app-kit/ , https://docs.rs/objc2-core-graphics/ , https://docs.rs/objc2-application-services/ , https://docs.rs/objc2-io-kit/ , https://docs.rs/objc2-quartz-core/
- `handy-keys` (Rust cross-platform modifier-only hotkeys): https://crates.io/crates/handy-keys / https://github.com/handy-computer/handy-keys
- `cjpais/Handy` (open-source Rust/Tauri local dictation): https://github.com/cjpais/Handy
- `Beingpax/VoiceInk` (open-source macOS dictation — AXUIElement, Fn key, pasteboard): https://github.com/Beingpax/VoiceInk
- `tauri-nspanel`: https://github.com/ahkohd/tauri-nspanel
- `reis` (Rust `libei` Wayland input): https://crates.io/crates/reis
- `ashpd` (Rust XDG Desktop Portals): https://crates.io/crates/ashpd
- `atspi` (Rust Linux AT-SPI2): https://crates.io/crates/atspi
- `uiautomation` (Rust Windows UIA): https://crates.io/crates/uiautomation
- `enigo` (cross-platform input simulation): https://github.com/enigo-rs/enigo
- `arboard` (cross-platform clipboard): https://github.com/1Password/arboard
