//! Dedicated-thread `CGEventTap` (`kCGEventTapOptionDefault`, Accessibility TCC only),
//! lock-free `rtrb` event channel, auto-recovery on `TapDisabledByTimeout` /
//! `TapDisabledByUserInput`, dead-tap detection, and `AppleFnUsageType` conflict reader.

use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use objc2::MainThreadMarker;
use objc2_application_services::{
    AXIsProcessTrusted, AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt,
};
use objc2_core_foundation::{
    CFBoolean, CFDictionary, CFMachPort, CFNumber, CFPreferencesAppSynchronize,
    CFPreferencesCopyAppValue, CFRetained, CFRunLoop, CFString, kCFRunLoopCommonModes,
};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventMask, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement,
    CGEventTapProxy, CGEventType, CGPreflightPostEventAccess, CGRequestPostEventAccess,
};
use rtrb::{Consumer, Producer, RingBuffer};

use crate::error::{AccessibilityStatus, FnConflictStatus, MacOsError, MacOsResult};
use crate::hotkey::{
    CG_EVENT_TAP_DISABLED_BY_TIMEOUT, CG_EVENT_TAP_DISABLED_BY_USER_INPUT, KVK_ANSI_B, KVK_ANSI_O,
    KVK_ESCAPE, ModifierFlags, RawTapEvent, TriggerKey, is_command_o_modifiers,
};
use crate::security::parse_apple_fn_usage_type;

/// Capacity of the wait-free SPSC ring buffer between the `CGEventTap` callback and consumer.
///
/// Also used for each Carbon hotkey ring. Events past it are dropped and counted, never blocked on.
pub const EVENT_TAP_RING_CAPACITY: usize = 1024;
/// macOS preference domain holding `AppleFnUsageType`.
const HITOOLBOX_DOMAIN: &str = "com.apple.HIToolbox";
/// macOS preference key configuring the hardware `Fn`/Globe key action.
const APPLE_FN_USAGE_TYPE_KEY: &str = "AppleFnUsageType";

/// Counters tracked atomically inside the non-blocking `CGEventTap` callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EventTapStats {
    /// Number of times `kCGEventTapDisabledByTimeout` (`0xFFFFFFFE`) triggered auto-reenable.
    pub timeout_recoveries: u64,
    /// Number of times `kCGEventTapDisabledByUserInput` (`0xFFFFFFFF`) triggered auto-reenable.
    pub user_input_recoveries: u64,
    /// Number of events dropped because the bounded `rtrb` ring buffer was full.
    pub dropped_events: u64,
}

/// Atomic backing store for [`EventTapStats`], shared by the tap callback and the handle.
///
/// `Relaxed` throughout: each counter stands alone and no other memory is published through it.
struct SharedCounters {
    /// See [`EventTapStats::timeout_recoveries`].
    timeout_recoveries: AtomicU64,
    /// See [`EventTapStats::user_input_recoveries`].
    user_input_recoveries: AtomicU64,
    /// See [`EventTapStats::dropped_events`].
    dropped_events: AtomicU64,
}

impl SharedCounters {
    /// All counters at zero.
    fn new() -> Self {
        Self {
            timeout_recoveries: AtomicU64::new(0),
            user_input_recoveries: AtomicU64::new(0),
            dropped_events: AtomicU64::new(0),
        }
    }

    /// Reads each counter once; the three values are not one atomic snapshot.
    fn snapshot(&self) -> EventTapStats {
        EventTapStats {
            timeout_recoveries: self.timeout_recoveries.load(Ordering::Relaxed),
            user_input_recoveries: self.user_input_recoveries.load(Ordering::Relaxed),
            dropped_events: self.dropped_events.load(Ordering::Relaxed),
        }
    }
}

/// Callback state owned by the dedicated `CFRunLoop` thread and accessed exclusively from
/// the single-threaded `CGEventTap` callback while the run loop executes.
struct TapCallbackContext {
    /// Producer half of the event ring; the handle owns the consumer.
    producer: Producer<RawTapEvent>,
    /// Borrowed tap port the callback re-enables after a disable event; null before the tap
    /// exists and after teardown.
    tap_port: AtomicPtr<CFMachPort>,
    /// Recovery and drop counters shared with the handle.
    counters: Arc<SharedCounters>,
    /// Whether `Cmd+O` is the trigger and so is observed and swallowed.
    capture_cmd_o: bool,
    /// A `Cmd+O` key-down was swallowed, so its matching key-up must be swallowed too.
    swallowing_cmd_o: bool,
    /// Last `FlagsChanged` had `Fn` down; turns other key-downs into `OtherKeyPressed`.
    fn_held: bool,
}

/// Wrapper sending a `CFRetained<CFRunLoop>` back to the owning handle strictly to invoke
/// Apple's thread-safe `CFRunLoopStop`.
struct SendRunLoop(CFRetained<CFRunLoop>);

// SAFETY: Apple CoreFoundation explicitly documents `CFRunLoopStop` and `CFRunLoopWakeUp`
// as thread-safe operations across threads on an owned retained `CFRunLoopRef`.
unsafe impl Send for SendRunLoop {}

/// Wrapper sending a `CFRetained<CFMachPort>` back to the owning handle strictly to run
/// read-only health probes (`CFMachPortIsValid` and `CGEventTapIsEnabled`).
struct SendMachPort(CFRetained<CFMachPort>);

// SAFETY: CoreFoundation `CFRetain`/`CFRelease`, `CFMachPortIsValid`, and `CGEventTapIsEnabled`
// are thread-safe read-only operations on an owned retained `CFMachPortRef`.
unsafe impl Send for SendMachPort {}

/// What the tap thread sends back once its tap is live.
struct TapStartHandles {
    /// The tap thread's run loop, for [`EventTapHandle::stop`].
    run_loop: SendRunLoop,
    /// The tap's port, for [`EventTapHandle::is_healthy`].
    tap_port: SendMachPort,
}

/// Handle to a running dedicated-thread `CGEventTap` and its wait-free event consumer.
///
/// Dropping it stops the run loop and joins the thread.
pub struct EventTapHandle {
    /// Consumer half of the event ring the callback fills.
    consumer: Consumer<RawTapEvent>,
    /// Counters the callback bumps; read by [`Self::stats`].
    counters: Arc<SharedCounters>,
    /// Tap thread's run loop; `None` once stopped.
    run_loop: Option<SendRunLoop>,
    /// Retained tap port for health probes; `None` once stopped.
    tap_port: Option<SendMachPort>,
    /// Tap thread; `None` once joined.
    join: Option<JoinHandle<()>>,
}

impl EventTapHandle {
    /// Starts a `CGEventTap` (`kCGEventTapOptionDefault` — Accessibility TCC only) on a
    /// dedicated `"owo-macos-event-tap"` thread running its own `CFRunLoop`.
    ///
    /// Surfaces [`AccessibilityStatus::TapUnavailable`] when `AXIsProcessTrusted()` returns
    /// `true` yet `CGEventTapCreate` returns `NULL` (stale TCC trust on macOS 15/26).
    pub fn start() -> MacOsResult<Self> {
        Self::start_for_trigger(TriggerKey::Fn)
    }

    /// Starts a `CGEventTap` (`kCGEventTapOptionDefault` — Accessibility TCC only) configured for
    /// `trigger`. When `trigger` is [`TriggerKey::CommandO`], `Cmd+O` key events are intercepted
    /// and swallowed so focused apps do not open file dialogs.
    ///
    /// Blocks until the tap thread reports in. Fails with [`MacOsError::Accessibility`]
    /// (`NotTrusted` or `TapUnavailable`) when the tap cannot be created,
    /// [`MacOsError::PlatformApi`] when its run loop source or run loop is missing, and
    /// [`MacOsError::Worker`] when the thread cannot spawn or dies before reporting.
    pub fn start_for_trigger(trigger: TriggerKey) -> MacOsResult<Self> {
        let (producer, consumer) = RingBuffer::<RawTapEvent>::new(EVENT_TAP_RING_CAPACITY);
        let counters = Arc::new(SharedCounters::new());
        let counters_for_thread = Arc::clone(&counters);
        let capture_cmd_o = trigger == TriggerKey::CommandO;

        let (ready_tx, ready_rx) = mpsc::sync_channel::<MacOsResult<TapStartHandles>>(1);

        let join = thread::Builder::new()
            .name("owo-macos-event-tap".to_owned())
            .spawn(move || {
                run_event_tap_thread(producer, counters_for_thread, capture_cmd_o, ready_tx);
            })
            .map_err(|err| MacOsError::Worker {
                worker: "owo-macos-event-tap",
                reason: err.to_string(),
            })?;

        match ready_rx.recv() {
            Ok(Ok(handles)) => Ok(Self {
                consumer,
                counters,
                run_loop: Some(handles.run_loop),
                tap_port: Some(handles.tap_port),
                join: Some(join),
            }),
            Ok(Err(err)) => {
                if join.join().is_err() {
                    eprintln!("owo-macos: event tap thread panicked after reporting startup error");
                }
                Err(err)
            }
            Err(err) => {
                if join.join().is_err() {
                    eprintln!("owo-macos: event tap thread panicked during startup");
                }
                Err(MacOsError::Worker {
                    worker: "owo-macos-event-tap",
                    reason: format!("event tap startup channel closed: {err}"),
                })
            }
        }
    }

    /// Pops the next [`RawTapEvent`] from the lock-free ring buffer without blocking.
    pub fn try_recv(&mut self) -> Option<RawTapEvent> {
        self.consumer.pop().ok()
    }

    /// Returns atomic recovery and ring-drop statistics from the tap callback.
    pub fn stats(&self) -> EventTapStats {
        self.counters.snapshot()
    }

    /// Returns `true` when the dedicated tap thread is alive, its `CFMachPort` is valid and
    /// enabled (`CGEventTapIsEnabled`), and Accessibility TCC trust (`AXIsProcessTrusted()`)
    /// remains granted.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        let thread_alive = self.join.as_ref().is_some_and(|join| !join.is_finished());
        let (port_valid, tap_enabled) = self.tap_port.as_ref().map_or((false, false), |port| {
            let valid = port.0.is_valid();
            let enabled = valid && CGEvent::tap_is_enabled(&port.0);
            (valid, enabled)
        });
        is_tap_healthy_from_probes(
            thread_alive,
            port_valid,
            tap_enabled,
            accessibility_status(),
        )
    }

    /// Stops the dedicated `CFRunLoop` thread cleanly and joins it.
    ///
    /// Idempotent. A thread panic is logged to stderr, not raised. Afterwards
    /// [`Self::is_healthy`] is `false`; events already in the ring can still be read.
    pub fn stop(&mut self) {
        if let Some(run_loop) = self.run_loop.take() {
            run_loop.0.stop();
        }
        if let Some(join) = self.join.take()
            && join.join().is_err()
        {
            eprintln!("owo-macos: event tap thread panicked before stop");
        }
        self.tap_port = None;
    }
}

impl Drop for EventTapHandle {
    /// Calls [`EventTapHandle::stop`].
    fn drop(&mut self) {
        self.stop();
    }
}

/// Checks current Accessibility TCC trust via `AXIsProcessTrusted()`.
pub fn accessibility_status() -> AccessibilityStatus {
    // SAFETY: `AXIsProcessTrusted` takes no arguments and is safe to call from any thread.
    if unsafe { AXIsProcessTrusted() } {
        AccessibilityStatus::Trusted
    } else {
        AccessibilityStatus::NotTrusted
    }
}

/// Checks Accessibility TCC trust and asks macOS to present the native Accessibility permission
/// prompt pointing directly to `OwO Speak` when trust is not yet granted.
///
/// Returns at once with the current status; it never waits for the user to answer the prompt.
pub fn request_accessibility_trust_prompt() -> AccessibilityStatus {
    // SAFETY: `kAXTrustedCheckOptionPrompt` is an immutable CoreFoundation string constant
    // exported by `ApplicationServices.framework`, initialised before `main`.
    let key = unsafe { kAXTrustedCheckOptionPrompt };
    let val = CFBoolean::new(true);
    let opts = CFDictionary::from_slices(&[key], &[val]);
    let raw_opts = opts.as_opaque();
    // SAFETY: `raw_opts` is a valid non-null `CFDictionary` containing `{kAXTrustedCheckOptionPrompt: true}`.
    if unsafe { AXIsProcessTrustedWithOptions(Some(raw_opts)) } {
        AccessibilityStatus::Trusted
    } else {
        AccessibilityStatus::NotTrusted
    }
}

/// Checks CoreGraphics synthetic event posting trust via `CGPreflightPostEventAccess()` without prompting.
pub fn post_event_access_granted() -> bool {
    CGPreflightPostEventAccess()
}

/// Requests CoreGraphics synthetic event posting trust via `CGRequestPostEventAccess()`,
/// surfacing the macOS prompt when eligible and returning immediately with current access state.
pub fn request_post_event_access_prompt() -> bool {
    CGRequestPostEventAccess()
}

/// Reads `com.apple.HIToolbox` → `AppleFnUsageType` via `CFPreferencesCopyAppValue` without
/// ever mutating user preferences, synchronizing the read cache first so live System Settings
/// changes take effect without restarting.
///
/// A missing or non-numeric value is passed to `parse_apple_fn_usage_type` as `None`.
pub fn read_apple_fn_usage_type() -> FnConflictStatus {
    let key = CFString::from_static_str(APPLE_FN_USAGE_TYPE_KEY);
    let domain = CFString::from_static_str(HITOOLBOX_DOMAIN);
    let _ = CFPreferencesAppSynchronize(&domain);
    let raw = CFPreferencesCopyAppValue(&key, &domain)
        .and_then(|value| value.downcast_ref::<CFNumber>().and_then(CFNumber::as_i64));
    parse_apple_fn_usage_type(raw)
}

/// Returns [`FnConflictStatus`] for `trigger` (`FnConflictStatus::None` for non-`Fn` triggers).
pub fn check_fn_conflict(trigger: TriggerKey) -> FnConflictStatus {
    match trigger {
        TriggerKey::Fn => read_apple_fn_usage_type(),
        TriggerKey::RightOption | TriggerKey::CommandO => FnConflictStatus::None,
    }
}

/// The pure rule behind [`EventTapHandle::is_healthy`]: every probe must pass and trust must
/// be [`AccessibilityStatus::Trusted`].
fn is_tap_healthy_from_probes(
    thread_alive: bool,
    port_valid: bool,
    tap_enabled: bool,
    ax_status: AccessibilityStatus,
) -> bool {
    thread_alive && port_valid && tap_enabled && ax_status == AccessibilityStatus::Trusted
}

/// Body of the `"owo-macos-event-tap"` thread: creates the tap, reports to `ready_tx`, and runs
/// the run loop until [`EventTapHandle::stop`].
///
/// Sends exactly one message: the handles, or the startup error (and returns). If the spawner
/// is gone when the handles are sent, the tap is torn down without running. After the run loop
/// exits the tap is disabled and invalidated before `ctx_box` is freed.
fn run_event_tap_thread(
    producer: Producer<RawTapEvent>,
    counters: Arc<SharedCounters>,
    capture_cmd_o: bool,
    ready_tx: mpsc::SyncSender<MacOsResult<TapStartHandles>>,
) {
    let mut ctx_box = Box::new(TapCallbackContext {
        producer,
        tap_port: AtomicPtr::new(ptr::null_mut()),
        counters,
        capture_cmd_o,
        swallowing_cmd_o: false,
        fn_held: false,
    });
    let ctx_ptr: *mut c_void = (&mut *ctx_box as *mut TapCallbackContext).cast();

    let mask: CGEventMask = (1u64 << CGEventType::FlagsChanged.0)
        | (1u64 << CGEventType::KeyDown.0)
        | (1u64 << CGEventType::KeyUp.0);

    // SAFETY: `tap_callback` matches `CGEventTapCallBack`, `ctx_ptr` points to `ctx_box` which
    // outlives the entire `CFRunLoop::run()` lifetime and is only dropped after the run loop exits
    // and the mach port is invalidated.
    let maybe_tap = unsafe {
        CGEvent::tap_create(
            CGEventTapLocation::SessionEventTap,
            CGEventTapPlacement::HeadInsertEventTap,
            CGEventTapOptions::Default,
            mask,
            Some(tap_callback),
            ctx_ptr,
        )
    };

    let Some(tap) = maybe_tap else {
        let status = match accessibility_status() {
            AccessibilityStatus::Trusted => AccessibilityStatus::TapUnavailable,
            other => other,
        };
        #[expect(
            clippy::let_underscore_must_use,
            reason = "spawner waits on recv; a failed send means it is gone and nobody needs the error"
        )]
        let _ = ready_tx.send(Err(MacOsError::Accessibility { status }));
        return;
    };

    let tap_raw = CFRetained::as_ptr(&tap).as_ptr();
    ctx_box.tap_port.store(tap_raw, Ordering::Release);

    let Some(source) = CFMachPort::new_run_loop_source(None, Some(&tap), 0) else {
        tap.invalidate();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "spawner waits on recv; a failed send means it is gone and nobody needs the error"
        )]
        let _ = ready_tx.send(Err(MacOsError::PlatformApi {
            api: "CFMachPortCreateRunLoopSource",
            reason: "returned null run loop source".to_owned(),
        }));
        return;
    };

    let Some(run_loop) = CFRunLoop::current() else {
        tap.invalidate();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "spawner waits on recv; a failed send means it is gone and nobody needs the error"
        )]
        let _ = ready_tx.send(Err(MacOsError::PlatformApi {
            api: "CFRunLoopGetCurrent",
            reason: "dedicated thread has no current CFRunLoop".to_owned(),
        }));
        return;
    };

    // SAFETY: `kCFRunLoopCommonModes` is an immutable system CFString constant.
    let common_modes = unsafe { kCFRunLoopCommonModes };
    run_loop.add_source(Some(&source), common_modes);
    CGEvent::tap_enable(&tap, true);

    if ready_tx
        .send(Ok(TapStartHandles {
            run_loop: SendRunLoop(run_loop.clone()),
            tap_port: SendMachPort(tap.clone()),
        }))
        .is_err()
    {
        CGEvent::tap_enable(&tap, false);
        run_loop.remove_source(Some(&source), common_modes);
        tap.invalidate();
        return;
    }

    CFRunLoop::run();

    // Clean teardown before dropping `ctx_box` so `tap_callback` can never fire after free.
    CGEvent::tap_enable(&tap, false);
    run_loop.remove_source(Some(&source), common_modes);
    tap.invalidate();
    ctx_box.tap_port.store(ptr::null_mut(), Ordering::Release);
}

/// Non-blocking `CGEventTap` callback: zero heap allocations, zero locks, zero UI/audio/AX calls.
///
/// On a disable event it re-enables the tap, resets the swallow and `Fn` state, and pushes
/// `TapDisabledBy*`. Otherwise it pushes only `FlagsChanged`, Escape, the `Cmd+O` trigger and a
/// keycode-less `OtherKeyPressed` while `Fn` is held. Returns null to swallow a `Cmd+O`
/// key-down/up pair, else the event unchanged. A full ring drops the event and counts it.
unsafe extern "C-unwind" fn tap_callback(
    _proxy: CGEventTapProxy,
    event_type: CGEventType,
    event: NonNull<CGEvent>,
    user_info: *mut c_void,
) -> *mut CGEvent {
    if user_info.is_null() {
        return event.as_ptr();
    }

    // SAFETY: `user_info` is the pinned `Box<TapCallbackContext>` owned by `run_event_tap_thread`,
    // guaranteed alive for the entire duration of `CFRunLoop::run()` and accessed exclusively on
    // this single `CFRunLoop` thread.
    let ctx = unsafe { &mut *(user_info.cast::<TapCallbackContext>()) };

    if event_type.0 == CG_EVENT_TAP_DISABLED_BY_TIMEOUT
        || event_type.0 == CG_EVENT_TAP_DISABLED_BY_USER_INPUT
    {
        ctx.swallowing_cmd_o = false;
        ctx.fn_held = false;
        let tap_ptr = ctx.tap_port.load(Ordering::Acquire);
        if !tap_ptr.is_null() {
            // SAFETY: `tap_ptr` is the port `run_event_tap_thread` still retains as `tap`; it is
            // nulled before that thread releases it, and both run on this one thread.
            let tap_ref = unsafe { &*tap_ptr };
            CGEvent::tap_enable(tap_ref, true);
        }
        let timestamp_ns = monotonic_uptime_ns();
        let raw_event = if event_type.0 == CG_EVENT_TAP_DISABLED_BY_TIMEOUT {
            ctx.counters
                .timeout_recoveries
                .fetch_add(1, Ordering::Relaxed);
            RawTapEvent::TapDisabledByTimeout { timestamp_ns }
        } else {
            ctx.counters
                .user_input_recoveries
                .fetch_add(1, Ordering::Relaxed);
            RawTapEvent::TapDisabledByUserInput { timestamp_ns }
        };
        if ctx.producer.push(raw_event).is_err() {
            ctx.counters.dropped_events.fetch_add(1, Ordering::Relaxed);
        }
        return event.as_ptr();
    }

    // SAFETY: CoreGraphics passes a valid non-null `CGEvent` reference for the callback duration.
    let event_ref = unsafe { event.as_ref() };
    let timestamp_ns = CGEvent::timestamp(Some(event_ref));
    let raw_keycode =
        CGEvent::integer_value_field(Some(event_ref), CGEventField::KeyboardEventKeycode);
    let keycode = u16::try_from(raw_keycode).unwrap_or(u16::MAX);
    let flags = ModifierFlags::from_bits_truncate(CGEvent::flags(Some(event_ref)).0);

    let mut swallow_event = false;
    let maybe_event = match event_type {
        // Fn is observed, never swallowed: dropping it breaks Fn+key for other apps, and the Globe
        // action is reported to fire below `CGEventTap` anyway (docs/research/06-os-integration.md).
        CGEventType::FlagsChanged => {
            ctx.fn_held = flags.contains(ModifierFlags::SECONDARY_FN);
            Some(RawTapEvent::FlagsChanged {
                timestamp_ns,
                keycode,
                flags,
            })
        }
        // Never forward arbitrary keystrokes (zero keylogging); only observe Escape, active Cmd+O,
        // and a keycode-less signal when another key is pressed while Fn is held.
        CGEventType::KeyDown if keycode == KVK_ESCAPE => Some(RawTapEvent::KeyDown {
            timestamp_ns,
            keycode,
            flags,
        }),
        CGEventType::KeyUp if keycode == KVK_ESCAPE => Some(RawTapEvent::KeyUp {
            timestamp_ns,
            keycode,
            flags,
        }),
        CGEventType::KeyDown if ctx.capture_cmd_o && keycode == KVK_ANSI_O => {
            if is_command_o_modifiers(flags) {
                ctx.swallowing_cmd_o = true;
                swallow_event = true;
                Some(RawTapEvent::KeyDown {
                    timestamp_ns,
                    keycode,
                    flags,
                })
            } else {
                ctx.swallowing_cmd_o = false;
                None
            }
        }
        CGEventType::KeyUp
            if ctx.capture_cmd_o && keycode == KVK_ANSI_O && ctx.swallowing_cmd_o =>
        {
            ctx.swallowing_cmd_o = false;
            swallow_event = true;
            Some(RawTapEvent::KeyUp {
                timestamp_ns,
                keycode,
                flags,
            })
        }
        CGEventType::KeyDown if ctx.fn_held && keycode != KVK_ESCAPE => {
            Some(RawTapEvent::OtherKeyPressed { timestamp_ns })
        }
        _ => None,
    };

    if let Some(tap_event) = maybe_event
        && ctx.producer.push(tap_event).is_err()
    {
        ctx.counters.dropped_events.fetch_add(1, Ordering::Relaxed);
    }

    if swallow_event {
        ptr::null_mut()
    } else {
        event.as_ptr()
    }
}

/// Monotonic uptime in nanoseconds (`CLOCK_UPTIME_RAW`), for events that carry no `CGEvent`
/// timestamp of their own (tap-disable notices and Carbon hotkeys).
fn monotonic_uptime_ns() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock_id: libc::clockid_t) -> u64;
    }
    // SAFETY: `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)` is an async-signal-safe Darwin libSystem
    // call returning monotonic uptime nanoseconds in the `mach_absolute_time()` domain.
    unsafe { clock_gettime_nsec_np(libc::CLOCK_UPTIME_RAW) }
}

/// Carbon HIToolbox `kEventClassKeyboard` (`'keyb'`).
const K_EVENT_CLASS_KEYBOARD: u32 = u32::from_be_bytes(*b"keyb");
/// Carbon HIToolbox `kEventHotKeyPressed` (`5`).
const K_EVENT_HOT_KEY_PRESSED: u32 = 5;
/// Carbon HIToolbox `kEventHotKeyReleased` (`6`).
const K_EVENT_HOT_KEY_RELEASED: u32 = 6;
/// Carbon HIToolbox `cmdKey` modifier bit (`1 << 8 = 256`).
const K_CARBON_CMD_KEY: u32 = 1 << 8;
/// Carbon HIToolbox `shiftKey` modifier bit (`1 << 9 = 512`).
const K_CARBON_SHIFT_KEY: u32 = 1 << 9;
/// Carbon HIToolbox `kEventParamDirectObject` (`'----'`).
const K_EVENT_PARAM_DIRECT_OBJECT: u32 = u32::from_be_bytes(*b"----");
/// Carbon HIToolbox `typeEventHotKeyID` (`'hkid'`).
const K_TYPE_EVENT_HOT_KEY_ID: u32 = u32::from_be_bytes(*b"hkid");
/// Carbon HIToolbox `eventNotHandledErr` (`-9874`), returned for events that are not ours so
/// other Carbon hotkey handlers still see them.
const ERR_EVENT_NOT_HANDLED: i32 = -9874;
/// FourCC signature identifying OwO Speak Carbon hotkeys (`'owos'`); the handler ignores any
/// other signature.
const OWO_HOTKEY_SIGNATURE: u32 = u32::from_be_bytes(*b"owos");
/// Hotkey ID for global `Cmd+O` dictation trigger.
const OWO_HOTKEY_ID_DICTATION: u32 = 1;
/// Hotkey ID for opt-in global `Cmd+Shift+B` "Flag Last Dictation" feedback trigger.
const OWO_HOTKEY_ID_FLAG_FEEDBACK: u32 = 2;

/// Carbon `EventTypeSpec`: one event class/kind pair a handler subscribes to.
#[repr(C)]
#[derive(Clone, Copy)]
struct EventTypeSpec {
    /// FourCC event class, e.g. [`K_EVENT_CLASS_KEYBOARD`].
    event_class: u32,
    /// Event kind within the class, e.g. [`K_EVENT_HOT_KEY_PRESSED`].
    event_kind: u32,
}

/// Carbon `EventHotKeyID`: identifies a registered hotkey in its press/release events.
#[repr(C)]
#[derive(Clone, Copy)]
struct EventHotKeyID {
    /// Owner FourCC; ours is [`OWO_HOTKEY_SIGNATURE`].
    signature: u32,
    /// Hotkey id under that signature, e.g. [`OWO_HOTKEY_ID_DICTATION`].
    id: u32,
}

/// Carbon `EventHandlerUPP`: returns `0` when handled or [`ERR_EVENT_NOT_HANDLED`] to pass on.
type EventHandlerUPP = unsafe extern "C-unwind" fn(
    next_handler: *mut c_void,
    event: *mut c_void,
    user_data: *mut c_void,
) -> i32;

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn GetApplicationEventTarget() -> *mut c_void;
    fn InstallEventHandler(
        target: *mut c_void,
        handler: EventHandlerUPP,
        num_types: u32,
        list: *const EventTypeSpec,
        user_data: *mut c_void,
        out_ref: *mut *mut c_void,
    ) -> i32;
    fn RemoveEventHandler(handler_ref: *mut c_void) -> i32;
    fn GetEventKind(event: *mut c_void) -> u32;
    fn GetEventParameter(
        in_event: *mut c_void,
        in_name: u32,
        in_desired_type: u32,
        out_actual_type: *mut u32,
        in_buffer_size: u32,
        out_actual_size: *mut u32,
        out_data: *mut c_void,
    ) -> i32;
    fn RegisterEventHotKey(
        hot_key_code: u32,
        hot_key_modifiers: u32,
        hot_key_id: EventHotKeyID,
        target: *mut c_void,
        options: u32,
        out_ref: *mut *mut c_void,
    ) -> i32;
    fn UnregisterEventHotKey(hot_key_ref: *mut c_void) -> i32;
}

/// Per-hotkey state the Carbon handler reads through `user_data`.
struct CarbonHotKeyContext {
    /// Producer half of the hotkey's event ring.
    producer: Producer<RawTapEvent>,
    /// Keycode reported in pushed events, as if a `CGEventTap` had seen it.
    keycode: u16,
    /// Modifier flags reported in pushed events.
    flags: ModifierFlags,
    /// Hotkey id this handler answers to; events for other ids are passed on.
    expected_hotkey_id: u32,
}

/// Carbon handler for one registered hotkey: pushes `KeyDown` on press and `KeyUp` on release.
///
/// Returns [`ERR_EVENT_NOT_HANDLED`] for null pointers, an unreadable id, or another hotkey's
/// event, so other handlers see it; else `0`. A full ring drops the event and logs to stderr.
unsafe extern "C-unwind" fn carbon_hotkey_handler(
    _next_handler: *mut c_void,
    event: *mut c_void,
    user_data: *mut c_void,
) -> i32 {
    if event.is_null() || user_data.is_null() {
        return ERR_EVENT_NOT_HANDLED;
    }
    // SAFETY: `user_data` points to the pinned `Box<CarbonHotKeyContext>` owned by
    // `CarbonHotKeyHandle`, which removes this handler before dropping the box.
    let ctx = unsafe { &mut *(user_data.cast::<CarbonHotKeyContext>()) };

    let mut fired_id = EventHotKeyID {
        signature: 0,
        id: 0,
    };
    // SAFETY: `event` is a valid non-null `EventRef` from HIToolbox and `&mut fired_id` has
    // exact byte size `size_of::<EventHotKeyID>()`.
    let param_status = unsafe {
        GetEventParameter(
            event,
            K_EVENT_PARAM_DIRECT_OBJECT,
            K_TYPE_EVENT_HOT_KEY_ID,
            ptr::null_mut(),
            std::mem::size_of::<EventHotKeyID>() as u32,
            ptr::null_mut(),
            (&raw mut fired_id).cast(),
        )
    };
    if param_status != 0
        || fired_id.signature != OWO_HOTKEY_SIGNATURE
        || fired_id.id != ctx.expected_hotkey_id
    {
        return ERR_EVENT_NOT_HANDLED;
    }

    // SAFETY: `event` is a valid non-null `EventRef` provided by HIToolbox for this callback.
    let kind = unsafe { GetEventKind(event) };
    let timestamp_ns = monotonic_uptime_ns();
    let raw_event = match kind {
        K_EVENT_HOT_KEY_PRESSED => Some(RawTapEvent::KeyDown {
            timestamp_ns,
            keycode: ctx.keycode,
            flags: ctx.flags,
        }),
        K_EVENT_HOT_KEY_RELEASED => Some(RawTapEvent::KeyUp {
            timestamp_ns,
            keycode: ctx.keycode,
            flags: ctx.flags,
        }),
        _ => None,
    };
    if let Some(ev) = raw_event
        && ctx.producer.push(ev).is_err()
    {
        eprintln!("owo-macos: hotkey event ring full; dropped Carbon hotkey event");
    }
    0
}

/// Zero-TCC global macOS Carbon `RegisterEventHotKey` handle (`Cmd+O` or opt-in `Cmd+Shift+B`).
///
/// Works across all apps without Accessibility or Input Monitoring TCC, survives ad-hoc
/// rebuilds cleanly, and automatically swallows the hotkey so focused apps never open dialogs.
///
/// Holds raw Carbon refs, so it is neither `Send` nor `Sync` and stays on the main thread.
/// Dropping it unregisters the hotkey.
pub struct CarbonHotKeyHandle {
    /// Consumer half of the hotkey's event ring.
    consumer: Consumer<RawTapEvent>,
    /// `EventHotKeyRef` from `RegisterEventHotKey`; null once stopped.
    hotkey_ref: *mut c_void,
    /// `EventHandlerRef` from `InstallEventHandler`; null once stopped.
    handler_ref: *mut c_void,
    /// Leaked box the handler reads; reclaimed by [`Self::stop`] after both refs are gone.
    ctx_ptr: *mut CarbonHotKeyContext,
}

impl CarbonHotKeyHandle {
    /// Registers global `Cmd+O` (`kEventHotKeyPressed` + `kEventHotKeyReleased`) on the main thread.
    ///
    /// Fails with [`MacOsError::PlatformApi`] when the Carbon handler or hotkey cannot be
    /// registered.
    pub fn register_cmd_o(mtm: MainThreadMarker) -> MacOsResult<Self> {
        Self::register_chord(
            mtm,
            KVK_ANSI_O,
            K_CARBON_CMD_KEY,
            ModifierFlags::COMMAND,
            OWO_HOTKEY_ID_DICTATION,
        )
    }

    /// Registers opt-in global `Cmd+Shift+B` ("Flag Last Dictation") on the main thread with zero
    /// additional TCC permissions. Callers must only invoke this when `feedback.enabled == true`.
    ///
    /// Fails with [`MacOsError::PlatformApi`] when the Carbon handler or hotkey cannot be
    /// registered.
    pub fn register_flag_feedback(mtm: MainThreadMarker) -> MacOsResult<Self> {
        Self::register_chord(
            mtm,
            KVK_ANSI_B,
            K_CARBON_CMD_KEY | K_CARBON_SHIFT_KEY,
            ModifierFlags::COMMAND.union(ModifierFlags::SHIFT),
            OWO_HOTKEY_ID_FLAG_FEEDBACK,
        )
    }

    /// Installs a press/release handler on the application target and registers `keycode` with
    /// `carbon_modifiers` under hotkey `id`; pushed events carry `keycode` and `flags`.
    ///
    /// Fails with [`MacOsError::PlatformApi`] when the event target is null or
    /// `InstallEventHandler`/`RegisterEventHotKey` return non-zero; anything installed so far is
    /// removed and the context freed first.
    fn register_chord(
        _mtm: MainThreadMarker,
        keycode: u16,
        carbon_modifiers: u32,
        flags: ModifierFlags,
        id: u32,
    ) -> MacOsResult<Self> {
        let (producer, consumer) = RingBuffer::<RawTapEvent>::new(EVENT_TAP_RING_CAPACITY);
        let ctx_ptr = Box::into_raw(Box::new(CarbonHotKeyContext {
            producer,
            keycode,
            flags,
            expected_hotkey_id: id,
        }));

        let specs = [
            EventTypeSpec {
                event_class: K_EVENT_CLASS_KEYBOARD,
                event_kind: K_EVENT_HOT_KEY_PRESSED,
            },
            EventTypeSpec {
                event_class: K_EVENT_CLASS_KEYBOARD,
                event_kind: K_EVENT_HOT_KEY_RELEASED,
            },
        ];

        let mut handler_ref: *mut c_void = ptr::null_mut();
        let mut hotkey_ref: *mut c_void = ptr::null_mut();

        // SAFETY: Called on the macOS main thread (`MainThreadMarker`); takes no arguments.
        let target = unsafe { GetApplicationEventTarget() };
        if target.is_null() {
            // SAFETY: `ctx_ptr` was just created with `Box::into_raw` and never registered.
            unsafe { drop(Box::from_raw(ctx_ptr)) };
            return Err(MacOsError::PlatformApi {
                api: "GetApplicationEventTarget",
                reason: "returned null event target".to_owned(),
            });
        }

        // SAFETY: `target`, `specs`, `ctx_ptr`, and `&mut handler_ref` are valid main-thread
        // pointers; `ctx_ptr` stays valid until `stop` removes this handler and then frees it.
        let install_status = unsafe {
            InstallEventHandler(
                target,
                carbon_hotkey_handler,
                specs.len() as u32,
                specs.as_ptr(),
                ctx_ptr.cast(),
                &mut handler_ref,
            )
        };
        if let Err(err) = carbon_status("InstallEventHandler", install_status) {
            // SAFETY: Handler installation failed so HIToolbox holds no reference to `ctx_ptr`.
            unsafe { drop(Box::from_raw(ctx_ptr)) };
            return Err(err);
        }

        let hotkey_id = EventHotKeyID {
            signature: OWO_HOTKEY_SIGNATURE,
            id,
        };
        // SAFETY: `target` and `&mut hotkey_ref` are valid main-thread pointers.
        let reg_status = unsafe {
            RegisterEventHotKey(
                u32::from(keycode),
                carbon_modifiers,
                hotkey_id,
                target,
                0,
                &mut hotkey_ref,
            )
        };
        if let Err(err) = carbon_status("RegisterEventHotKey", reg_status) {
            // SAFETY: `handler_ref` came from the successful `InstallEventHandler` above; removing
            // it first means HIToolbox holds no reference to `ctx_ptr` when it is freed.
            unsafe {
                if !handler_ref.is_null() {
                    log_carbon_status("RemoveEventHandler", RemoveEventHandler(handler_ref));
                }
                drop(Box::from_raw(ctx_ptr));
            }
            return Err(err);
        }

        Ok(Self {
            consumer,
            hotkey_ref,
            handler_ref,
            ctx_ptr,
        })
    }

    /// Pops the next hotkey event from the lock-free ring buffer without blocking.
    pub fn try_recv(&mut self) -> Option<RawTapEvent> {
        self.consumer.pop().ok()
    }

    /// Unregisters the Carbon hotkey and removes its handler cleanly.
    ///
    /// Idempotent; a non-zero Carbon status is logged, never fatal. Events already in the ring
    /// can still be read.
    pub fn stop(&mut self) {
        // SAFETY: Unregistering the hotkey and removing the event handler guarantees HIToolbox
        // will never invoke `carbon_hotkey_handler` again before `ctx_ptr` is reclaimed.
        unsafe {
            if !self.hotkey_ref.is_null() {
                log_carbon_status(
                    "UnregisterEventHotKey",
                    UnregisterEventHotKey(self.hotkey_ref),
                );
                self.hotkey_ref = ptr::null_mut();
            }
            if !self.handler_ref.is_null() {
                log_carbon_status("RemoveEventHandler", RemoveEventHandler(self.handler_ref));
                self.handler_ref = ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                drop(Box::from_raw(self.ctx_ptr));
                self.ctx_ptr = ptr::null_mut();
            }
        }
    }
}

/// Maps a Carbon `OSStatus` to `Ok` (`noErr`) or [`MacOsError::PlatformApi`] naming `api`.
fn carbon_status(api: &'static str, status: i32) -> MacOsResult<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(MacOsError::PlatformApi {
            api,
            reason: format!("OSStatus {status}"),
        })
    }
}

/// Logs a non-zero Carbon teardown status; teardown has no caller to return it to.
fn log_carbon_status(api: &'static str, status: i32) {
    if let Err(err) = carbon_status(api, status) {
        eprintln!("owo-macos: Carbon hotkey teardown: {err}");
    }
}

impl Drop for CarbonHotKeyHandle {
    /// Calls [`CarbonHotKeyHandle::stop`].
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carbon_status_maps_no_err_to_ok_and_anything_else_to_platform_api_error() {
        assert!(carbon_status("RegisterEventHotKey", 0).is_ok());
        assert!(matches!(
            carbon_status("RegisterEventHotKey", -9878),
            Err(MacOsError::PlatformApi { api: "RegisterEventHotKey", reason })
                if reason == "OSStatus -9878"
        ));
    }

    #[test]
    fn tap_health_requires_live_thread_valid_enabled_port_and_ax_trust() {
        assert!(is_tap_healthy_from_probes(
            true,
            true,
            true,
            AccessibilityStatus::Trusted
        ));
        assert!(!is_tap_healthy_from_probes(
            false,
            true,
            true,
            AccessibilityStatus::Trusted
        ));
        assert!(!is_tap_healthy_from_probes(
            true,
            false,
            true,
            AccessibilityStatus::Trusted
        ));
        assert!(!is_tap_healthy_from_probes(
            true,
            true,
            false,
            AccessibilityStatus::Trusted
        ));
        assert!(!is_tap_healthy_from_probes(
            true,
            true,
            true,
            AccessibilityStatus::NotTrusted
        ));
        assert!(!is_tap_healthy_from_probes(
            true,
            true,
            true,
            AccessibilityStatus::TapUnavailable
        ));
    }
}
