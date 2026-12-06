//! Pure, deterministic, clock-injected `HotkeyStateMachine` (`u64` monotonic nanoseconds
//! matching `mach_absolute_time()` / `AudioTimeStamp::mHostTime`).

use serde::{Deserialize, Serialize};

use crate::error::{MacOsError, MacOsResult};

/// macOS virtual keycode for `Fn` / Globe (`kVK_Function = 63` / `0x3F`).
pub const KVK_FUNCTION: u16 = 63;
/// macOS virtual keycode for Right Option (`kVK_RightOption = 61` / `0x3D`).
pub const KVK_RIGHT_OPTION: u16 = 61;
/// macOS virtual keycode for ANSI `B` (`kVK_ANSI_B = 11` / `0x0B`) used by opt-in `Cmd+Shift+B`.
pub const KVK_ANSI_B: u16 = 11;
/// macOS virtual keycode for ANSI `O` (`kVK_ANSI_O = 31` / `0x1F`) used by `Cmd+O`.
pub const KVK_ANSI_O: u16 = 31;
/// macOS virtual keycode for Escape (`kVK_Escape = 53` / `0x35`).
pub const KVK_ESCAPE: u16 = 53;
/// Default hold threshold separating a push-to-talk hold from a quick tap (`250 ms`).
pub const DEFAULT_HOLD_THRESHOLD_NS: u64 = 250_000_000;
/// Default double-tap window for entering `HandsFreeActive` (`350 ms`).
pub const DEFAULT_DOUBLE_TAP_WINDOW_NS: u64 = 350_000_000;
/// Minimum allowed hold threshold (`50 ms`).
pub const MIN_HOLD_THRESHOLD_NS: u64 = 50_000_000;
/// Maximum allowed hold threshold (`2_000 ms`).
pub const MAX_HOLD_THRESHOLD_NS: u64 = 2_000_000_000;
/// Minimum allowed double-tap window (`100 ms`).
pub const MIN_DOUBLE_TAP_WINDOW_NS: u64 = 100_000_000;
/// Maximum allowed double-tap window (`1_500 ms`).
pub const MAX_DOUBLE_TAP_WINDOW_NS: u64 = 1_500_000_000;
/// CoreGraphics `kCGEventTapDisabledByTimeout` raw event type (`0xFFFFFFFE`).
pub const CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
/// CoreGraphics `kCGEventTapDisabledByUserInput` raw event type (`0xFFFFFFFF`).
pub const CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;

/// Modifier bitmask matching `CGEventFlags` bits needed for hotkey state transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct ModifierFlags(u64);

impl ModifierFlags {
    /// `kCGEventFlagMaskShift` (`1 << 17`).
    pub const SHIFT: Self = Self(1 << 17);
    /// `kCGEventFlagMaskControl` (`1 << 18`).
    pub const CONTROL: Self = Self(1 << 18);
    /// `kCGEventFlagMaskAlternate` (`1 << 19`).
    pub const ALTERNATE: Self = Self(1 << 19);
    /// `kCGEventFlagMaskCommand` (`1 << 20`).
    pub const COMMAND: Self = Self(1 << 20);
    /// `kCGEventFlagMaskSecondaryFn` (`1 << 23`).
    pub const SECONDARY_FN: Self = Self(1 << 23);

    /// Returns an empty modifier mask.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Returns the raw `CGEventFlags`-compatible bit representation.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Constructs a [`ModifierFlags`] value from raw `CGEventFlags` bits.
    pub const fn from_bits_truncate(bits: u64) -> Self {
        let mask = Self::SHIFT.0
            | Self::CONTROL.0
            | Self::ALTERNATE.0
            | Self::COMMAND.0
            | Self::SECONDARY_FN.0;
        Self(bits & mask)
    }

    /// Returns the union of two flag masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when all bits in `other` are set on `self`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Primary physical trigger key supported by [`HotkeyStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerKey {
    /// Apple keyboard `Fn` / Globe (`kVK_Function = 63`, `MaskSecondaryFn`).
    #[default]
    Fn,
    /// Third-party / mechanical keyboard fallback (`kVK_RightOption = 61`, `MaskAlternate`).
    RightOption,
    /// `Cmd+O` chord (`kVK_ANSI_O = 31` + `MaskCommand`, swallowed by `CGEventTap`).
    CommandO,
}

impl TriggerKey {
    /// Returns the virtual keycode for this trigger.
    pub const fn keycode(self) -> u16 {
        match self {
            Self::Fn => KVK_FUNCTION,
            Self::RightOption => KVK_RIGHT_OPTION,
            Self::CommandO => KVK_ANSI_O,
        }
    }

    /// Returns the `CGEventFlags` bit corresponding to this trigger being held down.
    pub const fn flag(self) -> ModifierFlags {
        match self {
            Self::Fn => ModifierFlags::SECONDARY_FN,
            Self::RightOption => ModifierFlags::ALTERNATE,
            Self::CommandO => ModifierFlags::COMMAND,
        }
    }
}

/// Returns `true` when `flags` carries `Command` without `Shift`, `Control`, or `Option`.
pub const fn is_command_o_modifiers(flags: ModifierFlags) -> bool {
    flags.contains(ModifierFlags::COMMAND)
        && !flags.contains(ModifierFlags::SHIFT)
        && !flags.contains(ModifierFlags::CONTROL)
        && !flags.contains(ModifierFlags::ALTERNATE)
}

/// Configuration for [`HotkeyStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeyConfig {
    /// Active physical trigger key (`Fn` or `RightOption`).
    pub trigger: TriggerKey,
    /// Hold duration in nanoseconds distinguishing hold-to-talk from a quick tap.
    pub hold_threshold_ns: u64,
    /// Maximum inter-tap gap in nanoseconds to engage `HandsFreeActive`.
    pub double_tap_window_ns: u64,
    /// Whether `Fn+Cmd` activates `CommandModeActive`.
    pub enable_command_mode: bool,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            trigger: TriggerKey::Fn,
            hold_threshold_ns: DEFAULT_HOLD_THRESHOLD_NS,
            double_tap_window_ns: DEFAULT_DOUBLE_TAP_WINDOW_NS,
            enable_command_mode: true,
        }
    }
}

impl HotkeyConfig {
    /// Validates timing bounds up front (`PROG-075`).
    pub fn validate(&self) -> MacOsResult<()> {
        if !(MIN_HOLD_THRESHOLD_NS..=MAX_HOLD_THRESHOLD_NS).contains(&self.hold_threshold_ns) {
            return Err(MacOsError::InvalidConfig {
                field: "hotkeys.hold_threshold_ns",
                reason: format!(
                    "value {} must be in {MIN_HOLD_THRESHOLD_NS}..={MAX_HOLD_THRESHOLD_NS}",
                    self.hold_threshold_ns
                ),
            });
        }
        if !(MIN_DOUBLE_TAP_WINDOW_NS..=MAX_DOUBLE_TAP_WINDOW_NS)
            .contains(&self.double_tap_window_ns)
        {
            return Err(MacOsError::InvalidConfig {
                field: "hotkeys.double_tap_window_ns",
                reason: format!(
                    "value {} must be in {MIN_DOUBLE_TAP_WINDOW_NS}..={MAX_DOUBLE_TAP_WINDOW_NS}",
                    self.double_tap_window_ns
                ),
            });
        }
        Ok(())
    }
}

/// Public state of [`HotkeyStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotkeyState {
    /// No capture active; waiting for a trigger press.
    Idle,
    /// Trigger pressed; capture started immediately while resolving tap vs hold.
    PendingTapOrHold,
    /// Trigger held past `hold_threshold_ns`; release commits dictation.
    HoldingPushToTalk,
    /// Double-tap engaged; stays capturing after release until next trigger tap or `Escape`.
    HandsFreeActive,
    /// `Fn+Cmd` chord active for in-place selection rewrite.
    CommandModeActive,
}

/// Reason macOS temporarily disabled the `CGEventTap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapDisableReason {
    /// `kCGEventTapDisabledByTimeout` (`0xFFFFFFFE`).
    Timeout,
    /// `kCGEventTapDisabledByUserInput` (`0xFFFFFFFF`).
    UserInput,
}

/// Tiny `Copy` event pushed from the non-blocking `CGEventTap` callback into the ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawTapEvent {
    /// Modifier key state transition (`kCGEventFlagsChanged`).
    FlagsChanged {
        /// Monotonic timestamp in nanoseconds (`mach_absolute_time` domain).
        timestamp_ns: u64,
        /// Physical virtual keycode from `kCGKeyboardEventKeycode`.
        keycode: u16,
        /// Current modifier mask.
        flags: ModifierFlags,
    },
    /// Key press (`kCGEventKeyDown` — only forwarded for `Escape` and, when active, `Cmd+O`).
    KeyDown {
        /// Monotonic timestamp in nanoseconds.
        timestamp_ns: u64,
        /// Virtual keycode.
        keycode: u16,
        /// Current modifier mask.
        flags: ModifierFlags,
    },
    /// Key release (`kCGEventKeyUp`).
    KeyUp {
        /// Monotonic timestamp in nanoseconds.
        timestamp_ns: u64,
        /// Virtual keycode.
        keycode: u16,
        /// Current modifier mask.
        flags: ModifierFlags,
    },
    /// Keycode-less signal that another non-Escape key was pressed while `Fn` was held
    /// (e.g. `Fn+Backspace`, `Fn+Arrows`, `Fn+F1..12`), suppressing dictation without
    /// ever recording or forwarding keycodes or characters (zero keylogging).
    OtherKeyPressed {
        /// Monotonic timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Tap auto-disabled by macOS due to callback timeout and re-enabled.
    TapDisabledByTimeout {
        /// Monotonic timestamp in nanoseconds when recovery fired.
        timestamp_ns: u64,
    },
    /// Tap disabled by user input and re-enabled.
    TapDisabledByUserInput {
        /// Monotonic timestamp in nanoseconds when recovery fired.
        timestamp_ns: u64,
    },
    /// Periodic clock tick allowing threshold promotion (`PendingTapOrHold -> HoldingPushToTalk`).
    Tick {
        /// Monotonic timestamp in nanoseconds.
        timestamp_ns: u64,
    },
}

/// Deterministic action emitted by [`HotkeyStateMachine::handle_event`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotkeyAction {
    /// Immediately start audio capture / Pre-Roll Ring drain and LLM prefix pre-warm.
    CaptureStart {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Commit captured audio for ASR/LLM dictation cleanup and injection.
    CommitDictation {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Discard active capture cleanly without injecting text.
    CancelDictation {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Promote active capture into hands-free mode after a double-tap.
    EnterHandsFree {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Start Command Mode capture (`Fn+Cmd`) for in-place selection rewrite.
    StartCommandMode {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Commit Command Mode capture on trigger release.
    CommitCommandMode {
        /// Monotonic event timestamp in nanoseconds.
        timestamp_ns: u64,
    },
    /// Structured recovery notification that the `CGEventTap` was re-enabled.
    TapReenabled {
        /// Cause of tap disablement.
        reason: TapDisableReason,
        /// Monotonic recovery timestamp in nanoseconds.
        timestamp_ns: u64,
    },
}

/// Pure, clock-injected hotkey state machine with zero FFI or I/O dependencies.
#[derive(Debug, Clone)]
pub struct HotkeyStateMachine {
    config: HotkeyConfig,
    state: HotkeyState,
    press_started_ns: Option<u64>,
    last_short_tap_release_ns: Option<u64>,
    second_tap_candidate: bool,
    hands_free_stop_pressed: bool,
    cmd_o_held: bool,
}

impl HotkeyStateMachine {
    /// Creates a new [`HotkeyStateMachine`] after validating `config`.
    pub fn new(config: HotkeyConfig) -> MacOsResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            state: HotkeyState::Idle,
            press_started_ns: None,
            last_short_tap_release_ns: None,
            second_tap_candidate: false,
            hands_free_stop_pressed: false,
            cmd_o_held: false,
        })
    }

    /// Returns the active configuration.
    pub fn config(&self) -> HotkeyConfig {
        self.config
    }

    /// Returns the current [`HotkeyState`].
    pub fn state(&self) -> HotkeyState {
        self.state
    }

    /// Enters [`HotkeyState::HandsFreeActive`] from an external trigger (such as clicking the
    /// resting OwO Pill), so `Escape` cancels and a trigger tap commits hands-free dictation.
    pub fn enter_hands_free(&mut self) {
        self.state = HotkeyState::HandsFreeActive;
        self.press_started_ns = None;
        self.last_short_tap_release_ns = None;
        self.second_tap_candidate = false;
        self.hands_free_stop_pressed = false;
        self.cmd_o_held = false;
    }

    /// Advances the state machine by one [`RawTapEvent`] and returns emitted actions.
    pub fn handle_event(&mut self, event: RawTapEvent) -> Vec<HotkeyAction> {
        match event {
            RawTapEvent::TapDisabledByTimeout { timestamp_ns } => {
                self.cmd_o_held = false;
                vec![HotkeyAction::TapReenabled {
                    reason: TapDisableReason::Timeout,
                    timestamp_ns,
                }]
            }
            RawTapEvent::TapDisabledByUserInput { timestamp_ns } => {
                self.cmd_o_held = false;
                vec![HotkeyAction::TapReenabled {
                    reason: TapDisableReason::UserInput,
                    timestamp_ns,
                }]
            }
            RawTapEvent::Tick { timestamp_ns } => {
                self.handle_tick(timestamp_ns);
                Vec::new()
            }
            RawTapEvent::KeyDown {
                timestamp_ns,
                keycode,
                flags,
            } => self.handle_key_down(timestamp_ns, keycode, flags),
            RawTapEvent::KeyUp {
                timestamp_ns,
                keycode,
                ..
            } => self.handle_key_up(timestamp_ns, keycode),
            RawTapEvent::OtherKeyPressed { timestamp_ns } => {
                self.handle_other_key_pressed(timestamp_ns)
            }
            RawTapEvent::FlagsChanged {
                timestamp_ns,
                keycode,
                flags,
            } => self.handle_flags_changed(timestamp_ns, keycode, flags),
        }
    }

    fn handle_other_key_pressed(&mut self, timestamp_ns: u64) -> Vec<HotkeyAction> {
        if self.config.trigger != TriggerKey::Fn {
            return Vec::new();
        }
        match self.state {
            HotkeyState::Idle => Vec::new(),
            HotkeyState::PendingTapOrHold
            | HotkeyState::HoldingPushToTalk
            | HotkeyState::CommandModeActive => {
                self.reset_to_idle();
                vec![HotkeyAction::CancelDictation { timestamp_ns }]
            }
            HotkeyState::HandsFreeActive => {
                self.hands_free_stop_pressed = false;
                Vec::new()
            }
        }
    }

    fn handle_tick(&mut self, timestamp_ns: u64) {
        if self.state == HotkeyState::PendingTapOrHold
            && let Some(press_ns) = self.press_started_ns
            && elapsed_ns(timestamp_ns, press_ns) >= self.config.hold_threshold_ns
        {
            self.state = HotkeyState::HoldingPushToTalk;
            self.second_tap_candidate = false;
        }
    }

    fn handle_key_down(
        &mut self,
        timestamp_ns: u64,
        keycode: u16,
        flags: ModifierFlags,
    ) -> Vec<HotkeyAction> {
        if keycode == KVK_ESCAPE {
            if self.state == HotkeyState::Idle {
                return Vec::new();
            }
            self.reset_to_idle();
            return vec![HotkeyAction::CancelDictation { timestamp_ns }];
        }
        if self.config.trigger == TriggerKey::CommandO
            && keycode == KVK_ANSI_O
            && is_command_o_modifiers(flags)
        {
            if self.cmd_o_held {
                return Vec::new();
            }
            self.cmd_o_held = true;
            return self.handle_trigger_press(timestamp_ns, false);
        }
        Vec::new()
    }

    fn handle_key_up(&mut self, timestamp_ns: u64, keycode: u16) -> Vec<HotkeyAction> {
        if self.config.trigger == TriggerKey::CommandO && keycode == KVK_ANSI_O && self.cmd_o_held {
            self.cmd_o_held = false;
            return self.handle_trigger_release(timestamp_ns);
        }
        Vec::new()
    }

    fn handle_flags_changed(
        &mut self,
        timestamp_ns: u64,
        keycode: u16,
        flags: ModifierFlags,
    ) -> Vec<HotkeyAction> {
        if self.config.trigger == TriggerKey::CommandO {
            if self.cmd_o_held && !flags.contains(ModifierFlags::COMMAND) {
                self.cmd_o_held = false;
                return self.handle_trigger_release(timestamp_ns);
            }
            return Vec::new();
        }

        let trigger_flag = self.config.trigger.flag();
        let trigger_keycode = self.config.trigger.keycode();
        let trigger_down = flags.contains(trigger_flag);
        let is_trigger_key = keycode == trigger_keycode;
        let is_fn_cmd_chord = self.config.enable_command_mode
            && self.config.trigger == TriggerKey::Fn
            && flags.contains(ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND));

        match self.state {
            HotkeyState::Idle => {
                if !is_trigger_key || !trigger_down {
                    return Vec::new();
                }
                self.handle_trigger_press(timestamp_ns, is_fn_cmd_chord)
            }

            HotkeyState::PendingTapOrHold => {
                if is_fn_cmd_chord {
                    self.state = HotkeyState::CommandModeActive;
                    self.second_tap_candidate = false;
                    self.last_short_tap_release_ns = None;
                    return vec![HotkeyAction::StartCommandMode { timestamp_ns }];
                }
                if trigger_down {
                    return Vec::new();
                }
                self.handle_trigger_release(timestamp_ns)
            }

            HotkeyState::HoldingPushToTalk => {
                if is_fn_cmd_chord {
                    self.state = HotkeyState::CommandModeActive;
                    self.second_tap_candidate = false;
                    self.last_short_tap_release_ns = None;
                    return vec![HotkeyAction::StartCommandMode { timestamp_ns }];
                }
                if !trigger_down {
                    return self.handle_trigger_release(timestamp_ns);
                }
                Vec::new()
            }

            HotkeyState::CommandModeActive => {
                if !trigger_down {
                    return self.handle_trigger_release(timestamp_ns);
                }
                Vec::new()
            }

            HotkeyState::HandsFreeActive => {
                if is_trigger_key && trigger_down {
                    return self.handle_trigger_press(timestamp_ns, false);
                }
                if self.hands_free_stop_pressed && !trigger_down {
                    return self.handle_trigger_release(timestamp_ns);
                }
                Vec::new()
            }
        }
    }

    fn handle_trigger_press(
        &mut self,
        timestamp_ns: u64,
        is_fn_cmd_chord: bool,
    ) -> Vec<HotkeyAction> {
        match self.state {
            HotkeyState::Idle => {
                if is_fn_cmd_chord {
                    self.state = HotkeyState::CommandModeActive;
                    self.press_started_ns = Some(timestamp_ns);
                    self.last_short_tap_release_ns = None;
                    self.second_tap_candidate = false;
                    return vec![HotkeyAction::StartCommandMode { timestamp_ns }];
                }

                let within_double_tap =
                    self.last_short_tap_release_ns.is_some_and(|prev_release| {
                        elapsed_ns(timestamp_ns, prev_release) <= self.config.double_tap_window_ns
                    });
                self.state = HotkeyState::PendingTapOrHold;
                self.press_started_ns = Some(timestamp_ns);
                self.second_tap_candidate = within_double_tap;
                vec![HotkeyAction::CaptureStart { timestamp_ns }]
            }
            HotkeyState::HandsFreeActive => {
                self.hands_free_stop_pressed = true;
                Vec::new()
            }
            HotkeyState::PendingTapOrHold
            | HotkeyState::HoldingPushToTalk
            | HotkeyState::CommandModeActive => Vec::new(),
        }
    }

    fn handle_trigger_release(&mut self, timestamp_ns: u64) -> Vec<HotkeyAction> {
        match self.state {
            HotkeyState::Idle => Vec::new(),
            HotkeyState::PendingTapOrHold => {
                let held_ns = self
                    .press_started_ns
                    .map_or(0, |press_ns| elapsed_ns(timestamp_ns, press_ns));
                if held_ns >= self.config.hold_threshold_ns {
                    self.reset_to_idle();
                    return vec![HotkeyAction::CommitDictation { timestamp_ns }];
                }

                if self.second_tap_candidate {
                    self.state = HotkeyState::HandsFreeActive;
                    self.press_started_ns = None;
                    self.last_short_tap_release_ns = None;
                    self.second_tap_candidate = false;
                    self.hands_free_stop_pressed = false;
                    return vec![HotkeyAction::EnterHandsFree { timestamp_ns }];
                }

                // Single accidental quick tap below hold threshold: discard capture cleanly.
                self.reset_to_idle();
                self.last_short_tap_release_ns = Some(timestamp_ns);
                vec![HotkeyAction::CancelDictation { timestamp_ns }]
            }
            HotkeyState::HoldingPushToTalk => {
                self.reset_to_idle();
                vec![HotkeyAction::CommitDictation { timestamp_ns }]
            }
            HotkeyState::HandsFreeActive => {
                if self.hands_free_stop_pressed {
                    self.reset_to_idle();
                    return vec![HotkeyAction::CommitDictation { timestamp_ns }];
                }
                Vec::new()
            }
            HotkeyState::CommandModeActive => {
                self.reset_to_idle();
                vec![HotkeyAction::CommitCommandMode { timestamp_ns }]
            }
        }
    }

    fn reset_to_idle(&mut self) {
        self.state = HotkeyState::Idle;
        self.press_started_ns = None;
        self.last_short_tap_release_ns = None;
        self.second_tap_candidate = false;
        self.hands_free_stop_pressed = false;
        self.cmd_o_held = false;
    }
}

/// Computes monotonic elapsed nanoseconds, clamping to `0` if a clock source ever regresses.
fn elapsed_ns(now_ns: u64, earlier_ns: u64) -> u64 {
    // saturating_sub - clamping non-monotonic timestamps to zero avoids underflow without panicking.
    now_ns.saturating_sub(earlier_ns)
}
