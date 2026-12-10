//! Native Apple Silicon OwO Pill floating HUD (`NSPanel` + `NSGlassEffectView` / `NSVisualEffectView`),
//! exact `.owo-spec/tokens/tokens.json` styling, pure state machine, 0 Hz idle pause gating,
//! three-segment capsule geometry, and lock-free audio meter bridge.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject};
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel,
};
use objc2_app_kit::{
    NSAnimatablePropertyContainer, NSAnimationContext, NSApplication,
    NSApplicationActivationPolicy, NSBackingStoreType, NSBezelStyle, NSBezierPath, NSButton,
    NSColor, NSControl, NSEvent, NSGlassEffectView, NSGlassEffectViewStyle, NSImage,
    NSLineCapStyle, NSLineJoinStyle, NSPanel, NSResponder, NSScreen, NSStatusWindowLevel, NSView,
    NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView,
    NSWindow, NSWindowCollectionBehavior, NSWindowStyleMask,
};
use objc2_core_foundation::CGFloat;
use objc2_foundation::{NSObject, NSPoint, NSRect, NSSize, NSString};
use owo_audio::meter::{HUD_BAND_COUNT, MeterConsumer, MeterFrame};
use serde::{Deserialize, Serialize};

use crate::error::{MacOsError, MacOsResult};
use crate::theme::UnifiedTheme;

/// Default minimum visible duration (`300 ms`) for the `Starting` spin-up ready animation.
pub const DEFAULT_SPIN_UP_MIN_NS: u64 = 300_000_000;
/// Default commit-confirmation flash duration (`600 ms`) before returning to idle.
pub const DEFAULT_COMMIT_FLASH_NS: u64 = 600_000_000;
/// Default alert error display duration (`2_500 ms`) before returning to idle.
pub const DEFAULT_ERROR_DISPLAY_NS: u64 = 2_500_000_000;
/// Default active OwO Pill logical width in points.
pub const DEFAULT_PILL_WIDTH_PT: f64 = 148.0;
/// Default active OwO Pill logical height in points.
pub const DEFAULT_PILL_HEIGHT_PT: f64 = 32.0;
/// Default condensed `0 Hz` resting capsule logical width in points.
pub const DEFAULT_RESTING_PILL_WIDTH_PT: f64 = 56.0;
/// Default condensed `0 Hz` resting capsule logical height in points (`cornerRadius = 6 pt`).
pub const DEFAULT_RESTING_PILL_HEIGHT_PT: f64 = 12.0;
/// Smooth CoreAnimation resize duration (seconds) between resting (`56×12`) and active (`148×32`).
pub const DEFAULT_PILL_RESIZE_DURATION_SECS: f64 = 0.16;
/// Default bottom clearance above the active screen's visible frame (Dock-safe) in points.
pub const DEFAULT_PILL_BOTTOM_MARGIN_PT: f64 = 18.0;
/// Default minimum horizontal inset from visible screen edges in points.
pub const DEFAULT_PILL_EDGE_INSET_PT: f64 = 12.0;
/// Default horizontal padding inside the capsule around the left/right circular buttons in points.
pub const DEFAULT_PILL_INNER_PADDING_PT: f64 = 4.0;
/// Default gap between the circular buttons and the center Metal waveform canvas in points.
pub const DEFAULT_PILL_SEGMENT_GAP_PT: f64 = 6.0;
/// Default fast attack smoothing coefficient for waveform bar rise (< 1 frame at 120 Hz).
pub const DEFAULT_WAVEFORM_ATTACK_ALPHA: f32 = 0.65;
/// Default smooth release smoothing coefficient for waveform bar decay at 120 Hz.
pub const DEFAULT_WAVEFORM_RELEASE_ALPHA: f32 = 0.22;
/// ProMotion minimum target frame rate (Hz).
pub const PROMOTION_MIN_FPS: f32 = 60.0;
/// ProMotion maximum target frame rate (Hz).
pub const PROMOTION_MAX_FPS: f32 = 120.0;
/// ProMotion preferred target frame rate (Hz).
pub const PROMOTION_PREFERRED_FPS: f32 = 120.0;
/// Preferred frame latency for `CAMetalDisplayLink` (`1.0` frame inside the 8.33 ms budget).
pub const DEFAULT_PREFERRED_FRAME_LATENCY: f32 = 1.0;

/// Exact sRGB + alpha color value derived from `.owo-spec/tokens/tokens.json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OwOColor {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
    /// Opacity (`0.0..=1.0`).
    pub a: f32,
}

impl OwOColor {
    /// Constructs an opaque sRGB color.
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 1.0 }
    }

    /// Constructs a translucent sRGB color.
    pub const fn rgba(r: u8, g: u8, b: u8, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// Returns normalized floating-point `[r, g, b, a]` components in `0.0..=1.0`.
    pub fn to_rgba_f32(self) -> [f32; 4] {
        [
            f32::from(self.r) / 255.0,
            f32::from(self.g) / 255.0,
            f32::from(self.b) / 255.0,
            clamp_unit(self.a),
        ]
    }

    /// Returns a copy of this color with an overridden alpha value clamped to `0.0..=1.0`.
    pub fn with_alpha(self, alpha: f32) -> Self {
        Self {
            a: clamp_unit(alpha),
            ..self
        }
    }

    /// Formats the RGB channels as uppercase `#RRGGBB`.
    pub fn to_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }

    /// Converts this token color into an AppKit `NSColor` in sRGB space.
    pub fn to_ns_color(self) -> Retained<NSColor> {
        let [r, g, b, a] = self.to_rgba_f32();
        NSColor::colorWithSRGBRed_green_blue_alpha(
            CGFloat::from(r),
            CGFloat::from(g),
            CGFloat::from(b),
            CGFloat::from(a),
        )
    }
}

/// Canonical OwO Line design tokens matching `.owo-spec/tokens/tokens.json` verbatim.
pub struct OwOTokens;

impl OwOTokens {
    /// `surfaces.void`: `#04050A`.
    pub const VOID: OwOColor = OwOColor::rgb(4, 5, 10);
    /// `surfaces.anodized`: `#101113` (Anodized Black capsule shell).
    pub const ANODIZED: OwOColor = OwOColor::rgb(16, 17, 19);
    /// `surfaces.recessed`: `#121417`.
    pub const RECESSED: OwOColor = OwOColor::rgb(18, 20, 23);
    /// `surfaces.milled`: `#17191D` (Milled Panel).
    pub const MILLED: OwOColor = OwOColor::rgb(23, 25, 29);
    /// `surfaces.elevated`: `#1F2228` (Elevated button surface).
    pub const ELEVATED: OwOColor = OwOColor::rgb(31, 34, 40);

    /// `ink.primary`: `#ECEAE4` (Warm Ink — commit button fill & primary glyphs).
    pub const WARM_INK: OwOColor = OwOColor::rgb(236, 234, 228);
    /// `ink.muted`: `#8C8F96` (Muted secondary glyphs).
    pub const MUTED: OwOColor = OwOColor::rgb(140, 143, 150);

    /// `brand.brass`: `#C8A86B` (Satin Brass hairline / accent).
    pub const SATIN_BRASS: OwOColor = OwOColor::rgb(200, 168, 107);
    /// `brand.brassHighlight`: `#DEC084`.
    pub const BRASS_HIGHLIGHT: OwOColor = OwOColor::rgb(222, 192, 132);
    /// `brand.starlight`: `#8DB4FF`.
    pub const STARLIGHT: OwOColor = OwOColor::rgb(141, 180, 255);

    /// `states.idle`: `#7C5CFF` (Idle Violet).
    pub const IDLE_VIOLET: OwOColor = OwOColor::rgb(124, 92, 255);
    /// `states.thinking`: `#39C5CF` (Telemetry Cyan — Listening / Recording).
    pub const TELEMETRY_CYAN: OwOColor = OwOColor::rgb(57, 197, 207);
    /// `states.working`: `#E3B341` (Working Amber — Transcribing / Processing).
    pub const WORKING_AMBER: OwOColor = OwOColor::rgb(227, 179, 65);
    /// `states.happy`: `#56D364` (Status Green — Brief Commit Confirmation).
    pub const STATUS_GREEN: OwOColor = OwOColor::rgb(86, 211, 100);
    /// `states.alert`: `#FF6A5C` (Alert Coral — Permission or Injection Error).
    pub const ALERT_CORAL: OwOColor = OwOColor::rgb(255, 106, 92);
    /// `states.sleeping`: `#282A5C` (Sleeping Indigo).
    pub const SLEEPING_INDIGO: OwOColor = OwOColor::rgb(40, 42, 92);

    /// `borders.hairline`: `rgba(255, 255, 255, 0.085)`.
    pub const HAIRLINE: OwOColor = OwOColor::rgba(255, 255, 255, 0.085);
    /// `borders.hairlineStrong`: `rgba(255, 255, 255, 0.16)`.
    pub const HAIRLINE_STRONG: OwOColor = OwOColor::rgba(255, 255, 255, 0.16);
    /// `borders.brassSubtle`: `rgba(200, 168, 107, 0.34)`.
    pub const BRASS_SUBTLE: OwOColor = OwOColor::rgba(200, 168, 107, 0.34);
}

/// Visual/functional state of the floating OwO Pill HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudState {
    /// Pill is hidden; `CAMetalDisplayLink` MUST be paused (`0 Hz / 0 mW`).
    #[default]
    Hidden,
    /// Condensed persistent idle capsule (`56 × 12 pt`); `CAMetalDisplayLink` MUST stay paused (`0 Hz / 0 mW`).
    Resting,
    /// Audio capture & ASR warming up before microphone is live (`#8DB4FF` Starlight).
    Starting,
    /// Active microphone listening / dictation recording (`#39C5CF` Telemetry Cyan).
    Listening,
    /// Active `Fn+Cmd` Command Mode listening (`#C8A86B` Satin Brass accent and border).
    CommandListening,
    /// ASR / local LLM cleanup in progress (`#E3B341` Working Amber pulse).
    Processing,
    /// Dual-channel Meeting Mode recording (`#39C5CF` Telemetry Cyan + Satin Brass hairline).
    MeetingRecording,
    /// Automatic meeting detection prompt (`×` = dismiss + snooze, `✓` = start meeting).
    MeetingDetected,
    /// Brief commit confirmation flash (`#56D364` Status Green, default 600 ms).
    Committed,
    /// Permission, dead-tap, or text injection alert (`#FF6A5C` Alert Coral).
    Error,
    /// Low-power suspended / idle breathing (`#282A5C` Sleeping Indigo / `#7C5CFF` Idle Violet).
    Sleeping,
}

impl HudState {
    /// Returns `true` when the floating pill panel is shown on screen (including [`HudState::Resting`]).
    pub const fn is_visible(self) -> bool {
        !matches!(self, Self::Hidden)
    }

    /// Returns `true` when 120 Hz Metal waveform animation should run.
    ///
    /// Strictly `false` for both [`HudState::Hidden`] and [`HudState::Resting`] so
    /// `CAMetalDisplayLink` stays paused at `0 Hz / 0 mW` whenever dictation is idle.
    pub const fn is_animating(self) -> bool {
        !matches!(self, Self::Hidden | Self::Resting)
    }

    /// Returns `true` when the pill is in its condensed `0 Hz` resting capsule state.
    pub const fn is_resting(self) -> bool {
        matches!(self, Self::Resting)
    }

    /// Returns the numeric shader mode discriminant matching `shaders/owo_pill.metal`.
    pub const fn shader_mode(self) -> u32 {
        match self {
            Self::Hidden => 0,
            Self::Listening => 1,
            Self::Processing => 2,
            Self::MeetingRecording => 3,
            Self::Committed => 4,
            Self::Error => 5,
            Self::Sleeping => 6,
            Self::CommandListening => 7,
            Self::Resting => 8,
            Self::Starting => 9,
            Self::MeetingDetected => 10,
        }
    }

    /// Resolves the canonical OwO Line color theme for this HUD state.
    pub fn theme(self) -> HudTheme {
        UnifiedTheme::default().hud_theme_for_state(self)
    }
}

/// Complete OwO Pill visual palette for a given [`HudState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudTheme {
    /// Capsule primary surface (`#101113` Anodized Black).
    pub surface: OwOColor,
    /// Subtle translucent backdrop tint blending Anodized Black toward state accent.
    pub glass_tint: OwOColor,
    /// State accent driving the procedural Metal SDF waveform & glow.
    pub accent: OwOColor,
    /// Secondary highlight ink (`#ECEAE4` Warm Ink).
    pub secondary_ink: OwOColor,
    /// 1px hairline border color.
    pub border: OwOColor,
    /// Left circular `×` cancel button resting fill (`#1F2228` Elevated).
    pub cancel_surface: OwOColor,
    /// Left circular `×` cancel button pressed/recessed fill (`#17191D` Milled).
    pub cancel_surface_pressed: OwOColor,
    /// Left circular `×` cancel glyph active ink (`#ECEAE4` Warm Ink).
    pub cancel_glyph: OwOColor,
    /// Left circular `×` cancel glyph muted ink (`#8C8F96` Muted).
    pub cancel_glyph_muted: OwOColor,
    /// Right circular `✓` commit button fill (`#ECEAE4` Warm Ink).
    pub commit_surface: OwOColor,
    /// Right circular `✓` commit glyph ink (`#101113` Anodized Black).
    pub commit_glyph: OwOColor,
}

/// User-triggered actions emitted from the floating OwO Pill without stealing focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudAction {
    /// Left dark `×` button clicked — cancel active dictation/capture cleanly.
    Cancel,
    /// Right Warm Ink `✓` button clicked — commit active dictation immediately.
    Commit,
    /// Resting pill capsule clicked — start hands-free dictation without stealing focus.
    StartDictation,
}

/// Events fed into the pure [`HudStateMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudEvent {
    /// Enter audio/ASR warmup state before the microphone is active (`#8DB4FF` Starlight).
    StartWarmup {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Enter active dictation listening state.
    StartListening {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Enter active `Fn+Cmd` Command Mode listening state (`#C8A86B` Satin Brass).
    StartCommandListening {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Enter ASR/LLM processing state.
    StartProcessing {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Enter dual-channel Meeting Mode recording state.
    StartMeeting {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Show the automatic meeting detection prompt (`×` = dismiss + snooze, `✓` = start meeting).
    ShowMeetingDetected {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Show brief commit confirmation flash (returns to idle after `commit_flash_ns`).
    CommitSuccess {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Show non-blocking error alert (returns to idle after `error_display_ns`).
    ShowError {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Transition into low-power sleeping visual state.
    EnterSleep {
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
    /// Return to configured idle state (`Resting` when `resting_pill_enabled`, else `Hidden`),
    /// pausing the display link (`0 Hz / 0 mW`).
    ReturnToIdle,
    /// Explicitly hide the pill completely (`HudState::Hidden`) and pause display link (`0 Hz / 0 mW`).
    Hide,
    /// User clicked the left `×` or right `✓` pill button.
    ButtonClicked {
        /// Which pill button was clicked.
        action: HudAction,
        /// Monotonic nanosecond timestamp.
        timestamp_ns: u64,
    },
}

/// Output of a single [`HudStateMachine`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HudTransition {
    /// Previous HUD state before the event or tick.
    pub previous: HudState,
    /// Resulting HUD state after the event or tick.
    pub current: HudState,
    /// Whether the 120 Hz `CAMetalDisplayLink` must be paused (`true` in `Hidden` and `Resting`).
    pub display_link_paused: bool,
    /// Optional user action to dispatch upstream to the dictation/meeting controller.
    pub action: Option<HudAction>,
}

/// Validated configuration for the floating OwO Pill HUD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudConfig {
    /// Active three-segment pill width in logical points.
    pub width_pt: f64,
    /// Active three-segment pill height in logical points.
    pub height_pt: f64,
    /// Condensed resting capsule width in logical points (`56 pt`).
    pub resting_width_pt: f64,
    /// Condensed resting capsule height in logical points (`12 pt`).
    pub resting_height_pt: f64,
    /// Keep the condensed `0 Hz` resting capsule visible above the Dock while idle (default `true`).
    pub resting_pill_enabled: bool,
    /// Vertical clearance above the active screen's visible frame bottom (points).
    pub bottom_margin_pt: f64,
    /// Minimum horizontal inset from visible screen edges (points).
    pub edge_inset_pt: f64,
    /// Minimum visible duration of the `Starting` spin-up animation (`0` transitions immediately).
    pub spin_up_min_ns: u64,
    /// Duration of the `Committed` Status Green flash (`0` disables flash and returns to idle immediately).
    pub commit_flash_ns: u64,
    /// Duration of the `Error` Alert Coral banner before auto-dismissing (`0` = manual dismiss).
    pub error_display_ns: u64,
}

impl Default for HudConfig {
    fn default() -> Self {
        Self {
            width_pt: DEFAULT_PILL_WIDTH_PT,
            height_pt: DEFAULT_PILL_HEIGHT_PT,
            resting_width_pt: DEFAULT_RESTING_PILL_WIDTH_PT,
            resting_height_pt: DEFAULT_RESTING_PILL_HEIGHT_PT,
            resting_pill_enabled: true,
            bottom_margin_pt: DEFAULT_PILL_BOTTOM_MARGIN_PT,
            edge_inset_pt: DEFAULT_PILL_EDGE_INSET_PT,
            spin_up_min_ns: DEFAULT_SPIN_UP_MIN_NS,
            commit_flash_ns: DEFAULT_COMMIT_FLASH_NS,
            error_display_ns: DEFAULT_ERROR_DISPLAY_NS,
        }
    }
}

impl HudConfig {
    /// Returns the idle [`HudState`] (`Resting` when `resting_pill_enabled`, otherwise `Hidden`).
    pub const fn idle_state(self) -> HudState {
        if self.resting_pill_enabled {
            HudState::Resting
        } else {
            HudState::Hidden
        }
    }

    /// Validates geometry bounds so the active and resting capsules never collapse or overflow.
    pub fn validate(&self) -> MacOsResult<()> {
        if !self.width_pt.is_finite() || self.width_pt < 120.0 || self.width_pt > 640.0 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.width_pt",
                reason: format!(
                    "expected finite width in 120..=640 pt, got {}",
                    self.width_pt
                ),
            });
        }
        if !self.height_pt.is_finite() || self.height_pt < 32.0 || self.height_pt > 96.0 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.height_pt",
                reason: format!(
                    "expected finite height in 32..=96 pt, got {}",
                    self.height_pt
                ),
            });
        }
        if self.width_pt < self.height_pt * 2.8 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.width_pt",
                reason: "pill width must be at least 2.8x height to fit left/center/right segments"
                    .to_owned(),
            });
        }
        if !self.resting_width_pt.is_finite()
            || self.resting_width_pt < 24.0
            || self.resting_width_pt > 160.0
            || self.resting_width_pt > self.width_pt
        {
            return Err(MacOsError::InvalidConfig {
                field: "hud.resting_width_pt",
                reason: format!(
                    "expected finite resting width in 24..=160 pt (<= active width), got {}",
                    self.resting_width_pt
                ),
            });
        }
        if !self.resting_height_pt.is_finite()
            || self.resting_height_pt < 6.0
            || self.resting_height_pt > 32.0
            || self.resting_height_pt > self.height_pt
        {
            return Err(MacOsError::InvalidConfig {
                field: "hud.resting_height_pt",
                reason: format!(
                    "expected finite resting height in 6..=32 pt (<= active height), got {}",
                    self.resting_height_pt
                ),
            });
        }
        if self.resting_width_pt < self.resting_height_pt * 2.0 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.resting_width_pt",
                reason: "resting capsule width must be at least 2.0x resting height".to_owned(),
            });
        }
        if !self.bottom_margin_pt.is_finite() || self.bottom_margin_pt < 0.0 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.bottom_margin_pt",
                reason: "bottom_margin_pt must be finite and non-negative".to_owned(),
            });
        }
        if !self.edge_inset_pt.is_finite() || self.edge_inset_pt < 0.0 {
            return Err(MacOsError::InvalidConfig {
                field: "hud.edge_inset_pt",
                reason: "edge_inset_pt must be finite and non-negative".to_owned(),
            });
        }
        Ok(())
    }
}

/// Pure, clock-injected HUD state machine enforcing `0 Hz / 0 mW` idle pause gating.
#[derive(Debug, Clone)]
pub struct HudStateMachine {
    config: HudConfig,
    state: HudState,
    state_entered_ns: u64,
    auto_hide_deadline_ns: Option<u64>,
    pending_ready_state: Option<HudState>,
}

impl HudStateMachine {
    /// Constructs a new HUD state machine starting in `config.idle_state()` (`Resting` or `Hidden`,
    /// both strictly paused at `0 Hz / 0 mW`).
    pub fn new(config: HudConfig) -> MacOsResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            state: config.idle_state(),
            state_entered_ns: 0,
            auto_hide_deadline_ns: None,
            pending_ready_state: None,
        })
    }

    /// Returns `true` when the audio pipeline is ready and waiting for the `Starting` spin-up
    /// minimum dwell to finish before promoting to `Listening` or `CommandListening`.
    pub const fn has_pending_ready(&self) -> bool {
        self.pending_ready_state.is_some()
    }

    /// Clears any deferred `Starting -> Listening | CommandListening` promotion without changing
    /// the current visual state (used when a short tap cancels across a double-tap window).
    pub fn clear_pending_ready(&mut self) {
        self.pending_ready_state = None;
    }

    /// Returns the current [`HudState`].
    pub const fn state(&self) -> HudState {
        self.state
    }

    /// Returns `true` when the `CAMetalDisplayLink` must be paused (`0 Hz / 0 mW`).
    pub const fn is_display_link_paused(&self) -> bool {
        !self.state.is_animating()
    }

    /// Returns the active [`HudTheme`] for the current state.
    pub fn theme(&self) -> HudTheme {
        self.state.theme()
    }

    /// Returns the validated [`HudConfig`].
    pub const fn config(&self) -> HudConfig {
        self.config
    }

    /// Processes a [`HudEvent`] and returns the resulting [`HudTransition`].
    pub fn handle_event(&mut self, event: HudEvent) -> HudTransition {
        let previous = self.state;
        let mut action = None;

        match event {
            HudEvent::StartWarmup { timestamp_ns } => {
                self.enter(HudState::Starting, timestamp_ns, None);
            }
            HudEvent::StartListening { timestamp_ns } => {
                self.transition_to_listening(HudState::Listening, timestamp_ns);
            }
            HudEvent::StartCommandListening { timestamp_ns } => {
                self.transition_to_listening(HudState::CommandListening, timestamp_ns);
            }
            HudEvent::StartProcessing { timestamp_ns } => {
                self.enter(HudState::Processing, timestamp_ns, None);
            }
            HudEvent::StartMeeting { timestamp_ns } => {
                self.enter(HudState::MeetingRecording, timestamp_ns, None);
            }
            HudEvent::ShowMeetingDetected { timestamp_ns } => {
                self.enter(HudState::MeetingDetected, timestamp_ns, None);
            }
            HudEvent::CommitSuccess { timestamp_ns } => {
                if self.config.commit_flash_ns == 0 {
                    self.enter(self.config.idle_state(), timestamp_ns, None);
                } else {
                    let deadline = timestamp_ns.saturating_add(self.config.commit_flash_ns);
                    self.enter(HudState::Committed, timestamp_ns, Some(deadline));
                }
            }
            HudEvent::ShowError { timestamp_ns } => {
                let deadline = if self.config.error_display_ns == 0 {
                    None
                } else {
                    Some(timestamp_ns.saturating_add(self.config.error_display_ns))
                };
                self.enter(HudState::Error, timestamp_ns, deadline);
            }
            HudEvent::EnterSleep { timestamp_ns } => {
                self.enter(HudState::Sleeping, timestamp_ns, None);
            }
            HudEvent::ReturnToIdle => {
                self.enter(self.config.idle_state(), self.state_entered_ns, None);
            }
            HudEvent::Hide => {
                self.enter(HudState::Hidden, self.state_entered_ns, None);
            }
            HudEvent::ButtonClicked {
                action: clicked,
                timestamp_ns,
            } => match clicked {
                HudAction::Cancel => {
                    if self.state.is_animating() {
                        action = Some(HudAction::Cancel);
                        self.enter(self.config.idle_state(), timestamp_ns, None);
                    }
                }
                HudAction::Commit => {
                    if self.state == HudState::MeetingDetected {
                        action = Some(HudAction::Commit);
                        self.enter(HudState::MeetingRecording, timestamp_ns, None);
                    } else if matches!(
                        self.state,
                        HudState::Listening
                            | HudState::CommandListening
                            | HudState::MeetingRecording
                    ) {
                        action = Some(HudAction::Commit);
                        self.enter(HudState::Processing, timestamp_ns, None);
                    }
                }
                HudAction::StartDictation => {
                    if self.state == HudState::Resting {
                        action = Some(HudAction::StartDictation);
                        self.enter(HudState::Starting, timestamp_ns, None);
                    }
                }
            },
        }

        HudTransition {
            previous,
            current: self.state,
            display_link_paused: self.is_display_link_paused(),
            action,
        }
    }

    /// Advances monotonic timers (`Starting` spin-up promotion, `600 ms` `Committed` flash,
    /// and `Error` auto-dismiss).
    pub fn tick(&mut self, now_ns: u64) -> HudTransition {
        let previous = self.state;
        if self.state == HudState::Starting
            && let Some(next_ready) = self.pending_ready_state
            && now_ns
                >= self
                    .state_entered_ns
                    .saturating_add(self.config.spin_up_min_ns)
        {
            self.enter(next_ready, now_ns, None);
        } else if let Some(deadline_ns) = self.auto_hide_deadline_ns
            && now_ns >= deadline_ns
        {
            self.enter(self.config.idle_state(), now_ns, None);
        }

        HudTransition {
            previous,
            current: self.state,
            display_link_paused: self.is_display_link_paused(),
            action: None,
        }
    }

    fn transition_to_listening(&mut self, target: HudState, timestamp_ns: u64) {
        if self.state == HudState::Starting
            && self.config.spin_up_min_ns > 0
            && timestamp_ns
                < self
                    .state_entered_ns
                    .saturating_add(self.config.spin_up_min_ns)
        {
            self.pending_ready_state = Some(target);
            return;
        }
        self.enter(target, timestamp_ns, None);
    }

    fn enter(&mut self, next: HudState, timestamp_ns: u64, deadline_ns: Option<u64>) {
        self.state = next;
        self.state_entered_ns = timestamp_ns;
        self.auto_hide_deadline_ns = deadline_ns;
        self.pending_ready_state = None;
    }
}

/// Target frame-rate configuration mirroring QuartzCore's `CAFrameRateRange`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayRefreshProfile {
    /// Minimum acceptable frame rate (Hz).
    pub minimum_fps: f32,
    /// Maximum supported frame rate (Hz).
    pub maximum_fps: f32,
    /// Preferred target frame rate (Hz).
    pub preferred_fps: f32,
    /// Preferred frame latency (`1.0` frame = `< 8.33 ms` at 120 Hz).
    pub preferred_frame_latency: f32,
}

impl DisplayRefreshProfile {
    /// Returns the default 60–120 Hz ProMotion profile (`preferred: 120.0`, latency `1.0`).
    pub const fn promotion_120hz() -> Self {
        Self {
            minimum_fps: PROMOTION_MIN_FPS,
            maximum_fps: PROMOTION_MAX_FPS,
            preferred_fps: PROMOTION_PREFERRED_FPS,
            preferred_frame_latency: DEFAULT_PREFERRED_FRAME_LATENCY,
        }
    }

    /// Adapts target frame rate to a display's reported maximum refresh rate (e.g., 60 Hz external
    /// monitor vs 120 Hz ProMotion Liquid Retina panel).
    pub fn for_display_max_fps(display_max_fps: f32) -> Self {
        if !display_max_fps.is_finite() || display_max_fps <= 0.0 {
            return Self::promotion_120hz();
        }
        let max_fps = display_max_fps.clamp(30.0, PROMOTION_MAX_FPS);
        let min_fps = PROMOTION_MIN_FPS.min(max_fps);
        Self {
            minimum_fps: min_fps,
            maximum_fps: max_fps,
            preferred_fps: max_fps,
            preferred_frame_latency: DEFAULT_PREFERRED_FRAME_LATENCY,
        }
    }
}

/// Abstract display-link backend so `0 Hz` idle pause gating and display-rate transitions are
/// exhaustively unit-tested headlessly without requiring a WindowServer GPU surface.
pub trait DisplayLinkBackend {
    /// Sets whether the underlying `CAMetalDisplayLink` is paused (`true` => `0 Hz / 0 mW`).
    fn set_paused(&mut self, paused: bool);
    /// Returns `true` when the display link is currently paused.
    fn is_paused(&self) -> bool;
    /// Updates the preferred refresh rate range when migrating between 120 Hz and 60 Hz displays.
    fn set_refresh_profile(&mut self, profile: DisplayRefreshProfile);
}

/// Controller synchronizing [`HudStateMachine`] visibility with [`DisplayLinkBackend`] pause gating.
#[derive(Debug)]
pub struct HudDisplayLinkController<B: DisplayLinkBackend> {
    machine: HudStateMachine,
    backend: B,
    profile: DisplayRefreshProfile,
}

impl<B: DisplayLinkBackend> HudDisplayLinkController<B> {
    /// Creates a new controller and immediately enforces `set_paused(true)` for the initial
    /// `Hidden` state (`0 Hz / 0 mW`).
    pub fn new(config: HudConfig, mut backend: B) -> MacOsResult<Self> {
        let machine = HudStateMachine::new(config)?;
        let profile = DisplayRefreshProfile::promotion_120hz();
        backend.set_refresh_profile(profile);
        backend.set_paused(true);
        Ok(Self {
            machine,
            backend,
            profile,
        })
    }

    /// Processes a [`HudEvent`] and synchronizes `CAMetalDisplayLink` pause state immediately.
    pub fn handle_event(&mut self, event: HudEvent) -> HudTransition {
        let transition = self.machine.handle_event(event);
        self.sync_pause();
        transition
    }

    /// Advances timers and immediately pauses the display link if an auto-hide deadline expires.
    pub fn tick(&mut self, now_ns: u64) -> HudTransition {
        let transition = self.machine.tick(now_ns);
        self.sync_pause();
        transition
    }

    /// Updates target refresh rate when the active display changes (e.g., 120 Hz -> 60 Hz).
    pub fn update_display_max_fps(&mut self, max_fps: f32) -> DisplayRefreshProfile {
        let next = DisplayRefreshProfile::for_display_max_fps(max_fps);
        self.profile = next;
        self.backend.set_refresh_profile(next);
        next
    }

    /// Returns the current [`HudState`].
    pub const fn state(&self) -> HudState {
        self.machine.state()
    }

    /// Returns the active [`DisplayRefreshProfile`].
    pub const fn refresh_profile(&self) -> DisplayRefreshProfile {
        self.profile
    }

    /// Returns an immutable reference to the wrapped display link backend.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    fn sync_pause(&mut self) {
        let should_pause = self.machine.is_display_link_paused();
        if self.backend.is_paused() != should_pause {
            self.backend.set_paused(should_pause);
        }
    }
}

/// 2D logical point in macOS bottom-left screen/view coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// Horizontal coordinate in points.
    pub x: f64,
    /// Vertical coordinate in points.
    pub y: f64,
}

/// 2D logical size in points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Size {
    /// Width in points.
    pub width: f64,
    /// Height in points.
    pub height: f64,
}

/// Axis-aligned rectangle in macOS bottom-left coordinates (points).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    /// Bottom-left origin.
    pub origin: Point,
    /// Width and height.
    pub size: Size,
}

impl Rect {
    /// Creates a new rectangle from `(x, y, width, height)`.
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            origin: Point { x, y },
            size: Size { width, height },
        }
    }

    /// Returns the center point of this rectangle.
    pub fn center(self) -> Point {
        Point {
            x: self.origin.x + self.size.width * 0.5,
            y: self.origin.y + self.size.height * 0.5,
        }
    }

    /// Returns `true` when `point` lies inside this rectangle (half-open on max edges unless
    /// `width` or `height` is zero).
    pub fn contains_point(self, point: Point) -> bool {
        if !point.x.is_finite() || !point.y.is_finite() {
            return false;
        }
        point.x >= self.origin.x
            && point.x <= self.origin.x + self.size.width
            && point.y >= self.origin.y
            && point.y <= self.origin.y + self.size.height
    }

    /// Returns `true` when `point` lies inside the inscribed circle of this rectangle.
    pub fn contains_in_circle(self, point: Point) -> bool {
        if !point.x.is_finite() || !point.y.is_finite() {
            return false;
        }
        let c = self.center();
        let radius = self.size.width.min(self.size.height) * 0.5;
        let dx = point.x - c.x;
        let dy = point.y - c.y;
        dx * dx + dy * dy <= radius * radius
    }

    /// Converts to AppKit/Foundation [`NSRect`].
    pub fn to_ns_rect(self) -> NSRect {
        NSRect::new(
            NSPoint::new(self.origin.x, self.origin.y),
            NSSize::new(self.size.width, self.size.height),
        )
    }
}

/// Active screen geometry used to anchor the OwO Pill above the Dock and respect Retina DPI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenGeometry {
    /// Visible screen frame (excludes menu bar and Dock) in macOS global coordinates.
    pub visible_frame: Rect,
    /// Backing store scale factor (`1.0` standard, `2.0` Retina).
    pub scale_factor: f64,
}

/// Full and visible bounds of a connected macOS display used for active-screen selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScreenCandidate {
    /// Full display frame in global macOS coordinates (used for cursor hit-testing).
    pub frame: Rect,
    /// Dock- and menu-bar-safe visible geometry + backing scale factor.
    pub geometry: ScreenGeometry,
}

/// Selects the active display containing `cursor`, falling back to the first candidate if the
/// cursor is outside all reported frames.
pub fn select_active_screen(screens: &[ScreenCandidate], cursor: Point) -> Option<ScreenGeometry> {
    screens
        .iter()
        .find(|candidate| candidate.frame.contains_point(cursor))
        .or_else(|| screens.first())
        .map(|candidate| candidate.geometry)
}

/// Pure three-segment OwO Pill capsule layout in local pill coordinates (`(0, 0)..(width, height)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PillLayout {
    /// Full capsule bounding box.
    pub capsule: Rect,
    /// True pill corner radius (`height / 2.0`).
    pub corner_radius: f64,
    /// Left circular dark `×` cancel button frame.
    pub cancel_button: Rect,
    /// Center 120 Hz Metal procedural SDF `o w o` waveform canvas frame.
    pub waveform_canvas: Rect,
    /// Right circular Warm Ink `#ECEAE4` `✓` commit button frame.
    pub commit_button: Rect,
}

impl PillLayout {
    /// Computes the exact three-segment geometry from a validated [`HudConfig`].
    pub fn from_config(config: HudConfig) -> MacOsResult<Self> {
        config.validate()?;
        let padding = DEFAULT_PILL_INNER_PADDING_PT;
        let gap = DEFAULT_PILL_SEGMENT_GAP_PT;
        let button_diameter = (config.height_pt - padding * 2.0).max(20.0);

        let cancel_button = Rect::new(padding, padding, button_diameter, button_diameter);
        let commit_x = config.width_pt - padding - button_diameter;
        let commit_button = Rect::new(commit_x, padding, button_diameter, button_diameter);

        let wave_x = padding + button_diameter + gap;
        let wave_w = (commit_x - gap - wave_x).max(24.0);
        let waveform_canvas = Rect::new(wave_x, padding * 0.5, wave_w, config.height_pt - padding);

        Ok(Self {
            capsule: Rect::new(0.0, 0.0, config.width_pt, config.height_pt),
            corner_radius: config.height_pt * 0.5,
            cancel_button,
            waveform_canvas,
            commit_button,
        })
    }

    /// Performs circular hit-testing in local pill coordinates, returning [`HudAction`] if either
    /// circular button was hit.
    pub fn hit_test(self, local_point: Point) -> Option<HudAction> {
        if self.cancel_button.contains_in_circle(local_point) {
            Some(HudAction::Cancel)
        } else if self.commit_button.contains_in_circle(local_point) {
            Some(HudAction::Commit)
        } else {
            None
        }
    }
}

/// Returns the logical capsule dimensions for `state` (`56 × 12 pt` in [`HudState::Resting`],
/// `148 × 32 pt` for active three-segment states).
pub const fn pill_size_for_state(config: HudConfig, state: HudState) -> Size {
    match state {
        HudState::Resting => Size {
            width: config.resting_width_pt,
            height: config.resting_height_pt,
        },
        _ => Size {
            width: config.width_pt,
            height: config.height_pt,
        },
    }
}

/// Anchors the OwO Pill bottom-center inside `screen.visible_frame` for `state` (`Resting`
/// `56 × 12 pt` capsule or active `148 × 32 pt` three-segment pill), respecting Dock/menu-bar
/// insets, narrow display clamping, and Retina pixel alignment.
pub fn anchor_pill_frame_for_state(
    config: HudConfig,
    screen: ScreenGeometry,
    state: HudState,
) -> MacOsResult<Rect> {
    config.validate()?;
    let scale = if screen.scale_factor.is_finite() && screen.scale_factor >= 1.0 {
        screen.scale_factor
    } else {
        1.0
    };

    let target = pill_size_for_state(config, state);
    let vf = screen.visible_frame;
    let max_width = (vf.size.width - config.edge_inset_pt * 2.0).max(1.0);
    let width = target.width.min(max_width);
    let max_height = (vf.size.height - config.edge_inset_pt * 2.0).max(1.0);
    let height = target.height.min(max_height);

    let centered_x = vf.origin.x + (vf.size.width - width) * 0.5;
    let min_x = vf.origin.x + config.edge_inset_pt;
    let max_x = (vf.origin.x + vf.size.width - config.edge_inset_pt - width).max(min_x);
    let x = pixel_align(centered_x.clamp(min_x, max_x), scale);

    let desired_y = vf.origin.y + config.bottom_margin_pt;
    let max_y = (vf.origin.y + vf.size.height - config.edge_inset_pt - height).max(vf.origin.y);
    let y = pixel_align(desired_y.clamp(vf.origin.y, max_y), scale);

    Ok(Rect::new(x, y, width, height))
}

/// Anchors the active OwO Pill bottom-center inside `screen.visible_frame`, respecting Dock/menu-bar
/// insets, narrow display clamping, and Retina pixel alignment.
pub fn anchor_pill_frame(config: HudConfig, screen: ScreenGeometry) -> MacOsResult<Rect> {
    anchor_pill_frame_for_state(config, screen, HudState::Listening)
}

/// Snaps a logical coordinate to the nearest physical pixel boundary for `scale` DPI.
pub fn pixel_align(coord: f64, scale: f64) -> f64 {
    if !coord.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return 0.0;
    }
    (coord * scale).round() / scale
}

/// Clamps any floating-point meter sample into `0.0..=1.0`, mapping `NaN` / `±inf` to `0.0`.
#[inline]
pub fn clamp_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Normalized audio meter snapshot consumed by the 120 Hz Metal waveform renderer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveformSnapshot {
    /// Monotonic Mach `mHostTime` associated with this audio snapshot.
    pub host_time: u64,
    /// Smoothed RMS amplitude in `0.0..=1.0`.
    pub rms: f32,
    /// Instantaneous peak amplitude in `0.0..=1.0`.
    pub peak: f32,
    /// 8-band voice energy levels in `0.0..=1.0`.
    pub bands: [f32; HUD_BAND_COUNT],
    /// Whether VAD currently detects active speech.
    pub is_speech: bool,
}

impl Default for WaveformSnapshot {
    fn default() -> Self {
        Self {
            host_time: 0,
            rms: 0.0,
            peak: 0.0,
            bands: [0.0; HUD_BAND_COUNT],
            is_speech: false,
        }
    }
}

impl From<MeterFrame> for WaveformSnapshot {
    fn from(frame: MeterFrame) -> Self {
        let mut bands = [0.0_f32; HUD_BAND_COUNT];
        for (dst, &src) in bands.iter_mut().zip(frame.bands.iter()) {
            *dst = clamp_unit(src);
        }
        Self {
            host_time: frame.host_time,
            rms: clamp_unit(frame.rms),
            peak: clamp_unit(frame.peak),
            bands,
            is_speech: frame.is_speech,
        }
    }
}

/// Zero-allocation attack/release smoother and NaN/Inf sanitizer for 120 Hz pill waveform bars.
#[derive(Debug, Clone)]
pub struct WaveformSmoother {
    attack_alpha: f32,
    release_alpha: f32,
    current: WaveformSnapshot,
}

impl WaveformSmoother {
    /// Creates a new smoother with validated attack and release coefficients in `(0.0, 1.0]`.
    pub fn new(attack_alpha: f32, release_alpha: f32) -> MacOsResult<Self> {
        if !attack_alpha.is_finite() || attack_alpha <= 0.0 || attack_alpha > 1.0 {
            return Err(MacOsError::InvalidConfig {
                field: "waveform.attack_alpha",
                reason: format!("expected finite value in (0.0, 1.0], got {attack_alpha}"),
            });
        }
        if !release_alpha.is_finite() || release_alpha <= 0.0 || release_alpha > 1.0 {
            return Err(MacOsError::InvalidConfig {
                field: "waveform.release_alpha",
                reason: format!("expected finite value in (0.0, 1.0], got {release_alpha}"),
            });
        }
        Ok(Self {
            attack_alpha,
            release_alpha,
            current: WaveformSnapshot::default(),
        })
    }

    /// Creates a smoother with the canonical OwO Pill 120 Hz tuning (`attack=0.65`, `release=0.22`).
    pub fn standard() -> Self {
        Self {
            attack_alpha: DEFAULT_WAVEFORM_ATTACK_ALPHA,
            release_alpha: DEFAULT_WAVEFORM_RELEASE_ALPHA,
            current: WaveformSnapshot::default(),
        }
    }

    /// Applies one sanitized audio meter snapshot with fast attack and smooth release damping.
    pub fn step(&mut self, input: WaveformSnapshot) -> WaveformSnapshot {
        let attack = self.attack_alpha;
        let release = self.release_alpha;
        self.current.host_time = input.host_time;
        self.current.is_speech = input.is_speech;
        self.current.rms = smooth_envelope_scalar(self.current.rms, input.rms, attack, release);
        self.current.peak = smooth_envelope_scalar(self.current.peak, input.peak, attack, release);

        for (dst, &raw) in self.current.bands.iter_mut().zip(input.bands.iter()) {
            *dst = smooth_envelope_scalar(*dst, raw, attack, release);
        }

        self.current
    }

    /// Smoothly decays all levels toward zero on frames with no fresh audio sample.
    pub fn decay_step(&mut self) -> WaveformSnapshot {
        self.step(WaveformSnapshot {
            host_time: self.current.host_time,
            rms: 0.0,
            peak: 0.0,
            bands: [0.0; HUD_BAND_COUNT],
            is_speech: false,
        })
    }

    /// Resets all smoothed envelopes immediately to zero.
    pub fn reset(&mut self) {
        self.current = WaveformSnapshot::default();
    }

    /// Returns the most recent smoothed [`WaveformSnapshot`].
    pub const fn current(&self) -> WaveformSnapshot {
        self.current
    }
}

#[inline]
fn smooth_envelope_scalar(prev: f32, raw_next: f32, attack_alpha: f32, release_alpha: f32) -> f32 {
    let next = clamp_unit(raw_next);
    let alpha = if next >= prev {
        attack_alpha
    } else {
        release_alpha
    };
    clamp_unit(alpha * next + (1.0 - alpha) * prev)
}

impl Default for WaveformSmoother {
    fn default() -> Self {
        Self::standard()
    }
}

/// Lock-free atomic shared meter buffer bridging the DSP worker / `owo-audio` [`MeterConsumer`]
/// to the 120 Hz `CAMetalDisplayLink` render callback with zero heap allocation and zero locks.
#[derive(Debug)]
pub struct SharedMeterBuffer {
    host_time: AtomicU64,
    rms_bits: AtomicU32,
    peak_bits: AtomicU32,
    band_bits: [AtomicU32; HUD_BAND_COUNT],
    is_speech: AtomicBool,
    generation: AtomicU64,
}

impl SharedMeterBuffer {
    /// Creates a zeroed lock-free meter buffer.
    pub fn new() -> Self {
        Self {
            host_time: AtomicU64::new(0),
            rms_bits: AtomicU32::new(0.0_f32.to_bits()),
            peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            band_bits: std::array::from_fn(|_| AtomicU32::new(0.0_f32.to_bits())),
            is_speech: AtomicBool::new(false),
            generation: AtomicU64::new(0),
        }
    }

    /// Publishes a sanitized [`WaveformSnapshot`] wait-free.
    pub fn publish(&self, snapshot: WaveformSnapshot) {
        self.host_time.store(snapshot.host_time, Ordering::Relaxed);
        self.rms_bits
            .store(clamp_unit(snapshot.rms).to_bits(), Ordering::Relaxed);
        self.peak_bits
            .store(clamp_unit(snapshot.peak).to_bits(), Ordering::Relaxed);
        for (slot, &val) in self.band_bits.iter().zip(snapshot.bands.iter()) {
            slot.store(clamp_unit(val).to_bits(), Ordering::Relaxed);
        }
        self.is_speech.store(snapshot.is_speech, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Drains all queued frames from an `owo-audio` [`MeterConsumer`] and publishes the latest one.
    pub fn publish_latest_from_consumer(&self, consumer: &mut MeterConsumer) -> bool {
        if let Some(frame) = consumer.drain_latest() {
            self.publish(WaveformSnapshot::from(frame));
            true
        } else {
            false
        }
    }

    /// Reads the latest wait-free [`WaveformSnapshot`] along with its monotonic generation counter.
    pub fn load(&self) -> (u64, WaveformSnapshot) {
        let generation = self.generation.load(Ordering::Acquire);
        let mut bands = [0.0_f32; HUD_BAND_COUNT];
        for (dst, slot) in bands.iter_mut().zip(self.band_bits.iter()) {
            *dst = clamp_unit(f32::from_bits(slot.load(Ordering::Relaxed)));
        }
        let snapshot = WaveformSnapshot {
            host_time: self.host_time.load(Ordering::Relaxed),
            rms: clamp_unit(f32::from_bits(self.rms_bits.load(Ordering::Relaxed))),
            peak: clamp_unit(f32::from_bits(self.peak_bits.load(Ordering::Relaxed))),
            bands,
            is_speech: self.is_speech.load(Ordering::Relaxed),
        };
        (generation, snapshot)
    }

    /// Resets all meter slots back to zero (called when hiding the pill).
    pub fn clear(&self) {
        self.publish(WaveformSnapshot::default());
    }
}

impl Default for SharedMeterBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Runtime-detected native AppKit backdrop implementation for the OwO Pill capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackdropKind {
    /// macOS 26 Tahoe native `NSGlassEffectView` (content attached exclusively via `setContentView`).
    LiquidGlass,
    /// macOS 15 Sequoia fallback `NSVisualEffectView` (`HUDWindow`, `BehindWindow`, `Active`).
    VisualEffect,
}

/// Detects whether macOS 26 `NSGlassEffectView` is available in the running AppKit runtime
/// (equivalent to `NSClassFromString("NSGlassEffectView") != nil`).
pub fn detect_preferred_backdrop() -> BackdropKind {
    if AnyClass::get(c"NSGlassEffectView").is_some() {
        BackdropKind::LiquidGlass
    } else {
        BackdropKind::VisualEffect
    }
}

/// Configures the running `NSApplication` as an accessory agent (`LSUIElement` / no Dock icon,
/// no menu bar takeover).
pub fn configure_accessory_activation_policy(mtm: MainThreadMarker) -> bool {
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory)
}

/// Returns the active screen geometry (display containing the mouse pointer, falling back to
/// `NSScreen::mainScreen()`), respecting Dock/menu bar visible insets and backing scale factor.
pub fn active_screen_geometry(mtm: MainThreadMarker) -> Option<ScreenGeometry> {
    let mouse = NSEvent::mouseLocation();
    let cursor = Point {
        x: mouse.x,
        y: mouse.y,
    };

    let screens = NSScreen::screens(mtm);
    let mut candidates = Vec::with_capacity(screens.count());
    for screen in screens.iter() {
        let full = screen.frame();
        let vf = screen.visibleFrame();
        let scale = screen.backingScaleFactor();
        candidates.push(ScreenCandidate {
            frame: Rect::new(
                full.origin.x,
                full.origin.y,
                full.size.width,
                full.size.height,
            ),
            geometry: ScreenGeometry {
                visible_frame: Rect::new(vf.origin.x, vf.origin.y, vf.size.width, vf.size.height),
                scale_factor: scale,
            },
        });
    }

    select_active_screen(&candidates, cursor).or_else(|| {
        let main = NSScreen::mainScreen(mtm)?;
        let vf = main.visibleFrame();
        Some(ScreenGeometry {
            visible_frame: Rect::new(vf.origin.x, vf.origin.y, vf.size.width, vf.size.height),
            scale_factor: main.backingScaleFactor(),
        })
    })
}

define_class!(
    /// Non-activating floating `NSPanel` subclass that never steals key or main window focus.
    #[unsafe(super(NSPanel, objc2_app_kit::NSWindow, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ()]
    pub struct OwOPillPanel;

    impl OwOPillPanel {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key_window(&self) -> bool {
            false
        }

        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main_window(&self) -> bool {
            false
        }
    }
);

impl OwOPillPanel {
    /// Allocates and configures the zero-focus-stealing floating OwO Pill `NSPanel`.
    pub fn new(frame: Rect, mtm: MainThreadMarker) -> Retained<Self> {
        let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
        let alloc = Self::alloc(mtm).set_ivars(());
        // SAFETY: `initWithContentRect:styleMask:backing:defer:` is `NSPanel`'s designated
        // initializer on the main thread; `alloc` is freshly allocated with `()` ivars.
        let panel: Retained<Self> = unsafe {
            msg_send![
                super(alloc),
                initWithContentRect: frame.to_ns_rect(),
                styleMask: style,
                backing: NSBackingStoreType::Buffered,
                defer: false
            ]
        };

        panel.setLevel(NSStatusWindowLevel);
        panel.setCollectionBehavior(
            NSWindowCollectionBehavior::CanJoinAllSpaces
                | NSWindowCollectionBehavior::FullScreenAuxiliary
                | NSWindowCollectionBehavior::Stationary
                | NSWindowCollectionBehavior::IgnoresCycle,
        );
        panel.setHidesOnDeactivate(false);
        panel.setFloatingPanel(true);
        panel.setWorksWhenModal(true);
        panel.setBecomesKeyOnlyIfNeeded(true);
        panel.setOpaque(false);
        panel.setBackgroundColor(Some(&NSColor::clearColor()));
        // Disable WindowServer's rectangular borderless-panel shadow/frame so the rounded
        // capsule silhouette never renders with a hard rectangular outline box.
        panel.setHasShadow(false);

        panel
    }

    /// Shows the panel above full-screen Spaces without activating OwO Speak or stealing focus.
    pub fn show_non_activating(&self) {
        self.orderFrontRegardless();
    }

    /// Hides the panel immediately.
    pub fn hide(&self) {
        self.orderOut(None);
    }
}

/// Callback type invoked when the user clicks the resting pill or active `×`/`✓` buttons.
pub type PillActionCallback = Arc<dyn Fn(HudAction) + Send + Sync + 'static>;

struct PillButtonTargetIvars {
    callback: RefCell<Option<PillActionCallback>>,
}

define_class!(
    /// Objective-C target dispatching pill button clicks into Rust without activating the app.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = PillButtonTargetIvars]
    struct OwOPillButtonTarget;

    impl OwOPillButtonTarget {
        #[unsafe(method(onCancelClicked:))]
        fn on_cancel_clicked(&self, _sender: Option<&AnyObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(HudAction::Cancel);
            }
        }

        #[unsafe(method(onCommitClicked:))]
        fn on_commit_clicked(&self, _sender: Option<&AnyObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(HudAction::Commit);
            }
        }

        #[unsafe(method(onRestingPillClicked:))]
        fn on_resting_pill_clicked(&self, _sender: Option<&AnyObject>) {
            if let Some(cb) = self.ivars().callback.borrow().as_ref() {
                cb(HudAction::StartDictation);
            }
        }
    }
);

impl OwOPillButtonTarget {
    fn new(callback: PillActionCallback, mtm: MainThreadMarker) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(PillButtonTargetIvars {
            callback: RefCell::new(Some(callback)),
        });
        // SAFETY: `NSObject`'s `init` initializes the freshly allocated target instance.
        unsafe { msg_send![super(this), init] }
    }
}

/// Native backdrop view wrapping either macOS 26 `NSGlassEffectView` or macOS 15 `NSVisualEffectView`.
enum NativeBackdrop {
    LiquidGlass(Retained<NSGlassEffectView>),
    VisualEffect(Retained<NSVisualEffectView>),
}

/// Native AppKit floating OwO Pill shell hosting the condensed resting capsule (`56 × 12 pt`)
/// and active three-segment capsule (`148 × 32 pt`: cancel `×`, center `CAMetalLayer` waveform,
/// and `✓` commit button).
pub struct OwOPillWindow {
    panel: Retained<OwOPillPanel>,
    root_container: Retained<NSView>,
    content_root: Retained<NSView>,
    backdrop: NativeBackdrop,
    backdrop_kind: BackdropKind,
    cancel_btn: Retained<NSButton>,
    waveform_host_view: Retained<NSView>,
    commit_btn: Retained<NSButton>,
    resting_btn: Retained<NSButton>,
    _button_target: Retained<OwOPillButtonTarget>,
    layout: PillLayout,
    config: HudConfig,
    palette: RefCell<UnifiedTheme>,
    last_screen: Cell<ScreenGeometry>,
    last_applied_state: Cell<Option<HudState>>,
    last_panel_frame: Cell<Option<Rect>>,
}

/// Returns `true` when `next` differs from `previous` so AppKit state mutations stay idempotent
/// and never cause backdrop re-tint or panel re-ordering flicker on repeated `SyncUi` ticks.
pub(crate) fn should_apply_hud_state(previous: Option<HudState>, next: HudState) -> bool {
    previous != Some(next)
}

/// Returns `true` when the left `×` cancel button should be shown for `state`.
pub(crate) const fn is_cancel_button_visible(state: HudState) -> bool {
    !matches!(
        state,
        HudState::Hidden | HudState::Resting | HudState::Committed
    )
}

/// Returns `true` when the right `✓` commit button should be shown for `state`.
pub(crate) const fn is_commit_button_visible(state: HudState) -> bool {
    matches!(
        state,
        HudState::Listening
            | HudState::CommandListening
            | HudState::MeetingRecording
            | HudState::MeetingDetected
    )
}

/// Returns `true` when `next` differs from `previous` by more than sub-pixel epsilon so
/// `reanchor_to_screen` avoids forcing unnecessary window redraws on identical display frames.
pub(crate) fn should_reanchor_frame(previous: Option<Rect>, next: Rect) -> bool {
    let Some(prev) = previous else {
        return true;
    };
    const EPS: f64 = 0.25;
    (prev.origin.x - next.origin.x).abs() > EPS
        || (prev.origin.y - next.origin.y).abs() > EPS
        || (prev.size.width - next.size.width).abs() > EPS
        || (prev.size.height - next.size.height).abs() > EPS
}

impl OwOPillWindow {
    /// Constructs the native floating OwO Pill panel, dynamically selecting `NSGlassEffectView` on
    /// macOS 26+ (attaching content strictly via `setContentView`, never invoking macOS 27-only
    /// `effectIsInteractive`) and falling back cleanly to a capsule-masked `NSVisualEffectView`
    /// on macOS 15.
    pub fn new(
        config: HudConfig,
        initial_screen: ScreenGeometry,
        on_action: PillActionCallback,
        mtm: MainThreadMarker,
    ) -> MacOsResult<Self> {
        config.validate()?;
        let layout = PillLayout::from_config(config)?;
        let initial_state = config.idle_state();
        let panel_frame = anchor_pill_frame_for_state(config, initial_screen, initial_state)?;
        let initial_local = Rect::new(0.0, 0.0, panel_frame.size.width, panel_frame.size.height);
        let initial_radius = panel_frame.size.height * 0.5;
        let panel = OwOPillPanel::new(panel_frame, mtm);

        let root_container = NSView::initWithFrame(NSView::alloc(mtm), initial_local.to_ns_rect());
        root_container.setWantsLayer(true);

        let content_root = NSView::initWithFrame(NSView::alloc(mtm), initial_local.to_ns_rect());
        content_root.setWantsLayer(true);
        // Keep active button and waveform subview frames pinned to `layout` (`148 × 32`) while
        // `content_root` collapses to `56 × 12` during `HudState::Resting` (with subviews hidden).
        content_root.setAutoresizesSubviews(false);

        let button_target = OwOPillButtonTarget::new(on_action, mtm);
        let palette = UnifiedTheme::default();
        let theme = palette.hud_theme_for_state(initial_state);

        let cancel_btn = build_circular_pill_button(
            layout.cancel_button,
            theme.cancel_surface,
            theme.cancel_glyph,
            PillButtonGlyph::Cancel,
            &button_target,
            sel!(onCancelClicked:),
            mtm,
        );
        content_root.addSubview(&cancel_btn);

        let waveform_host_view =
            NSView::initWithFrame(NSView::alloc(mtm), layout.waveform_canvas.to_ns_rect());
        waveform_host_view.setWantsLayer(true);
        content_root.addSubview(&waveform_host_view);

        let commit_btn = build_circular_pill_button(
            layout.commit_button,
            theme.commit_surface,
            theme.commit_glyph,
            PillButtonGlyph::Commit,
            &button_target,
            sel!(onCommitClicked:),
            mtm,
        );
        content_root.addSubview(&commit_btn);

        let resting_btn = build_resting_pill_button(
            initial_local,
            &button_target,
            sel!(onRestingPillClicked:),
            mtm,
        );
        content_root.addSubview(&resting_btn);

        let is_resting = initial_state == HudState::Resting;
        cancel_btn.setHidden(!is_cancel_button_visible(initial_state));
        commit_btn.setHidden(!is_commit_button_visible(initial_state));
        waveform_host_view.setHidden(is_resting);
        resting_btn.setHidden(!is_resting);
        panel.setIgnoresMouseEvents(!initial_state.is_visible());

        let (backdrop_kind, backdrop) = match detect_preferred_backdrop() {
            BackdropKind::LiquidGlass => {
                let glass = NSGlassEffectView::initWithFrame(
                    NSGlassEffectView::alloc(mtm),
                    initial_local.to_ns_rect(),
                );
                glass.setCornerRadius(initial_radius);
                glass.setStyle(NSGlassEffectViewStyle::Regular);
                glass.setTintColor(Some(&theme.glass_tint.to_ns_color()));
                // AppKit SDK requirement: attach pill content strictly via `setContentView`.
                // Never invoke macOS 27-only `effectIsInteractive` selector on macOS 26.x.
                glass.setContentView(Some(&content_root));
                root_container.addSubview(&glass);
                panel.setContentView(Some(&root_container));
                (
                    BackdropKind::LiquidGlass,
                    NativeBackdrop::LiquidGlass(glass),
                )
            }
            BackdropKind::VisualEffect => {
                let effect = NSVisualEffectView::initWithFrame(
                    NSVisualEffectView::alloc(mtm),
                    initial_local.to_ns_rect(),
                );
                // Keep NSVisualEffectView strictly for behind-window vibrancy + capsule mask;
                // AppKit resets its backing layer cornerRadius to 0.0 when maskImage is active,
                // so capsule clipping and the 1px hairline border live on plain NSViews.
                effect.setMaterial(NSVisualEffectMaterial::UnderWindowBackground);
                effect.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
                effect.setState(NSVisualEffectState::Active);
                let mask = build_capsule_mask_image(panel_frame.size, initial_radius);
                effect.setMaskImage(Some(&mask));

                if let Some(root_layer) = root_container.layer() {
                    root_layer.setCornerRadius(initial_radius);
                    root_layer.setMasksToBounds(true);
                }
                if let Some(content_layer) = content_root.layer() {
                    content_layer.setCornerRadius(initial_radius);
                    content_layer.setMasksToBounds(true);
                    content_layer.setBorderWidth(1.0);
                    let bg_cg = theme.glass_tint.to_ns_color().CGColor();
                    content_layer.setBackgroundColor(Some(&bg_cg));
                    let border_cg = theme.border.to_ns_color().CGColor();
                    content_layer.setBorderColor(Some(&border_cg));
                }

                root_container.addSubview(&effect);
                root_container.addSubview(&content_root);
                panel.setContentView(Some(&root_container));
                (
                    BackdropKind::VisualEffect,
                    NativeBackdrop::VisualEffect(effect),
                )
            }
        };

        Ok(Self {
            panel,
            root_container,
            content_root,
            backdrop,
            backdrop_kind,
            cancel_btn,
            waveform_host_view,
            commit_btn,
            resting_btn,
            _button_target: button_target,
            layout,
            config,
            palette: RefCell::new(palette),
            last_screen: Cell::new(initial_screen),
            last_applied_state: Cell::new(None),
            last_panel_frame: Cell::new(Some(panel_frame)),
        })
    }

    /// Returns which native backdrop (`LiquidGlass` or `VisualEffect`) was instantiated.
    pub const fn backdrop_kind(&self) -> BackdropKind {
        self.backdrop_kind
    }

    /// Returns the center `NSView` that hosts the 120 Hz `CAMetalLayer`.
    pub fn waveform_host_view(&self) -> &NSView {
        &self.waveform_host_view
    }

    /// Returns the computed active three-segment [`PillLayout`].
    pub const fn layout(&self) -> PillLayout {
        self.layout
    }

    /// Updates the resolved [`UnifiedTheme`] (from `~/.config/owo/owo.toml` hot-reload) and
    /// re-applies backdrop and button colors immediately without restarting the app.
    pub fn apply_theme(&self, unified: UnifiedTheme) {
        if *self.palette.borrow() == unified {
            return;
        }
        *self.palette.borrow_mut() = unified;

        let active_state = self
            .last_applied_state
            .get()
            .unwrap_or_else(|| self.config.idle_state());
        let theme = self.palette.borrow().hud_theme_for_state(active_state);
        self.apply_backdrop_colors(&theme);
        style_circular_pill_button(
            &self.cancel_btn,
            self.layout.cancel_button.size,
            theme.cancel_surface,
            theme.cancel_glyph,
            PillButtonGlyph::Cancel,
        );
        style_circular_pill_button(
            &self.commit_btn,
            self.layout.commit_button.size,
            theme.commit_surface,
            theme.commit_glyph,
            PillButtonGlyph::Commit,
        );
        NSView::setNeedsDisplay(&self.cancel_btn, true);
        NSView::setNeedsDisplay(&self.commit_btn, true);
        self.content_root.setNeedsDisplay(true);
        self.root_container.setNeedsDisplay(true);
        if active_state.is_visible() {
            // Flush the dirty backdrop/layer immediately even while `CAMetalDisplayLink`
            // stays paused at `0 Hz` in `HudState::Resting`.
            self.panel.displayIfNeeded();
        }
    }

    /// Applies state tinting, resting <-> active geometry transitions, and non-activating
    /// panel visibility without ever stealing focus.
    ///
    /// Idempotent across unchanged states so steady-state `SyncUi` ticks never re-order or
    /// re-tint the backdrop (eliminating visual flicker).
    pub fn apply_state(&self, state: HudState) {
        let previous = self.last_applied_state.get();
        if !should_apply_hud_state(previous, state) {
            return;
        }
        self.last_applied_state.set(Some(state));

        let theme = self.palette.borrow().hud_theme_for_state(state);
        self.apply_backdrop_colors(&theme);

        self.panel.setIgnoresMouseEvents(!state.is_visible());

        if state.is_visible() {
            let is_resting = state == HudState::Resting;
            self.cancel_btn.setHidden(!is_cancel_button_visible(state));
            self.commit_btn.setHidden(!is_commit_button_visible(state));
            self.waveform_host_view.setHidden(is_resting);
            self.resting_btn.setHidden(!is_resting);

            if let Ok(target_frame) =
                anchor_pill_frame_for_state(self.config, self.last_screen.get(), state)
            {
                let animate = previous.is_some_and(HudState::is_visible);
                self.update_capsule_frame(target_frame, animate);
            }
            self.panel.show_non_activating();
        } else {
            self.panel.hide();
        }
    }

    /// Repositions the floating pill to the bottom-center of `screen` only when geometry changed.
    pub fn reanchor_to_screen(&self, screen: ScreenGeometry) -> MacOsResult<()> {
        self.last_screen.set(screen);
        let state = self
            .last_applied_state
            .get()
            .unwrap_or_else(|| self.config.idle_state());
        let frame = anchor_pill_frame_for_state(self.config, screen, state)?;
        if !should_reanchor_frame(self.last_panel_frame.get(), frame) {
            return Ok(());
        }
        self.update_capsule_frame(frame, false);
        Ok(())
    }

    fn apply_backdrop_colors(&self, theme: &HudTheme) {
        match &self.backdrop {
            NativeBackdrop::LiquidGlass(glass) => {
                glass.setTintColor(Some(&theme.glass_tint.to_ns_color()));
                glass.setNeedsDisplay(true);
            }
            NativeBackdrop::VisualEffect(effect) => {
                if let Some(content_layer) = self.content_root.layer() {
                    let bg_cg = theme.glass_tint.to_ns_color().CGColor();
                    content_layer.setBackgroundColor(Some(&bg_cg));
                    let border_cg = theme.border.to_ns_color().CGColor();
                    content_layer.setBorderColor(Some(&border_cg));
                    content_layer.setNeedsDisplay();
                }
                effect.setNeedsDisplay(true);
            }
        }
    }

    fn update_capsule_frame(&self, target_frame: Rect, animate: bool) {
        let prev_frame = self.last_panel_frame.get();
        if !should_reanchor_frame(prev_frame, target_frame) {
            return;
        }
        let size_changed = prev_frame.is_none_or(|p| {
            (p.size.width - target_frame.size.width).abs() > 0.25
                || (p.size.height - target_frame.size.height).abs() > 0.25
        });
        self.last_panel_frame.set(Some(target_frame));

        let local =
            Rect::new(0.0, 0.0, target_frame.size.width, target_frame.size.height).to_ns_rect();
        let corner_radius = target_frame.size.height * 0.5;

        if size_changed {
            self.root_container.setFrame(local);
            self.content_root.setFrame(local);
            self.resting_btn.setFrame(local);
            match &self.backdrop {
                NativeBackdrop::LiquidGlass(glass) => {
                    glass.setFrame(local);
                    glass.setCornerRadius(corner_radius);
                }
                NativeBackdrop::VisualEffect(effect) => {
                    effect.setFrame(local);
                    let mask = build_capsule_mask_image(target_frame.size, corner_radius);
                    effect.setMaskImage(Some(&mask));
                    if let Some(root_layer) = self.root_container.layer() {
                        root_layer.setCornerRadius(corner_radius);
                        root_layer.setMasksToBounds(true);
                    }
                    if let Some(content_layer) = self.content_root.layer() {
                        content_layer.setCornerRadius(corner_radius);
                        content_layer.setMasksToBounds(true);
                    }
                }
            }
        }

        if animate {
            NSAnimationContext::beginGrouping();
            let ctx = NSAnimationContext::currentContext();
            ctx.setDuration(DEFAULT_PILL_RESIZE_DURATION_SECS);
            ctx.setAllowsImplicitAnimation(true);
            let window: &NSWindow = &self.panel;
            window
                .animator()
                .setFrame_display(target_frame.to_ns_rect(), true);
            NSAnimationContext::endGrouping();
        } else {
            self.panel
                .setFrame_display(target_frame.to_ns_rect(), size_changed);
        }
    }
}

/// Renders an opaque rounded-capsule `NSImage` mask for `NSVisualEffectView::setMaskImage` so
/// macOS 15 behind-window blur clips strictly to the pill silhouette with zero rectangular frame.
fn build_capsule_mask_image(size: Size, corner_radius: f64) -> Retained<NSImage> {
    let ns_size = NSSize::new(size.width.max(1.0), size.height.max(1.0));
    let image = NSImage::initWithSize(NSImage::alloc(), ns_size);
    #[allow(deprecated)]
    {
        image.lockFocus();
        NSColor::blackColor().setFill();
        let rect = NSRect::new(NSPoint::new(0.0, 0.0), ns_size);
        let path = NSBezierPath::bezierPathWithRoundedRect_xRadius_yRadius(
            rect,
            corner_radius,
            corner_radius,
        );
        path.fill();
        image.unlockFocus();
    }
    image
}

#[derive(Debug, Clone, Copy)]
enum PillButtonGlyph {
    Cancel,
    Commit,
}

fn build_circular_pill_button(
    frame: Rect,
    fill: OwOColor,
    glyph_color: OwOColor,
    glyph: PillButtonGlyph,
    target: &OwOPillButtonTarget,
    action: objc2::runtime::Sel,
    mtm: MainThreadMarker,
) -> Retained<NSButton> {
    let button = NSButton::initWithFrame(NSButton::alloc(mtm), frame.to_ns_rect());
    button.setBordered(false);
    button.setBezelStyle(NSBezelStyle::Circular);
    button.setTitle(&NSString::from_str(""));
    button.setWantsLayer(true);
    style_circular_pill_button(&button, frame.size, fill, glyph_color, glyph);

    // SAFETY: `target` outlives the button inside `OwOPillWindow` and implements `action`.
    unsafe {
        let control: &NSControl = &button;
        control.setTarget(Some(target));
        control.setAction(Some(action));
    }

    button
}

fn build_resting_pill_button(
    frame: Rect,
    target: &OwOPillButtonTarget,
    action: objc2::runtime::Sel,
    mtm: MainThreadMarker,
) -> Retained<NSButton> {
    let button = NSButton::initWithFrame(NSButton::alloc(mtm), frame.to_ns_rect());
    button.setBordered(false);
    button.setTransparent(true);
    button.setTitle(&NSString::from_str(""));

    // SAFETY: `target` outlives the button inside `OwOPillWindow` and implements `action`.
    unsafe {
        let control: &NSControl = &button;
        control.setTarget(Some(target));
        control.setAction(Some(action));
    }

    button
}

fn style_circular_pill_button(
    button: &NSButton,
    size: Size,
    fill: OwOColor,
    glyph_color: OwOColor,
    glyph: PillButtonGlyph,
) {
    if let Some(layer) = button.layer() {
        layer.setCornerRadius(size.height * 0.5);
        layer.setMasksToBounds(true);
        let fill_cg = fill.to_ns_color().CGColor();
        layer.setBackgroundColor(Some(&fill_cg));
    }
    let icon = render_vector_button_glyph(size, glyph, glyph_color);
    button.setImage(Some(&icon));
}

/// Draws crisp procedural vector `×` or `✓` glyphs via `NSBezierPath` (zero proprietary assets).
fn render_vector_button_glyph(
    size: Size,
    glyph: PillButtonGlyph,
    color: OwOColor,
) -> Retained<NSImage> {
    let icon_side = (size.width.min(size.height) * 0.44).max(9.0);
    let image = NSImage::initWithSize(NSImage::alloc(), NSSize::new(icon_side, icon_side));
    image.setTemplate(false);

    #[allow(deprecated)]
    {
        image.lockFocus();
        color.to_ns_color().setStroke();

        let path = NSBezierPath::bezierPath();
        path.setLineWidth(1.4);
        path.setLineCapStyle(NSLineCapStyle::Round);
        path.setLineJoinStyle(NSLineJoinStyle::Round);
        match glyph {
            PillButtonGlyph::Cancel => {
                let inset = icon_side * 0.24;
                let far = icon_side - inset;
                path.moveToPoint(NSPoint::new(inset, inset));
                path.lineToPoint(NSPoint::new(far, far));
                path.moveToPoint(NSPoint::new(far, inset));
                path.lineToPoint(NSPoint::new(inset, far));
            }
            PillButtonGlyph::Commit => {
                path.moveToPoint(NSPoint::new(icon_side * 0.20, icon_side * 0.50));
                path.lineToPoint(NSPoint::new(icon_side * 0.42, icon_side * 0.26));
                path.lineToPoint(NSPoint::new(icon_side * 0.82, icon_side * 0.74));
            }
        }
        path.stroke();
        image.unlockFocus();
    }

    image
}

/// Linearly blends `base` toward `accent` by `weight`, assigning `alpha`.
pub(crate) fn blend_tint(base: OwOColor, accent: OwOColor, weight: f32, alpha: f32) -> OwOColor {
    let w = clamp_unit(weight);
    let inv = 1.0 - w;
    let mix_u8 = |a: u8, b: u8| -> u8 {
        (f32::from(a) * inv + f32::from(b) * w)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    OwOColor::rgba(
        mix_u8(base.r, accent.r),
        mix_u8(base.g, accent.g),
        mix_u8(base.b, accent.b),
        clamp_unit(alpha),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use owo_audio::meter::MeterRing;

    #[derive(Debug, Default)]
    struct MockDisplayLink {
        paused: bool,
        pause_calls: Vec<bool>,
        profiles: Vec<DisplayRefreshProfile>,
    }

    impl DisplayLinkBackend for MockDisplayLink {
        fn set_paused(&mut self, paused: bool) {
            self.paused = paused;
            self.pause_calls.push(paused);
        }

        fn is_paused(&self) -> bool {
            self.paused
        }

        fn set_refresh_profile(&mut self, profile: DisplayRefreshProfile) {
            self.profiles.push(profile);
        }
    }

    #[test]
    fn tokens_match_owo_spec_tokens_json_verbatim() -> Result<(), Box<dyn std::error::Error>> {
        let raw = include_str!("../../../.owo-spec/tokens/tokens.json");
        let json: serde_json::Value = serde_json::from_str(raw)?;

        let check_rgb =
            |path: &[&str], actual: OwOColor| -> Result<(), Box<dyn std::error::Error>> {
                let mut node = &json;
                for key in path {
                    node = node.get(*key).ok_or_else(|| format!("missing key {key}"))?;
                }
                let expected_hex = node
                    .get("hex")
                    .and_then(|v| v.as_str())
                    .ok_or("missing hex")?;
                let rgb = node
                    .get("rgb")
                    .and_then(|v| v.as_array())
                    .ok_or("missing rgb")?;
                assert_eq!(actual.to_hex(), expected_hex);
                assert_eq!(u64::from(actual.r), rgb[0].as_u64().ok_or("r")?);
                assert_eq!(u64::from(actual.g), rgb[1].as_u64().ok_or("g")?);
                assert_eq!(u64::from(actual.b), rgb[2].as_u64().ok_or("b")?);
                Ok(())
            };

        check_rgb(&["surfaces", "void"], OwOTokens::VOID)?;
        check_rgb(&["surfaces", "anodized"], OwOTokens::ANODIZED)?;
        check_rgb(&["surfaces", "recessed"], OwOTokens::RECESSED)?;
        check_rgb(&["surfaces", "milled"], OwOTokens::MILLED)?;
        check_rgb(&["surfaces", "elevated"], OwOTokens::ELEVATED)?;
        check_rgb(&["ink", "primary"], OwOTokens::WARM_INK)?;
        check_rgb(&["ink", "muted"], OwOTokens::MUTED)?;
        check_rgb(&["brand", "brass"], OwOTokens::SATIN_BRASS)?;
        check_rgb(&["brand", "brassHighlight"], OwOTokens::BRASS_HIGHLIGHT)?;
        check_rgb(&["brand", "starlight"], OwOTokens::STARLIGHT)?;
        check_rgb(&["states", "idle"], OwOTokens::IDLE_VIOLET)?;
        check_rgb(&["states", "thinking"], OwOTokens::TELEMETRY_CYAN)?;
        check_rgb(&["states", "working"], OwOTokens::WORKING_AMBER)?;
        check_rgb(&["states", "happy"], OwOTokens::STATUS_GREEN)?;
        check_rgb(&["states", "alert"], OwOTokens::ALERT_CORAL)?;
        check_rgb(&["states", "sleeping"], OwOTokens::SLEEPING_INDIGO)?;

        let hairline = json["borders"]["hairline"]
            .as_str()
            .ok_or("missing borders.hairline")?;
        assert_eq!(hairline, "rgba(255, 255, 255, 0.085)");
        assert_eq!(OwOTokens::HAIRLINE.r, 255);
        assert_eq!(OwOTokens::HAIRLINE.g, 255);
        assert_eq!(OwOTokens::HAIRLINE.b, 255);
        assert!((OwOTokens::HAIRLINE.a - 0.085).abs() < 1e-6);

        assert_eq!(HudState::Starting.theme().accent, OwOTokens::STARLIGHT);
        assert_eq!(
            HudState::Starting.theme().border.to_hex(),
            OwOTokens::STARLIGHT.to_hex()
        );
        assert!(HudState::Starting.is_visible());
        assert!(HudState::Starting.is_animating());
        assert_eq!(HudState::Starting.shader_mode(), 9);
        assert_eq!(DEFAULT_COMMIT_FLASH_NS, 600_000_000);
        assert_eq!(
            HudState::Listening.theme().accent,
            OwOTokens::TELEMETRY_CYAN
        );
        assert_eq!(
            HudState::CommandListening.theme().accent,
            OwOTokens::SATIN_BRASS
        );
        assert_eq!(
            HudState::CommandListening.theme().border.to_hex(),
            OwOTokens::SATIN_BRASS.to_hex()
        );
        assert_eq!(
            HudState::Processing.theme().accent,
            OwOTokens::WORKING_AMBER
        );
        assert_eq!(HudState::Committed.theme().accent, OwOTokens::STATUS_GREEN);
        assert_eq!(HudState::Error.theme().accent, OwOTokens::ALERT_CORAL);
        assert_eq!(
            HudState::Sleeping.theme().accent,
            OwOTokens::SLEEPING_INDIGO
        );
        assert!(HudState::Resting.is_visible());
        assert!(!HudState::Resting.is_animating());
        assert!(!HudState::Hidden.is_visible());
        assert!(!HudState::Hidden.is_animating());
        assert!(HudState::CommandListening.is_visible());
        assert!(HudState::CommandListening.is_animating());
        Ok(())
    }

    #[test]
    fn state_machine_and_display_link_enforce_zero_hz_idle_pause()
    -> Result<(), Box<dyn std::error::Error>> {
        // Default config has resting_pill_enabled = true -> starts in Resting at strictly 0 Hz / 0 mW.
        let mut ctrl =
            HudDisplayLinkController::new(HudConfig::default(), MockDisplayLink::default())?;
        assert_eq!(ctrl.state(), HudState::Resting);
        assert!(ctrl.state().is_visible());
        assert!(!ctrl.state().is_animating());
        assert!(ctrl.backend().is_paused());
        assert_eq!(ctrl.backend().pause_calls, vec![true]);

        // Listening wakes the display link.
        let t1 = ctrl.handle_event(HudEvent::StartListening {
            timestamp_ns: 1_000_000,
        });
        assert_eq!(t1.current, HudState::Listening);
        assert!(!t1.display_link_paused);
        assert!(!ctrl.backend().is_paused());

        // Clicking right Warm Ink commit dispatches Commit and moves to Processing (stays active).
        let t2 = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Commit,
            timestamp_ns: 2_000_000,
        });
        assert_eq!(t2.action, Some(HudAction::Commit));
        assert_eq!(t2.current, HudState::Processing);
        assert!(!ctrl.backend().is_paused());

        // CommitSuccess shows 600 ms Status Green flash, then collapses to 0 Hz Resting.
        let t3 = ctrl.handle_event(HudEvent::CommitSuccess {
            timestamp_ns: 3_000_000,
        });
        assert_eq!(t3.current, HudState::Committed);
        assert!(!ctrl.backend().is_paused());

        let before_deadline = ctrl.tick(3_000_000 + DEFAULT_COMMIT_FLASH_NS - 1);
        assert_eq!(before_deadline.current, HudState::Committed);
        assert!(!ctrl.backend().is_paused());

        let at_deadline = ctrl.tick(3_000_000 + DEFAULT_COMMIT_FLASH_NS);
        assert_eq!(at_deadline.current, HudState::Resting);
        assert!(at_deadline.display_link_paused);
        assert!(ctrl.backend().is_paused());

        // CommandListening wakes 120 Hz Metal with Satin Brass accent and supports Commit.
        let cmd_t = ctrl.handle_event(HudEvent::StartCommandListening {
            timestamp_ns: 400_000_000,
        });
        assert_eq!(cmd_t.current, HudState::CommandListening);
        assert!(!cmd_t.display_link_paused);
        assert!(!ctrl.backend().is_paused());
        let cmd_commit = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Commit,
            timestamp_ns: 450_000_000,
        });
        assert_eq!(cmd_commit.action, Some(HudAction::Commit));
        assert_eq!(cmd_commit.current, HudState::Processing);

        // Cancel during MeetingRecording collapses to Resting and pauses display link (0 Hz).
        ctrl.handle_event(HudEvent::StartMeeting {
            timestamp_ns: 500_000_000,
        });
        assert!(!ctrl.backend().is_paused());
        let cancelled = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Cancel,
            timestamp_ns: 600_000_000,
        });
        assert_eq!(cancelled.action, Some(HudAction::Cancel));
        assert_eq!(cancelled.current, HudState::Resting);
        assert!(ctrl.backend().is_paused());

        // Clicking Cancel while already Resting is a no-op and keeps 0 Hz pause.
        let noop_cancel = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Cancel,
            timestamp_ns: 650_000_000,
        });
        assert_eq!(noop_cancel.action, None);
        assert_eq!(noop_cancel.current, HudState::Resting);
        assert!(ctrl.backend().is_paused());

        // Explicit resting_pill_enabled = false starts in and returns to Hidden (also 0 Hz).
        let mut hidden_ctrl = HudDisplayLinkController::new(
            HudConfig {
                resting_pill_enabled: false,
                ..HudConfig::default()
            },
            MockDisplayLink::default(),
        )?;
        assert_eq!(hidden_ctrl.state(), HudState::Hidden);
        assert!(hidden_ctrl.backend().is_paused());
        hidden_ctrl.handle_event(HudEvent::StartListening { timestamp_ns: 10 });
        assert!(!hidden_ctrl.backend().is_paused());
        let back = hidden_ctrl.handle_event(HudEvent::ReturnToIdle);
        assert_eq!(back.current, HudState::Hidden);
        assert!(back.display_link_paused);
        assert!(hidden_ctrl.backend().is_paused());

        // Display migration between 120 Hz ProMotion and 60 Hz external monitor.
        let ext = ctrl.update_display_max_fps(60.0);
        assert_eq!(ext.preferred_fps, 60.0);
        assert_eq!(ext.maximum_fps, 60.0);
        let pro = ctrl.update_display_max_fps(120.0);
        assert_eq!(pro.preferred_fps, 120.0);
        assert_eq!(pro.minimum_fps, 60.0);
        Ok(())
    }

    #[test]
    fn pill_layout_hit_testing_and_bottom_center_anchoring_respect_dock_and_scale()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = HudConfig::default();
        let layout = PillLayout::from_config(cfg)?;
        assert!((layout.corner_radius - cfg.height_pt * 0.5).abs() < 1e-6);

        // Left cancel hit, right commit hit, center waveform non-button hit.
        assert_eq!(
            layout.hit_test(layout.cancel_button.center()),
            Some(HudAction::Cancel)
        );
        assert_eq!(
            layout.hit_test(layout.commit_button.center()),
            Some(HudAction::Commit)
        );
        assert_eq!(layout.hit_test(layout.waveform_canvas.center()), None);
        assert_eq!(
            layout.hit_test(Point {
                x: f64::NAN,
                y: 24.0
            }),
            None
        );

        // Standard 1512x982 Retina screen with bottom Dock (visible y starts at 72.0).
        let screen = ScreenGeometry {
            visible_frame: Rect::new(0.0, 72.0, 1512.0, 886.0),
            scale_factor: 2.0,
        };
        let frame = anchor_pill_frame(cfg, screen)?;
        assert_eq!(frame.origin.x, (1512.0 - cfg.width_pt) * 0.5);
        assert_eq!(frame.origin.y, 72.0 + cfg.bottom_margin_pt);
        assert_eq!(frame.size.width, cfg.width_pt);
        assert_eq!(frame.size.height, cfg.height_pt);

        // Condensed resting capsule (56x12) shares exact bottom edge and horizontal center above Dock.
        let resting_frame = anchor_pill_frame_for_state(cfg, screen, HudState::Resting)?;
        assert_eq!(resting_frame.size.width, DEFAULT_RESTING_PILL_WIDTH_PT);
        assert_eq!(resting_frame.size.height, DEFAULT_RESTING_PILL_HEIGHT_PT);
        assert_eq!(resting_frame.origin.y, frame.origin.y);
        assert!((resting_frame.center().x - frame.center().x).abs() < 1e-6);

        // Active CommandListening expands smoothly to 148x32 at the same bottom-center anchor.
        let cmd_frame = anchor_pill_frame_for_state(cfg, screen, HudState::CommandListening)?;
        assert_eq!(cmd_frame, frame);

        // Narrow display clamps cleanly inside visible bounds.
        let narrow = ScreenGeometry {
            visible_frame: Rect::new(100.0, 40.0, 180.0, 100.0),
            scale_factor: 2.0,
        };
        let clamped = anchor_pill_frame(cfg, narrow)?;
        assert!(clamped.origin.x >= narrow.visible_frame.origin.x + cfg.edge_inset_pt);
        assert!(
            clamped.origin.x + clamped.size.width
                <= narrow.visible_frame.origin.x + narrow.visible_frame.size.width
                    - cfg.edge_inset_pt
                    + 1e-6
        );
        Ok(())
    }

    #[test]
    fn waveform_smoother_clamps_nan_inf_negative_and_bridges_meter_ring()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut smoother = WaveformSmoother::new(0.65, 0.22)?;

        // Attack rises quickly on valid impulse.
        let rise = smoother.step(WaveformSnapshot {
            host_time: 10,
            rms: 1.0,
            peak: 1.0,
            bands: [1.0; HUD_BAND_COUNT],
            is_speech: true,
        });
        assert!((rise.rms - 0.65).abs() < 1e-5);
        assert!((rise.bands[0] - 0.65).abs() < 1e-5);

        // NaN, +inf, -inf, and negative inputs clamp safely to 0.0 and decay cleanly.
        let sanitized = smoother.step(WaveformSnapshot {
            host_time: 11,
            rms: f32::NAN,
            peak: f32::INFINITY,
            bands: [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -5.0,
                2.5,
                0.0,
                0.0,
                0.0,
            ],
            is_speech: false,
        });
        assert!(sanitized.rms.is_finite());
        assert!(sanitized.peak.is_finite());
        assert!((sanitized.rms - (0.65 * 0.78)).abs() < 1e-5);
        assert!((sanitized.bands[4] - (0.65 * 0.35 + 1.0 * 0.65)).abs() < 1e-5);
        for b in sanitized.bands {
            assert!(b.is_finite() && (0.0..=1.0).contains(&b));
        }

        // Lock-free SharedMeterBuffer bridges owo-audio MeterConsumer::drain_latest.
        let (mut tx, mut rx) = MeterRing::channel(8);
        let shared = SharedMeterBuffer::new();
        assert!(tx.publish(MeterFrame {
            host_time: 42,
            rms: 0.4,
            peak: 0.8,
            bands: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            is_speech: true,
        }));
        assert!(tx.publish(MeterFrame {
            host_time: 99,
            rms: 0.75,
            peak: 0.95,
            bands: [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            is_speech: true,
        }));
        assert!(shared.publish_latest_from_consumer(&mut rx));
        let (generation, snap) = shared.load();
        assert_eq!(generation, 1);
        assert_eq!(snap.host_time, 99);
        assert!((snap.rms - 0.75).abs() < 1e-6);
        assert!((snap.bands[0] - 0.8).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn hud_source_enforces_sdk_safety_and_non_activating_invariants() {
        let src = include_str!("hud.rs");
        let code_only = src.split("#[cfg(test)]").next().unwrap_or(src);

        // Mandatory macOS 26 SDK safety guard: never call macOS 27-only selector.
        let forbidden_selector = ["setEffect", "IsInteractive"].concat();
        assert!(
            !code_only.contains(&forbidden_selector),
            "forbidden macOS 27 selector found in hud.rs"
        );
        // Zero-focus-stealing guard: never activate app or make key window.
        let forbidden_key = ["makeKey", "AndOrderFront"].concat();
        let forbidden_activate = ["activate", "IgnoringOtherApps"].concat();
        assert!(!code_only.contains(&forbidden_key));
        assert!(!code_only.contains(&forbidden_activate));
        assert!(code_only.contains("orderFrontRegardless"));
        assert!(code_only.contains("NSGlassEffectView"));
        assert!(code_only.contains("setContentView"));
        assert!(code_only.contains("setHasShadow(false)"));
        assert!(code_only.contains("setMaskImage"));
        assert!(code_only.contains("setIgnoresMouseEvents(!state.is_visible())"));
        assert!(code_only.contains("onRestingPillClicked:"));
    }

    #[test]
    fn resting_pill_click_starts_dictation_and_ignores_non_resting_states()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut ctrl =
            HudDisplayLinkController::new(HudConfig::default(), MockDisplayLink::default())?;
        assert_eq!(ctrl.state(), HudState::Resting);
        assert!(ctrl.backend().is_paused());

        let started = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::StartDictation,
            timestamp_ns: 1_000_000,
        });
        assert_eq!(started.previous, HudState::Resting);
        assert_eq!(started.current, HudState::Starting);
        assert_eq!(started.action, Some(HudAction::StartDictation));
        assert!(!started.display_link_paused);
        assert!(!ctrl.backend().is_paused());

        let commit_during_starting = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Commit,
            timestamp_ns: 1_200_000,
        });
        assert_eq!(commit_during_starting.action, None);
        assert_eq!(commit_during_starting.current, HudState::Starting);

        let cancel_during_starting = ctrl.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Cancel,
            timestamp_ns: 1_400_000,
        });
        assert_eq!(cancel_during_starting.action, Some(HudAction::Cancel));
        assert_eq!(cancel_during_starting.current, HudState::Resting);
        assert!(ctrl.backend().is_paused());

        let states: [(HudEvent, HudState); 9] = [
            (
                HudEvent::StartWarmup {
                    timestamp_ns: 1_800_000,
                },
                HudState::Starting,
            ),
            (
                HudEvent::StartListening {
                    timestamp_ns: 1_800_000 + DEFAULT_SPIN_UP_MIN_NS,
                },
                HudState::Listening,
            ),
            (
                HudEvent::StartCommandListening {
                    timestamp_ns: 400_000_000,
                },
                HudState::CommandListening,
            ),
            (
                HudEvent::StartProcessing {
                    timestamp_ns: 500_000_000,
                },
                HudState::Processing,
            ),
            (
                HudEvent::StartMeeting {
                    timestamp_ns: 600_000_000,
                },
                HudState::MeetingRecording,
            ),
            (
                HudEvent::CommitSuccess {
                    timestamp_ns: 700_000_000,
                },
                HudState::Committed,
            ),
            (
                HudEvent::ShowError {
                    timestamp_ns: 800_000_000,
                },
                HudState::Error,
            ),
            (
                HudEvent::EnterSleep {
                    timestamp_ns: 900_000_000,
                },
                HudState::Sleeping,
            ),
            (HudEvent::Hide, HudState::Hidden),
        ];
        for (enter_ev, expected_state) in states {
            ctrl.handle_event(enter_ev);
            assert_eq!(ctrl.state(), expected_state);
            let noop = ctrl.handle_event(HudEvent::ButtonClicked {
                action: HudAction::StartDictation,
                timestamp_ns: 9_000_000,
            });
            assert_eq!(noop.action, None);
            assert_eq!(noop.current, expected_state);
        }
        Ok(())
    }

    #[test]
    fn visual_effect_backdrop_keeps_border_and_capsule_clip_off_effect_layer() {
        let src = include_str!("hud.rs");
        let code_only = src.split("#[cfg(test)]").next().unwrap_or(src);

        // macOS 15 AppKit resets NSVisualEffectView.layer().cornerRadius to 0 when maskImage is
        // active; mutating effect.layer() (especially setBorderWidth) draws a sharp 1px rectangle.
        assert!(
            !code_only.contains("effect.layer()"),
            "NSVisualEffectView.layer() must not be mutated (causes macOS 15 1px rectangular border)"
        );
        assert!(
            !code_only.contains("effect.addSubview(&content_root)"),
            "content_root must be stacked as a sibling in root_container above effect"
        );

        // Capsule clip + 1px hairline border must be applied on plain NSView layers instead.
        assert!(code_only.contains("root_container.layer()"));
        assert!(code_only.contains("content_root.layer()"));
        assert!(code_only.contains("content_layer.setBorderWidth(1.0)"));
        assert!(code_only.contains("content_layer.setBorderColor("));
        assert!(code_only.contains("content_layer.setBackgroundColor("));
        assert!(code_only.contains("root_container.addSubview(&content_root)"));
        assert!(code_only.contains("self.root_container.layer()"));
        assert!(code_only.contains("self.content_root.layer()"));
    }

    #[test]
    fn hud_apply_state_and_reanchor_are_idempotent_to_prevent_flicker() {
        assert!(should_apply_hud_state(None, HudState::Resting));
        assert!(!should_apply_hud_state(
            Some(HudState::Resting),
            HudState::Resting
        ));
        assert!(should_apply_hud_state(
            Some(HudState::Resting),
            HudState::Listening
        ));
        assert!(!should_apply_hud_state(
            Some(HudState::Listening),
            HudState::Listening
        ));
        assert!(should_apply_hud_state(
            Some(HudState::Listening),
            HudState::CommandListening
        ));
        assert!(should_apply_hud_state(
            Some(HudState::CommandListening),
            HudState::Processing
        ));
        assert!(should_apply_hud_state(
            Some(HudState::Processing),
            HudState::Hidden
        ));
        assert!(!should_apply_hud_state(
            Some(HudState::Hidden),
            HudState::Hidden
        ));

        let f1 = Rect::new(682.0, 90.0, 148.0, 32.0);
        let f_same = Rect::new(682.1, 90.0, 148.0, 32.0);
        let f_moved = Rect::new(720.0, 90.0, 148.0, 32.0);
        assert!(should_reanchor_frame(None, f1));
        assert!(!should_reanchor_frame(Some(f1), f_same));
        assert!(should_reanchor_frame(Some(f1), f_moved));
    }

    #[test]
    fn pill_button_visibility_matches_lifecycle_states() {
        assert!(!is_cancel_button_visible(HudState::Hidden));
        assert!(!is_commit_button_visible(HudState::Hidden));
        assert!(!is_cancel_button_visible(HudState::Resting));
        assert!(!is_commit_button_visible(HudState::Resting));

        assert!(is_cancel_button_visible(HudState::Starting));
        assert!(!is_commit_button_visible(HudState::Starting));

        assert!(is_cancel_button_visible(HudState::Listening));
        assert!(is_commit_button_visible(HudState::Listening));
        assert!(is_cancel_button_visible(HudState::CommandListening));
        assert!(is_commit_button_visible(HudState::CommandListening));
        assert!(is_cancel_button_visible(HudState::MeetingRecording));
        assert!(is_commit_button_visible(HudState::MeetingRecording));
        assert!(is_cancel_button_visible(HudState::MeetingDetected));
        assert!(is_commit_button_visible(HudState::MeetingDetected));

        assert!(is_cancel_button_visible(HudState::Processing));
        assert!(!is_commit_button_visible(HudState::Processing));

        assert!(!is_cancel_button_visible(HudState::Committed));
        assert!(!is_commit_button_visible(HudState::Committed));

        assert!(is_cancel_button_visible(HudState::Error));
        assert!(!is_commit_button_visible(HudState::Error));
        assert!(is_cancel_button_visible(HudState::Sleeping));
        assert!(!is_commit_button_visible(HudState::Sleeping));
    }

    #[test]
    fn meeting_detected_prompt_handles_accept_dismiss_and_idle_collapse() -> MacOsResult<()> {
        let mut sm = HudStateMachine::new(HudConfig::default())?;

        let shown = sm.handle_event(HudEvent::ShowMeetingDetected {
            timestamp_ns: 1_000,
        });
        assert_eq!(shown.current, HudState::MeetingDetected);
        assert!(!shown.display_link_paused);
        assert_eq!(HudState::MeetingDetected.shader_mode(), 10);

        let accepted = sm.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Commit,
            timestamp_ns: 2_000,
        });
        assert_eq!(accepted.current, HudState::MeetingRecording);
        assert_eq!(accepted.action, Some(HudAction::Commit));

        let _ = sm.handle_event(HudEvent::ShowMeetingDetected {
            timestamp_ns: 3_000,
        });
        let dismissed = sm.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Cancel,
            timestamp_ns: 4_000,
        });
        assert_eq!(dismissed.current, HudState::Resting);
        assert!(dismissed.display_link_paused);
        assert_eq!(dismissed.action, Some(HudAction::Cancel));

        let _ = sm.handle_event(HudEvent::ShowMeetingDetected {
            timestamp_ns: 5_000,
        });
        let collapsed = sm.handle_event(HudEvent::ReturnToIdle);
        assert_eq!(collapsed.current, HudState::Resting);
        assert!(collapsed.display_link_paused);
        Ok(())
    }

    #[test]
    fn spin_up_enforces_minimum_visible_duration_and_handles_early_cancel() -> MacOsResult<()> {
        let mut sm = HudStateMachine::new(HudConfig::default())?;
        let t0 = 1_000_000_000u64;

        let start = sm.handle_event(HudEvent::StartWarmup { timestamp_ns: t0 });
        assert_eq!(start.current, HudState::Starting);
        assert!(!start.display_link_paused);

        let immediate_ready = sm.handle_event(HudEvent::StartListening {
            timestamp_ns: t0 + 5_000_000,
        });
        assert_eq!(immediate_ready.current, HudState::Starting);
        assert!(!immediate_ready.display_link_paused);

        let mid = sm.tick(t0 + 299_999_999);
        assert_eq!(mid.current, HudState::Starting);

        let promoted = sm.tick(t0 + 300_000_000);
        assert_eq!(promoted.previous, HudState::Starting);
        assert_eq!(promoted.current, HudState::Listening);
        assert!(!promoted.display_link_paused);

        let proc = sm.handle_event(HudEvent::StartProcessing {
            timestamp_ns: t0 + 900_000_000,
        });
        assert_eq!(proc.current, HudState::Processing);

        let committed = sm.handle_event(HudEvent::CommitSuccess {
            timestamp_ns: t0 + 1_100_000_000,
        });
        assert_eq!(committed.current, HudState::Committed);

        let idle = sm.tick(t0 + 1_100_000_000 + DEFAULT_COMMIT_FLASH_NS);
        assert_eq!(idle.current, HudState::Resting);
        assert!(idle.display_link_paused);

        let _ = sm.handle_event(HudEvent::StartWarmup {
            timestamp_ns: t0 + 2_000_000_000,
        });
        let _ = sm.handle_event(HudEvent::StartListening {
            timestamp_ns: t0 + 2_005_000_000,
        });
        assert_eq!(sm.state(), HudState::Starting);
        let cancelled = sm.handle_event(HudEvent::ButtonClicked {
            action: HudAction::Cancel,
            timestamp_ns: t0 + 2_050_000_000,
        });
        assert_eq!(cancelled.current, HudState::Resting);
        assert!(cancelled.display_link_paused);
        let after_deadline = sm.tick(t0 + 2_500_000_000);
        assert_eq!(after_deadline.current, HudState::Resting);

        let _ = sm.handle_event(HudEvent::StartWarmup {
            timestamp_ns: t0 + 3_000_000_000,
        });
        let cold_ready = sm.handle_event(HudEvent::StartListening {
            timestamp_ns: t0 + 3_350_000_000,
        });
        assert_eq!(cold_ready.previous, HudState::Starting);
        assert_eq!(cold_ready.current, HudState::Listening);

        let mut zero_spin = HudStateMachine::new(HudConfig {
            spin_up_min_ns: 0,
            ..HudConfig::default()
        })?;
        let _ = zero_spin.handle_event(HudEvent::StartWarmup { timestamp_ns: t0 });
        let instant = zero_spin.handle_event(HudEvent::StartListening {
            timestamp_ns: t0 + 1_000,
        });
        assert_eq!(instant.current, HudState::Listening);
        assert!(!zero_spin.has_pending_ready());
        Ok(())
    }
}
