//! 120 Hz ProMotion Metal procedural SDF `o w o` waveform renderer (`CAMetalLayer` +
//! `CAMetalDisplayLink` + `MTLResourceStorageModeShared` uniform ring).
//!
//! Enforces strict `0 Hz / 0 mW` idle power gating via `CAMetalDisplayLink::setPaused(true)`,
//! zero per-frame heap allocations inside `metalDisplayLink:needsUpdate:`, and triple-buffered
//! 256-byte-aligned uniform slots, each fenced until the GPU frame reading it completes.

use std::cell::RefCell;
use std::mem::{align_of, offset_of, size_of};
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, MainThreadMarker, define_class, msg_send};
use objc2_app_kit::NSView;
use objc2_core_foundation::CGSize;
use objc2_foundation::{NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSString};
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
    MTLCommandEncoder, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLDrawable,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLResourceOptions, MTLStoreAction, MTLTexture,
};
use objc2_quartz_core::{
    CAFrameRateRange, CAMetalDisplayLink, CAMetalDisplayLinkDelegate, CAMetalDisplayLinkUpdate,
    CAMetalDrawable, CAMetalLayer,
};

use crate::error::{MacOsError, MacOsResult};
use crate::hud::{
    DisplayLinkBackend, DisplayRefreshProfile, HudState, HudTheme, SharedMeterBuffer,
    WaveformSmoother, WaveformSnapshot, clamp_unit,
};
use crate::theme::UnifiedTheme;

/// Embedded Metal Shading Language (MSL) source for the OwO Pill procedural SDF waveform.
pub const OWO_PILL_MSL_SOURCE: &str = include_str!("../shaders/owo_pill.metal");
/// Vertex entry point name in [`OWO_PILL_MSL_SOURCE`].
pub const OWO_PILL_VERTEX_FN: &str = "owo_pill_vertex";
/// Fragment entry point name in [`OWO_PILL_MSL_SOURCE`].
pub const OWO_PILL_FRAGMENT_FN: &str = "owo_pill_fragment";
/// Number of triple-buffered uniform slots inside the single `StorageModeShared` buffer.
///
/// Three keeps the CPU's slot apart from the two frames Core Animation may still have queued.
pub const UNIFORM_RING_SLOTS: usize = 3;
/// Byte stride between uniform slots: Metal's constant-buffer offset alignment (`256`), which
/// also covers the 96-byte [`OwoPillUniforms`].
pub const UNIFORM_SLOT_STRIDE_BYTES: usize = 256;
/// Duration (seconds) of the `Starting` spin-up ticking-clock entrance envelope (`300 ms`).
pub const SPIN_UP_ANIMATION_DURATION_SECS: f32 = 0.30;
/// Duration (seconds) of the ready-to-speak visual pop upon entering Listening from Starting.
pub const READY_BURST_DURATION_SECS: f32 = 0.30;
/// Duration (seconds) of the Committed SDF checkmark draw-on and green bloom envelope.
pub const COMMIT_ANIMATION_DURATION_SECS: f32 = 0.60;

/// `#[repr(C)]` uniform payload matching `struct OwoPillUniforms` in `shaders/owo_pill.metal`
/// (exact size: 96 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OwoPillUniforms {
    /// State accent tint RGBA (`offset 0`).
    pub tint_color: [f32; 4],
    /// Warm Ink / specular highlight RGBA (`offset 16`).
    pub secondary_color: [f32; 4],
    /// Smoothed frequency bands `0..=3` in `0.0..=1.0` (`offset 32`).
    pub bands_lo: [f32; 4],
    /// Smoothed frequency bands `4..=7` in `0.0..=1.0` (`offset 48`).
    pub bands_hi: [f32; 4],
    /// Drawable pixel dimensions `[width_px, height_px]` (`offset 64`).
    pub viewport_px: [f32; 2],
    /// Monotonic animation clock in seconds (`offset 72`).
    pub time_sec: f32,
    /// Smoothed RMS amplitude in `0.0..=1.0` (`offset 76`).
    pub rms: f32,
    /// Peak amplitude / ready-to-speak burst envelope in `0.0..=1.0` (`offset 80`).
    pub peak: f32,
    /// State pulse / breathing envelope / commit draw progress in `0.0..=1.0` (`offset 84`).
    pub pulse: f32,
    /// Numeric [`HudState::shader_mode`] discriminant (`offset 88`).
    pub mode: u32,
    /// Display backing scale factor (`offset 92`).
    pub scale_factor: f32,
}

impl OwoPillUniforms {
    /// Builds a sanitized, finite [`OwoPillUniforms`] struct from HUD state and waveform data
    /// using the canonical [`HudState::theme`].
    ///
    /// Sanitizes as [`Self::from_frame_with_colors`] does.
    pub fn from_frame(
        state: HudState,
        snapshot: WaveformSnapshot,
        viewport_px: [f32; 2],
        time_sec: f32,
        scale_factor: f32,
    ) -> Self {
        let theme = state.theme();
        Self::from_frame_with_theme(state, theme, snapshot, viewport_px, time_sec, scale_factor)
    }

    /// Builds a sanitized, finite [`OwoPillUniforms`] struct using an explicit resolved [`HudTheme`].
    ///
    /// Tint is the theme's accent, secondary its secondary ink; sanitizes as
    /// [`Self::from_frame_with_colors`] does.
    pub fn from_frame_with_theme(
        state: HudState,
        theme: HudTheme,
        snapshot: WaveformSnapshot,
        viewport_px: [f32; 2],
        time_sec: f32,
        scale_factor: f32,
    ) -> Self {
        Self::from_frame_with_colors(
            state,
            theme.accent.to_rgba_f32(),
            theme.secondary_ink.to_rgba_f32(),
            snapshot,
            viewport_px,
            time_sec,
            scale_factor,
        )
    }

    /// Builds a sanitized, finite [`OwoPillUniforms`] struct from pre-resolved RGBA accent and
    /// secondary colors (used wait-free inside `metalDisplayLink:needsUpdate:`).
    ///
    /// Colors, bands, RMS, peak and pulse clamp to `0.0..=1.0` (non-finite → `0.0`). Time wraps
    /// at one hour so `sin` keeps its precision, non-finite → `0.0`. A non-finite or non-positive
    /// viewport side becomes `1.0`; a scale below `1.0` or non-finite becomes `1.0`. Pulse is a
    /// sine per state for Starting/Processing/Error/Sleeping, `1.0` for Committed, RMS-driven while
    /// listening or recording, and `0.0` when hidden or resting.
    pub fn from_frame_with_colors(
        state: HudState,
        tint_color: [f32; 4],
        secondary_color: [f32; 4],
        snapshot: WaveformSnapshot,
        viewport_px: [f32; 2],
        time_sec: f32,
        scale_factor: f32,
    ) -> Self {
        let safe_time = if time_sec.is_finite() {
            time_sec.rem_euclid(3600.0)
        } else {
            0.0
        };
        let safe_w = if viewport_px[0].is_finite() && viewport_px[0] > 0.0 {
            viewport_px[0]
        } else {
            1.0
        };
        let safe_h = if viewport_px[1].is_finite() && viewport_px[1] > 0.0 {
            viewport_px[1]
        } else {
            1.0
        };
        let safe_scale = if scale_factor.is_finite() && scale_factor >= 1.0 {
            scale_factor
        } else {
            1.0
        };

        let pulse = match state {
            HudState::Starting => 0.5 + 0.5 * (safe_time * 3.5).sin(),
            HudState::MeetingDetected => 0.5 + 0.5 * (safe_time * 2.0).sin(),
            HudState::Processing => 0.5 + 0.5 * (safe_time * 4.5).sin(),
            HudState::Committed => 1.0,
            HudState::Error => 0.5 + 0.5 * (safe_time * 7.5).sin(),
            HudState::Sleeping => 0.35 + 0.25 * (safe_time * 1.4).sin(),
            HudState::Listening | HudState::CommandListening | HudState::MeetingRecording => {
                clamp_unit(snapshot.rms * 0.8 + 0.2)
            }
            HudState::Hidden | HudState::Resting => 0.0,
        };

        Self {
            tint_color: [
                clamp_unit(tint_color[0]),
                clamp_unit(tint_color[1]),
                clamp_unit(tint_color[2]),
                clamp_unit(tint_color[3]),
            ],
            secondary_color: [
                clamp_unit(secondary_color[0]),
                clamp_unit(secondary_color[1]),
                clamp_unit(secondary_color[2]),
                clamp_unit(secondary_color[3]),
            ],
            bands_lo: [
                clamp_unit(snapshot.bands[0]),
                clamp_unit(snapshot.bands[1]),
                clamp_unit(snapshot.bands[2]),
                clamp_unit(snapshot.bands[3]),
            ],
            bands_hi: [
                clamp_unit(snapshot.bands[4]),
                clamp_unit(snapshot.bands[5]),
                clamp_unit(snapshot.bands[6]),
                clamp_unit(snapshot.bands[7]),
            ],
            viewport_px: [safe_w, safe_h],
            time_sec: safe_time,
            rms: clamp_unit(snapshot.rms),
            peak: clamp_unit(snapshot.peak),
            pulse: clamp_unit(pulse),
            mode: state.shader_mode(),
            scale_factor: safe_scale,
        }
    }
}

/// Converts a [`DisplayRefreshProfile`] to QuartzCore's [`CAFrameRateRange`] (min, max,
/// preferred), field for field.
pub fn to_ca_frame_rate_range(profile: DisplayRefreshProfile) -> CAFrameRateRange {
    CAFrameRateRange::new(
        profile.minimum_fps,
        profile.maximum_fps,
        profile.preferred_fps,
    )
}

/// Result of verifying the MSL shader source against Apple's Metal compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderCompileOutcome {
    /// Compiled via runtime `MTLDevice::newLibraryWithSource` and verified both entry points.
    CompiledRuntime {
        /// Metal GPU device name.
        device_name: String,
    },
    /// Compiled offline via `xcrun -sdk macosx metal` + `metallib`.
    CompiledOfflineToolchain,
    /// Skipped gracefully because neither a Metal GPU nor Xcode's MetalToolchain is present.
    SkippedUnavailable {
        /// Human-readable reason the compiler was unavailable on this host.
        reason: String,
    },
}

/// Compiles [`OWO_PILL_MSL_SOURCE`] via the active Apple Silicon Metal device (if available) and
/// confirms both `owo_pill_vertex` and `owo_pill_fragment` functions resolve cleanly.
///
/// Returns [`ShaderCompileOutcome::SkippedUnavailable`] when there is no Metal device. Fails
/// with [`MacOsError::PlatformApi`] on a compile error or a missing entry point.
pub fn verify_shader_runtime_compilation() -> MacOsResult<ShaderCompileOutcome> {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return Ok(ShaderCompileOutcome::SkippedUnavailable {
            reason: "MTLCreateSystemDefaultDevice returned nil (headless CI runner)".to_owned(),
        });
    };

    let source = NSString::from_str(OWO_PILL_MSL_SOURCE);
    let library = device
        .newLibraryWithSource_options_error(&source, None)
        .map_err(|err| MacOsError::PlatformApi {
            api: "MTLDevice.newLibraryWithSource",
            reason: err.localizedDescription().to_string(),
        })?;

    let vfn = NSString::from_str(OWO_PILL_VERTEX_FN);
    if library.newFunctionWithName(&vfn).is_none() {
        return Err(MacOsError::PlatformApi {
            api: "MTLLibrary.newFunctionWithName",
            reason: format!("missing vertex entry point `{OWO_PILL_VERTEX_FN}`"),
        });
    }

    let ffn = NSString::from_str(OWO_PILL_FRAGMENT_FN);
    if library.newFunctionWithName(&ffn).is_none() {
        return Err(MacOsError::PlatformApi {
            api: "MTLLibrary.newFunctionWithName",
            reason: format!("missing fragment entry point `{OWO_PILL_FRAGMENT_FN}`"),
        });
    }

    Ok(ShaderCompileOutcome::CompiledRuntime {
        device_name: device.name().to_string(),
    })
}

/// Compiles `shader_path` via `xcrun -sdk macosx metal` -> `.air` -> `metallib` into `scratch_dir`
/// whenever the Xcode `MetalToolchain` CLI is installed on the host.
///
/// Writes `owo_pill.air` and `owo_pill.metallib` into `scratch_dir`, which must exist. Returns
/// [`ShaderCompileOutcome::SkippedUnavailable`] when `xcrun` or the toolchain is missing. Fails
/// with [`MacOsError::Io`] when `xcrun` cannot be spawned, or [`MacOsError::PlatformApi`] with
/// its stderr when a step exits non-zero.
pub fn verify_shader_xcrun_compilation(
    shader_path: &Path,
    scratch_dir: &Path,
) -> MacOsResult<ShaderCompileOutcome> {
    let probe = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "--version"])
        .output();

    let Ok(probe_out) = probe else {
        return Ok(ShaderCompileOutcome::SkippedUnavailable {
            reason: "xcrun binary unavailable".to_owned(),
        });
    };
    if !probe_out.status.success() {
        let stderr = String::from_utf8_lossy(&probe_out.stderr);
        return Ok(ShaderCompileOutcome::SkippedUnavailable {
            reason: format!("xcrun metal toolchain not installed: {}", stderr.trim()),
        });
    }

    let air_path = scratch_dir.join("owo_pill.air");
    let lib_path = scratch_dir.join("owo_pill.metallib");

    let air_out = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-c"])
        .arg(shader_path)
        .arg("-o")
        .arg(&air_path)
        .output()
        .map_err(|source| MacOsError::Io {
            context: "xcrun metal -c",
            source,
        })?;

    if !air_out.status.success() {
        return Err(MacOsError::PlatformApi {
            api: "xcrun metal -c",
            reason: String::from_utf8_lossy(&air_out.stderr).trim().to_owned(),
        });
    }

    let lib_out = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air_path)
        .arg("-o")
        .arg(&lib_path)
        .output()
        .map_err(|source| MacOsError::Io {
            context: "xcrun metallib",
            source,
        })?;

    if !lib_out.status.success() {
        return Err(MacOsError::PlatformApi {
            api: "xcrun metallib",
            reason: String::from_utf8_lossy(&lib_out.stderr).trim().to_owned(),
        });
    }

    Ok(ShaderCompileOutcome::CompiledOfflineToolchain)
}

/// Shared atomic HUD state handle read wait-free inside `metalDisplayLink:needsUpdate:`.
///
/// Colors and scale are stored as `f32` bits. Writers store colors before `mode` (`Release`)
/// and readers load `mode` first (`Acquire`), so a reader that sees a new mode sees its colors.
#[derive(Debug)]
pub struct SharedHudRenderState {
    /// [`HudState::shader_mode`] of the state to render.
    mode: AtomicU32,
    /// Backing scale factor, as `f32` bits; always finite and `>= 1.0`.
    scale_bits: AtomicU32,
    /// Accent RGBA, as `f32` bits.
    tint_bits: [AtomicU32; 4],
    /// Secondary ink RGBA, as `f32` bits.
    secondary_bits: [AtomicU32; 4],
    /// Monotonic counter incremented on every state change (not on same-state recolors).
    state_generation: AtomicU64,
    /// Latched when transitioning `Starting -> Listening | CommandListening`, consumed on render.
    ready_burst_pending: AtomicBool,
}

impl SharedHudRenderState {
    /// Creates a render state initialized to [`HudState::Hidden`] and its theme colors at
    /// `scale_factor` (`2.0` when non-finite or below `1.0`).
    pub fn new(scale_factor: f32) -> Self {
        let safe_scale = if scale_factor.is_finite() && scale_factor >= 1.0 {
            scale_factor
        } else {
            2.0
        };
        let default_theme = HudState::Hidden.theme();
        let tint = default_theme.accent.to_rgba_f32();
        let sec = default_theme.secondary_ink.to_rgba_f32();
        Self {
            mode: AtomicU32::new(HudState::Hidden.shader_mode()),
            scale_bits: AtomicU32::new(safe_scale.to_bits()),
            tint_bits: std::array::from_fn(|i| AtomicU32::new(tint[i].to_bits())),
            secondary_bits: std::array::from_fn(|i| AtomicU32::new(sec[i].to_bits())),
            state_generation: AtomicU64::new(0),
            ready_burst_pending: AtomicBool::new(false),
        }
    }

    /// Updates the rendered [`HudState`] wait-free using the canonical [`HudState::theme`].
    pub fn set_state(&self, state: HudState) {
        self.set_state_with_theme(state, state.theme());
    }

    /// Updates the rendered [`HudState`] and resolved [`HudTheme`] colors wait-free.
    pub fn set_state_with_theme(&self, state: HudState, theme: HudTheme) {
        let tint = theme.accent.to_rgba_f32();
        let sec = theme.secondary_ink.to_rgba_f32();
        for (slot, val) in self.tint_bits.iter().zip(tint) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        for (slot, val) in self.secondary_bits.iter().zip(sec) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        let next_mode = state.shader_mode();
        let prev_mode = self.mode.swap(next_mode, Ordering::AcqRel);
        if next_mode != prev_mode {
            let from_starting = prev_mode == HudState::Starting.shader_mode()
                && matches!(state, HudState::Listening | HudState::CommandListening);
            self.ready_burst_pending
                .store(from_starting, Ordering::Release);
            self.state_generation.fetch_add(1, Ordering::Release);
        }
    }

    /// Updates the display scale factor wait-free; a non-finite value or one below `1.0` is
    /// ignored.
    pub fn set_scale_factor(&self, scale_factor: f32) {
        if scale_factor.is_finite() && scale_factor >= 1.0 {
            self.scale_bits
                .store(scale_factor.to_bits(), Ordering::Relaxed);
        }
    }

    /// Loads the current [`HudState`]; an unknown mode reads as [`HudState::Hidden`].
    pub fn state(&self) -> HudState {
        match self.mode.load(Ordering::Acquire) {
            1 => HudState::Listening,
            2 => HudState::Processing,
            3 => HudState::MeetingRecording,
            4 => HudState::Committed,
            5 => HudState::Error,
            6 => HudState::Sleeping,
            7 => HudState::CommandListening,
            8 => HudState::Resting,
            9 => HudState::Starting,
            10 => HudState::MeetingDetected,
            _ => HudState::Hidden,
        }
    }

    /// Loads the current tint and secondary RGBA colors wait-free.
    ///
    /// Each channel loads on its own, so a read racing [`Self::set_state_with_theme`] can mix
    /// old and new channels for one frame.
    pub fn colors(&self) -> ([f32; 4], [f32; 4]) {
        let tint =
            std::array::from_fn(|i| f32::from_bits(self.tint_bits[i].load(Ordering::Relaxed)));
        let sec =
            std::array::from_fn(|i| f32::from_bits(self.secondary_bits[i].load(Ordering::Relaxed)));
        (tint, sec)
    }

    /// Loads the current display scale factor.
    pub fn scale_factor(&self) -> f32 {
        f32::from_bits(self.scale_bits.load(Ordering::Relaxed))
    }

    /// Loads the monotonic state-transition generation counter.
    pub fn state_generation(&self) -> u64 {
        self.state_generation.load(Ordering::Acquire)
    }

    /// Consumes and returns whether the latest state transition armed the ready-to-speak burst.
    pub fn take_ready_burst_pending(&self) -> bool {
        self.ready_burst_pending.swap(false, Ordering::AcqRel)
    }
}

/// Per-slot GPU fence for the uniform ring: a slot is busy from `commit` until its command
/// buffer's completed handler runs, so the CPU never rewrites uniforms the GPU may still read.
#[derive(Debug, Default)]
struct UniformSlotFences {
    /// `true` while a committed frame may still read the slot.
    busy: [AtomicBool; UNIFORM_RING_SLOTS],
}

impl UniformSlotFences {
    /// Whether `slot` may still be read by the GPU; a slot outside the ring counts as busy.
    fn is_busy(&self, slot: usize) -> bool {
        self.busy
            .get(slot)
            .is_none_or(|flag| flag.load(Ordering::Acquire))
    }

    /// Marks `slot` as read by a frame about to be committed.
    fn mark_busy(&self, slot: usize) {
        if let Some(flag) = self.busy.get(slot) {
            flag.store(true, Ordering::Release);
        }
    }

    /// Frees `slot` once the GPU has finished the frame that read it.
    fn release(&self, slot: usize) {
        if let Some(flag) = self.busy.get(slot) {
            flag.store(false, Ordering::Release);
        }
    }
}

/// Completed handler for one ring slot, called by Metal on a GPU completion thread.
type SlotReleaseHandler = RcBlock<dyn Fn(NonNull<ProtocolObject<dyn MTLCommandBuffer>>)>;

/// Builds one completed handler per ring slot, each releasing its slot in `fences`.
///
/// Built once at attach time so the render loop reuses them without a per-frame allocation.
fn slot_release_handlers(
    fences: &Arc<UniformSlotFences>,
) -> [SlotReleaseHandler; UNIFORM_RING_SLOTS] {
    std::array::from_fn(|slot| {
        let fences = Arc::clone(fences);
        RcBlock::new(
            move |_cmd_buf: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                fences.release(slot);
            },
        )
    })
}

/// Fences `slot` until the GPU finishes `cmd_buf`, then commits it.
fn commit_fenced(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    fences: &UniformSlotFences,
    handler: &SlotReleaseHandler,
    slot: usize,
) {
    fences.mark_busy(slot);
    // SAFETY: `handler` is a live heap block Metal retains; its closure only stores an atomic.
    unsafe { cmd_buf.addCompletedHandler(RcBlock::as_ptr(handler)) };
    cmd_buf.commit();
}

/// Everything [`render_single_frame`] needs, built once in
/// [`MetalWaveformRenderer::attach_to_view`] and owned by the delegate.
struct RenderDelegateState {
    /// Queue each frame's command buffer comes from.
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Compiled pill pipeline (BGRA8, premultiplied-alpha blending).
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Shared buffer of [`UNIFORM_RING_SLOTS`] slots, [`UNIFORM_SLOT_STRIDE_BYTES`] apart.
    uniform_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Audio meter the capture side publishes into.
    meter: Arc<SharedMeterBuffer>,
    /// HUD state, colors and scale set from the main thread.
    render_state: Arc<SharedHudRenderState>,
    /// Envelope smoother between raw meter snapshots and the shader.
    smoother: WaveformSmoother,
    /// Whether the last frame was animating; a change resets the smoother.
    was_visible: bool,
    /// Meter generation last fed to the smoother; an unchanged one decays instead.
    last_generation: u64,
    /// Presentation timestamp of the first frame, the zero of the shader clock.
    first_timestamp: Option<f64>,
    /// Last `SharedHudRenderState::state_generation` observed by the render callback.
    last_state_generation: u64,
    /// Presentation timestamp when the current state generation was first rendered.
    state_entered_ts: Option<f64>,
    /// Whether the current `Listening` / `CommandListening` state was entered from `Starting`.
    entered_from_starting: bool,
    /// Committed-frame counter; modulo [`UNIFORM_RING_SLOTS`] picks the slot.
    slot_index: usize,
    /// Busy flag per ring slot, cleared by `slot_handlers`.
    fences: Arc<UniformSlotFences>,
    /// Completed handler per ring slot, attached to the command buffer that reads it.
    slot_handlers: [SlotReleaseHandler; UNIFORM_RING_SLOTS],
}

/// Instance variables of [`OwOMetalDisplayLinkDelegate`].
struct DisplayLinkDelegateIvars {
    /// Render state; `RefCell` because the delegate callback gets `&self`.
    inner: RefCell<RenderDelegateState>,
}

define_class!(
    /// `CAMetalDisplayLinkDelegate` performing zero-allocation 120 Hz Metal SDF rendering.
    #[unsafe(super(NSObject))]
    #[ivars = DisplayLinkDelegateIvars]
    struct OwOMetalDisplayLinkDelegate;

    unsafe impl NSObjectProtocol for OwOMetalDisplayLinkDelegate {}

    unsafe impl CAMetalDisplayLinkDelegate for OwOMetalDisplayLinkDelegate {
        /// Renders one frame; a re-entrant call (state already borrowed) skips the frame.
        #[unsafe(method(metalDisplayLink:needsUpdate:))]
        fn metal_display_link_needs_update(
            &self,
            _link: &CAMetalDisplayLink,
            update: &CAMetalDisplayLinkUpdate,
        ) {
            let Ok(mut state) = self.ivars().inner.try_borrow_mut() else {
                return;
            };
            render_single_frame(&mut state, update);
        }
    }
);

impl OwOMetalDisplayLinkDelegate {
    /// Allocates and initializes a delegate owning `inner`.
    fn new(inner: RenderDelegateState) -> Retained<Self> {
        let alloc = Self::alloc().set_ivars(DisplayLinkDelegateIvars {
            inner: RefCell::new(inner),
        });
        // SAFETY: `NSObject`'s `init` initializes the freshly allocated delegate instance.
        unsafe { msg_send![super(alloc), init] }
    }
}

/// Applies state-entry transition envelopes to `uniforms` without altering the locked 96-byte ABI:
/// - `Starting`: drives `pulse` from `0.0` to `1.0` over `300 ms` for the spin-up ticking-clock cue.
/// - `Listening` / `CommandListening`: drives `peak` as a `300 ms` ready-to-speak burst when
///   transitioning from `Starting` (and `0.0` otherwise so audio peaks do not trigger the burst).
/// - `Committed`: drives `pulse` from `0.0` to `1.0` over `600 ms` for the SDF checkmark animation.
pub(crate) fn apply_state_transition_uniforms(
    uniforms: &mut OwoPillUniforms,
    state: HudState,
    entered_from_starting: bool,
    state_elapsed_sec: f32,
) {
    let elapsed = if state_elapsed_sec.is_finite() && state_elapsed_sec > 0.0 {
        state_elapsed_sec
    } else {
        0.0
    };
    match state {
        HudState::Starting => {
            uniforms.pulse = clamp_unit(elapsed / SPIN_UP_ANIMATION_DURATION_SECS);
        }
        HudState::Listening | HudState::CommandListening => {
            let ready_burst = if entered_from_starting {
                clamp_unit(1.0 - elapsed / READY_BURST_DURATION_SECS)
            } else {
                0.0
            };
            uniforms.peak = ready_burst;
            uniforms.pulse = clamp_unit(uniforms.pulse.max(ready_burst));
        }
        HudState::Committed => {
            uniforms.pulse = clamp_unit(elapsed / COMMIT_ANIMATION_DURATION_SECS);
        }
        _ => {}
    }
}

/// Encodes and presents a single 120 Hz Metal SDF waveform frame with zero Rust heap allocations.
///
/// Draws nothing for a non-animating state (resetting the smoother on the way out) or a drawable
/// under one pixel. Skips the frame, before touching the smoother, while the GPU still reads the
/// next ring slot. Steps the smoother on a new meter generation, else decays it. Writes the
/// uniforms into that slot and draws one 3-vertex triangle. A missing command buffer or encoder
/// skips the frame silently.
fn render_single_frame(state: &mut RenderDelegateState, update: &CAMetalDisplayLinkUpdate) {
    let hud_state = state.render_state.state();
    let state_gen = state.render_state.state_generation();
    if !hud_state.is_animating() {
        if state.was_visible {
            state.smoother.reset();
            state.was_visible = false;
        }
        state.last_state_generation = state_gen;
        state.state_entered_ts = None;
        state.entered_from_starting = false;
        return;
    }
    if !state.was_visible {
        state.smoother.reset();
        state.was_visible = true;
    }

    let drawable = update.drawable();
    let texture = drawable.texture();
    let width_px = texture.width() as f32;
    let height_px = texture.height() as f32;
    if width_px < 1.0 || height_px < 1.0 {
        return;
    }

    let slot = state.slot_index % UNIFORM_RING_SLOTS;
    if state.fences.is_busy(slot) {
        return;
    }
    let Some(handler) = state.slot_handlers.get(slot) else {
        return;
    };

    let target_ts = update.targetPresentationTimestamp();
    let base_ts = *state.first_timestamp.get_or_insert(target_ts);
    let elapsed_sec = (target_ts - base_ts).max(0.0) as f32;
    if state_gen != state.last_state_generation {
        state.last_state_generation = state_gen;
        state.state_entered_ts = Some(target_ts);
        state.entered_from_starting = state.render_state.take_ready_burst_pending();
        if matches!(hud_state, HudState::Starting) {
            state.smoother.reset();
        }
    }
    let state_elapsed_sec = state
        .state_entered_ts
        .map_or(0.0, |entered| (target_ts - entered).max(0.0) as f32);

    let (generation, raw_snap) = state.meter.load();
    let smoothed = if generation != state.last_generation {
        state.last_generation = generation;
        state.smoother.step(raw_snap)
    } else {
        state.smoother.decay_step()
    };

    let (tint_rgba, secondary_rgba) = state.render_state.colors();
    let mut uniforms = OwoPillUniforms::from_frame_with_colors(
        hud_state,
        tint_rgba,
        secondary_rgba,
        smoothed,
        [width_px, height_px],
        elapsed_sec,
        state.render_state.scale_factor(),
    );
    apply_state_transition_uniforms(
        &mut uniforms,
        hud_state,
        state.entered_from_starting,
        state_elapsed_sec,
    );

    let byte_offset = slot * UNIFORM_SLOT_STRIDE_BYTES;

    let buf_len = state.uniform_buffer.length();
    if byte_offset + size_of::<OwoPillUniforms>() > buf_len {
        return;
    }

    let base_ptr = state.uniform_buffer.contents().as_ptr().cast::<u8>();
    // SAFETY: `uniform_buffer` is `StorageModeShared` CPU-visible memory, the write is
    // bounds-checked above, and `byte_offset` is a multiple of 256, so it meets
    // `align_of::<OwoPillUniforms>() == 16`. The slot's fence is clear, so no in-flight frame
    // reads these bytes.
    unsafe {
        let dst = base_ptr.add(byte_offset).cast::<OwoPillUniforms>();
        ptr::write(dst, uniforms);
    }

    let Some(cmd_buf) = state.command_queue.commandBuffer() else {
        return;
    };

    let pass = MTLRenderPassDescriptor::renderPassDescriptor();
    // SAFETY: Color attachment 0 is always valid in `MTLRenderPassColorAttachmentDescriptorArray`.
    let color0 = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
    color0.setTexture(Some(&texture));
    color0.setLoadAction(MTLLoadAction::Clear);
    color0.setStoreAction(MTLStoreAction::Store);
    color0.setClearColor(MTLClearColor {
        red: 0.0,
        green: 0.0,
        blue: 0.0,
        alpha: 0.0,
    });

    let Some(encoder) = cmd_buf.renderCommandEncoderWithDescriptor(&pass) else {
        return;
    };
    encoder.setRenderPipelineState(&state.pipeline);
    // SAFETY: `uniform_buffer` is a valid shared `MTLBuffer`, `byte_offset` is 256-byte aligned
    // and in-bounds for `OwoPillUniforms`, matching `[[buffer(0)]]` in `owo_pill_fragment`.
    unsafe {
        encoder.setFragmentBuffer_offset_atIndex(Some(&state.uniform_buffer), byte_offset, 0);
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    encoder.endEncoding();

    let mtl_drawable: &ProtocolObject<dyn MTLDrawable> = ProtocolObject::from_ref(&*drawable);
    cmd_buf.presentDrawable(mtl_drawable);
    commit_fenced(&cmd_buf, &state.fences, handler, slot);
    state.slot_index = state.slot_index.wrapping_add(1);
}

/// Native 120 Hz `CAMetalLayer` + `CAMetalDisplayLink` renderer attached to the pill's center view.
///
/// Main-thread only. Dropping it pauses and invalidates the display link.
pub struct MetalWaveformRenderer {
    /// Layer installed as the host view's backing layer.
    layer: Retained<CAMetalLayer>,
    /// Display link driving frames; paused whenever the state is not animating.
    display_link: Retained<CAMetalDisplayLink>,
    /// Keeps the delegate alive; the display link holds it only weakly.
    _delegate: Retained<OwOMetalDisplayLinkDelegate>,
    /// Meter shared with the renderer; cleared when the pill stops animating.
    meter: Arc<SharedMeterBuffer>,
    /// State shared with the delegate.
    render_state: Arc<SharedHudRenderState>,
    /// Theme the per-state colors come from.
    unified_theme: UnifiedTheme,
    /// Last state applied, so unchanged states are no-ops.
    last_state: Option<HudState>,
}

impl MetalWaveformRenderer {
    /// Initializes Metal pipeline, shared triple-buffered uniforms, `CAMetalLayer`, and a paused
    /// (`0 Hz / 0 mW`) `CAMetalDisplayLink` attached to `host_view`.
    ///
    /// Replaces `host_view`'s layer. `scale_factor` below `1.0` or non-finite becomes `2.0`.
    /// Fails with [`MacOsError::PlatformApi`] when there is no Metal device, or the queue,
    /// shader library, entry points, pipeline or uniform buffer cannot be created.
    pub fn attach_to_view(
        host_view: &NSView,
        meter: Arc<SharedMeterBuffer>,
        scale_factor: f64,
        _mtm: MainThreadMarker,
    ) -> MacOsResult<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| MacOsError::PlatformApi {
            api: "MTLCreateSystemDefaultDevice",
            reason: "no Apple Silicon Metal GPU device available".to_owned(),
        })?;
        let command_queue = device
            .newCommandQueue()
            .ok_or_else(|| MacOsError::PlatformApi {
                api: "MTLDevice.newCommandQueue",
                reason: "failed to create Metal command queue".to_owned(),
            })?;

        let source = NSString::from_str(OWO_PILL_MSL_SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|err| MacOsError::PlatformApi {
                api: "MTLDevice.newLibraryWithSource",
                reason: err.localizedDescription().to_string(),
            })?;

        let vertex_fn = library
            .newFunctionWithName(&NSString::from_str(OWO_PILL_VERTEX_FN))
            .ok_or_else(|| MacOsError::PlatformApi {
                api: "MTLLibrary.newFunctionWithName",
                reason: format!("missing `{OWO_PILL_VERTEX_FN}`"),
            })?;
        let fragment_fn = library
            .newFunctionWithName(&NSString::from_str(OWO_PILL_FRAGMENT_FN))
            .ok_or_else(|| MacOsError::PlatformApi {
                api: "MTLLibrary.newFunctionWithName",
                reason: format!("missing `{OWO_PILL_FRAGMENT_FN}`"),
            })?;

        let pipeline_desc = MTLRenderPipelineDescriptor::new();
        pipeline_desc.setVertexFunction(Some(&vertex_fn));
        pipeline_desc.setFragmentFunction(Some(&fragment_fn));
        // SAFETY: Color attachment 0 is always valid on `MTLRenderPipelineDescriptor`.
        let attachment0 = unsafe { pipeline_desc.colorAttachments().objectAtIndexedSubscript(0) };
        attachment0.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        attachment0.setBlendingEnabled(true);
        attachment0.setRgbBlendOperation(MTLBlendOperation::Add);
        attachment0.setAlphaBlendOperation(MTLBlendOperation::Add);
        attachment0.setSourceRGBBlendFactor(MTLBlendFactor::One);
        attachment0.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        attachment0.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        attachment0.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);

        let pipeline = device
            .newRenderPipelineStateWithDescriptor_error(&pipeline_desc)
            .map_err(|err| MacOsError::PlatformApi {
                api: "MTLDevice.newRenderPipelineState",
                reason: err.localizedDescription().to_string(),
            })?;

        let uniform_bytes = UNIFORM_RING_SLOTS * UNIFORM_SLOT_STRIDE_BYTES;
        let uniform_buffer = device
            .newBufferWithLength_options(uniform_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| MacOsError::PlatformApi {
                api: "MTLDevice.newBufferWithLength",
                reason: "failed to allocate shared Metal uniform buffer".to_owned(),
            })?;

        let safe_scale = if scale_factor.is_finite() && scale_factor >= 1.0 {
            scale_factor
        } else {
            2.0
        };
        let bounds = host_view.bounds();

        let layer = CAMetalLayer::layer();
        layer.setDevice(Some(&device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        layer.setFramebufferOnly(true);
        layer.setOpaque(false);
        layer.setContentsScale(safe_scale);
        layer.setDrawableSize(CGSize::new(
            (bounds.size.width * safe_scale).max(1.0),
            (bounds.size.height * safe_scale).max(1.0),
        ));

        host_view.setWantsLayer(true);
        host_view.setLayer(Some(&layer));

        let render_state = Arc::new(SharedHudRenderState::new(safe_scale as f32));
        let fences = Arc::new(UniformSlotFences::default());
        let delegate = OwOMetalDisplayLinkDelegate::new(RenderDelegateState {
            command_queue,
            pipeline,
            uniform_buffer,
            meter: Arc::clone(&meter),
            render_state: Arc::clone(&render_state),
            smoother: WaveformSmoother::standard(),
            was_visible: false,
            last_generation: 0,
            first_timestamp: None,
            last_state_generation: 0,
            state_entered_ts: None,
            entered_from_starting: false,
            slot_index: 0,
            slot_handlers: slot_release_handlers(&fences),
            fences,
        });

        let display_link =
            CAMetalDisplayLink::initWithMetalLayer(CAMetalDisplayLink::alloc(), &layer);
        let proto = ProtocolObject::from_ref(&*delegate);
        display_link.setDelegate(Some(proto));
        let profile = DisplayRefreshProfile::promotion_120hz();
        display_link.setPreferredFrameRateRange(to_ca_frame_rate_range(profile));
        display_link.setPreferredFrameLatency(profile.preferred_frame_latency);
        // Mandatory 0 Hz / 0 mW idle default until HUD becomes visible.
        display_link.setPaused(true);

        let main_run_loop = NSRunLoop::mainRunLoop();
        // SAFETY: `attach_to_view` requires `MainThreadMarker`, so adding `display_link` to
        // `NSRunLoop::mainRunLoop()` runs on the main thread with a valid static mode string.
        // Using `NSRunLoopCommonModes` keeps 120 Hz rendering smooth while menus are open.
        unsafe {
            display_link.addToRunLoop_forMode(&main_run_loop, NSRunLoopCommonModes);
        }

        Ok(Self {
            layer,
            display_link,
            _delegate: delegate,
            meter,
            render_state,
            unified_theme: UnifiedTheme::default(),
            last_state: Some(HudState::Hidden),
        })
    }

    /// Updates the resolved [`UnifiedTheme`] used for Metal waveform accents and highlights.
    ///
    /// Recolors the current state at once; an unchanged theme is a no-op.
    pub fn set_theme(&mut self, theme: UnifiedTheme) {
        if self.unified_theme == theme {
            return;
        }
        self.unified_theme = theme;
        let state = self.last_state.unwrap_or(HudState::Hidden);
        self.render_state
            .set_state_with_theme(state, self.unified_theme.hud_theme_for_state(state));
    }

    /// Updates the rendered HUD state and automatically pauses/unpauses the `CAMetalDisplayLink`.
    ///
    /// Strictly pauses the display link (`0 Hz / 0 mW`) for BOTH [`HudState::Hidden`] and
    /// [`HudState::Resting`]. Idempotent across unchanged states so steady-state `SyncUi` ticks
    /// never re-toggle the link.
    pub fn set_hud_state(&mut self, state: HudState) {
        if self.last_state == Some(state) {
            return;
        }
        self.last_state = Some(state);
        self.render_state
            .set_state_with_theme(state, self.unified_theme.hud_theme_for_state(state));
        if !state.is_animating() {
            self.meter.clear();
        }
        self.set_paused(!state.is_animating());
    }

    /// Updates `CAMetalLayer` backing scale & drawable dimensions after a display DPI change.
    ///
    /// A non-finite scale or one below `1.0` becomes `1.0`; each drawable side is at least one
    /// pixel.
    pub fn resize(&self, logical_width: f64, logical_height: f64, scale_factor: f64) {
        let safe_scale = if scale_factor.is_finite() && scale_factor >= 1.0 {
            scale_factor
        } else {
            1.0
        };
        self.render_state.set_scale_factor(safe_scale as f32);
        self.layer.setContentsScale(safe_scale);
        self.layer.setDrawableSize(CGSize::new(
            (logical_width * safe_scale).max(1.0),
            (logical_height * safe_scale).max(1.0),
        ));
    }

    /// Cleanly pauses and invalidates the `CAMetalDisplayLink` during shutdown.
    ///
    /// Permanent: an invalidated link never fires again, even if unpaused.
    pub fn invalidate(&self) {
        self.display_link.setPaused(true);
        self.display_link.invalidate();
    }
}

impl DisplayLinkBackend for MetalWaveformRenderer {
    /// Pauses or resumes the display link directly, bypassing the HUD state.
    fn set_paused(&mut self, paused: bool) {
        self.display_link.setPaused(paused);
    }

    /// Whether the display link is paused.
    fn is_paused(&self) -> bool {
        self.display_link.isPaused()
    }

    /// Applies `profile`'s frame-rate range and frame latency to the display link.
    fn set_refresh_profile(&mut self, profile: DisplayRefreshProfile) {
        self.display_link
            .setPreferredFrameRateRange(to_ca_frame_rate_range(profile));
        self.display_link
            .setPreferredFrameLatency(profile.preferred_frame_latency);
    }
}

impl Drop for MetalWaveformRenderer {
    /// Calls [`MetalWaveformRenderer::invalidate`].
    fn drop(&mut self) {
        self.invalidate();
    }
}

/// Compile-time layout assertions ensuring Rust [`OwoPillUniforms`] matches MSL bit-for-bit.
const _: () = {
    assert!(size_of::<OwoPillUniforms>() == 96);
    assert!(align_of::<OwoPillUniforms>() == 16);
    assert!(offset_of!(OwoPillUniforms, tint_color) == 0);
    assert!(offset_of!(OwoPillUniforms, secondary_color) == 16);
    assert!(offset_of!(OwoPillUniforms, bands_lo) == 32);
    assert!(offset_of!(OwoPillUniforms, bands_hi) == 48);
    assert!(offset_of!(OwoPillUniforms, viewport_px) == 64);
    assert!(offset_of!(OwoPillUniforms, time_sec) == 72);
    assert!(offset_of!(OwoPillUniforms, rms) == 76);
    assert!(offset_of!(OwoPillUniforms, peak) == 80);
    assert!(offset_of!(OwoPillUniforms, pulse) == 84);
    assert!(offset_of!(OwoPillUniforms, mode) == 88);
    assert!(offset_of!(OwoPillUniforms, scale_factor) == 92);
    assert!(size_of::<OwoPillUniforms>() <= UNIFORM_SLOT_STRIDE_BYTES);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::OwOTokens;

    #[test]
    fn uniforms_sanitize_nan_and_map_exact_state_tints() {
        let snap = WaveformSnapshot {
            host_time: 123,
            rms: f32::NAN,
            peak: f32::INFINITY,
            bands: [f32::NAN, -1.0, 0.25, 2.0, 0.5, 0.75, f32::NEG_INFINITY, 1.0],
            is_speech: true,
        };
        let u = OwoPillUniforms::from_frame(
            HudState::Listening,
            snap,
            [f32::NAN, -10.0],
            f32::INFINITY,
            f32::NAN,
        );

        assert_eq!(u.mode, HudState::Listening.shader_mode());
        assert_eq!(u.tint_color, OwOTokens::TELEMETRY_CYAN.to_rgba_f32());
        assert_eq!(u.secondary_color, OwOTokens::WARM_INK.to_rgba_f32());
        assert_eq!(u.rms, 0.0);
        assert_eq!(u.peak, 0.0);
        assert_eq!(u.bands_lo, [0.0, 0.0, 0.25, 1.0]);
        assert_eq!(u.bands_hi, [0.5, 0.75, 0.0, 1.0]);
        assert_eq!(u.viewport_px, [1.0, 1.0]);
        assert_eq!(u.time_sec, 0.0);
        assert_eq!(u.scale_factor, 1.0);
        assert!(u.pulse.is_finite());

        let proc_u = OwoPillUniforms::from_frame(
            HudState::Processing,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            1.25,
            2.0,
        );
        assert_eq!(proc_u.tint_color, OwOTokens::WORKING_AMBER.to_rgba_f32());
        assert_eq!(proc_u.mode, 2);

        let err_u = OwoPillUniforms::from_frame(
            HudState::Error,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            0.5,
            2.0,
        );
        assert_eq!(err_u.tint_color, OwOTokens::ALERT_CORAL.to_rgba_f32());
        assert_eq!(err_u.mode, 5);

        let starting_u = OwoPillUniforms::from_frame(
            HudState::Starting,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            0.5,
            2.0,
        );
        assert_eq!(starting_u.tint_color, OwOTokens::STARLIGHT.to_rgba_f32());
        assert_eq!(starting_u.mode, 9);
        assert!(starting_u.pulse.is_finite() && (0.0..=1.0).contains(&starting_u.pulse));
    }

    #[test]
    fn transition_envelopes_drive_ready_burst_and_committed_checkmark_progress() {
        let mut ready_u = OwoPillUniforms::from_frame(
            HudState::Listening,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            1.0,
            2.0,
        );
        apply_state_transition_uniforms(&mut ready_u, HudState::Listening, true, 0.0);
        assert!((ready_u.peak - 1.0).abs() < 1e-6);
        assert!((ready_u.pulse - 1.0).abs() < 1e-6);

        apply_state_transition_uniforms(
            &mut ready_u,
            HudState::Listening,
            true,
            READY_BURST_DURATION_SECS * 0.5,
        );
        assert!((ready_u.peak - 0.5).abs() < 1e-5);

        apply_state_transition_uniforms(
            &mut ready_u,
            HudState::Listening,
            true,
            READY_BURST_DURATION_SECS + 0.1,
        );
        assert_eq!(ready_u.peak, 0.0);

        let mut direct_u = OwoPillUniforms::from_frame(
            HudState::Listening,
            WaveformSnapshot {
                peak: 0.9,
                ..WaveformSnapshot::default()
            },
            [240.0, 72.0],
            1.0,
            2.0,
        );
        apply_state_transition_uniforms(&mut direct_u, HudState::Listening, false, 0.0);
        assert_eq!(direct_u.peak, 0.0);

        let mut done_u = OwoPillUniforms::from_frame(
            HudState::Committed,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            2.0,
            2.0,
        );
        apply_state_transition_uniforms(&mut done_u, HudState::Committed, false, 0.0);
        assert_eq!(done_u.pulse, 0.0);
        apply_state_transition_uniforms(
            &mut done_u,
            HudState::Committed,
            false,
            COMMIT_ANIMATION_DURATION_SECS * 0.5,
        );
        assert!((done_u.pulse - 0.5).abs() < 1e-5);
        apply_state_transition_uniforms(
            &mut done_u,
            HudState::Committed,
            false,
            COMMIT_ANIMATION_DURATION_SECS,
        );
        assert!((done_u.pulse - 1.0).abs() < 1e-5);

        let mut spin_u = OwoPillUniforms::from_frame(
            HudState::Starting,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            2.0,
            2.0,
        );
        apply_state_transition_uniforms(&mut spin_u, HudState::Starting, false, 0.0);
        assert_eq!(spin_u.pulse, 0.0);
        apply_state_transition_uniforms(&mut spin_u, HudState::Starting, false, 0.15);
        assert!((spin_u.pulse - 0.5).abs() < 1e-5);
        apply_state_transition_uniforms(&mut spin_u, HudState::Starting, false, 0.30);
        assert!((spin_u.pulse - 1.0).abs() < 1e-5);
    }

    #[test]
    fn shared_render_state_tracks_generation_and_ready_burst_across_subframe_transitions() {
        let rs = SharedHudRenderState::new(2.0);
        let gen0 = rs.state_generation();
        assert!(!rs.take_ready_burst_pending());

        rs.set_state(HudState::Starting);
        let gen1 = rs.state_generation();
        assert!(gen1 > gen0);
        assert!(!rs.take_ready_burst_pending());

        rs.set_state(HudState::Listening);
        let gen2 = rs.state_generation();
        assert!(gen2 > gen1);
        assert!(rs.take_ready_burst_pending());
        assert!(!rs.take_ready_burst_pending());

        rs.set_state_with_theme(HudState::Listening, HudState::Listening.theme());
        assert_eq!(rs.state_generation(), gen2);
        assert!(!rs.take_ready_burst_pending());

        rs.set_state(HudState::Resting);
        let gen3 = rs.state_generation();
        assert!(gen3 > gen2);
        assert!(!rs.take_ready_burst_pending());

        rs.set_state(HudState::Listening);
        assert!(rs.state_generation() > gen3);
        assert!(!rs.take_ready_burst_pending());
    }

    /// A marked slot stays busy until released, other slots stay free, and a slot outside the
    /// ring counts as busy, so it is never written.
    #[test]
    fn uniform_slot_fences_hold_a_slot_until_its_gpu_frame_completes() {
        let fences = UniformSlotFences::default();
        assert!((0..UNIFORM_RING_SLOTS).all(|slot| !fences.is_busy(slot)));

        fences.mark_busy(0);
        fences.mark_busy(1);
        assert!(fences.is_busy(0));
        assert!(fences.is_busy(1));
        assert!(!fences.is_busy(2));

        fences.release(0);
        assert!(!fences.is_busy(0));
        assert!(fences.is_busy(1));

        assert!(fences.is_busy(UNIFORM_RING_SLOTS));
    }

    /// Skips on a machine with no GPU device. Metal may run the completed handler just after
    /// `waitUntilCompleted` returns, hence the bounded wait.
    #[test]
    fn completed_handler_releases_its_slot_after_the_gpu_finishes()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = MTLCreateSystemDefaultDevice() else {
            return Ok(());
        };
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        let fences = Arc::new(UniformSlotFences::default());
        let handlers = slot_release_handlers(&fences);

        for (slot, handler) in handlers.iter().enumerate() {
            let cmd_buf = queue.commandBuffer().ok_or("no command buffer")?;
            commit_fenced(&cmd_buf, &fences, handler, slot);
            cmd_buf.waitUntilCompleted();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while (0..UNIFORM_RING_SLOTS).any(|slot| fences.is_busy(slot))
            && std::time::Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        assert!((0..UNIFORM_RING_SLOTS).all(|slot| !fences.is_busy(slot)));
        Ok(())
    }

    #[test]
    fn ca_frame_rate_range_tracks_promotion_and_60hz_displays() {
        let pro = to_ca_frame_rate_range(DisplayRefreshProfile::promotion_120hz());
        assert_eq!(pro.minimum, 60.0);
        assert_eq!(pro.maximum, 120.0);
        assert_eq!(pro.preferred, 120.0);

        let ext = to_ca_frame_rate_range(DisplayRefreshProfile::for_display_max_fps(60.0));
        assert_eq!(ext.minimum, 60.0);
        assert_eq!(ext.maximum, 60.0);
        assert_eq!(ext.preferred, 60.0);
    }

    /// The runtime compile skips only on a headless CI VM with no GPU device; the `xcrun` build
    /// is checked only where the offline Metal toolchain is installed.
    #[test]
    fn metal_shader_compiles_with_runtime_device_and_optional_xcrun_toolchain()
    -> Result<(), Box<dyn std::error::Error>> {
        let runtime_outcome = verify_shader_runtime_compilation()?;
        match runtime_outcome {
            ShaderCompileOutcome::CompiledRuntime { device_name } => {
                assert!(!device_name.is_empty());
            }
            ShaderCompileOutcome::SkippedUnavailable { .. } => {}
            ShaderCompileOutcome::CompiledOfflineToolchain => {}
        }

        let shader_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/owo_pill.metal");
        assert!(shader_path.is_file());
        let scratch = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../target/owo-pill-shader-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&scratch)?;
        let xcrun_outcome = verify_shader_xcrun_compilation(&shader_path, &scratch)?;
        if matches!(
            xcrun_outcome,
            ShaderCompileOutcome::CompiledOfflineToolchain
        ) {
            assert!(scratch.join("owo_pill.metallib").is_file());
        }
        std::fs::remove_dir_all(&scratch)?;
        Ok(())
    }

    #[test]
    fn starting_mode_uses_clock_early_return_and_theme_uniforms()
    -> Result<(), Box<dyn std::error::Error>> {
        let mode9_pos = OWO_PILL_MSL_SOURCE
            .find("if (u.mode == 9u)")
            .ok_or("owo_pill.metal must handle mode 9 (HudState::Starting)")?;
        let bar_loop_pos = OWO_PILL_MSL_SOURCE
            .find("constexpr uint BAR_COUNT")
            .ok_or("owo_pill.metal must define BAR_COUNT for waveform bars")?;
        assert!(
            mode9_pos < bar_loop_pos,
            "mode == 9u must early-return before the waveform bar loop"
        );
        assert!(
            !OWO_PILL_MSL_SOURCE[bar_loop_pos..].contains("u.mode == 9u"),
            "mode == 9u must not remain inside the waveform bar loop"
        );

        let clock_block = &OWO_PILL_MSL_SOURCE[mode9_pos..bar_loop_pos];
        assert!(clock_block.contains("return float4("));
        assert!(clock_block.contains("u.tint_color"));
        assert!(clock_block.contains("u.secondary_color"));
        assert!(clock_block.contains("u.pulse"));
        assert!(clock_block.contains("u.time_sec"));
        assert!(
            !clock_block.contains("float3("),
            "mode == 9u clock must derive all colors from theme uniforms with no hardcoded float3 literals"
        );
        Ok(())
    }

    #[test]
    fn starting_uniforms_propagate_active_theme_colors_and_sweep_pulse() {
        let mut custom_theme = HudState::Starting.theme();
        custom_theme.accent = crate::hud::OwOColor::rgba(0xFF, 0x5A, 0x36, 0.95);
        custom_theme.secondary_ink = crate::hud::OwOColor::rgb(0xE8, 0xF4, 0xF8);

        let mut u = OwoPillUniforms::from_frame_with_theme(
            HudState::Starting,
            custom_theme,
            WaveformSnapshot::default(),
            [240.0, 72.0],
            1.75,
            2.0,
        );
        assert_eq!(u.mode, 9);
        assert_eq!(u.tint_color, custom_theme.accent.to_rgba_f32());
        assert_eq!(u.secondary_color, custom_theme.secondary_ink.to_rgba_f32());
        assert!((u.time_sec - 1.75).abs() < 1e-6);

        apply_state_transition_uniforms(&mut u, HudState::Starting, false, 0.0);
        assert_eq!(u.pulse, 0.0);
        apply_state_transition_uniforms(
            &mut u,
            HudState::Starting,
            false,
            SPIN_UP_ANIMATION_DURATION_SECS * 0.5,
        );
        assert!((u.pulse - 0.5).abs() < 1e-5);
        apply_state_transition_uniforms(
            &mut u,
            HudState::Starting,
            false,
            SPIN_UP_ANIMATION_DURATION_SECS,
        );
        assert!((u.pulse - 1.0).abs() < 1e-5);
        apply_state_transition_uniforms(
            &mut u,
            HudState::Starting,
            false,
            SPIN_UP_ANIMATION_DURATION_SECS + 0.5,
        );
        assert_eq!(u.pulse, 1.0);
        assert!((u.time_sec - 1.75).abs() < 1e-6);
    }
}
