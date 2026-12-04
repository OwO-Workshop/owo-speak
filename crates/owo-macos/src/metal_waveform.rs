//! 120 Hz ProMotion Metal procedural SDF `o w o` waveform renderer (`CAMetalLayer` +
//! `CAMetalDisplayLink` + `MTLResourceStorageModeShared` uniform ring).
//!
//! Enforces strict `0 Hz / 0 mW` idle power gating via `CAMetalDisplayLink::setPaused(true)`,
//! zero per-frame heap allocations inside `metalDisplayLink:needsUpdate:`, and triple-buffered
//! 256-byte-aligned uniform slots so CPU writes never race in-flight GPU frames.

use std::cell::RefCell;
use std::mem::{align_of, offset_of, size_of};
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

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
pub const UNIFORM_RING_SLOTS: usize = 3;
/// Metal constant-buffer offset alignment on Apple Silicon (`256` bytes).
pub const UNIFORM_SLOT_STRIDE_BYTES: usize = 256;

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
    /// Peak amplitude in `0.0..=1.0` (`offset 80`).
    pub peak: f32,
    /// State pulse / breathing envelope in `0.0..=1.0` (`offset 84`).
    pub pulse: f32,
    /// Numeric [`HudState::shader_mode`] discriminant (`offset 88`).
    pub mode: u32,
    /// Display backing scale factor (`offset 92`).
    pub scale_factor: f32,
}

impl OwoPillUniforms {
    /// Builds a sanitized, finite [`OwoPillUniforms`] struct from HUD state and waveform data
    /// using the canonical [`HudState::theme`].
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

/// Converts a [`DisplayRefreshProfile`] to QuartzCore's [`CAFrameRateRange`].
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
#[derive(Debug)]
pub struct SharedHudRenderState {
    mode: AtomicU32,
    scale_bits: AtomicU32,
    tint_bits: [AtomicU32; 4],
    secondary_bits: [AtomicU32; 4],
}

impl SharedHudRenderState {
    /// Creates a render state initialized to [`HudState::Hidden`] at `scale_factor`.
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
        self.mode.store(state.shader_mode(), Ordering::Release);
    }

    /// Updates the display scale factor wait-free.
    pub fn set_scale_factor(&self, scale_factor: f32) {
        if scale_factor.is_finite() && scale_factor >= 1.0 {
            self.scale_bits
                .store(scale_factor.to_bits(), Ordering::Relaxed);
        }
    }

    /// Loads the current [`HudState`].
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
            _ => HudState::Hidden,
        }
    }

    /// Loads the current tint and secondary RGBA colors wait-free.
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
}

struct RenderDelegateState {
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    uniform_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    meter: Arc<SharedMeterBuffer>,
    render_state: Arc<SharedHudRenderState>,
    smoother: WaveformSmoother,
    was_visible: bool,
    last_generation: u64,
    first_timestamp: Option<f64>,
    slot_index: usize,
}

struct DisplayLinkDelegateIvars {
    inner: RefCell<RenderDelegateState>,
}

define_class!(
    /// `CAMetalDisplayLinkDelegate` performing zero-allocation 120 Hz Metal SDF rendering.
    #[unsafe(super(NSObject))]
    #[ivars = DisplayLinkDelegateIvars]
    struct OwOMetalDisplayLinkDelegate;

    unsafe impl NSObjectProtocol for OwOMetalDisplayLinkDelegate {}

    unsafe impl CAMetalDisplayLinkDelegate for OwOMetalDisplayLinkDelegate {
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
    fn new(inner: RenderDelegateState) -> Retained<Self> {
        let alloc = Self::alloc().set_ivars(DisplayLinkDelegateIvars {
            inner: RefCell::new(inner),
        });
        // SAFETY: `NSObject`'s `init` initializes the freshly allocated delegate instance.
        unsafe { msg_send![super(alloc), init] }
    }
}

/// Encodes and presents a single 120 Hz Metal SDF waveform frame with zero Rust heap allocations.
fn render_single_frame(state: &mut RenderDelegateState, update: &CAMetalDisplayLinkUpdate) {
    let hud_state = state.render_state.state();
    if !hud_state.is_animating() {
        if state.was_visible {
            state.smoother.reset();
            state.was_visible = false;
        }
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

    let target_ts = update.targetPresentationTimestamp();
    let base_ts = *state.first_timestamp.get_or_insert(target_ts);
    let elapsed_sec = (target_ts - base_ts).max(0.0) as f32;

    let (generation, raw_snap) = state.meter.load();
    let smoothed = if generation != state.last_generation {
        state.last_generation = generation;
        state.smoother.step(raw_snap)
    } else {
        state.smoother.decay_step()
    };

    let (tint_rgba, secondary_rgba) = state.render_state.colors();
    let uniforms = OwoPillUniforms::from_frame_with_colors(
        hud_state,
        tint_rgba,
        secondary_rgba,
        smoothed,
        [width_px, height_px],
        elapsed_sec,
        state.render_state.scale_factor(),
    );

    let slot = state.slot_index % UNIFORM_RING_SLOTS;
    state.slot_index = state.slot_index.wrapping_add(1);
    let byte_offset = slot * UNIFORM_SLOT_STRIDE_BYTES;

    let buf_len = state.uniform_buffer.length();
    if byte_offset + size_of::<OwoPillUniforms>() > buf_len {
        return;
    }

    let base_ptr = state.uniform_buffer.contents().as_ptr().cast::<u8>();
    // SAFETY: `uniform_buffer` was allocated with `StorageModeShared` and length
    // `UNIFORM_RING_SLOTS * UNIFORM_SLOT_STRIDE_BYTES`. `byte_offset` is a multiple of 256
    // (exceeding `align_of::<OwoPillUniforms>() == 16`), bounds were verified above, and the
    // 3-slot ring prevents overwriting a slot still being read by an in-flight drawable pass.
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
    cmd_buf.commit();
}

/// Native 120 Hz `CAMetalLayer` + `CAMetalDisplayLink` renderer attached to the pill's center view.
pub struct MetalWaveformRenderer {
    layer: Retained<CAMetalLayer>,
    display_link: Retained<CAMetalDisplayLink>,
    _delegate: Retained<OwOMetalDisplayLinkDelegate>,
    meter: Arc<SharedMeterBuffer>,
    render_state: Arc<SharedHudRenderState>,
    unified_theme: UnifiedTheme,
    last_state: Option<HudState>,
}

impl MetalWaveformRenderer {
    /// Initializes Metal pipeline, shared triple-buffered uniforms, `CAMetalLayer`, and a paused
    /// (`0 Hz / 0 mW`) `CAMetalDisplayLink` attached to `host_view`.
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
            slot_index: 0,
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
    pub fn invalidate(&self) {
        self.display_link.setPaused(true);
        self.display_link.invalidate();
    }
}

impl DisplayLinkBackend for MetalWaveformRenderer {
    fn set_paused(&mut self, paused: bool) {
        self.display_link.setPaused(paused);
    }

    fn is_paused(&self) -> bool {
        self.display_link.isPaused()
    }

    fn set_refresh_profile(&mut self, profile: DisplayRefreshProfile) {
        self.display_link
            .setPreferredFrameRateRange(to_ca_frame_rate_range(profile));
        self.display_link
            .setPreferredFrameLatency(profile.preferred_frame_latency);
    }
}

impl Drop for MetalWaveformRenderer {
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

    #[test]
    fn metal_shader_compiles_with_runtime_device_and_optional_xcrun_toolchain()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Live Apple Silicon Metal runtime compiler check (always compiles on M-series Macs;
        //    skips gracefully only when no GPU device exists on headless CI VMs).
        let runtime_outcome = verify_shader_runtime_compilation()?;
        match runtime_outcome {
            ShaderCompileOutcome::CompiledRuntime { device_name } => {
                assert!(!device_name.is_empty());
            }
            ShaderCompileOutcome::SkippedUnavailable { .. } => {}
            ShaderCompileOutcome::CompiledOfflineToolchain => {}
        }

        // 2. Offline xcrun metal -> .air -> .metallib check whenever MetalToolchain is installed.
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
        let _ = std::fs::remove_dir_all(&scratch);
        Ok(())
    }
}
