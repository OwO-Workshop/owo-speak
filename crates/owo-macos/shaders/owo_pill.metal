#include <metal_stdlib>
using namespace metal;

/// Per-frame uniforms in buffer 0, uploaded via `MTLResourceStorageModeShared` with zero
/// per-frame heap allocation. Layout matches the `#[repr(C, align(16))]` `OwoPillUniforms` in
/// `crates/owo-macos/src/metal_waveform.rs` (96 bytes, 16-byte aligned): change both together.
struct OwoPillUniforms {
    /// State accent RGBA (offset 0); its alpha scales the whole output.
    float4 tint_color;
    /// Warm ink / specular highlight RGBA (offset 16), mixed into the bar fill.
    float4 secondary_color;
    /// Smoothed meter bands 0..3 in `0..=1` (offset 32).
    float4 bands_lo;
    /// Smoothed meter bands 4..7 in `0..=1` (offset 48).
    float4 bands_hi;
    /// Drawable size in pixels (offset 64); the shader clamps each side to at least 1.
    float2 viewport_px;
    /// Monotonic animation clock in seconds (offset 72).
    float  time_sec;
    /// Smoothed AGC-normalized loudness in `0..=1` (offset 76).
    float  rms;
    /// Peak magnitude in `0..=1` (offset 80); uploaded but unused by this shader.
    float  peak;
    /// State breathing / processing pulse in `0..=1` (offset 84).
    float  pulse;
    /// `HudState::shader_mode` discriminant (offset 88).
    uint   mode;
    /// Display backing scale factor (offset 92); uploaded but unused by this shader.
    float  scale_factor;
};

/// Vertex-to-fragment payload of the full-screen triangle.
struct VertexOut {
    /// Clip-space position.
    float4 position [[position]];
    /// Viewport coordinates, `0..=1` on both axes across the drawable.
    float2 uv;
};

/// Signed distance to a vertical rounded capsule centered at origin with half-height `hh`
/// and cap radius `r`.
static inline float sd_capsule_y(float2 p, float hh, float r) {
    float2 q = float2(p.x, p.y - clamp(p.y, -hh, hh));
    return length(q) - r;
}

/// Band `idx` (0..7) of the uniforms' two `float4` halves; any index above 6 reads band 7.
static inline float band_at(constant OwoPillUniforms& u, uint idx) {
    switch (idx) {
        case 0: return u.bands_lo.x;
        case 1: return u.bands_lo.y;
        case 2: return u.bands_lo.z;
        case 3: return u.bands_lo.w;
        case 4: return u.bands_hi.x;
        case 5: return u.bands_hi.y;
        case 6: return u.bands_hi.z;
        default: return u.bands_hi.w;
    }
}

/// Full-screen single-triangle vertex shader: draw 3 vertices with no vertex buffer; the
/// triangle covers clip space and `uv` spans `0..=1` across the viewport.
vertex VertexOut owo_pill_vertex(uint vid [[vertex_id]]) {
    float2 pos;
    pos.x = (vid == 1) ? 3.0f : -1.0f;
    pos.y = (vid == 2) ? 3.0f : -1.0f;

    VertexOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.uv = pos * 0.5f + 0.5f;
    return out;
}

/// Procedural SDF fragment shader drawing the OwO Pill's 8 anti-aliased capsule bars with a
/// soft halo, on a transparent background, as premultiplied RGBA.
///
/// Bar heights follow `u.mode` (`HudState::shader_mode`): 0 Hidden and 8 Resting draw nothing;
/// 2 Processing a traveling wave; 4 Committed an outward bloom scaled by `pulse`; 5 Error a fast
/// alert wave; 6 Sleeping a low idle breath; every other mode (Listening, MeetingRecording,
/// CommandListening) the live bands, floored at 30% of `rms`, plus a small idle motion.
fragment float4 owo_pill_fragment(
    VertexOut in [[stage_in]],
    constant OwoPillUniforms& u [[buffer(0)]]
) {
    if (u.mode == 0u || u.mode == 8u) {
        return float4(0.0f);
    }

    float safe_w = max(u.viewport_px.x, 1.0f);
    float safe_h = max(u.viewport_px.y, 1.0f);
    float aspect = safe_w / safe_h;

    float2 p = float2((in.uv.x - 0.5f) * aspect, in.uv.y - 0.5f);
    float aa = max(1.15f / safe_h, 0.004f);

    float min_d = 1e6f;
    float energy_weight = 0.0f;

    constexpr uint BAR_COUNT = 8u;
    float span = min(aspect * 0.76f, 2.05f);
    float step_x = span / float(BAR_COUNT - 1u);
    float bar_radius = clamp(step_x * 0.16f, 0.024f, 0.044f);

    for (uint i = 0u; i < BAR_COUNT; ++i) {
        float fi = float(i);
        float norm_i = (fi / float(BAR_COUNT - 1u)) * 2.0f - 1.0f;
        float cx = norm_i * (span * 0.5f);

        float b = clamp(band_at(u, i), 0.0f, 1.0f);
        float arch = 1.0f - 0.32f * (norm_i * norm_i);

        float h;
        if (u.mode == 2u) {
            float wave = 0.5f + 0.5f * sin(u.time_sec * 5.0f - fi * 0.85f);
            h = mix(0.055f, 0.22f, wave * (0.45f + 0.55f * u.pulse)) * arch;
        } else if (u.mode == 4u) {
            float bloom = 0.5f + 0.5f * cos(norm_i * 2.2f);
            h = mix(0.07f, 0.22f, bloom * u.pulse);
        } else if (u.mode == 5u) {
            float alert_wave = 0.5f + 0.5f * sin(u.time_sec * 8.0f + abs(norm_i) * 2.5f);
            h = mix(0.06f, 0.24f, alert_wave);
        } else if (u.mode == 6u) {
            float breath = 0.5f + 0.5f * sin(u.time_sec * 1.4f + fi * 0.35f);
            h = mix(0.025f, 0.075f, breath) * arch;
        } else {
            float idle_micro = 0.020f * (0.5f + 0.5f * sin(u.time_sec * 3.0f + fi * 0.85f));
            float reactive = max(b, u.rms * 0.3f) * (0.68f + 0.32f * arch);
            h = clamp(0.042f + idle_micro + reactive * 0.29f, 0.032f, 0.34f);
        }

        float d = sd_capsule_y(p - float2(cx, 0.0f), max(h - bar_radius, 0.0f), bar_radius);
        if (d < min_d) {
            min_d = d;
            energy_weight = b;
        }
    }

    float bar_fill = 1.0f - smoothstep(-aa, aa, min_d);
    float bar_glow = exp(-max(min_d, 0.0f) * 22.0f) * (0.12f + 0.16f * clamp(u.rms + u.pulse * 0.3f, 0.0f, 1.0f));

    float3 accent = u.tint_color.rgb;
    float3 bar_color = mix(u.secondary_color.rgb, accent, 0.38f + 0.32f * energy_weight);

    float3 color = accent * bar_glow + bar_color * bar_fill;
    float alpha = clamp(bar_fill + bar_glow * 0.55f, 0.0f, 1.0f) * u.tint_color.a;

    // Premultiplied alpha output for transparent `CAMetalLayer`.
    return float4(color * alpha, alpha);
}
