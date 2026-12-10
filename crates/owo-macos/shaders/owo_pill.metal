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
    /// Peak magnitude / ready-to-speak burst envelope in `0..=1` (offset 80).
    float  peak;
    /// State breathing / processing pulse / commit draw progress in `0..=1` (offset 84).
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

/// Unsigned distance from point `p` to line segment `a -> b`.
static inline float sd_segment(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    float denom = max(dot(ba, ba), 1e-6f);
    float h = clamp(dot(pa, ba) / denom, 0.0f, 1.0f);
    return length(pa - ba * h);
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

/// Procedural SDF fragment shader drawing the OwO Pill's 8 anti-aliased capsule bars (or a
/// procedural SDF ticking clock in Starting mode, or a checkmark in Committed mode) with a soft
/// halo, on a transparent background, as premultiplied RGBA.
///
/// Modes follow `HudState::shader_mode`: 0 Hidden and 8 Resting draw nothing; 9 Starting draws
/// an animated ticking clock SDF driven by `pulse` and `time_sec`; 10 MeetingDetected draws a calm
/// breathing indicator; 2 Processing a high-contrast amber traveling wave; 4 Committed draws a
/// procedural SDF checkmark with a green bloom driven by `pulse`; 5 Error a fast alert wave;
/// 6 Sleeping a low idle breath; Listening / CommandListening / MeetingRecording draw live bands
/// plus a ready-to-speak pop driven by `peak` when transitioning from Starting.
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

    if (u.mode == 4u) {
        float progress = clamp(u.pulse, 0.0f, 1.0f);
        float draw_t = clamp(progress / 0.45f, 0.0f, 1.0f);
        float2 a = float2(-0.22f, 0.02f);
        float2 b = float2(-0.05f, -0.18f);
        float2 c = float2(0.25f, 0.22f);

        float leg1_t = clamp(draw_t / 0.38f, 0.0f, 1.0f);
        float d1 = sd_segment(p, a, mix(a, b, leg1_t));
        float d = d1;
        if (draw_t > 0.38f) {
            float leg2_t = clamp((draw_t - 0.38f) / 0.62f, 0.0f, 1.0f);
            float d2 = sd_segment(p, b, mix(b, c, leg2_t));
            d = min(d, d2);
        }

        float stroke_r = 0.046f;
        float check_d = d - stroke_r;
        float check_fill = 1.0f - smoothstep(-aa, aa, check_d);
        float bloom_env = 0.35f + 0.65f * sin(progress * 3.14159265f);
        float check_glow = exp(-max(check_d, 0.0f) * 14.0f) * (0.28f + 0.40f * bloom_env);
        float radial_bloom = exp(-dot(p, p) * 6.0f) * 0.22f * bloom_env;

        float3 accent = u.tint_color.rgb;
        float3 stroke_color = mix(accent, u.secondary_color.rgb, 0.42f);
        float3 color = accent * (check_glow + radial_bloom) + stroke_color * check_fill;
        float alpha = clamp(check_fill + check_glow * 0.65f + radial_bloom * 0.55f, 0.0f, 1.0f)
            * u.tint_color.a;
        return float4(color * alpha, alpha);
    }

    if (u.mode == 9u) {
        float progress = clamp(u.pulse, 0.0f, 1.0f);
        float ease = progress * (2.0f - progress);
        float scale = mix(0.84f, 1.0f, ease) + 0.03f * sin(progress * 3.14159265f);
        float2 cp = p / scale;
        float c_aa = aa / scale;

        float ring_d = abs(length(cp) - 0.285f) - 0.032f;

        float2 ap = abs(cp);
        float ticks_d = min(
            sd_segment(ap, float2(0.0f, 0.195f), float2(0.0f, 0.232f)),
            sd_segment(ap, float2(0.195f, 0.0f), float2(0.232f, 0.0f))
        ) - 0.015f;

        float hour_angle = -0.95f + u.time_sec * 0.45f;
        float2 hour_tip = float2(sin(hour_angle), cos(hour_angle)) * 0.120f;
        float hour_d = sd_segment(cp, float2(0.0f), hour_tip) - 0.024f;

        float tick_phase = u.time_sec * 4.0f + progress * 2.0f;
        float tick_step = floor(tick_phase);
        float tick_snap = smoothstep(0.0f, 0.35f, fract(tick_phase));
        float sweep_angle = (tick_step + tick_snap) * 0.52359878f;
        float2 sweep_tip = float2(sin(sweep_angle), cos(sweep_angle)) * 0.182f;
        float sweep_d = sd_segment(cp, float2(0.0f), sweep_tip) - 0.019f;

        float pivot_d = length(cp) - 0.034f;
        float hands_d = min(min(hour_d, sweep_d), pivot_d);
        float clock_d = min(ring_d, min(ticks_d, hands_d));

        float ring_fill = 1.0f - smoothstep(-c_aa, c_aa, ring_d);
        float ticks_fill = 1.0f - smoothstep(-c_aa, c_aa, ticks_d);
        float hands_fill = 1.0f - smoothstep(-c_aa, c_aa, hands_d);

        float bloom_env = 0.35f + 0.65f * sin(progress * 3.14159265f);
        float clock_glow = exp(-max(clock_d, 0.0f) * 16.0f) * (0.24f + 0.30f * bloom_env);
        float radial_bloom = exp(-dot(cp, cp) * 6.5f) * 0.16f * bloom_env;

        float3 accent = u.tint_color.rgb;
        float3 secondary = u.secondary_color.rgb;
        float3 ring_color = mix(accent, secondary, 0.35f);
        float3 tick_color = mix(accent, secondary, 0.20f);
        float3 hand_color = mix(accent, secondary, 0.62f);

        float fg_fill = clamp(max(max(ring_fill, ticks_fill * 0.68f), hands_fill), 0.0f, 1.0f);
        float3 fg_color = mix(ring_color, tick_color, ticks_fill * (1.0f - ring_fill));
        fg_color = mix(fg_color, hand_color, hands_fill);

        float3 color = accent * (clock_glow + radial_bloom) + fg_color * fg_fill;
        float alpha = clamp(fg_fill + clock_glow * 0.60f + radial_bloom * 0.50f, 0.0f, 1.0f)
            * u.tint_color.a;
        return float4(color * alpha, alpha);
    }

    float min_d = 1e6f;
    float energy_weight = 0.0f;

    constexpr uint BAR_COUNT = 8u;
    float span = min(aspect * 0.76f, 2.05f);
    float step_x = span / float(BAR_COUNT - 1u);
    float bar_radius = clamp(step_x * 0.16f, 0.024f, 0.044f);
    float ready_pop = (u.mode == 1u || u.mode == 7u) ? clamp(u.peak, 0.0f, 1.0f) : 0.0f;
    float ready_arc = sin(ready_pop * 3.14159265f);

    for (uint i = 0u; i < BAR_COUNT; ++i) {
        float fi = float(i);
        float norm_i = (fi / float(BAR_COUNT - 1u)) * 2.0f - 1.0f;
        float cx = norm_i * (span * 0.5f);

        float b = clamp(band_at(u, i), 0.0f, 1.0f);
        float arch = 1.0f - 0.32f * (norm_i * norm_i);

        float h;
        float bar_energy = b;
        if (u.mode == 10u) {
            float calm = 0.5f + 0.5f * sin(u.time_sec * 2.2f - abs(norm_i) * 1.8f);
            h = mix(0.042f, 0.145f, calm * (0.60f + 0.40f * u.pulse)) * arch;
            bar_energy = calm * 0.55f;
        } else if (u.mode == 2u) {
            float wave = pow(0.5f + 0.5f * sin(u.time_sec * 6.5f - fi * 0.90f), 1.6f);
            h = mix(0.045f, 0.27f, wave * (0.55f + 0.45f * u.pulse)) * arch;
            bar_energy = wave;
        } else if (u.mode == 5u) {
            float alert_wave = 0.5f + 0.5f * sin(u.time_sec * 8.0f + abs(norm_i) * 2.5f);
            h = mix(0.06f, 0.24f, alert_wave);
        } else if (u.mode == 6u) {
            float breath = 0.5f + 0.5f * sin(u.time_sec * 1.4f + fi * 0.35f);
            h = mix(0.025f, 0.075f, breath) * arch;
        } else {
            float idle_micro = 0.020f * (0.5f + 0.5f * sin(u.time_sec * 3.0f + fi * 0.85f));
            float reactive = max(b, u.rms * 0.3f) * (0.68f + 0.32f * arch);
            float burst = ready_arc * 0.15f * arch;
            h = clamp(0.042f + idle_micro + reactive * 0.29f + burst, 0.032f, 0.36f);
            bar_energy = max(b, ready_arc * 0.85f);
        }

        float d = sd_capsule_y(p - float2(cx, 0.0f), max(h - bar_radius, 0.0f), bar_radius);
        if (d < min_d) {
            min_d = d;
            energy_weight = bar_energy;
        }
    }

    float bar_fill = 1.0f - smoothstep(-aa, aa, min_d);
    float glow_boost = 0.12f + 0.16f * clamp(u.rms + u.pulse * 0.3f, 0.0f, 1.0f) + 0.24f * ready_arc;
    float bar_glow = exp(-max(min_d, 0.0f) * 22.0f) * glow_boost;

    float3 accent = u.tint_color.rgb;
    float3 bar_color = mix(u.secondary_color.rgb, accent, 0.38f + 0.32f * energy_weight);

    float3 color = accent * bar_glow + bar_color * bar_fill;
    float alpha = clamp(bar_fill + bar_glow * 0.55f, 0.0f, 1.0f) * u.tint_color.a;

    // Premultiplied alpha output for transparent `CAMetalLayer`.
    return float4(color * alpha, alpha);
}
