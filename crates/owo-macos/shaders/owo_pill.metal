#include <metal_stdlib>
using namespace metal;

/// Shared uniform payload uploaded via `MTLResourceStorageModeShared` with zero per-frame
/// heap allocation. Layout matches `OwoPillUniforms` in `crates/owo-macos/src/metal_waveform.rs`
/// (exact size: 96 bytes, 16-byte aligned).
struct OwoPillUniforms {
    float4 tint_color;       // offset 0:  state accent RGBA
    float4 secondary_color;  // offset 16: warm ink / specular highlight RGBA
    float4 bands_lo;         // offset 32: smoothed voice bands 0..3 (0..=1)
    float4 bands_hi;         // offset 48: smoothed voice bands 4..7 (0..=1)
    float2 viewport_px;      // offset 64: drawable size in pixels
    float  time_sec;         // offset 72: monotonic animation phase in seconds
    float  rms;              // offset 76: smoothed RMS magnitude (0..=1)
    float  peak;             // offset 80: peak magnitude (0..=1)
    float  pulse;            // offset 84: state breathing/processing pulse (0..=1)
    uint   mode;             // offset 88: HudShaderMode discriminant
    float  scale_factor;     // offset 92: display backing scale factor
};

struct VertexOut {
    float4 position [[position]];
    float2 uv;
};

/// Signed distance to a vertical rounded capsule centered at origin with half-height `hh`
/// and cap radius `r`.
static inline float sd_capsule_y(float2 p, float hh, float r) {
    float2 q = float2(p.x, p.y - clamp(p.y, -hh, hh));
    return length(q) - r;
}

/// Signed distance to a ring (`o` motif) centered at origin with radius `r` and half-thickness `t`.
static inline float sd_ring(float2 p, float r, float t) {
    return abs(length(p) - r) - t;
}

/// Signed distance to a line segment between `a` and `b`.
static inline float sd_segment(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    float denom = max(dot(ba, ba), 1e-6f);
    float h = clamp(dot(pa, ba) / denom, 0.0f, 1.0f);
    return length(pa - ba * h);
}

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

/// Full-screen single-triangle vertex shader (3 vertices, zero vertex buffers).
vertex VertexOut owo_pill_vertex(uint vid [[vertex_id]]) {
    float2 pos;
    pos.x = (vid == 1) ? 3.0f : -1.0f;
    pos.y = (vid == 2) ? 3.0f : -1.0f;

    VertexOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    out.uv = pos * 0.5f + 0.5f;
    return out;
}

/// Procedural SDF fragment shader drawing the OwO Pill reactive 8-band `o w o` waveform
/// with smooth anti-aliased edge glow over a transparent glass backdrop.
fragment float4 owo_pill_fragment(
    VertexOut in [[stage_in]],
    constant OwoPillUniforms& u [[buffer(0)]]
) {
    if (u.mode == 0u) {
        return float4(0.0f);
    }

    float safe_w = max(u.viewport_px.x, 1.0f);
    float safe_h = max(u.viewport_px.y, 1.0f);
    float aspect = safe_w / safe_h;

    // Aspect-corrected coordinates centered at (0, 0), y in [-0.5, 0.5].
    float2 p = float2((in.uv.x - 0.5f) * aspect, in.uv.y - 0.5f);
    float aa = max(1.25f / safe_h, 0.004f);

    float min_d = 1e6f;
    float energy_weight = 0.0f;

    // 8 reactive capsule waveform bars distributed symmetrically across the center canvas.
    constexpr uint BAR_COUNT = 8u;
    float span = min(aspect * 0.78f, 2.20f);
    float step_x = span / float(BAR_COUNT - 1u);
    float bar_radius = clamp(step_x * 0.19f, 0.028f, 0.052f);

    for (uint i = 0u; i < BAR_COUNT; ++i) {
        float fi = float(i);
        float norm_i = (fi / float(BAR_COUNT - 1u)) * 2.0f - 1.0f;
        float cx = norm_i * (span * 0.5f);

        float b = clamp(band_at(u, i), 0.0f, 1.0f);
        float arch = 1.0f - 0.35f * (norm_i * norm_i);

        float h;
        if (u.mode == 2u) {
            // Processing / Transcribing: traveling amber pulse wave.
            float wave = 0.5f + 0.5f * sin(u.time_sec * 5.2f - fi * 0.85f);
            h = mix(0.055f, 0.25f, wave * (0.45f + 0.55f * u.pulse)) * arch;
        } else if (u.mode == 4u) {
            // Committed flash: calm outward green bloom.
            float bloom = 0.5f + 0.5f * cos(norm_i * 2.2f);
            h = mix(0.08f, 0.24f, bloom * u.pulse);
        } else if (u.mode == 5u) {
            // Error alert: crisp twin-pulse coral cadence.
            float alert_wave = 0.5f + 0.5f * sin(u.time_sec * 8.0f + abs(norm_i) * 2.5f);
            h = mix(0.07f, 0.26f, alert_wave);
        } else if (u.mode == 6u) {
            // Sleeping: low-amplitude gentle idle breath.
            float breath = 0.5f + 0.5f * sin(u.time_sec * 1.4f + fi * 0.35f);
            h = mix(0.025f, 0.085f, breath) * arch;
        } else {
            // Listening / MeetingRecording: live 8-band voice envelope + micro breath.
            float idle_micro = 0.025f * (0.5f + 0.5f * sin(u.time_sec * 3.1f + fi * 0.9f));
            float reactive = max(b, u.rms * 0.55f) * (0.65f + 0.35f * arch);
            h = clamp(0.045f + idle_micro + reactive * 0.31f, 0.035f, 0.36f);
        }

        float d = sd_capsule_y(p - float2(cx, 0.0f), max(h - bar_radius, 0.0f), bar_radius);
        if (d < min_d) {
            min_d = d;
            energy_weight = b;
        }
    }

    // Subtle `o w o` geometric signature integrated softly behind/through the center bars.
    float owo_scale = min(aspect * 0.24f, 0.28f);
    float eye_offset_x = owo_scale * 1.35f;
    float eye_radius = owo_scale * (0.34f + 0.10f * clamp(u.rms, 0.0f, 1.0f));
    float stroke = max(bar_radius * 0.45f, 0.014f);

    float d_left_o = sd_ring(p - float2(-eye_offset_x, 0.0f), eye_radius, stroke);
    float d_right_o = sd_ring(p - float2(eye_offset_x, 0.0f), eye_radius, stroke);

    float w_half = owo_scale * 0.56f;
    float w_amp = owo_scale * (0.20f + 0.14f * clamp(u.rms + 0.25f * u.pulse, 0.0f, 1.0f));
    float2 w0 = float2(-w_half, w_amp * 0.45f);
    float2 w1 = float2(-w_half * 0.48f, -w_amp);
    float2 w2 = float2(0.0f, w_amp * 0.20f);
    float2 w3 = float2(w_half * 0.48f, -w_amp);
    float2 w4 = float2(w_half, w_amp * 0.45f);
    float d_w = min(
        min(sd_segment(p, w0, w1), sd_segment(p, w1, w2)),
        min(sd_segment(p, w2, w3), sd_segment(p, w3, w4))
    ) - stroke;

    float d_owo = min(min(d_left_o, d_right_o), d_w);

    // Anti-aliased coverage for waveform bars + subtle `o w o` signature + soft edge glow.
    float bar_fill = 1.0f - smoothstep(-aa, aa, min_d);
    float bar_glow = exp(-max(min_d, 0.0f) * 14.0f) * (0.24f + 0.26f * clamp(u.rms + u.pulse * 0.4f, 0.0f, 1.0f));
    float owo_fill = (1.0f - smoothstep(-aa, aa, d_owo)) * 0.28f;

    float3 accent = u.tint_color.rgb;
    float3 highlight = mix(accent, u.secondary_color.rgb, 0.42f + 0.35f * energy_weight);

    float3 color = accent * (bar_glow + owo_fill) + highlight * bar_fill;
    float alpha = clamp(bar_fill + bar_glow * 0.72f + owo_fill * 0.85f, 0.0f, 1.0f) * u.tint_color.a;

    // Premultiplied alpha output for transparent `CAMetalLayer`.
    return float4(color * alpha, alpha);
}
