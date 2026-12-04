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

/// Procedural SDF fragment shader drawing the sleek OwO Pill reactive 8-band capsule waveform
/// with crisp anti-aliased bars over a dark translucent pill backdrop.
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

    // Aspect-corrected coordinates centered at (0, 0), y in [-0.5, 0.5].
    float2 p = float2((in.uv.x - 0.5f) * aspect, in.uv.y - 0.5f);
    float aa = max(1.15f / safe_h, 0.004f);

    float min_d = 1e6f;
    float energy_weight = 0.0f;

    // 8 slim, symmetric reactive vertical capsule bars across the center canvas.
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
            // Processing / Transcribing: calm traveling amber wave.
            float wave = 0.5f + 0.5f * sin(u.time_sec * 5.0f - fi * 0.85f);
            h = mix(0.055f, 0.22f, wave * (0.45f + 0.55f * u.pulse)) * arch;
        } else if (u.mode == 4u) {
            // Committed flash: crisp outward green bloom.
            float bloom = 0.5f + 0.5f * cos(norm_i * 2.2f);
            h = mix(0.07f, 0.22f, bloom * u.pulse);
        } else if (u.mode == 5u) {
            // Error alert: crisp twin-pulse coral cadence.
            float alert_wave = 0.5f + 0.5f * sin(u.time_sec * 8.0f + abs(norm_i) * 2.5f);
            h = mix(0.06f, 0.24f, alert_wave);
        } else if (u.mode == 6u) {
            // Sleeping: low-amplitude gentle idle breath.
            float breath = 0.5f + 0.5f * sin(u.time_sec * 1.4f + fi * 0.35f);
            h = mix(0.025f, 0.075f, breath) * arch;
        } else {
            // Listening / MeetingRecording: live 8-band voice envelope + subtle idle breath.
            float idle_micro = 0.020f * (0.5f + 0.5f * sin(u.time_sec * 3.0f + fi * 0.85f));
            float reactive = max(b, u.rms * 0.55f) * (0.68f + 0.32f * arch);
            h = clamp(0.042f + idle_micro + reactive * 0.29f, 0.032f, 0.34f);
        }

        float d = sd_capsule_y(p - float2(cx, 0.0f), max(h - bar_radius, 0.0f), bar_radius);
        if (d < min_d) {
            min_d = d;
            energy_weight = b;
        }
    }

    // Crisp anti-aliased capsule bars with subtle tight halo (no colliding background watermark).
    float bar_fill = 1.0f - smoothstep(-aa, aa, min_d);
    float bar_glow = exp(-max(min_d, 0.0f) * 22.0f) * (0.12f + 0.16f * clamp(u.rms + u.pulse * 0.3f, 0.0f, 1.0f));

    float3 accent = u.tint_color.rgb;
    float3 bar_color = mix(u.secondary_color.rgb, accent, 0.38f + 0.32f * energy_weight);

    float3 color = accent * bar_glow + bar_color * bar_fill;
    float alpha = clamp(bar_fill + bar_glow * 0.55f, 0.0f, 1.0f) * u.tint_color.a;

    // Premultiplied alpha output for transparent `CAMetalLayer`.
    return float4(color * alpha, alpha);
}
