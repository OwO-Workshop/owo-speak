#include "common.h"

// Kernel 6: 3-way fused per-head QK-Norm (BEFORE RoPE) -> NeoX split-half RoPE (i, i + D/2)
// -> contiguous KV cache write [max_ctx, n_kv_heads, head_dim] (layer offset via buffer offset).
// Grid: (n_q_heads + n_kv_heads, M, 1) threadgroups, (32, 1, 1) threads per threadgroup.
kernel void qk_norm_rope_kv_write(
    device half* q [[buffer(0)]],
    device half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const half* q_norm_w [[buffer(3)]],
    device const half* k_norm_w [[buffer(4)]],
    device half* k_cache [[buffer(5)]],
    device half* v_cache [[buffer(6)]],
    constant QkNormRopeKvParams& params [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head_idx = tg_pos.x;
    uint m = tg_pos.y;
    if (m >= params.m || head_idx >= (params.n_q_heads + params.n_kv_heads)) {
        return;
    }

    uint d = params.head_dim;
    uint half_d = d >> 1u;
    uint pos = params.start_pos + m;
    float log_theta = log(params.rope_theta);

    if (head_idx < params.n_q_heads) {
        uint q_off = (m * params.n_q_heads + head_idx) * d;
        float sum_sq = 0.0f;
        for (uint i = lane; i < half_d; i += 32u) {
            float a = float(q[q_off + i]);
            float b = float(q[q_off + i + half_d]);
            sum_sq = fma(a, a, fma(b, b, sum_sq));
        }
        float total_sq = simd_sum(sum_sq);
        float inv_rms = rsqrt(total_sq / float(d) + params.eps);

        for (uint i = lane; i < half_d; i += 32u) {
            float x0 = float(q[q_off + i]) * inv_rms * float(q_norm_w[i]);
            float x1 = float(q[q_off + i + half_d]) * inv_rms * float(q_norm_w[i + half_d]);

            float inv_freq = exp(-float(2u * i) / float(d) * log_theta);
            float angle = float(pos) * inv_freq;
            float c = cos(angle);
            float s = sin(angle);

            q[q_off + i] = half(x0 * c - x1 * s);
            q[q_off + i + half_d] = half(x1 * c + x0 * s);
        }
    } else {
        uint kv_h = head_idx - params.n_q_heads;
        uint kv_in_off = (m * params.n_kv_heads + kv_h) * d;

        float sum_sq = 0.0f;
        for (uint i = lane; i < half_d; i += 32u) {
            float a = float(k[kv_in_off + i]);
            float b = float(k[kv_in_off + i + half_d]);
            sum_sq = fma(a, a, fma(b, b, sum_sq));
        }
        float total_sq = simd_sum(sum_sq);
        float inv_rms = rsqrt(total_sq / float(d) + params.eps);

        bool can_write_cache = pos < params.max_ctx;
        uint cache_off = (pos * params.n_kv_heads + kv_h) * d;

        for (uint i = lane; i < half_d; i += 32u) {
            float x0 = float(k[kv_in_off + i]) * inv_rms * float(k_norm_w[i]);
            float x1 = float(k[kv_in_off + i + half_d]) * inv_rms * float(k_norm_w[i + half_d]);

            float inv_freq = exp(-float(2u * i) / float(d) * log_theta);
            float angle = float(pos) * inv_freq;
            float c = cos(angle);
            float s = sin(angle);

            half r0 = half(x0 * c - x1 * s);
            half r1 = half(x1 * c + x0 * s);
            k[kv_in_off + i] = r0;
            k[kv_in_off + i + half_d] = r1;

            if (can_write_cache) {
                k_cache[cache_off + i] = r0;
                k_cache[cache_off + i + half_d] = r1;
                v_cache[cache_off + i] = v[kv_in_off + i];
                v_cache[cache_off + i + half_d] = v[kv_in_off + i + half_d];
            }
        }
    }
}

// Kernel 7a: Vector GQA Decode SDPA (M = 1), single-pass 4-simdgroup online softmax in FP32.
// Grid: (n_q_heads, 1, 1) threadgroups, (128, 1, 1) threads per threadgroup.
// Supports head_dim <= 128 (up to 4 elements per SIMD lane).
kernel void sdpa_decode_gqa(
    device const half* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant SdpaDecodeParams& params [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_h = tg_x;
    if (q_h >= params.n_q_heads) {
        return;
    }

    uint d = params.head_dim;
    uint gqa_ratio = params.n_q_heads / params.n_kv_heads;
    uint kv_h = q_h / gqa_ratio;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint q_off = q_h * d;
    for (uint e = 0u; e < 4u; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) {
            q_reg[e] = float(q[q_off + idx]);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint t = sg_id; t < params.seq_len; t += 4u) {
        uint kv_off = (t * params.n_kv_heads + kv_h) * d;
        float dot = 0.0f;
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                dot = fma(q_reg[e], float(k_cache[kv_off + idx]), dot);
            }
        }
        float score = simd_sum(dot) * params.scale;

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);

        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                acc[e] = fma(acc[e], alpha, p * float(v_cache[kv_off + idx]));
            }
        }
        m_i = m_new;
    }

    threadgroup float partial_m[4];
    threadgroup float partial_l[4];
    threadgroup float partial_acc[4u * 128u];

    if (lane == 0u) {
        partial_m[sg_id] = m_i;
        partial_l[sg_id] = l_i;
    }
    for (uint e = 0u; e < 4u; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) {
            partial_acc[sg_id * 128u + idx] = acc[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_max = max(max(partial_m[0], partial_m[1]), max(partial_m[2], partial_m[3]));
        float w0 = (partial_l[0] > 0.0f) ? exp(partial_m[0] - m_max) : 0.0f;
        float w1 = (partial_l[1] > 0.0f) ? exp(partial_m[1] - m_max) : 0.0f;
        float w2 = (partial_l[2] > 0.0f) ? exp(partial_m[2] - m_max) : 0.0f;
        float w3 = (partial_l[3] > 0.0f) ? exp(partial_m[3] - m_max) : 0.0f;
        float l_tot = w0 * partial_l[0] + w1 * partial_l[1] + w2 * partial_l[2] + w3 * partial_l[3];
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                float merged = w0 * partial_acc[0u * 128u + idx]
                             + w1 * partial_acc[1u * 128u + idx]
                             + w2 * partial_acc[2u * 128u + idx]
                             + w3 * partial_acc[3u * 128u + idx];
                out[q_off + idx] = half(merged * inv_l);
            }
        }
    }
}

// Kernel 7b: Split-K stage 1 for longer contexts (seq_len up to n_ctx = 2048).
// Grid: (n_q_heads, num_splits, 1) threadgroups, (32, 1, 1) threads per threadgroup.
kernel void sdpa_decode_gqa_splitk(
    device const half* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* partials [[buffer(3)]],
    constant SdpaDecodeParams& params [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_h = tg_pos.x;
    uint split_id = tg_pos.y;
    if (q_h >= params.n_q_heads || split_id >= params.num_splits) {
        return;
    }

    uint d = params.head_dim;
    uint gqa_ratio = params.n_q_heads / params.n_kv_heads;
    uint kv_h = q_h / gqa_ratio;

    uint chunk = (params.seq_len + params.num_splits - 1u) / params.num_splits;
    uint t_start = split_id * chunk;
    uint t_end = min(params.seq_len, t_start + chunk);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint q_off = q_h * d;
    for (uint e = 0u; e < 4u; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) {
            q_reg[e] = float(q[q_off + idx]);
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint t = t_start; t < t_end; ++t) {
        uint kv_off = (t * params.n_kv_heads + kv_h) * d;
        float dot = 0.0f;
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                dot = fma(q_reg[e], float(k_cache[kv_off + idx]), dot);
            }
        }
        float score = simd_sum(dot) * params.scale;

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = fma(l_i, alpha, p);

        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                acc[e] = fma(acc[e], alpha, p * float(v_cache[kv_off + idx]));
            }
        }
        m_i = m_new;
    }

    uint stride = d + 2u;
    uint part_off = (q_h * params.num_splits + split_id) * stride;
    if (lane == 0u) {
        partials[part_off + 0u] = m_i;
        partials[part_off + 1u] = l_i;
    }
    for (uint e = 0u; e < 4u; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) {
            partials[part_off + 2u + idx] = acc[e];
        }
    }
}

// Kernel 7c: Split-K stage 2 reduction merging all splits into FP16 output.
// Grid: (n_q_heads, 1, 1) threadgroups, (32, 1, 1) threads per threadgroup.
kernel void sdpa_decode_gqa_reduce(
    device const float* partials [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant SdpaDecodeParams& params [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_h = tg_x;
    if (q_h >= params.n_q_heads) {
        return;
    }

    uint d = params.head_dim;
    uint stride = d + 2u;

    float m_max = -INFINITY;
    for (uint s = 0u; s < params.num_splits; ++s) {
        uint part_off = (q_h * params.num_splits + s) * stride;
        float l_s = partials[part_off + 1u];
        if (l_s > 0.0f) {
            m_max = max(m_max, partials[part_off + 0u]);
        }
    }

    float l_tot = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < params.num_splits; ++s) {
        uint part_off = (q_h * params.num_splits + s) * stride;
        float m_s = partials[part_off + 0u];
        float l_s = partials[part_off + 1u];
        if (l_s > 0.0f) {
            float w = exp(m_s - m_max);
            l_tot = fma(w, l_s, l_tot);
            for (uint e = 0u; e < 4u; ++e) {
                uint idx = lane + e * 32u;
                if (idx < d) {
                    acc[e] = fma(w, partials[part_off + 2u + idx], acc[e]);
                }
            }
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint out_off = q_h * d;
    for (uint e = 0u; e < 4u; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) {
            out[out_off + idx] = half(acc[e] * inv_l);
        }
    }
}

// Kernel 8: Tiled Flash-style Causal GQA Prefill & PLD Verification (M >= 2).
// Arbitrary offset causal mask: query row `i` at `q_pos = start_pos + i` attends to `j <= q_pos`.
// Grid: (n_q_heads, ceil(M / 4), 1) threadgroups, (128, 1, 1) threads per threadgroup.
kernel void sdpa_prefill_gqa(
    device const half* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant SdpaPrefillParams& params [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_h = tg_pos.x;
    uint m_tile_base = tg_pos.y * 4u;
    if (q_h >= params.n_q_heads || m_tile_base >= params.m) {
        return;
    }

    uint d = params.head_dim;
    uint gqa_ratio = params.n_q_heads / params.n_kv_heads;
    uint kv_h = q_h / gqa_ratio;

    uint q_row = m_tile_base + sg_id;
    bool active_row = q_row < params.m;
    uint q_pos = params.start_pos + q_row;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_row) {
        uint q_off = (q_row * params.n_q_heads + q_h) * d;
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                q_reg[e] = float(q[q_off + idx]);
            }
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    threadgroup half Ks[16u * 128u];
    threadgroup half Vs[16u * 128u];

    uint last_row_in_tg = min(params.m - 1u, m_tile_base + 3u);
    uint max_kv_len = params.start_pos + last_row_in_tg + 1u;

    for (uint k_base = 0u; k_base < max_kv_len; k_base += 16u) {
        uint tile_len = min(16u, max_kv_len - k_base);
        uint total_tile_elems = tile_len * d;
        for (uint idx = tid; idx < total_tile_elems; idx += 128u) {
            uint t_loc = idx / d;
            uint col = idx % d;
            uint t = k_base + t_loc;
            uint kv_off = (t * params.n_kv_heads + kv_h) * d + col;
            Ks[t_loc * 128u + col] = k_cache[kv_off];
            Vs[t_loc * 128u + col] = v_cache[kv_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_row) {
            for (uint t_loc = 0u; t_loc < tile_len; ++t_loc) {
                uint t = k_base + t_loc;
                if (t > q_pos) {
                    break;
                }
                float dot = 0.0f;
                for (uint e = 0u; e < 4u; ++e) {
                    uint idx = lane + e * 32u;
                    if (idx < d) {
                        dot = fma(q_reg[e], float(Ks[t_loc * 128u + idx]), dot);
                    }
                }
                float score = simd_sum(dot) * params.scale;

                float m_new = max(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
                float p = exp(score - m_new);
                l_i = fma(l_i, alpha, p);

                for (uint e = 0u; e < 4u; ++e) {
                    uint idx = lane + e * 32u;
                    if (idx < d) {
                        acc[e] = fma(acc[e], alpha, p * float(Vs[t_loc * 128u + idx]));
                    }
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_row) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint out_off = (q_row * params.n_q_heads + q_h) * d;
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) {
                out[out_off + idx] = half(acc[e] * inv_l);
            }
        }
    }
}
