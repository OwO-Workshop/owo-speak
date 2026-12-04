#include "common.h"

// Kernel 9: Fused SwiGLU elementwise `silu(gate) * up` computed in FP32, stored as FP16.
kernel void silu_mul(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SwiGluParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.total_elems) {
        return;
    }
    float g = float(gate[gid]);
    float u = float(up[gid]);
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * u);
}

// Kernel 10a: LoRA stage 1 `tmp[M, r] = x[M, K] @ lora_a[r, K]^T` in FP32.
// Grid: (rank, M, 1) threadgroups, (64, 1, 1) threads per threadgroup (2 simdgroups).
kernel void lora_a_proj(
    device const half* x [[buffer(0)]],
    device const half* lora_a [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant LoraParams& params [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r_idx = tg_pos.x;
    uint m = tg_pos.y;
    if (r_idx >= params.rank || m >= params.m) {
        return;
    }

    float acc = 0.0f;
    uint x_off = m * params.k;
    uint a_off = r_idx * params.k;
    for (uint k = tid; k < params.k; k += 64u) {
        acc = fma(float(x[x_off + k]), float(lora_a[a_off + k]), acc);
    }
    acc = simd_sum(acc);

    threadgroup float sg_parts[2];
    if (lane == 0u) {
        sg_parts[sg_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        tmp[m * params.rank + r_idx] = sg_parts[0] + sg_parts[1];
    }
}

// Kernel 10b: LoRA stage 2 `y[M, N] += (alpha / r) * tmp[M, r] @ lora_b[N, r]^T`.
// Grid: (ceil(N / 64), M, 1) threadgroups, (64, 1, 1) threads per threadgroup.
kernel void lora_b_add(
    device const float* tmp [[buffer(0)]],
    device const half* lora_b [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant LoraParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    if (n >= params.n || m >= params.m) {
        return;
    }

    float acc = 0.0f;
    uint t_off = m * params.rank;
    uint b_off = n * params.rank;
    for (uint r_idx = 0u; r_idx < params.rank; ++r_idx) {
        acc = fma(tmp[t_off + r_idx], float(lora_b[b_off + r_idx]), acc);
    }
    uint y_idx = m * params.n + n;
    y[y_idx] = half(fma(params.scale, acc, float(y[y_idx])));
}

// Kernel 10c: Single-dispatch fused LoRA delta `y += scale * (x @ A^T) @ B^T` (r <= 32).
// Grid: (ceil(N / 64), M, 1) threadgroups, (64, 1, 1) threads per threadgroup.
kernel void lora_ab_add(
    device const half* x [[buffer(0)]],
    device const half* lora_a [[buffer(1)]],
    device const half* lora_b [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant LoraParams& params [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint m = tg_pos.y;
    if (m >= params.m) {
        return;
    }

    threadgroup float tmp_r[32];
    threadgroup float sg_parts[2];

    uint x_off = m * params.k;
    for (uint r_idx = 0u; r_idx < params.rank; ++r_idx) {
        float acc = 0.0f;
        uint a_off = r_idx * params.k;
        for (uint k = tid; k < params.k; k += 64u) {
            acc = fma(float(x[x_off + k]), float(lora_a[a_off + k]), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            sg_parts[sg_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            tmp_r[r_idx] = sg_parts[0] + sg_parts[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n = tg_pos.x * 64u + tid;
    if (n < params.n) {
        float acc = 0.0f;
        uint b_off = n * params.rank;
        for (uint r_idx = 0u; r_idx < params.rank; ++r_idx) {
            acc = fma(tmp_r[r_idx], float(lora_b[b_off + r_idx]), acc);
        }
        uint y_idx = m * params.n + n;
        y[y_idx] = half(fma(params.scale, acc, float(y[y_idx])));
    }
}

// Kernel 11a: 2-stage on-GPU argmax (Stage 1: vocab chunks -> per-chunk (token_id, value)).
// Deterministic tie-breaking: strictly lowest token_id wins on equal value.
// Grid: (num_chunks, M, 1) threadgroups, (256, 1, 1) threads per threadgroup.
kernel void argmax_stage1(
    device const half* logits [[buffer(0)]],
    device ArgmaxPair* partials [[buffer(1)]],
    constant ArgmaxStage1Params& params [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint chunk_id = tg_pos.x;
    uint m = tg_pos.y;
    if (chunk_id >= params.num_chunks || m >= params.m) {
        return;
    }

    uint chunk_size = (params.vocab_size + params.num_chunks - 1u) / params.num_chunks;
    uint start = chunk_id * chunk_size;
    uint end = min(params.vocab_size, start + chunk_size);
    uint row_off = m * params.vocab_size;

    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint idx = start + tid; idx < end; idx += 256u) {
        float val = float(logits[row_off + idx]);
        if (val > best_val || (val == best_val && idx < best_idx)) {
            best_val = val;
            best_idx = idx;
        }
    }

    threadgroup float s_vals[256];
    threadgroup uint s_idxs[256];
    s_vals[tid] = best_val;
    s_idxs[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float other_val = s_vals[tid + stride];
            uint other_idx = s_idxs[tid + stride];
            float cur_val = s_vals[tid];
            uint cur_idx = s_idxs[tid];
            if (other_val > cur_val || (other_val == cur_val && other_idx < cur_idx)) {
                s_vals[tid] = other_val;
                s_idxs[tid] = other_idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        partials[m * params.num_chunks + chunk_id] = ArgmaxPair { s_idxs[0], s_vals[0] };
    }
}

// Kernel 11b: 2-stage on-GPU argmax (Stage 2: per-chunk partials -> M * 8B output).
// Grid: (M, 1, 1) threadgroups, (256, 1, 1) threads per threadgroup.
kernel void argmax_stage2(
    device const ArgmaxPair* partials [[buffer(0)]],
    device ArgmaxPair* out [[buffer(1)]],
    constant ArgmaxStage2Params& params [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m = tg_x;
    if (m >= params.m) {
        return;
    }

    uint base = m * params.num_chunks;
    float best_val = -INFINITY;
    uint best_idx = 0xFFFFFFFFu;

    for (uint c = tid; c < params.num_chunks; c += 256u) {
        ArgmaxPair p = partials[base + c];
        if (p.token_id != 0xFFFFFFFFu) {
            if (p.value > best_val || (p.value == best_val && p.token_id < best_idx)) {
                best_val = p.value;
                best_idx = p.token_id;
            }
        }
    }

    threadgroup float s_vals[256];
    threadgroup uint s_idxs[256];
    s_vals[tid] = best_val;
    s_idxs[tid] = best_idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float other_val = s_vals[tid + stride];
            uint other_idx = s_idxs[tid + stride];
            float cur_val = s_vals[tid];
            uint cur_idx = s_idxs[tid];
            if (other_val > cur_val || (other_val == cur_val && other_idx < cur_idx)) {
                s_vals[tid] = other_val;
                s_idxs[tid] = other_idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out[m] = ArgmaxPair { s_idxs[0], s_vals[0] };
    }
}

// Kernel 11c: Explicit GPU KV-cache range zeroing for PLD rollback & post-turn privacy wiping.
// Writes exact 0x0000 bits across `[start_pos, end_pos)` for all layers in both K and V caches.
kernel void kv_zero_range(
    device half* k_cache [[buffer(0)]],
    device half* v_cache [[buffer(1)]],
    constant KvZeroParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (params.end_pos <= params.start_pos) {
        return;
    }
    uint span = params.end_pos - params.start_pos;
    uint per_pos = params.n_kv_heads * params.head_dim;
    uint per_layer = span * per_pos;
    uint total = params.num_layers * per_layer;
    if (gid >= total) {
        return;
    }

    uint layer = gid / per_layer;
    uint rem = gid % per_layer;
    uint rel_pos = rem / per_pos;
    uint inner = rem % per_pos;

    uint pos = params.start_pos + rel_pos;
    if (pos >= params.max_ctx) {
        return;
    }

    uint cache_idx = (layer * params.max_ctx + pos) * per_pos + inner;
    half zero_h = as_type<half>(ushort(0));
    k_cache[cache_idx] = zero_h;
    v_cache[cache_idx] = zero_h;
}
