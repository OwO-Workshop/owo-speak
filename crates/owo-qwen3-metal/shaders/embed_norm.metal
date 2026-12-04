#include "common.h"

// Kernel 1: Tied quantized embedding lookup (4-bit or 8-bit MLX affine -> FP16 [M, H]).
kernel void embed_gather(
    device const uint* token_ids [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant EmbedParams& params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= params.hidden_size || row >= params.m) {
        return;
    }

    uint tok = token_ids[row];
    if (tok >= params.vocab_size) {
        out[row * params.hidden_size + col] = half(0.0f);
        return;
    }

    uint groups_per_row = params.hidden_size / params.group_size;
    uint g = col / params.group_size;
    float s = float(scales[tok * groups_per_row + g]);
    float b = float(biases[tok * groups_per_row + g]);

    float q = 0.0f;
    if (params.bits == 4u) {
        uint words_per_row = params.hidden_size / 8u;
        uint packed = weight[tok * words_per_row + (col >> 3u)];
        uint shift = (col & 7u) * 4u;
        q = float((packed >> shift) & 0xFu);
    } else {
        uint words_per_row = params.hidden_size / 4u;
        uint packed = weight[tok * words_per_row + (col >> 2u)];
        uint shift = (col & 3u) * 8u;
        q = float((packed >> shift) & 0xFFu);
    }

    out[row * params.hidden_size + col] = half(fma(q, s, b));
}

// Kernel 2a: RMSNorm (eps = 1e-6, FP32 simd_sum over H).
// Grid: (M, 1, 1) threadgroups, (256, 1, 1) threads per threadgroup (8 simdgroups).
kernel void rms_norm(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RmsNormParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg_id >= params.m) {
        return;
    }

    uint row_off = tg_id * params.hidden_size;
    float sum_sq = 0.0f;
    for (uint i = tid; i < params.hidden_size; i += 256u) {
        float v = float(x[row_off + i]);
        sum_sq = fma(v, v, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    threadgroup float shared_inv_rms;

    if (lane == 0u) {
        sg_sums[sg_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_inv_rms = rsqrt(total / float(params.hidden_size) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_inv_rms;
    for (uint i = tid; i < params.hidden_size; i += 256u) {
        float v = float(x[row_off + i]);
        float w = float(weight[i]);
        out[row_off + i] = half(v * inv_rms * w);
    }
}

// Kernel 2b: Fused residual addition + RMSNorm.
// Updates `residual[m, i] = half(residual[m, i] + x[m, i])` in-place and writes RMSNorm to `out`.
kernel void add_rms_norm(
    device half* residual [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant RmsNormParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg_id >= params.m) {
        return;
    }

    uint row_off = tg_id * params.hidden_size;
    float sum_sq = 0.0f;
    for (uint i = tid; i < params.hidden_size; i += 256u) {
        half r_h = half(float(residual[row_off + i]) + float(x[row_off + i]));
        residual[row_off + i] = r_h;
        float r_f = float(r_h);
        sum_sq = fma(r_f, r_f, sum_sq);
    }

    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    threadgroup float shared_inv_rms;

    if (lane == 0u) {
        sg_sums[sg_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) {
            shared_inv_rms = rsqrt(total / float(params.hidden_size) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_inv_rms;
    for (uint i = tid; i < params.hidden_size; i += 256u) {
        float r_f = float(residual[row_off + i]);
        float w = float(weight[i]);
        out[row_off + i] = half(r_f * inv_rms * w);
    }
}
