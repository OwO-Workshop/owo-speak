#include "common.h"

// Kernel 3: MLX-affine 4-bit quantized matvec (M = 1).
// Grid: (ceil(N / 8), 1, 1) threadgroups, (32, 2, 1) threads per threadgroup.
// Each simdgroup computes 4 output rows with coalesced 128-byte reads, vectorized half4
// activation loads, register nibble unpack, FP32 accumulation, and horizontal simd_sum.
kernel void qmv_q4(
    device const half* x [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantMatParams& params [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]]
) {
    uint lane = tid_in_tg.x;
    uint sg = tid_in_tg.y;
    uint base_row = tg_pos.x * 8u + sg * 4u;
    if (base_row >= params.n) {
        return;
    }

    uint words_per_row = params.k >> 3u;
    uint g_shift = (params.group_size == 64u) ? 6u : 5u;
    uint groups_per_row = params.k >> g_shift;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    bool valid1 = (base_row + 1u) < params.n;
    bool valid2 = (base_row + 2u) < params.n;
    bool valid3 = (base_row + 3u) < params.n;

    device const uint* w0 = weight + base_row * words_per_row;
    device const uint* w1 = weight + (valid1 ? (base_row + 1u) : base_row) * words_per_row;
    device const uint* w2 = weight + (valid2 ? (base_row + 2u) : base_row) * words_per_row;
    device const uint* w3 = weight + (valid3 ? (base_row + 3u) : base_row) * words_per_row;

    device const half* s0 = scales + base_row * groups_per_row;
    device const half* s1 = scales + (valid1 ? (base_row + 1u) : base_row) * groups_per_row;
    device const half* s2 = scales + (valid2 ? (base_row + 2u) : base_row) * groups_per_row;
    device const half* s3 = scales + (valid3 ? (base_row + 3u) : base_row) * groups_per_row;

    device const half* b0 = biases + base_row * groups_per_row;
    device const half* b1 = biases + (valid1 ? (base_row + 1u) : base_row) * groups_per_row;
    device const half* b2 = biases + (valid2 ? (base_row + 2u) : base_row) * groups_per_row;
    device const half* b3 = biases + (valid3 ? (base_row + 3u) : base_row) * groups_per_row;

    device const half4* x4 = reinterpret_cast<device const half4*>(x);

    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
        float4 xv0 = float4(x4[w_idx * 2u + 0u]);
        float4 xv1 = float4(x4[w_idx * 2u + 1u]);
        float sum_x = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

        uint g = (w_idx << 3u) >> g_shift;

        {
            uint p = w0[w_idx];
            float s = float(s0[g]);
            float b = float(b0[g]);
            float4 q0 = float4(float(p & 0xFu), float((p >> 4u) & 0xFu), float((p >> 8u) & 0xFu), float((p >> 12u) & 0xFu));
            float4 q1 = float4(float((p >> 16u) & 0xFu), float((p >> 20u) & 0xFu), float((p >> 24u) & 0xFu), float((p >> 28u) & 0xFu));
            acc0 = fma(s, dot(xv0, q0) + dot(xv1, q1), fma(b, sum_x, acc0));
        }
        if (valid1) {
            uint p = w1[w_idx];
            float s = float(s1[g]);
            float b = float(b1[g]);
            float4 q0 = float4(float(p & 0xFu), float((p >> 4u) & 0xFu), float((p >> 8u) & 0xFu), float((p >> 12u) & 0xFu));
            float4 q1 = float4(float((p >> 16u) & 0xFu), float((p >> 20u) & 0xFu), float((p >> 24u) & 0xFu), float((p >> 28u) & 0xFu));
            acc1 = fma(s, dot(xv0, q0) + dot(xv1, q1), fma(b, sum_x, acc1));
        }
        if (valid2) {
            uint p = w2[w_idx];
            float s = float(s2[g]);
            float b = float(b2[g]);
            float4 q0 = float4(float(p & 0xFu), float((p >> 4u) & 0xFu), float((p >> 8u) & 0xFu), float((p >> 12u) & 0xFu));
            float4 q1 = float4(float((p >> 16u) & 0xFu), float((p >> 20u) & 0xFu), float((p >> 24u) & 0xFu), float((p >> 28u) & 0xFu));
            acc2 = fma(s, dot(xv0, q0) + dot(xv1, q1), fma(b, sum_x, acc2));
        }
        if (valid3) {
            uint p = w3[w_idx];
            float s = float(s3[g]);
            float b = float(b3[g]);
            float4 q0 = float4(float(p & 0xFu), float((p >> 4u) & 0xFu), float((p >> 8u) & 0xFu), float((p >> 12u) & 0xFu));
            float4 q1 = float4(float((p >> 16u) & 0xFu), float((p >> 20u) & 0xFu), float((p >> 24u) & 0xFu), float((p >> 28u) & 0xFu));
            acc3 = fma(s, dot(xv0, q0) + dot(xv1, q1), fma(b, sum_x, acc3));
        }
    }

    float r0 = simd_sum(acc0);
    float r1 = simd_sum(acc1);
    float r2 = simd_sum(acc2);
    float r3 = simd_sum(acc3);

    if (lane == 0u) {
        y[base_row] = half(r0);
        if (valid1) {
            y[base_row + 1u] = half(r1);
        }
        if (valid2) {
            y[base_row + 2u] = half(r2);
        }
        if (valid3) {
            y[base_row + 3u] = half(r3);
        }
    }
}

// Kernel 4: MLX-affine 8-bit quantized matvec (M = 1).
// Grid: (ceil(N / 8), 1, 1) threadgroups, (32, 2, 1) threads per threadgroup.
kernel void qmv_q8(
    device const half* x [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantMatParams& params [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]]
) {
    uint lane = tid_in_tg.x;
    uint sg = tid_in_tg.y;
    uint base_row = tg_pos.x * 8u + sg * 4u;
    if (base_row >= params.n) {
        return;
    }

    uint words_per_row = params.k >> 2u;
    uint g_shift = (params.group_size == 64u) ? 6u : 5u;
    uint groups_per_row = params.k >> g_shift;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    bool valid1 = (base_row + 1u) < params.n;
    bool valid2 = (base_row + 2u) < params.n;
    bool valid3 = (base_row + 3u) < params.n;

    device const uint* w0 = weight + base_row * words_per_row;
    device const uint* w1 = weight + (valid1 ? (base_row + 1u) : base_row) * words_per_row;
    device const uint* w2 = weight + (valid2 ? (base_row + 2u) : base_row) * words_per_row;
    device const uint* w3 = weight + (valid3 ? (base_row + 3u) : base_row) * words_per_row;

    device const half* s0 = scales + base_row * groups_per_row;
    device const half* s1 = scales + (valid1 ? (base_row + 1u) : base_row) * groups_per_row;
    device const half* s2 = scales + (valid2 ? (base_row + 2u) : base_row) * groups_per_row;
    device const half* s3 = scales + (valid3 ? (base_row + 3u) : base_row) * groups_per_row;

    device const half* b0 = biases + base_row * groups_per_row;
    device const half* b1 = biases + (valid1 ? (base_row + 1u) : base_row) * groups_per_row;
    device const half* b2 = biases + (valid2 ? (base_row + 2u) : base_row) * groups_per_row;
    device const half* b3 = biases + (valid3 ? (base_row + 3u) : base_row) * groups_per_row;

    device const half4* x4 = reinterpret_cast<device const half4*>(x);

    for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
        float4 xv = float4(x4[w_idx]);
        float sum_x = (xv.x + xv.y) + (xv.z + xv.w);

        uint g = (w_idx << 2u) >> g_shift;

        {
            uint p = w0[w_idx];
            float s = float(s0[g]);
            float b = float(b0[g]);
            float4 qv = float4(float(p & 0xFFu), float((p >> 8u) & 0xFFu), float((p >> 16u) & 0xFFu), float((p >> 24u) & 0xFFu));
            acc0 = fma(s, dot(xv, qv), fma(b, sum_x, acc0));
        }
        if (valid1) {
            uint p = w1[w_idx];
            float s = float(s1[g]);
            float b = float(b1[g]);
            float4 qv = float4(float(p & 0xFFu), float((p >> 8u) & 0xFFu), float((p >> 16u) & 0xFFu), float((p >> 24u) & 0xFFu));
            acc1 = fma(s, dot(xv, qv), fma(b, sum_x, acc1));
        }
        if (valid2) {
            uint p = w2[w_idx];
            float s = float(s2[g]);
            float b = float(b2[g]);
            float4 qv = float4(float(p & 0xFFu), float((p >> 8u) & 0xFFu), float((p >> 16u) & 0xFFu), float((p >> 24u) & 0xFFu));
            acc2 = fma(s, dot(xv, qv), fma(b, sum_x, acc2));
        }
        if (valid3) {
            uint p = w3[w_idx];
            float s = float(s3[g]);
            float b = float(b3[g]);
            float4 qv = float4(float(p & 0xFFu), float((p >> 8u) & 0xFFu), float((p >> 16u) & 0xFFu), float((p >> 24u) & 0xFFu));
            acc3 = fma(s, dot(xv, qv), fma(b, sum_x, acc3));
        }
    }

    float r0 = simd_sum(acc0);
    float r1 = simd_sum(acc1);
    float r2 = simd_sum(acc2);
    float r3 = simd_sum(acc3);

    if (lane == 0u) {
        y[base_row] = half(r0);
        if (valid1) {
            y[base_row + 1u] = half(r1);
        }
        if (valid2) {
            y[base_row + 2u] = half(r2);
        }
        if (valid3) {
            y[base_row + 3u] = half(r3);
        }
    }
}

// Direct native ushort->half conversion of packed 4-bit/8-bit unsigned integers.
inline half4 unpack_q4_ushort(ushort u, half4 sv, half4 bv) {
    half4 q = half4(
        half(u & 0x000Fu),
        half((u >> 4u) & 0x000Fu),
        half((u >> 8u) & 0x000Fu),
        half(u >> 12u)
    );
    return fma(q, sv, bv);
}

inline half4 unpack_q8_uint(uint p, half4 sv, half4 bv) {
    half4 q = half4(
        half(p & 0xFFu),
        half((p >> 8u) & 0xFFu),
        half((p >> 16u) & 0xFFu),
        half(p >> 24u)
    );
    return fma(q, sv, bv);
}

// Double-buffered 6.91 KB SRAM union for BM=16, BN=32, BK=32 (1 threadgroup_barrier per K-tile).
// Stride 36 halfs = 72 bytes: 8-byte (half4) aligned and halves 32-bank conflicts vs stride 40.
constant uint QMM_STRIDE = 36u;

struct QmmStage32N {
    half a[16u * QMM_STRIDE];        // 1,152 B
    half b[32u * QMM_STRIDE];        // 2,304 B
};

union QmmDoubleBufSram {
    QmmStage32N stage[2];            // 6,912 B
    float c[16u * 32u];              // 2,048 B
};

// Kernel 5a: Double-buffered skinny PLD & prefill 4-bit quantized GEMM (M >= 2).
// Tile: BM = 16, BN = 32, BK = 32 using 2 simdgroups (64 threads, 1x2 N-split, 1.0 MMA/load reuse),
// simdgroup_matrix<half, 8, 8> with FP32 accumulators, 6.91 KB double-buffered SRAM (1 barrier/tile),
// and BM=8 fast path when m_base + 8 >= M.
// Grid: (ceil(N / 32), ceil(M / 16), 1) threadgroups, (64, 1, 1) threads per threadgroup.
kernel void qmm_q4(
    device const half* x [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantMatParams& params [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint n_base = tg_pos.x * 32u;
    uint m_base = tg_pos.y * 16u;
    bool has_m8 = (m_base + 8u) < params.m;

    uint words_per_row = params.k >> 3u;
    uint g_shift = (params.group_size == 64u) ? 6u : 5u;
    uint groups_per_row = params.k >> g_shift;

    threadgroup QmmDoubleBufSram smem;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 4 consecutive threads load 2 half4s each = 64 contiguous bytes per activation row.
    uint a_row = tid >> 2u;          // 0..15
    uint a_col = (tid & 3u) * 8u;    // 0, 8, 16, 24
    uint m_idx = m_base + a_row;
    bool a_row_valid = m_idx < params.m;
    device const half* x_row_ptr = x + (a_row_valid ? m_idx : 0u) * params.k;

    // 2 threads per weight row across 32 rows = 64 threads, 2 uints (16 Q4 weights) per thread.
    uint b_row = tid >> 1u;          // 0..31
    uint b_col = (tid & 1u) * 16u;   // 0 or 16
    uint n_idx = n_base + b_row;
    bool b_row_valid = n_idx < params.n;
    device const uint* w_row_ptr = weight + (b_row_valid ? n_idx : 0u) * words_per_row;
    device const half* s_row_ptr = scales + (b_row_valid ? n_idx : 0u) * groups_per_row;
    device const half* b_row_ptr = biases + (b_row_valid ? n_idx : 0u) * groups_per_row;

    uint sg_n = sg_id * 16u;         // 0 or 16

    // Prologue: load tile 0 into stage 0.
    {
        threadgroup half4* as4 = reinterpret_cast<threadgroup half4*>(
            smem.stage[0].a + a_row * QMM_STRIDE + a_col);
        if (a_row_valid) {
            device const half4* x4 = reinterpret_cast<device const half4*>(x_row_ptr + a_col);
            as4[0] = x4[0];
            as4[1] = x4[1];
        } else {
            as4[0] = half4(0.0h);
            as4[1] = half4(0.0h);
        }

        threadgroup half4* bs4 = reinterpret_cast<threadgroup half4*>(
            smem.stage[0].b + b_row * QMM_STRIDE + b_col);
        if (b_row_valid) {
            uint w_idx = b_col >> 3u;
            uint p0 = w_row_ptr[w_idx];
            uint p1 = w_row_ptr[w_idx + 1u];
            uint g = b_col >> g_shift;
            half4 sv = half4(s_row_ptr[g]);
            half4 bv = half4(b_row_ptr[g]);
            bs4[0] = unpack_q4_ushort(ushort(p0), sv, bv);
            bs4[1] = unpack_q4_ushort(ushort(p0 >> 16u), sv, bv);
            bs4[2] = unpack_q4_ushort(ushort(p1), sv, bv);
            bs4[3] = unpack_q4_ushort(ushort(p1 >> 16u), sv, bv);
        } else {
            bs4[0] = half4(0.0h);
            bs4[1] = half4(0.0h);
            bs4[2] = half4(0.0h);
            bs4[3] = half4(0.0h);
        }
    }

    uint buf_idx = 0u;
    uint num_tiles = params.k >> 5u;

    for (uint tile = 0u; tile < num_tiles; ++tile) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* a_cur = smem.stage[buf_idx].a;
        threadgroup const half* b_cur = smem.stage[buf_idx].b;
        if (has_m8) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0;
                simdgroup_half8x8 a1;
                simdgroup_half8x8 b0;
                simdgroup_half8x8 b1;
                simdgroup_load(a0, a_cur + 0u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(a1, a_cur + 8u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(b0, b_cur + (sg_n + 0u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);
                simdgroup_load(b1, b_cur + (sg_n + 8u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0;
                simdgroup_half8x8 b0;
                simdgroup_half8x8 b1;
                simdgroup_load(a0, a_cur + 0u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(b0, b_cur + (sg_n + 0u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);
                simdgroup_load(b1, b_cur + (sg_n + 8u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }

        uint next_tile = tile + 1u;
        uint next_buf = buf_idx ^ 1u;
        if (next_tile < num_tiles) {
            uint k_next = next_tile << 5u;

            threadgroup half4* as4 = reinterpret_cast<threadgroup half4*>(
                smem.stage[next_buf].a + a_row * QMM_STRIDE + a_col);
            if (a_row_valid) {
                device const half4* x4 =
                    reinterpret_cast<device const half4*>(x_row_ptr + k_next + a_col);
                as4[0] = x4[0];
                as4[1] = x4[1];
            } else {
                as4[0] = half4(0.0h);
                as4[1] = half4(0.0h);
            }

            threadgroup half4* bs4 = reinterpret_cast<threadgroup half4*>(
                smem.stage[next_buf].b + b_row * QMM_STRIDE + b_col);
            if (b_row_valid) {
                uint bk_off = k_next + b_col;
                uint w_idx = bk_off >> 3u;
                uint p0 = w_row_ptr[w_idx];
                uint p1 = w_row_ptr[w_idx + 1u];
                uint g = bk_off >> g_shift;
                half4 sv = half4(s_row_ptr[g]);
                half4 bv = half4(b_row_ptr[g]);
                bs4[0] = unpack_q4_ushort(ushort(p0), sv, bv);
                bs4[1] = unpack_q4_ushort(ushort(p0 >> 16u), sv, bv);
                bs4[2] = unpack_q4_ushort(ushort(p1), sv, bv);
                bs4[3] = unpack_q4_ushort(ushort(p1 >> 16u), sv, bv);
            } else {
                bs4[0] = half4(0.0h);
                bs4[1] = half4(0.0h);
                bs4[2] = half4(0.0h);
                bs4[3] = half4(0.0h);
            }
        }

        buf_idx = next_buf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(acc00, smem.c + 0u * 32u + (sg_n + 0u), 32u);
    simdgroup_store(acc01, smem.c + 0u * 32u + (sg_n + 8u), 32u);
    if (has_m8) {
        simdgroup_store(acc10, smem.c + 8u * 32u + (sg_n + 0u), 32u);
        simdgroup_store(acc11, smem.c + 8u * 32u + (sg_n + 8u), 32u);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = tid >> 2u;
    uint out_c_base = (tid & 3u) * 8u;
    uint out_m = m_base + out_r;
    if (out_m < params.m) {
        for (uint p = 0u; p < 8u; ++p) {
            uint out_n = n_base + out_c_base + p;
            if (out_n < params.n) {
                y[out_m * params.n + out_n] = half(smem.c[out_r * 32u + out_c_base + p]);
            }
        }
    }
}

// Kernel 5b: Double-buffered skinny PLD & prefill 8-bit quantized GEMM (M >= 2).
// Grid: (ceil(N / 32), ceil(M / 16), 1) threadgroups, (64, 1, 1) threads per threadgroup.
kernel void qmm_q8(
    device const half* x [[buffer(0)]],
    device const uint* weight [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const half* biases [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant QuantMatParams& params [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint n_base = tg_pos.x * 32u;
    uint m_base = tg_pos.y * 16u;
    bool has_m8 = (m_base + 8u) < params.m;

    uint words_per_row = params.k >> 2u;
    uint g_shift = (params.group_size == 64u) ? 6u : 5u;
    uint groups_per_row = params.k >> g_shift;

    threadgroup QmmDoubleBufSram smem;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_row = tid >> 2u;
    uint a_col = (tid & 3u) * 8u;
    uint m_idx = m_base + a_row;
    bool a_row_valid = m_idx < params.m;
    device const half* x_row_ptr = x + (a_row_valid ? m_idx : 0u) * params.k;

    uint b_row = tid >> 1u;
    uint b_col = (tid & 1u) * 16u;
    uint n_idx = n_base + b_row;
    bool b_row_valid = n_idx < params.n;
    device const uint* w_row_ptr = weight + (b_row_valid ? n_idx : 0u) * words_per_row;
    device const half* s_row_ptr = scales + (b_row_valid ? n_idx : 0u) * groups_per_row;
    device const half* b_row_ptr = biases + (b_row_valid ? n_idx : 0u) * groups_per_row;

    uint sg_n = sg_id * 16u;

    {
        threadgroup half4* as4 = reinterpret_cast<threadgroup half4*>(
            smem.stage[0].a + a_row * QMM_STRIDE + a_col);
        if (a_row_valid) {
            device const half4* x4 = reinterpret_cast<device const half4*>(x_row_ptr + a_col);
            as4[0] = x4[0];
            as4[1] = x4[1];
        } else {
            as4[0] = half4(0.0h);
            as4[1] = half4(0.0h);
        }

        threadgroup half4* bs4 = reinterpret_cast<threadgroup half4*>(
            smem.stage[0].b + b_row * QMM_STRIDE + b_col);
        if (b_row_valid) {
            uint w_idx = b_col >> 2u;
            uint p0 = w_row_ptr[w_idx];
            uint p1 = w_row_ptr[w_idx + 1u];
            uint p2 = w_row_ptr[w_idx + 2u];
            uint p3 = w_row_ptr[w_idx + 3u];
            uint g = b_col >> g_shift;
            half4 sv = half4(s_row_ptr[g]);
            half4 bv = half4(b_row_ptr[g]);
            bs4[0] = unpack_q8_uint(p0, sv, bv);
            bs4[1] = unpack_q8_uint(p1, sv, bv);
            bs4[2] = unpack_q8_uint(p2, sv, bv);
            bs4[3] = unpack_q8_uint(p3, sv, bv);
        } else {
            bs4[0] = half4(0.0h);
            bs4[1] = half4(0.0h);
            bs4[2] = half4(0.0h);
            bs4[3] = half4(0.0h);
        }
    }

    uint buf_idx = 0u;
    uint num_tiles = params.k >> 5u;

    for (uint tile = 0u; tile < num_tiles; ++tile) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* a_cur = smem.stage[buf_idx].a;
        threadgroup const half* b_cur = smem.stage[buf_idx].b;
        if (has_m8) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0;
                simdgroup_half8x8 a1;
                simdgroup_half8x8 b0;
                simdgroup_half8x8 b1;
                simdgroup_load(a0, a_cur + 0u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(a1, a_cur + 8u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(b0, b_cur + (sg_n + 0u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);
                simdgroup_load(b1, b_cur + (sg_n + 8u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        } else {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0;
                simdgroup_half8x8 b0;
                simdgroup_half8x8 b1;
                simdgroup_load(a0, a_cur + 0u * QMM_STRIDE + kk, QMM_STRIDE);
                simdgroup_load(b0, b_cur + (sg_n + 0u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);
                simdgroup_load(b1, b_cur + (sg_n + 8u) * QMM_STRIDE + kk, QMM_STRIDE, ulong2(0), true);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            }
        }

        uint next_tile = tile + 1u;
        uint next_buf = buf_idx ^ 1u;
        if (next_tile < num_tiles) {
            uint k_next = next_tile << 5u;

            threadgroup half4* as4 = reinterpret_cast<threadgroup half4*>(
                smem.stage[next_buf].a + a_row * QMM_STRIDE + a_col);
            if (a_row_valid) {
                device const half4* x4 =
                    reinterpret_cast<device const half4*>(x_row_ptr + k_next + a_col);
                as4[0] = x4[0];
                as4[1] = x4[1];
            } else {
                as4[0] = half4(0.0h);
                as4[1] = half4(0.0h);
            }

            threadgroup half4* bs4 = reinterpret_cast<threadgroup half4*>(
                smem.stage[next_buf].b + b_row * QMM_STRIDE + b_col);
            if (b_row_valid) {
                uint bk_off = k_next + b_col;
                uint w_idx = bk_off >> 2u;
                uint p0 = w_row_ptr[w_idx];
                uint p1 = w_row_ptr[w_idx + 1u];
                uint p2 = w_row_ptr[w_idx + 2u];
                uint p3 = w_row_ptr[w_idx + 3u];
                uint g = bk_off >> g_shift;
                half4 sv = half4(s_row_ptr[g]);
                half4 bv = half4(b_row_ptr[g]);
                bs4[0] = unpack_q8_uint(p0, sv, bv);
                bs4[1] = unpack_q8_uint(p1, sv, bv);
                bs4[2] = unpack_q8_uint(p2, sv, bv);
                bs4[3] = unpack_q8_uint(p3, sv, bv);
            } else {
                bs4[0] = half4(0.0h);
                bs4[1] = half4(0.0h);
                bs4[2] = half4(0.0h);
                bs4[3] = half4(0.0h);
            }
        }

        buf_idx = next_buf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(acc00, smem.c + 0u * 32u + (sg_n + 0u), 32u);
    simdgroup_store(acc01, smem.c + 0u * 32u + (sg_n + 8u), 32u);
    if (has_m8) {
        simdgroup_store(acc10, smem.c + 8u * 32u + (sg_n + 0u), 32u);
        simdgroup_store(acc11, smem.c + 8u * 32u + (sg_n + 8u), 32u);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_r = tid >> 2u;
    uint out_c_base = (tid & 3u) * 8u;
    uint out_m = m_base + out_r;
    if (out_m < params.m) {
        for (uint p = 0u; p < 8u; ++p) {
            uint out_n = n_base + out_c_base + p;
            if (out_n < params.n) {
                y[out_m * params.n + out_n] = half(smem.c[out_r * 32u + out_c_base + p]);
            }
        }
    }
}
