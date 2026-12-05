//! Reproducible `criterion` microbenchmark comparing `qmv_q4` (`M = 1`) and `qmm_q4`
//! narrow-batch PLD verification (`M = 12`) effective DRAM bandwidth (GB/s) against the
//! in-tree safe Rust FP32 reference on Apple Silicon (`.owo-spec/policies/apple-silicon-performance.md` §6).

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use objc2_metal::MTLComputeCommandEncoder;
use owo_qwen3_metal::metal_runtime::{
    QMM_THREADS, QMM_TILE_M, QMM_TILE_N, bind_buffer, bind_bytes, div_ceil_usize, end_encoding,
    mtl_size,
};
use owo_qwen3_metal::{
    DeterministicRng, MetalRuntime, QuantBits, QuantMatParams, RefQuantMatrix,
    f32_slice_to_f16_bits, ref_quant_matmul,
};

/// Affine quantization group size; 64 is the MLX default.
const GROUP_SIZE: usize = 64;
/// A narrow PLD verify batch width, to see how cost scales below the default draft.
const PLD_BATCH_M8: usize = 8;
/// PLD verify batch width at the default `draft_k` of 12.
const PLD_BATCH_M12: usize = 12;

/// Benches `qmv_q4` at `M = 1` and `qmm_q4` at `M = 8` and `M = 12` over `num_projections`
/// distinct `n x k` Q4 matrices in one encoder per iteration, reporting throughput as the
/// bytes of weights, scales and biases streamed.
///
/// Weights are a fixed bit pattern, not a real model. Returns early, benching nothing, when a
/// buffer cannot be allocated; a failed iteration is logged to stderr.
fn bench_q4_workload(
    c: &mut Criterion,
    rt: &MetalRuntime,
    rng: &mut DeterministicRng,
    group_name: &str,
    n: usize,
    k: usize,
    num_projections: usize,
) {
    let words_per_mat = n * (k / 8);
    let groups_per_mat = n * (k / GROUP_SIZE);
    let single_mat_bytes = (words_per_mat * 4 + groups_per_mat * 2 + groups_per_mat * 2) as u64;
    let total_streamed_bytes = single_mat_bytes * (num_projections as u64);

    let sample_words: Vec<u32> = (0..words_per_mat)
        .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9)) ^ 0x55AA_33CC)
        .collect();
    let sample_scales = vec![0x2C00_u16; groups_per_mat];
    let sample_biases = vec![0xAC00_u16; groups_per_mat];

    let mut weight_bufs = Vec::with_capacity(num_projections);
    let mut scale_bufs = Vec::with_capacity(num_projections);
    let mut bias_bufs = Vec::with_capacity(num_projections);
    for _ in 0..num_projections {
        let Ok(wb) = rt.alloc_shared_from_slice(&sample_words, "bench_w") else {
            return;
        };
        let Ok(sb) = rt.alloc_shared_from_slice(&sample_scales, "bench_s") else {
            return;
        };
        let Ok(bb) = rt.alloc_shared_from_slice(&sample_biases, "bench_b") else {
            return;
        };
        weight_bufs.push(wb);
        scale_bufs.push(sb);
        bias_bufs.push(bb);
    }

    let x_m1_f16 = f32_slice_to_f16_bits(&rng.gen_f16_rounded_vec(k, 0.4));
    let x_m12_f16 = f32_slice_to_f16_bits(&rng.gen_f16_rounded_vec(PLD_BATCH_M12 * k, 0.4));
    let Ok(x_m1_buf) = rt.alloc_shared_from_slice(&x_m1_f16, "bench_x1") else {
        return;
    };
    let Ok(x_m12_buf) = rt.alloc_shared_from_slice(&x_m12_f16, "bench_x12") else {
        return;
    };
    let Ok(y_m1_buf) = rt.alloc_shared::<u16>(n, "bench_y1") else {
        return;
    };
    let Ok(y_m12_buf) = rt.alloc_shared::<u16>(PLD_BATCH_M12 * n, "bench_y12") else {
        return;
    };

    let mut gpu_group = c.benchmark_group(group_name);
    gpu_group.sample_size(30);
    gpu_group.throughput(Throughput::Bytes(total_streamed_bytes));

    let p_m1 = QuantMatParams {
        m: 1,
        n: n as u32,
        k: k as u32,
        group_size: GROUP_SIZE as u32,
    };
    gpu_group.bench_function("qmv_q4_m1", |b| {
        b.iter(|| {
            let Ok(cb) = rt.new_command_buffer("bench_qmv") else {
                return;
            };
            let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "bench_qmv") else {
                return;
            };
            enc.setComputePipelineState(&rt.pipelines().qmv_q4);
            for i in 0..num_projections {
                bind_buffer(&enc, x_m1_buf.mtl_buffer(), 0, 0);
                bind_buffer(&enc, weight_bufs[i].mtl_buffer(), 0, 1);
                bind_buffer(&enc, scale_bufs[i].mtl_buffer(), 0, 2);
                bind_buffer(&enc, bias_bufs[i].mtl_buffer(), 0, 3);
                bind_buffer(&enc, y_m1_buf.mtl_buffer(), 0, 4);
                bind_bytes(&enc, &p_m1, 5);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(div_ceil_usize(n, 8), 1, 1),
                    mtl_size(32, 2, 1),
                );
            }
            end_encoding(&enc);
            if let Err(err) = rt.commit_and_wait(cb, "bench_qmv") {
                eprintln!("owo-qwen3-metal bench: bench_qmv failed: {err}");
            }
        });
    });

    let p_m8 = QuantMatParams {
        m: PLD_BATCH_M8 as u32,
        n: n as u32,
        k: k as u32,
        group_size: GROUP_SIZE as u32,
    };
    gpu_group.bench_function("qmm_q4_pld_m8", |b| {
        b.iter(|| {
            let Ok(cb) = rt.new_command_buffer("bench_qmm_m8") else {
                return;
            };
            let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "bench_qmm_m8") else {
                return;
            };
            enc.setComputePipelineState(&rt.pipelines().qmm_q4);
            for i in 0..num_projections {
                bind_buffer(&enc, x_m12_buf.mtl_buffer(), 0, 0);
                bind_buffer(&enc, weight_bufs[i].mtl_buffer(), 0, 1);
                bind_buffer(&enc, scale_bufs[i].mtl_buffer(), 0, 2);
                bind_buffer(&enc, bias_bufs[i].mtl_buffer(), 0, 3);
                bind_buffer(&enc, y_m12_buf.mtl_buffer(), 0, 4);
                bind_bytes(&enc, &p_m8, 5);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(
                        div_ceil_usize(n, QMM_TILE_N),
                        div_ceil_usize(PLD_BATCH_M8, QMM_TILE_M),
                        1,
                    ),
                    mtl_size(QMM_THREADS, 1, 1),
                );
            }
            end_encoding(&enc);
            if let Err(err) = rt.commit_and_wait(cb, "bench_qmm_m8") {
                eprintln!("owo-qwen3-metal bench: bench_qmm_m8 failed: {err}");
            }
        });
    });

    let p_m12 = QuantMatParams {
        m: PLD_BATCH_M12 as u32,
        n: n as u32,
        k: k as u32,
        group_size: GROUP_SIZE as u32,
    };
    gpu_group.bench_function("qmm_q4_pld_m12", |b| {
        b.iter(|| {
            let Ok(cb) = rt.new_command_buffer("bench_qmm") else {
                return;
            };
            let Ok(enc) = MetalRuntime::new_compute_encoder(&cb, "bench_qmm") else {
                return;
            };
            enc.setComputePipelineState(&rt.pipelines().qmm_q4);
            for i in 0..num_projections {
                bind_buffer(&enc, x_m12_buf.mtl_buffer(), 0, 0);
                bind_buffer(&enc, weight_bufs[i].mtl_buffer(), 0, 1);
                bind_buffer(&enc, scale_bufs[i].mtl_buffer(), 0, 2);
                bind_buffer(&enc, bias_bufs[i].mtl_buffer(), 0, 3);
                bind_buffer(&enc, y_m12_buf.mtl_buffer(), 0, 4);
                bind_bytes(&enc, &p_m12, 5);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(
                        div_ceil_usize(n, QMM_TILE_N),
                        div_ceil_usize(PLD_BATCH_M12, QMM_TILE_M),
                        1,
                    ),
                    mtl_size(QMM_THREADS, 1, 1),
                );
            }
            end_encoding(&enc);
            if let Err(err) = rt.commit_and_wait(cb, "bench_qmm") {
                eprintln!("owo-qwen3-metal bench: bench_qmm failed: {err}");
            }
        });
    });

    gpu_group.finish();
}

/// Benches the safe Rust reference on a `384 x 2048` slice of a Qwen3-1.7B MLP projection, then
/// the GPU kernels on a 0.6B MLP shape (`3072 x 1024` x 28, ~49.5 MB streamed per iteration)
/// and a 1.7B one (`6144 x 2048` x 16, ~113.2 MB).
///
/// Benches only the reference when the Metal runtime cannot be built.
fn bench_q4_metal_vs_reference(c: &mut Criterion) {
    let mut rng = DeterministicRng::new(0x5157_454E_3300_0013);

    let ref_n = 384_usize;
    let ref_k = 2048_usize;
    let ref_w_f32 = rng.gen_f16_rounded_vec(ref_n * ref_k, 0.1);
    let Ok(ref_qm) =
        RefQuantMatrix::quantize_from_f32(&ref_w_f32, ref_n, ref_k, GROUP_SIZE, QuantBits::Q4)
    else {
        return;
    };
    let ref_x = rng.gen_f16_rounded_vec(ref_k, 0.4);
    let ref_bytes =
        (ref_qm.weight.len() * 4 + ref_qm.scales.len() * 2 + ref_qm.biases.len() * 2) as u64;

    let mut ref_group = c.benchmark_group("q4_safe_rust_reference");
    ref_group.throughput(Throughput::Bytes(ref_bytes));
    ref_group.bench_function("ref_quant_matmul_m1_384x2048", |b| {
        b.iter(|| std::hint::black_box(ref_quant_matmul(std::hint::black_box(&ref_x), &ref_qm, 1)));
    });
    ref_group.finish();

    let Ok(rt) = MetalRuntime::new() else {
        return;
    };

    bench_q4_workload(
        c,
        &rt,
        &mut rng,
        "q4_qwen3_0_6b_28x_3072x1024",
        3072,
        1024,
        28,
    );

    bench_q4_workload(
        c,
        &rt,
        &mut rng,
        "q4_qwen3_1_7b_16x_6144x2048",
        6144,
        2048,
        16,
    );
}

criterion_group!(benches, bench_q4_metal_vs_reference);
criterion_main!(benches);
