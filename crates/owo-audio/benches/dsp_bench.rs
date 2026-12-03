//! Apple Silicon microbenchmark comparing safe Rust reference kernels against
//! Apple Accelerate `vDSP` fast paths (`vDSP_desamp`, `vDSP_rmsqv`, `vDSP_maxmgv`)
//! per `.owo-spec/policies/apple-silicon-performance.md` §6.
//!
//! Run with:
//! `RUSTFLAGS="-C target-cpu=apple-m1" cargo bench -p owo-audio --locked`

use std::hint::black_box;
use std::time::Instant;

use owo_audio::{
    FIR_31_COEFFS, desamp_3to1_output_len, desamp_3to1_safe, desamp_3to1_vdsp, peak_magnitude_safe,
    peak_magnitude_vdsp, rms_safe, rms_vdsp,
};

const WARMUP_ITERS: usize = 500;
const SAMPLES_PER_BENCH: usize = 120;
const INNER_REPS: usize = 64;

fn synth_signal(len: usize) -> Vec<f32> {
    let mut state = 0x5EED_1234_ABCD_9876_u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

struct BenchStats {
    median_ns: f64,
    p99_ns: f64,
}

fn measure<F: FnMut()>(mut f: F) -> BenchStats {
    for _ in 0..WARMUP_ITERS {
        f();
    }

    let mut timings = Vec::with_capacity(SAMPLES_PER_BENCH);
    for _ in 0..SAMPLES_PER_BENCH {
        let t0 = Instant::now();
        for _ in 0..INNER_REPS {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64 / (INNER_REPS as f64);
        timings.push(elapsed_ns);
    }

    timings.sort_by(f64::total_cmp);
    let median_ns = timings[timings.len() / 2];
    let p99_idx = ((timings.len() * 99) / 100).min(timings.len() - 1);
    let p99_ns = timings[p99_idx];
    BenchStats { median_ns, p99_ns }
}

fn main() {
    println!(
        "owo-audio Apple Silicon DSP benchmark (arch={}, os={})",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!("=== 31-tap 48 -> 16 kHz FIR decimation: safe Rust vs vDSP_desamp ===");
    println!(
        "{:<14} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "input_samples", "safe_med_ns", "safe_p99_ns", "vdsp_med_ns", "vdsp_p99_ns", "speedup"
    );

    for &input_len in &[128_usize, 256, 1_024, 4_800] {
        // Include 28-sample streaming history prefix so `out_len` matches steady-state AUHAL chunks.
        let total_len = input_len + 28;
        let input = synth_signal(total_len);
        let out_len = desamp_3to1_output_len(total_len);
        let mut out_safe = vec![0.0_f32; out_len];
        let mut out_vdsp = vec![0.0_f32; out_len];

        let safe_stats = measure(|| {
            let res = desamp_3to1_safe(black_box(&input), black_box(&FIR_31_COEFFS), &mut out_safe);
            black_box(res.ok());
            black_box(out_safe[0]);
        });

        let vdsp_stats = measure(|| {
            let res = desamp_3to1_vdsp(black_box(&input), black_box(&FIR_31_COEFFS), &mut out_vdsp);
            black_box(res.ok());
            black_box(out_vdsp[0]);
        });

        let speedup = safe_stats.median_ns / vdsp_stats.median_ns.max(1e-9);
        println!(
            "{:<14} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x",
            input_len,
            safe_stats.median_ns,
            safe_stats.p99_ns,
            vdsp_stats.median_ns,
            vdsp_stats.p99_ns,
            speedup
        );
    }

    println!();
    println!("=== HUD Metering RMS + Peak: safe Rust vs vDSP_rmsqv / vDSP_maxmgv ===");
    println!(
        "{:<14} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "samples", "safe_med_ns", "safe_p99_ns", "vdsp_med_ns", "vdsp_p99_ns", "speedup"
    );

    for &len in &[256_usize, 1_024, 4_096] {
        let input = synth_signal(len);

        let safe_stats = measure(|| {
            let r = rms_safe(black_box(&input));
            let p = peak_magnitude_safe(black_box(&input));
            black_box((r, p));
        });

        let vdsp_stats = measure(|| {
            let r = rms_vdsp(black_box(&input));
            let p = peak_magnitude_vdsp(black_box(&input));
            black_box((r, p));
        });

        let speedup = safe_stats.median_ns / vdsp_stats.median_ns.max(1e-9);
        println!(
            "{:<14} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x",
            len,
            safe_stats.median_ns,
            safe_stats.p99_ns,
            vdsp_stats.median_ns,
            vdsp_stats.p99_ns,
            speedup
        );
    }
}
