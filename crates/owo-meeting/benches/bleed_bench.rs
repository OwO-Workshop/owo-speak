//! Apple Silicon microbenchmark comparing safe Rust cross-correlation against
//! Apple Accelerate `vDSP_conv` for built-in speaker bleed suppression
//! per `.owo-spec/policies/apple-silicon-performance.md` §6.
//!
//! Run with:
//! `RUSTFLAGS="-C target-cpu=apple-m1" cargo bench -p owo-meeting --locked`

use std::hint::black_box;
use std::time::Instant;

use owo_meeting::{
    cross_correlate_lags_safe, cross_correlate_lags_vdsp, cross_correlate_output_len,
};

const WARMUP_ITERS: usize = 100;
const SAMPLES_PER_BENCH: usize = 80;
const INNER_REPS: usize = 16;

fn synth_signal(len: usize, mut state: u64) -> Vec<f32> {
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
    BenchStats {
        median_ns,
        p99_ns: timings[p99_idx],
    }
}

fn main() {
    println!(
        "owo-meeting Apple Silicon bleed cross-correlation benchmark (arch={}, os={})",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!("=== 10..80 ms lag cross-correlation (16 kHz): safe Rust vs vDSP_conv ===");
    println!(
        "{:<16} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "frame_samples", "safe_med_ns", "safe_p99_ns", "vdsp_med_ns", "vdsp_p99_ns", "speedup"
    );

    // 70 ms lag span at 16 kHz = 1,121 lags (`160..=1280` samples).
    let lag_count = 1_121_usize;
    for &frame_len in &[256_usize, 512, 1_024] {
        let signal_len = lag_count + frame_len - 1;
        let signal = synth_signal(signal_len, 0x5EED_1234_5678_9ABC);
        let template = synth_signal(frame_len, 0xCAFE_BABE_DEAD_BEEF);
        let out_len = cross_correlate_output_len(signal.len(), template.len());
        let mut out_safe = vec![0.0_f32; out_len];
        let mut out_vdsp = vec![0.0_f32; out_len];

        let safe_stats = measure(|| {
            let res =
                cross_correlate_lags_safe(black_box(&signal), black_box(&template), &mut out_safe);
            black_box(res.ok());
            black_box(out_safe[0]);
        });

        let vdsp_stats = measure(|| {
            let res =
                cross_correlate_lags_vdsp(black_box(&signal), black_box(&template), &mut out_vdsp);
            black_box(res.ok());
            black_box(out_vdsp[0]);
        });

        let speedup = safe_stats.median_ns / vdsp_stats.median_ns.max(1e-9);
        println!(
            "{:<16} {:>12.1} {:>12.1} {:>12.1} {:>12.1} {:>9.2}x",
            frame_len,
            safe_stats.median_ns,
            safe_stats.p99_ns,
            vdsp_stats.median_ns,
            vdsp_stats.p99_ns,
            speedup
        );
    }
}
