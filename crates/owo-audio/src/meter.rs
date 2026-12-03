//! Lock-free 120 Hz `OwO Pill` HUD metering ring and Apple Accelerate `vDSP` RMS/peak kernels.
//!
//! Computes timestamped RMS (`vDSP_rmsqv`), peak magnitude (`vDSP_maxmgv`), and smoothed
//! 8-band voice energy envelopes, publishing them through a wait-free SPSC ring that drops
//! unconsumed HUD frames cleanly without ever stalling audio ingestion.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rtrb::{Consumer, Producer, RingBuffer};

use crate::config::TARGET_SAMPLE_RATE_HZ;

/// Number of frequency bands rendered by the 120 Hz Metal `OwO Pill` waveform visualizer.
pub const HUD_BAND_COUNT: usize = 8;

/// Center frequencies (Hz) of the 8 logarithmically spaced voice visualizer bands at 16 kHz.
const HUD_BAND_FREQS_HZ: [f32; HUD_BAND_COUNT] = [
    160.0, 280.0, 480.0, 820.0, 1_400.0, 2_300.0, 3_700.0, 5_600.0,
];

/// Fast attack smoothing factor so pill bars react instantaneously (< 1 display frame) to plosives.
const METER_ATTACK_ALPHA: f32 = 0.65;

/// Smooth release decay factor so pill bars settle gracefully at 120 Hz without jitter.
const METER_RELEASE_ALPHA: f32 = 0.22;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_rmsqv(input: *const f32, stride: isize, output: *mut f32, count: usize);
    fn vDSP_maxmgv(input: *const f32, stride: isize, output: *mut f32, count: usize);
}

/// Safe Rust reference RMS magnitude calculation (oracle for [`rms_vdsp`]).
pub fn rms_safe(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / (samples.len() as f32)).sqrt()
}

/// Apple Accelerate `vDSP_rmsqv` fast path for RMS magnitude calculation.
pub fn rms_vdsp(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut out = 0.0_f32;
    // SAFETY: `samples` is non-empty and `samples.as_ptr()` is valid for reading `samples.len()`
    // contiguous `f32` elements at stride `1`; `&raw mut out` points to a valid writable `f32`.
    unsafe {
        vDSP_rmsqv(samples.as_ptr(), 1, &raw mut out, samples.len());
    }
    out
}

/// Safe Rust reference peak absolute magnitude calculation (oracle for [`peak_magnitude_vdsp`]).
pub fn peak_magnitude_safe(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()))
}

/// Apple Accelerate `vDSP_maxmgv` fast path for peak absolute magnitude calculation.
pub fn peak_magnitude_vdsp(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut out = 0.0_f32;
    // SAFETY: `samples` is non-empty and `samples.as_ptr()` is valid for reading `samples.len()`
    // contiguous `f32` elements at stride `1`; `&raw mut out` points to a valid writable `f32`.
    unsafe {
        vDSP_maxmgv(samples.as_ptr(), 1, &raw mut out, samples.len());
    }
    out
}

/// Single timestamped HUD meter snapshot consumed by the 120 Hz Metal `OwO Pill`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterFrame {
    /// Monotonic Mach `mHostTime` associated with this meter frame.
    pub host_time: u64,
    /// Smoothed RMS amplitude in `0.0..=1.0`.
    pub rms: f32,
    /// Instantaneous peak absolute amplitude in `0.0..=1.0`.
    pub peak: f32,
    /// Smoothed 8-band energy levels in `0.0..=1.0` spanning 160 Hz .. 5.6 kHz.
    pub bands: [f32; HUD_BAND_COUNT],
    /// Latest VAD speech flag synchronized with this audio window.
    pub is_speech: bool,
}

/// Zero-allocation stateful HUD meter analyzer computing smoothed RMS, peak, and 8-band levels.
#[derive(Debug, Clone)]
pub struct MeterAnalyzer {
    band_coeffs: [f32; HUD_BAND_COUNT],
    smoothed_rms: f32,
    smoothed_bands: [f32; HUD_BAND_COUNT],
}

impl MeterAnalyzer {
    /// Creates a new HUD meter analyzer tuned for 16 kHz mono PCM frames.
    pub fn new() -> Self {
        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        let mut band_coeffs = [0.0_f32; HUD_BAND_COUNT];
        for (dst, &f) in band_coeffs.iter_mut().zip(HUD_BAND_FREQS_HZ.iter()) {
            *dst = 2.0 * (2.0 * std::f32::consts::PI * f / sr).cos();
        }
        Self {
            band_coeffs,
            smoothed_rms: 0.0,
            smoothed_bands: [0.0; HUD_BAND_COUNT],
        }
    }

    /// Analyzes a 16 kHz mono frame using `vDSP_rmsqv` + `vDSP_maxmgv` + 8-band Goertzel envelopes.
    pub fn analyze(&mut self, samples: &[f32], host_time: u64, is_speech: bool) -> MeterFrame {
        let raw_rms = clamp_unit(rms_vdsp(samples));
        let peak = clamp_unit(peak_magnitude_vdsp(samples));

        self.smoothed_rms = smooth_envelope(self.smoothed_rms, raw_rms);

        if !samples.is_empty() {
            let norm = samples.len() as f32;
            for (idx, &coeff) in self.band_coeffs.iter().enumerate() {
                let mut s1 = 0.0_f32;
                let mut s2 = 0.0_f32;
                for &sample in samples {
                    let s0 = sample + coeff * s1 - s2;
                    s2 = s1;
                    s1 = s0;
                }
                let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
                // Convert Goertzel magnitude to perceptual 0..=1 bar height (soft-compressed).
                let mag = clamp_unit(power.sqrt() * 2.0 / norm);
                let boosted = clamp_unit((mag * 3.0).sqrt());
                self.smoothed_bands[idx] = smooth_envelope(self.smoothed_bands[idx], boosted);
            }
        } else {
            for band in &mut self.smoothed_bands {
                *band = smooth_envelope(*band, 0.0);
            }
        }

        MeterFrame {
            host_time,
            rms: self.smoothed_rms,
            peak,
            bands: self.smoothed_bands,
            is_speech,
        }
    }

    /// Resets smoothed meter envelopes back to zero.
    pub fn reset(&mut self) {
        self.smoothed_rms = 0.0;
        self.smoothed_bands = [0.0; HUD_BAND_COUNT];
    }
}

impl Default for MeterAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn clamp_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn smooth_envelope(prev: f32, next: f32) -> f32 {
    let alpha = if next >= prev {
        METER_ATTACK_ALPHA
    } else {
        METER_RELEASE_ALPHA
    };
    clamp_unit(alpha * next + (1.0 - alpha) * prev)
}

/// Lock-free telemetry counters for the 120 Hz HUD meter ring.
#[derive(Debug, Default)]
pub struct MeterStats {
    published_frames: AtomicU64,
    dropped_frames: AtomicU64,
}

impl MeterStats {
    /// Total HUD frames successfully written to the meter ring.
    pub fn published_frames(&self) -> u64 {
        self.published_frames.load(Ordering::Relaxed)
    }

    /// Total HUD frames dropped because the UI consumer was detached or idle.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }
}

/// Wait-free SPSC producer owned by the DSP worker thread.
pub struct MeterProducer {
    tx: Producer<MeterFrame>,
    stats: Arc<MeterStats>,
}

impl MeterProducer {
    /// Publishes a [`MeterFrame`] without blocking.
    ///
    /// Returns `true` if enqueued, or `false` if full (incrementing `dropped_frames` so audio
    /// ingestion never blocks or stalls when no UI consumer is attached).
    pub fn publish(&mut self, frame: MeterFrame) -> bool {
        if self.tx.push(frame).is_ok() {
            self.stats.published_frames.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.stats.dropped_frames.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Returns a handle to the shared lock-free meter statistics.
    pub fn stats(&self) -> Arc<MeterStats> {
        Arc::clone(&self.stats)
    }
}

/// Wait-free SPSC consumer owned by the 120 Hz `CAMetalDisplayLink` UI thread.
pub struct MeterConsumer {
    rx: Consumer<MeterFrame>,
    stats: Arc<MeterStats>,
}

impl MeterConsumer {
    /// Pops the next chronological [`MeterFrame`], if available.
    pub fn pop(&mut self) -> Option<MeterFrame> {
        self.rx.pop().ok()
    }

    /// Drains all queued frames and returns only the most recent [`MeterFrame`]
    /// so the 120 Hz Metal renderer always draws current audio state with zero backlog.
    pub fn drain_latest(&mut self) -> Option<MeterFrame> {
        let mut latest = None;
        while let Ok(frame) = self.rx.pop() {
            latest = Some(frame);
        }
        latest
    }

    /// Returns a handle to the shared lock-free meter statistics.
    pub fn stats(&self) -> Arc<MeterStats> {
        Arc::clone(&self.stats)
    }
}

/// Factory constructing a paired lock-free [`MeterProducer`] and [`MeterConsumer`].
pub struct MeterRing;

impl MeterRing {
    /// Allocates a pre-sized SPSC meter ring holding `capacity_frames` HUD snapshots.
    pub fn channel(capacity_frames: usize) -> (MeterProducer, MeterConsumer) {
        let (tx, rx) = RingBuffer::<MeterFrame>::new(capacity_frames);
        let stats = Arc::new(MeterStats::default());
        (
            MeterProducer {
                tx,
                stats: Arc::clone(&stats),
            },
            MeterConsumer { rx, stats },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift64(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        ((x >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
    }

    #[test]
    fn vdsp_rms_and_peak_match_safe_reference_across_empty_tails_unaligned_and_random() {
        const TOL: f32 = 2e-5;
        let mut seed = 0xCAFE_BABE_1122_3344_u64;

        // Empty + tail lengths 0..=64 + larger buffers + unaligned offsets.
        for len in 0..=64 {
            let buf: Vec<f32> = (0..len).map(|_| xorshift64(&mut seed)).collect();
            assert!((rms_safe(&buf) - rms_vdsp(&buf)).abs() <= TOL);
            assert!((peak_magnitude_safe(&buf) - peak_magnitude_vdsp(&buf)).abs() <= TOL);
        }

        let large: Vec<f32> = (0..4_096).map(|_| xorshift64(&mut seed)).collect();
        for offset in 0..4 {
            let slice = &large[offset..];
            assert!((rms_safe(slice) - rms_vdsp(slice)).abs() <= TOL);
            assert!((peak_magnitude_safe(slice) - peak_magnitude_vdsp(slice)).abs() <= TOL);
        }

        // Boundary values: all zeros, negative peak dominance, uniform +1.0.
        let neg_peak = [0.1_f32, -0.95, 0.3, -0.2];
        assert!((peak_magnitude_vdsp(&neg_peak) - 0.95).abs() <= 1e-6);
        assert!((rms_vdsp(&[1.0_f32; 256]) - 1.0).abs() <= 1e-6);
        assert_eq!(rms_vdsp(&[]), 0.0);
        assert_eq!(peak_magnitude_vdsp(&[]), 0.0);
    }

    #[test]
    fn meter_ring_never_stalls_when_no_ui_consumer_is_attached() {
        let (mut tx, mut rx) = MeterRing::channel(8);
        let stats = tx.stats();

        let dummy = MeterFrame {
            host_time: 100,
            rms: 0.25,
            peak: 0.5,
            bands: [0.1; HUD_BAND_COUNT],
            is_speech: true,
        };

        // Push 1000 frames without consuming: first 8 enqueue, remaining 992 drop wait-free.
        let mut accepted = 0_usize;
        for i in 0..1_000_u64 {
            let mut f = dummy;
            f.host_time = i;
            if tx.publish(f) {
                accepted += 1;
            }
        }
        assert_eq!(accepted, 8);
        assert_eq!(stats.published_frames(), 8);
        assert_eq!(stats.dropped_frames(), 992);

        // Once UI wakes up and calls `drain_latest`, it recovers immediately with newest buffered frame.
        let latest = rx.drain_latest();
        assert_eq!(latest.map(|f| f.host_time), Some(7));

        let mut fresh = dummy;
        fresh.host_time = 2_000;
        assert!(tx.publish(fresh));
        assert_eq!(rx.pop().map(|f| f.host_time), Some(2_000));
    }

    #[test]
    fn meter_analyzer_separates_low_and_high_frequency_bands_and_decays_on_silence() {
        let mut analyzer = MeterAnalyzer::new();
        let low_tone: Vec<f32> = (0..256)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 280.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let f_low = analyzer.analyze(&low_tone, 1, true);
        assert!(f_low.rms > 0.15);
        assert!(f_low.peak > 0.45);
        // Band 1 (280 Hz) must dominate band 7 (5600 Hz).
        assert!(f_low.bands[1] > f_low.bands[7] * 3.0);

        analyzer.reset();
        let high_tone: Vec<f32> = (0..256)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 3_700.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let f_high = analyzer.analyze(&high_tone, 2, true);
        // Band 6 (3700 Hz) must dominate band 0 (160 Hz).
        assert!(f_high.bands[6] > f_high.bands[0] * 3.0);

        let silent = [0.0_f32; 256];
        let mut decayed = f_high;
        for step in 0..30 {
            decayed = analyzer.analyze(&silent, 10 + step, false);
        }
        assert!(decayed.rms < 0.01);
        assert!(decayed.bands[6] < 0.02);
    }
}
