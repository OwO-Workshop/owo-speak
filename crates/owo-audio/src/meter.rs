//! Lock-free 120 Hz `OwO Pill` HUD metering ring and Apple Accelerate `vDSP` RMS/peak kernels.
//!
//! Computes timestamped AGC-normalized loudness (`vDSP_rmsqv` in dBFS), peak magnitude
//! (`vDSP_maxmgv`), and smoothed 8-band Goertzel levels, publishing them through a wait-free
//! SPSC ring that drops HUD frames when full without ever stalling audio ingestion.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rtrb::{Consumer, Producer, RingBuffer};

use crate::config::TARGET_SAMPLE_RATE_HZ;

/// Number of frequency bands rendered by the 120 Hz Metal `OwO Pill` waveform visualizer:
/// one per pill bar, matching the shader's two `float4` band uniforms.
pub const HUD_BAND_COUNT: usize = 8;

/// Center frequencies (Hz) of the 8 logarithmically spaced voice visualizer bands at 16 kHz.
///
/// Band 0 sits at 110 Hz because each Goertzel bin over a 256-sample frame has nulls ~62.5 Hz off
/// center: at 160 Hz a ~100 Hz fundamental of a low voice lands next to the null and barely registers.
const HUD_BAND_FREQS_HZ: [f32; HUD_BAND_COUNT] = [
    110.0, 190.0, 320.0, 560.0, 1_000.0, 1_700.0, 2_900.0, 4_800.0,
];

/// Absolute noise gate (dBFS): broadband levels at or below this read as silence so the pill
/// stays calm; sits just above the ~-60 dBFS room noise the meter tests feed in.
const METER_NOISE_GATE_DBFS: f32 = -58.0;

/// Dynamic range (dB) under the adaptive reference that maps onto `0.0..=1.0` loudness; the
/// floor it sets never drops under [`METER_NOISE_GATE_DBFS`].
const METER_DISPLAY_RANGE_DB: f32 = 30.0;

/// Most AGC gain: the reference's lowest value and its start/reset value, so with the AGC
/// released a voice at or above -36 dBFS reaches full scale.
const AGC_REFERENCE_MIN_DBFS: f32 = -36.0;

/// Least AGC gain: the reference never climbs past this, however loud the input.
const AGC_REFERENCE_MAX_DBFS: f32 = -6.0;

/// AGC release rate: after a loud burst the reference falls this many dB per second of audio.
const AGC_RELEASE_DB_PER_SEC: f32 = 12.0;

/// Envelope weight on a rising value: 65% of a rise shows in one meter frame, so bars jump
/// with plosives.
const METER_ATTACK_ALPHA: f32 = 0.65;

/// Envelope weight on a falling value: bars close 22% of the gap per meter frame, so they
/// settle without jitter.
const METER_RELEASE_ALPHA: f32 = 0.22;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    /// Accelerate: writes the RMS of `count` samples read at `stride` into `*output`.
    fn vDSP_rmsqv(input: *const f32, stride: isize, output: *mut f32, count: usize);
    /// Accelerate: writes the largest absolute value of `count` samples read at `stride` into
    /// `*output`.
    fn vDSP_maxmgv(input: *const f32, stride: isize, output: *mut f32, count: usize);
}

/// Safe Rust reference RMS magnitude calculation (oracle for [`rms_vdsp`]); empty input
/// returns `0.0`.
pub fn rms_safe(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / (samples.len() as f32)).sqrt()
}

/// Apple Accelerate `vDSP_rmsqv` fast path for RMS magnitude calculation; empty input returns
/// `0.0` without calling into Accelerate.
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

/// Safe Rust reference peak absolute magnitude calculation (oracle for [`peak_magnitude_vdsp`]);
/// empty input returns `0.0`.
pub fn peak_magnitude_safe(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()))
}

/// Apple Accelerate `vDSP_maxmgv` fast path for peak absolute magnitude calculation; empty
/// input returns `0.0` without calling into Accelerate.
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
    /// Mach `mHostTime` the caller stamped on this frame (the pipeline passes the end of the
    /// analyzed samples).
    pub host_time: u64,
    /// Smoothed AGC-normalized loudness in `0.0..=1.0` (`0.0` = gated silence, `1.0` = at the
    /// adaptive reference), so quiet and loud voices both drive the pill near full scale.
    pub rms: f32,
    /// Unsmoothed peak absolute amplitude of the analyzed samples, clamped to `0.0..=1.0`
    /// (non-finite reads `0.0`).
    pub peak: f32,
    /// Smoothed 8-band levels in `0.0..=1.0` spanning 110 Hz .. 4.8 kHz: the loudness scaled by
    /// each band's (square-rooted) share of the loudest band.
    pub bands: [f32; HUD_BAND_COUNT],
    /// VAD speech flag the caller passed for this audio window, copied through unchanged.
    pub is_speech: bool,
}

/// Zero-allocation stateful HUD meter analyzer computing smoothed AGC loudness, peak, and 8-band levels.
#[derive(Debug, Clone)]
pub struct MeterAnalyzer {
    /// Goertzel `2 cos(w)` coefficient per [`HUD_BAND_FREQS_HZ`] entry at 16 kHz, computed once
    /// in [`Self::new`] so analysis runs no trig.
    band_coeffs: [f32; HUD_BAND_COUNT],
    /// AGC reference level (dBFS) that maps to full scale, kept within
    /// [`AGC_REFERENCE_MIN_DBFS`]`..=`[`AGC_REFERENCE_MAX_DBFS`].
    agc_reference_dbfs: f32,
    /// Smoothed loudness last published as [`MeterFrame::rms`].
    smoothed_rms: f32,
    /// Smoothed band levels last published as [`MeterFrame::bands`].
    smoothed_bands: [f32; HUD_BAND_COUNT],
}

impl MeterAnalyzer {
    /// Creates a new HUD meter analyzer tuned for 16 kHz mono PCM frames, with zeroed envelopes
    /// and the AGC at full sensitivity.
    pub fn new() -> Self {
        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        let mut band_coeffs = [0.0_f32; HUD_BAND_COUNT];
        for (dst, &f) in band_coeffs.iter_mut().zip(HUD_BAND_FREQS_HZ.iter()) {
            *dst = 2.0 * (2.0 * std::f32::consts::PI * f / sr).cos();
        }
        Self {
            band_coeffs,
            agc_reference_dbfs: AGC_REFERENCE_MIN_DBFS,
            smoothed_rms: 0.0,
            smoothed_bands: [0.0; HUD_BAND_COUNT],
        }
    }

    /// Analyzes a 16 kHz mono frame using `vDSP_rmsqv` + `vDSP_maxmgv` + 8-band Goertzel envelopes.
    ///
    /// Broadband RMS sets the loudness through the AGC, so no frequency range is weighted down;
    /// the Goertzel bands only shape how that loudness spreads across the bars. Advances the AGC
    /// release clock by `samples.len()` at 16 kHz and updates the smoothed envelopes. Empty
    /// `samples` read as silence: every target is `0.0`, so the envelopes decay.
    pub fn analyze(&mut self, samples: &[f32], host_time: u64, is_speech: bool) -> MeterFrame {
        let elapsed_sec = samples.len() as f32 / TARGET_SAMPLE_RATE_HZ as f32;
        self.analyze_with_clock(samples, host_time, is_speech, elapsed_sec)
    }

    /// Like [`Self::analyze`] for a sub-frame preview whose samples get analyzed again once their
    /// full frame completes, so the AGC release clock does not count them twice.
    pub fn analyze_partial(
        &mut self,
        samples: &[f32],
        host_time: u64,
        is_speech: bool,
    ) -> MeterFrame {
        self.analyze_with_clock(samples, host_time, is_speech, 0.0)
    }

    /// Shared body of [`Self::analyze`] and [`Self::analyze_partial`]: steps the AGC by
    /// `elapsed_sec` of audio, then smooths loudness and band levels toward this frame's targets.
    fn analyze_with_clock(
        &mut self,
        samples: &[f32],
        host_time: u64,
        is_speech: bool,
        elapsed_sec: f32,
    ) -> MeterFrame {
        let level_dbfs = amplitude_to_dbfs(rms_vdsp(samples));
        let peak = clamp_unit(peak_magnitude_vdsp(samples));

        self.agc_reference_dbfs =
            agc_reference_step(self.agc_reference_dbfs, level_dbfs, elapsed_sec);
        let loudness = level_to_amplitude(level_dbfs, self.agc_reference_dbfs);

        self.smoothed_rms = smooth_envelope(self.smoothed_rms, loudness);

        let mags: [f32; HUD_BAND_COUNT] = if samples.is_empty() {
            [0.0; HUD_BAND_COUNT]
        } else {
            self.band_coeffs
                .map(|coeff| goertzel_magnitude(samples, coeff))
        };
        let loudest = mags.iter().fold(0.0_f32, |acc, &m| acc.max(m));
        for (band, &mag) in self.smoothed_bands.iter_mut().zip(mags.iter()) {
            let shape = if loudest > 0.0 {
                (mag / loudest).sqrt()
            } else {
                0.0
            };
            *band = smooth_envelope(*band, loudness * shape);
        }

        MeterFrame {
            host_time,
            rms: self.smoothed_rms,
            peak,
            bands: self.smoothed_bands,
            is_speech,
        }
    }

    /// Resets smoothed meter envelopes back to zero and the AGC back to full sensitivity.
    pub fn reset(&mut self) {
        self.agc_reference_dbfs = AGC_REFERENCE_MIN_DBFS;
        self.smoothed_rms = 0.0;
        self.smoothed_bands = [0.0; HUD_BAND_COUNT];
    }
}

impl Default for MeterAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

/// Linear RMS amplitude to dBFS; zero, negative and non-finite input map to `-inf` (below any
/// gate).
#[inline]
fn amplitude_to_dbfs(amplitude: f32) -> f32 {
    if amplitude.is_finite() && amplitude > 0.0 {
        20.0 * amplitude.log10()
    } else {
        f32::NEG_INFINITY
    }
}

/// One AGC step: the reference jumps straight up to louder input (fast attack) and otherwise
/// falls at [`AGC_RELEASE_DB_PER_SEC`] (slow release), clamped to the allowed gain range.
#[inline]
fn agc_reference_step(reference_dbfs: f32, level_dbfs: f32, elapsed_sec: f32) -> f32 {
    let released = reference_dbfs - AGC_RELEASE_DB_PER_SEC * elapsed_sec;
    released
        .max(level_dbfs)
        .clamp(AGC_REFERENCE_MIN_DBFS, AGC_REFERENCE_MAX_DBFS)
}

/// Maps a broadband level linearly in dB onto `0.0..=1.0` between the noise floor and the AGC
/// reference, clamped to `0.0..=1.0`. The floor sits [`METER_DISPLAY_RANGE_DB`] under the
/// reference but never under [`METER_NOISE_GATE_DBFS`], so silence reads exactly `0.0`.
#[inline]
fn level_to_amplitude(level_dbfs: f32, reference_dbfs: f32) -> f32 {
    let floor_dbfs = (reference_dbfs - METER_DISPLAY_RANGE_DB).max(METER_NOISE_GATE_DBFS);
    clamp_unit((level_dbfs - floor_dbfs) / (reference_dbfs - floor_dbfs))
}

/// Goertzel amplitude estimate (bin magnitude scaled by `2 / len`) of `samples` at the bin whose
/// `2 cos(w)` coefficient is `coeff`. `samples` must be non-empty: empty input yields NaN.
#[inline]
fn goertzel_magnitude(samples: &[f32], coeff: f32) -> f32 {
    let (s1, s2) = samples
        .iter()
        .fold((0.0_f32, 0.0_f32), |(s1, s2), &sample| {
            (sample + coeff * s1 - s2, s1)
        });
    let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    power.sqrt() * 2.0 / samples.len() as f32
}

/// Clamps `value` to `0.0..=1.0`; NaN and infinities read `0.0`.
#[inline]
fn clamp_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// One-pole envelope step from `prev` toward `next`: [`METER_ATTACK_ALPHA`] when rising,
/// [`METER_RELEASE_ALPHA`] when falling; the result is clamped to `0.0..=1.0`.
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
    /// Frames [`MeterProducer::publish`] enqueued.
    published_frames: AtomicU64,
    /// Frames [`MeterProducer::publish`] dropped because the ring was full.
    dropped_frames: AtomicU64,
}

impl MeterStats {
    /// Total HUD frames successfully written to the meter ring.
    pub fn published_frames(&self) -> u64 {
        self.published_frames.load(Ordering::Relaxed)
    }

    /// Total HUD frames dropped because the ring was full (the UI consumer was detached or
    /// fell behind).
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }
}

/// Wait-free SPSC producer owned by the DSP worker thread.
pub struct MeterProducer {
    /// Write half of the SPSC frame ring.
    tx: Producer<MeterFrame>,
    /// Counters shared with the paired [`MeterConsumer`].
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
    /// Read half of the SPSC frame ring.
    rx: Consumer<MeterFrame>,
    /// Counters shared with the paired [`MeterProducer`].
    stats: Arc<MeterStats>,
}

impl MeterConsumer {
    /// Pops the oldest queued [`MeterFrame`], or `None` when the ring is empty.
    pub fn pop(&mut self) -> Option<MeterFrame> {
        self.rx.pop().ok()
    }

    /// Drains all queued frames and returns only the most recent [`MeterFrame`]
    /// so the 120 Hz Metal renderer always draws current audio state with zero backlog; `None`
    /// when the ring is empty.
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
    /// Allocates a pre-sized SPSC meter ring holding `capacity_frames` HUD snapshots; both
    /// halves share one [`MeterStats`].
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

    /// Advances the xorshift64 `state` and maps its top 24 bits to a uniform `f32` in `-1.0..1.0`.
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

        let latest = rx.drain_latest();
        assert_eq!(latest.map(|f| f.host_time), Some(7));

        let mut fresh = dummy;
        fresh.host_time = 2_000;
        assert!(tx.publish(fresh));
        assert_eq!(rx.pop().map(|f| f.host_time), Some(2_000));
    }

    /// Harmonic-rich voiced signal: fundamental `f0_hz` plus 7 harmonics rolling off at 1/k,
    /// scaled so the whole frame hits `target_rms` (a stand-in for a low, chesty voice).
    fn voiced_frame(f0_hz: f32, target_rms: f32, frame_idx: usize) -> Vec<f32> {
        let raw: Vec<f32> = (0..256)
            .map(|i| {
                let t = (frame_idx * 256 + i) as f32 / 16_000.0;
                (1..=8)
                    .map(|k| (2.0 * std::f32::consts::PI * f0_hz * k as f32 * t).sin() / k as f32)
                    .sum()
            })
            .collect();
        let gain = target_rms / rms_safe(&raw);
        raw.iter().map(|s| s * gain).collect()
    }

    /// Feeds `frames` consecutive [`voiced_frame`]s (after one empty frame that seeds the
    /// result) through `analyzer` and returns the last [`MeterFrame`].
    fn run_frames(analyzer: &mut MeterAnalyzer, f0_hz: f32, rms: f32, frames: usize) -> MeterFrame {
        let mut last = analyzer.analyze(&[], 0, false);
        for idx in 0..frames {
            last = analyzer.analyze(&voiced_frame(f0_hz, rms, idx), idx as u64, true);
        }
        last
    }

    /// Highest band level in `frame`.
    fn max_band(frame: &MeterFrame) -> f32 {
        frame.bands.iter().fold(0.0_f32, |acc, &b| acc.max(b))
    }

    #[test]
    fn quiet_low_pitched_voice_drives_near_full_scale_motion() {
        // ~-44 dBFS, 100 Hz fundamental: a quiet, low voice a laptop mic actually hears.
        let mut analyzer = MeterAnalyzer::new();
        let frame = run_frames(&mut analyzer, 100.0, 0.006, 20);
        assert!(
            frame.rms > 0.5,
            "quiet low voice level too flat: {}",
            frame.rms
        );
        assert!(
            max_band(&frame) > 0.5,
            "quiet low voice bars too flat: {:?}",
            frame.bands
        );
    }

    #[test]
    fn low_fundamental_lights_the_lowest_band() {
        let analyzer = MeterAnalyzer::new();
        // 85..120 Hz fundamentals must sit inside band 0's main lobe, not near its null.
        for f0_hz in [85.0_f32, 100.0, 120.0] {
            let tone: Vec<f32> = (0..256)
                .map(|i| 0.02 * (2.0 * std::f32::consts::PI * f0_hz * (i as f32) / 16_000.0).sin())
                .collect();
            let mag = goertzel_magnitude(&tone, analyzer.band_coeffs[0]);
            assert!(
                mag > 0.02 * 0.6,
                "{f0_hz} Hz fundamental missed by band 0: {mag}"
            );
        }
    }

    #[test]
    fn loud_voice_stays_in_range_and_agc_recovers_for_a_later_quiet_voice() {
        let mut analyzer = MeterAnalyzer::new();
        let loud = run_frames(&mut analyzer, 100.0, 0.3, 20);
        assert!(
            loud.rms > 0.9 && loud.rms <= 1.0,
            "loud voice level: {}",
            loud.rms
        );

        // Fast attack: the reference sits at the loud level, so a quiet voice reads as gated...
        let loud_ref = analyzer.agc_reference_dbfs;
        assert!(
            loud_ref > -15.0,
            "AGC attack did not follow loud voice: {loud_ref}"
        );
        assert_eq!(level_to_amplitude(-44.0, loud_ref), 0.0);
        // ...and the slow release brings it back near full scale within ~3 s (190 x 16 ms).
        let recovered = run_frames(&mut analyzer, 100.0, 0.006, 190);
        assert!(
            recovered.rms > 0.5,
            "AGC release never recovered: {}",
            recovered.rms
        );
    }

    /// `pipeline.rs` re-analyzes sub-frame samples once their full VAD frame completes, so
    /// partial previews must not count elapsed time twice.
    #[test]
    fn partial_chunks_do_not_advance_the_agc_release_clock() {
        let mut analyzer = MeterAnalyzer::new();
        run_frames(&mut analyzer, 100.0, 0.3, 5);
        let loud_ref = analyzer.agc_reference_dbfs;
        for step in 0..500 {
            analyzer.analyze_partial(&[0.0_f32; 42], step, false);
        }
        assert_eq!(analyzer.agc_reference_dbfs, loud_ref);
        analyzer.analyze(&[0.0_f32; 1_600], 600, false);
        let expected = loud_ref - AGC_RELEASE_DB_PER_SEC * 0.1;
        assert!((analyzer.agc_reference_dbfs - expected).abs() < 1e-3);
    }

    #[test]
    fn silence_and_room_noise_stay_calm() {
        let mut analyzer = MeterAnalyzer::new();
        let mut seed = 0x0BAD_F00D_u64;
        for step in 0..200 {
            // ~-60 dBFS broadband noise (uniform, RMS = a / sqrt(3)), just under the gate.
            let noise: Vec<f32> = (0..256).map(|_| 0.0017 * xorshift64(&mut seed)).collect();
            let frame = analyzer.analyze(&noise, step, false);
            assert!(frame.rms < 0.02, "noise jitter on level: {}", frame.rms);
            assert!(
                max_band(&frame) < 0.02,
                "noise jitter on bars: {:?}",
                frame.bands
            );
        }
        let silent = analyzer.analyze(&[0.0_f32; 256], 999, false);
        assert_eq!(silent.rms, 0.0);
        assert_eq!(max_band(&silent), 0.0);
    }

    #[test]
    fn meter_analyzer_separates_low_and_high_frequency_bands_and_decays_on_silence() {
        let mut analyzer = MeterAnalyzer::new();
        let low_tone: Vec<f32> = (0..256)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 190.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let f_low = analyzer.analyze(&low_tone, 1, true);
        assert!(f_low.rms > 0.15);
        assert!(f_low.peak > 0.45);
        assert!(f_low.bands[1] > f_low.bands[7] * 3.0);

        analyzer.reset();
        let high_tone: Vec<f32> = (0..256)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 2_900.0 * (i as f32) / 16_000.0).sin())
            .collect();
        let f_high = analyzer.analyze(&high_tone, 2, true);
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
