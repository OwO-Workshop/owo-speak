//! Built-in speaker bleed suppression without `VoiceProcessingIO`.
//!
//! Two complementary layers protect `Ch0 (Me)` when the active macOS output device is
//! `kAudioDeviceTransportTypeBuiltIn` (MacBook / iMac built-in speakers), and bypass with
//! zero overhead when the user wears headphones or AirPods:
//!
//! 1. **Acoustic Echo-Gate ([`SpeakerBleedGate`])**: Delay-aligned normalized cross-correlation
//!    across `10..=80 ms` lags between the RAM-only `Zeroizing` `Ch1` reference delay line and
//!    incoming `Ch0` frames, with a safe Rust reference kernel ([`cross_correlate_lags_safe`])
//!    and Apple Accelerate `vDSP_conv` fast path ([`cross_correlate_lags_vdsp`]) verified by
//!    equivalence tests and `benches/bleed_bench.rs` per `apple-silicon-performance.md` §6.
//! 2. **Transcript-Level Bleed Deduplication ([`TranscriptBleedDeduplicator`])**: Compares
//!    finalized `Ch0 (Me)` and `Ch1 (Others)` segments within `±500 ms` using normalized token
//!    similarity, suppressing duplicated speaker bleed on `Ch0` while preserving distinct
//!    simultaneous speech by `Me`.

use owo_audio::{TARGET_SAMPLE_RATE_HZ, TransportType, rms_vdsp};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::config::BleedGuardConfig;
use crate::error::{MeetingError, MeetingResult};

/// Minimum RMS floor on `Ch1` reference or `Ch0` mic to run bleed correlation (~`-66 dBFS`).
const MIN_ACTIVE_RMS: f32 = 5e-4;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_conv(
        signal: *const f32,
        signal_stride: isize,
        filter: *const f32,
        filter_stride: isize,
        output: *mut f32,
        output_stride: isize,
        output_len: usize,
        filter_len: usize,
    );
}

/// Returns `true` when the active macOS output transport requires built-in speaker bleed
/// suppression (`kAudioDeviceTransportTypeBuiltIn`). Headphones and AirPods return `false`.
#[inline]
#[must_use]
pub const fn requires_speaker_bleed_guard(output_transport: TransportType) -> bool {
    matches!(output_transport, TransportType::BuiltIn)
}

/// Returns the number of correlation outputs produced across `signal` (length `S`)
/// against `template` (length `P`): `S - P + 1` when `S >= P`, else `0`.
#[inline]
#[must_use]
pub const fn cross_correlate_output_len(signal_len: usize, template_len: usize) -> usize {
    if template_len == 0 || signal_len < template_len {
        0
    } else {
        signal_len - template_len + 1
    }
}

/// Safe Rust reference implementation of sliding unnormalized cross-correlation:
/// `out[n] = sum_{p=0..P} signal[n + p] * template[p]`.
///
/// Kept in-tree as the verified semantic oracle for [`cross_correlate_lags_vdsp`]
/// per `.owo-spec/policies/apple-silicon-performance.md` §6.
pub fn cross_correlate_lags_safe(
    signal: &[f32],
    template: &[f32],
    out: &mut [f32],
) -> MeetingResult<usize> {
    let expected = cross_correlate_output_len(signal.len(), template.len());
    if expected == 0 {
        return Ok(0);
    }
    if out.len() < expected {
        return Err(MeetingError::InvalidConfig {
            field: "cross_correlate.out",
            reason: format!("output slice len {} < required {expected}", out.len()),
        });
    }
    let p = template.len();
    for (n, dst) in out[..expected].iter_mut().enumerate() {
        let window = &signal[n..n + p];
        let mut acc = 0.0_f32;
        for (&s, &t) in window.iter().zip(template.iter()) {
            acc += s * t;
        }
        *dst = acc;
    }
    Ok(expected)
}

/// Apple Accelerate `vDSP_conv` fast path for sliding unnormalized cross-correlation
/// (`filter_stride = +1` computes correlation rather than reversed convolution).
pub fn cross_correlate_lags_vdsp(
    signal: &[f32],
    template: &[f32],
    out: &mut [f32],
) -> MeetingResult<usize> {
    let expected = cross_correlate_output_len(signal.len(), template.len());
    if expected == 0 {
        return Ok(0);
    }
    if out.len() < expected {
        return Err(MeetingError::InvalidConfig {
            field: "cross_correlate.out",
            reason: format!("output slice len {} < required {expected}", out.len()),
        });
    }
    // SAFETY:
    // - `expected = signal.len() - template.len() + 1 >= 1` and `template.len() >= 1`, so
    //   `signal` contains at least `(expected - 1) + template.len() == signal.len()` readable
    //   contiguous `f32` elements at stride `+1`.
    // - `template` contains `template.len()` readable contiguous `f32` elements at stride `+1`.
    // - `out` has `out.len() >= expected` writable contiguous `f32` elements at stride `+1`,
    //   and Rust's `&[f32]` / `&mut [f32]` aliasing rules guarantee `out` does not alias inputs.
    // - With `filter_stride = +1`, Apple's `vDSP_conv` reads `filter[0..filter_len]` forward
    //   (cross-correlation mode) and writes `output[0..expected]`.
    unsafe {
        vDSP_conv(
            signal.as_ptr(),
            1,
            template.as_ptr(),
            1,
            out.as_mut_ptr(),
            1,
            expected,
            template.len(),
        );
    }
    Ok(expected)
}

/// Decision returned by [`SpeakerBleedGate::process_ch0_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticBleedDecision {
    /// `true` when the `Ch0` frame was gated (zeroed) as built-in speaker bleed.
    pub suppressed: bool,
    /// `true` when the gate was bypassed (disabled or output device is headphones/AirPods).
    pub bypassed: bool,
    /// Peak absolute normalized cross-correlation observed across `min_lag..=max_lag`.
    pub peak_correlation: f32,
    /// Estimated speaker-to-mic acoustic lag in milliseconds at `peak_correlation`.
    pub estimated_lag_ms: f32,
}

/// Stateful delay-aligned acoustic speaker-bleed echo gate operating at 16 kHz mono.
///
/// Holds all `Ch1` reference history and correlation scratch memory inside RAM-only
/// [`Zeroizing`] buffers that are wiped immediately on [`Self::reset`] and `Drop`.
pub struct SpeakerBleedGate {
    config: BleedGuardConfig,
    output_transport: TransportType,
    min_lag_samples: usize,
    max_lag_samples: usize,
    frame_samples: usize,
    /// Contiguous chronologically ordered `Ch1` 16 kHz reference history (`max_lag + frame`).
    ref_history: Zeroizing<Vec<f32>>,
    /// Number of valid `Ch1` samples populated in `ref_history` so far.
    ref_populated: usize,
    /// Pre-allocated correlation output buffer (`max_lag - min_lag + 1`).
    corr_scratch: Zeroizing<Vec<f32>>,
    /// Pre-allocated squared-sample prefix-sum buffer for `O(N + P)` window energies.
    prefix_sq: Zeroizing<Vec<f64>>,
    /// Exponential moving average of acoustic speaker-to-mic coupling gain (`|dot| / ref_energy`)
    /// learned during confirmed single-talk bleed frames for independent double-talk detection.
    echo_gain_ema: Option<f32>,
    /// Hysteresis holdover frames after strong bleed detection to suppress acoustic room tail.
    holdover_frames: u8,
}

impl SpeakerBleedGate {
    /// Creates a validated [`SpeakerBleedGate`] for `frame_samples`-sized 16 kHz frames.
    pub fn new(
        config: BleedGuardConfig,
        output_transport: TransportType,
        frame_samples: usize,
    ) -> MeetingResult<Self> {
        config.validate()?;
        if frame_samples == 0 {
            return Err(MeetingError::InvalidConfig {
                field: "frame_samples",
                reason: "frame_samples must be non-zero".to_owned(),
            });
        }

        let sr = TARGET_SAMPLE_RATE_HZ as usize;
        let min_lag_samples = ((config.min_lag_ms as usize) * sr) / 1_000;
        let max_lag_samples = ((config.max_lag_ms as usize) * sr) / 1_000;
        let history_len =
            max_lag_samples
                .checked_add(frame_samples)
                .ok_or(MeetingError::ArithmeticOverflow {
                    context: "SpeakerBleedGate history_len",
                })?;
        let lag_count = max_lag_samples - min_lag_samples + 1;
        let signal_len = lag_count + frame_samples - 1;

        Ok(Self {
            config,
            output_transport,
            min_lag_samples,
            max_lag_samples,
            frame_samples,
            ref_history: Zeroizing::new(vec![0.0_f32; history_len]),
            ref_populated: 0,
            corr_scratch: Zeroizing::new(vec![0.0_f32; lag_count]),
            prefix_sq: Zeroizing::new(vec![0.0_f64; signal_len + 1]),
            echo_gain_ema: None,
            holdover_frames: 0,
        })
    }

    /// Returns `true` when acoustic bleed suppression is actively engaged
    /// (`config.enabled && output_transport == TransportType::BuiltIn`).
    #[inline]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.config.enabled && requires_speaker_bleed_guard(self.output_transport)
    }

    /// Updates the active macOS output transport (e.g., when headphones are plugged/unplugged).
    pub fn set_output_transport(&mut self, transport: TransportType) {
        if self.output_transport != transport {
            self.output_transport = transport;
            if !self.is_active() {
                self.reset();
            }
        }
    }

    /// Pushes new 16 kHz mono `Ch1 (Others)` reference samples into the RAM-only delay line.
    ///
    /// No-op with zero overhead when the bleed guard is bypassed (e.g., headphones/AirPods).
    pub fn push_ch1_reference(&mut self, samples_16k: &[f32]) -> MeetingResult<()> {
        if !self.is_active() || samples_16k.is_empty() {
            return Ok(());
        }
        if samples_16k.iter().any(|s| !s.is_finite()) {
            return Err(MeetingError::NonFiniteSample {
                context: "SpeakerBleedGate::push_ch1_reference",
            });
        }

        let hist_len = self.ref_history.len();
        if samples_16k.len() >= hist_len {
            let tail = &samples_16k[samples_16k.len() - hist_len..];
            self.ref_history.copy_from_slice(tail);
            self.ref_populated = hist_len;
        } else {
            let shift = samples_16k.len();
            self.ref_history.copy_within(shift..hist_len, 0);
            self.ref_history[hist_len - shift..].copy_from_slice(samples_16k);
            self.ref_populated = self.ref_populated.saturating_add(shift).min(hist_len);
        }
        Ok(())
    }

    /// Evaluates one `Ch0 (Me)` 16 kHz mono frame against the delayed `Ch1` reference.
    ///
    /// When built-in speaker bleed is detected without near-field double-talk, zeros `ch0_frame`
    /// in place and returns `suppressed = true`. On headphones/AirPods or disabled config,
    /// returns `bypassed = true` without modifying `ch0_frame`.
    pub fn process_ch0_frame(
        &mut self,
        ch0_frame: &mut [f32],
    ) -> MeetingResult<AcousticBleedDecision> {
        if !self.is_active() {
            return Ok(AcousticBleedDecision {
                suppressed: false,
                bypassed: true,
                peak_correlation: 0.0,
                estimated_lag_ms: 0.0,
            });
        }
        if ch0_frame.len() != self.frame_samples {
            return Err(MeetingError::InvalidConfig {
                field: "ch0_frame",
                reason: format!(
                    "expected {} samples, got {}",
                    self.frame_samples,
                    ch0_frame.len()
                ),
            });
        }
        if ch0_frame.iter().any(|s| !s.is_finite()) {
            return Err(MeetingError::NonFiniteSample {
                context: "SpeakerBleedGate::process_ch0_frame",
            });
        }

        let ch0_rms = rms_vdsp(ch0_frame);
        if ch0_rms < MIN_ACTIVE_RMS
            || self.ref_populated < self.min_lag_samples + self.frame_samples
        {
            self.holdover_frames = self.holdover_frames.saturating_sub(1);
            return Ok(AcousticBleedDecision {
                suppressed: false,
                bypassed: false,
                peak_correlation: 0.0,
                estimated_lag_ms: 0.0,
            });
        }

        let hist_len = self.ref_history.len();
        let signal = &self.ref_history[..hist_len - self.min_lag_samples];
        let count = cross_correlate_lags_vdsp(signal, ch0_frame, &mut self.corr_scratch)?;

        // Compute `O(N + P)` prefix sum of squares for exact lagged `Ch1` window energies.
        self.prefix_sq[0] = 0.0;
        for (idx, &s) in signal.iter().enumerate() {
            self.prefix_sq[idx + 1] = self.prefix_sq[idx] + f64::from(s) * f64::from(s);
        }

        let ch0_energy: f64 = ch0_frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        let min_energy =
            f64::from(MIN_ACTIVE_RMS) * f64::from(MIN_ACTIVE_RMS) * (self.frame_samples as f64);

        let mut best_abs_corr = 0.0_f32;
        let mut best_dot = 0.0_f64;
        let mut best_ref_energy = 0.0_f64;
        let mut best_lag_samples = self.min_lag_samples;

        let p = self.frame_samples;
        for (n, &dot_f32) in self.corr_scratch[..count].iter().enumerate() {
            let ref_energy = (self.prefix_sq[n + p] - self.prefix_sq[n]).max(0.0);
            if ref_energy < min_energy {
                continue;
            }
            let dot = f64::from(dot_f32);
            let denom = (ch0_energy * ref_energy).sqrt();
            if denom <= 0.0 {
                continue;
            }
            let abs_corr = (dot.abs() / denom).clamp(0.0, 1.0) as f32;
            if abs_corr > best_abs_corr {
                best_abs_corr = abs_corr;
                best_dot = dot;
                best_ref_energy = ref_energy;
                best_lag_samples = self.max_lag_samples - n;
            }
        }

        let estimated_lag_ms = (best_lag_samples as f32) * 1_000.0 / (TARGET_SAMPLE_RATE_HZ as f32);

        // Double-talk guard using tracked acoustic coupling gain `echo_gain_ema` (independent of
        // instantaneous correlation `best_abs_corr`, so `correlation_threshold` and room-tail
        // holdover operate at their exact configured thresholds).
        let best_ref_rms = (best_ref_energy / (self.frame_samples as f64)).sqrt() as f32;
        let instant_gain = if best_ref_energy > 0.0 {
            (best_dot.abs() / best_ref_energy) as f32
        } else {
            0.0
        };
        let double_talk_detected = match self.echo_gain_ema {
            Some(tracked_gain) if best_ref_rms > 0.0 => {
                let expected_bleed_rms = tracked_gain * best_ref_rms;
                ch0_rms > expected_bleed_rms * self.config.double_talk_ratio
            }
            _ => false,
        };

        let is_bleed = best_abs_corr >= self.config.correlation_threshold && !double_talk_detected;
        if is_bleed {
            if instant_gain.is_finite() && instant_gain > 0.0 {
                self.echo_gain_ema = Some(match self.echo_gain_ema {
                    Some(prev) => 0.8 * prev + 0.2 * instant_gain,
                    None => instant_gain,
                });
            }
            ch0_frame.zeroize();
            self.holdover_frames = 2;
            return Ok(AcousticBleedDecision {
                suppressed: true,
                bypassed: false,
                peak_correlation: best_abs_corr,
                estimated_lag_ms,
            });
        }

        // Mild room-reverb tail holdover only when `Ch0` stays weakly correlated without double-talk.
        if self.holdover_frames > 0
            && best_abs_corr >= self.config.correlation_threshold * 0.7
            && !double_talk_detected
        {
            self.holdover_frames -= 1;
            ch0_frame.zeroize();
            return Ok(AcousticBleedDecision {
                suppressed: true,
                bypassed: false,
                peak_correlation: best_abs_corr,
                estimated_lag_ms,
            });
        }

        self.holdover_frames = 0;
        Ok(AcousticBleedDecision {
            suppressed: false,
            bypassed: false,
            peak_correlation: best_abs_corr,
            estimated_lag_ms,
        })
    }

    /// Zeroizes all delay-line and scratch audio buffers in RAM while keeping pre-allocated lengths.
    pub fn reset(&mut self) {
        self.ref_history.as_mut_slice().zeroize();
        self.corr_scratch.as_mut_slice().zeroize();
        self.prefix_sq.as_mut_slice().zeroize();
        self.ref_populated = 0;
        self.echo_gain_ema = None;
        self.holdover_frames = 0;
    }
}

impl ZeroizeOnDrop for SpeakerBleedGate {}

/// Transcript-level `±500 ms` bleed deduplicator comparing finalized `Ch0 (Me)` and
/// `Ch1 (Others)` text spans using normalized token similarity.
#[derive(Debug, Clone, Copy)]
pub struct TranscriptBleedDeduplicator {
    window_ms: u64,
    similarity_threshold: f32,
}

impl TranscriptBleedDeduplicator {
    /// Creates a validated [`TranscriptBleedDeduplicator`] from [`BleedGuardConfig`].
    pub fn new(config: BleedGuardConfig) -> MeetingResult<Self> {
        config.validate()?;
        Ok(Self {
            window_ms: config.transcript_dedup_window_ms,
            similarity_threshold: config.transcript_similarity_threshold,
        })
    }

    /// Returns the configured timestamp tolerance window in milliseconds (`±window_ms`).
    #[inline]
    #[must_use]
    pub const fn window_ms(self) -> u64 {
        self.window_ms
    }

    /// Returns `true` when `me_text` within `[me_start_ms, me_end_ms]` is a speaker-bleed
    /// duplicate of `others_text` within `[others_start_ms, others_end_ms]`.
    #[must_use]
    pub fn is_duplicate_bleed(
        &self,
        me_start_ms: u64,
        me_end_ms: u64,
        me_text: &str,
        others_start_ms: u64,
        others_end_ms: u64,
        others_text: &str,
    ) -> bool {
        if !timestamps_within_window(
            me_start_ms,
            me_end_ms,
            others_start_ms,
            others_end_ms,
            self.window_ms,
        ) {
            return false;
        }
        let similarity = normalized_token_similarity(me_text, others_text);
        similarity >= self.similarity_threshold
    }
}

/// Returns `true` when two `[start, end]` intervals overlap or lie within `±window_ms` of each other.
#[inline]
#[must_use]
pub fn timestamps_within_window(
    a_start: u64,
    a_end: u64,
    b_start: u64,
    b_end: u64,
    window_ms: u64,
) -> bool {
    let a_lo = a_start.saturating_sub(window_ms);
    let a_hi = a_end.saturating_add(window_ms);
    a_lo <= b_end && b_start <= a_hi
}

/// Computes normalized token similarity in `0.0..=1.0` between two transcript strings.
///
/// Lowercases ASCII/Unicode letters, strips punctuation, and combines multiset token overlap
/// (Dice/F1) with shorter-segment containment so partial acoustic bleed (e.g., `Ch0` picking
/// up a tail phrase of `Ch1`) is cleanly identified without matching unrelated simultaneous speech.
#[must_use]
pub fn normalized_token_similarity(me_text: &str, others_text: &str) -> f32 {
    let me_tokens = normalize_tokens(me_text);
    let others_tokens = normalize_tokens(others_text);
    if me_tokens.is_empty() || others_tokens.is_empty() {
        return 0.0;
    }

    // Count multiset token intersection so repeated filler words cannot inflate score > 1.0.
    let mut unmatched_others: Vec<bool> = vec![true; others_tokens.len()];
    let mut matched = 0_usize;
    for me_tok in &me_tokens {
        if let Some((idx, _)) = others_tokens
            .iter()
            .enumerate()
            .find(|(idx, tok)| unmatched_others[*idx] && *tok == me_tok)
        {
            unmatched_others[idx] = false;
            matched += 1;
        }
    }

    let dice = (2.0 * (matched as f32)) / ((me_tokens.len() + others_tokens.len()) as f32);
    // Containment of `me` inside `others` handles truncated acoustic echo tails when `me`
    // has at least 2 tokens (avoiding false positives on a single coincidental word like "yes").
    let me_containment = if me_tokens.len() >= 2 {
        (matched as f32) / (me_tokens.len() as f32)
    } else {
        0.0
    };

    dice.max(me_containment).clamp(0.0, 1.0)
}

fn normalize_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift_signal(len: usize, mut state: u64) -> Vec<f32> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn vdsp_cross_correlation_matches_safe_reference_across_empty_tails_unaligned_and_random()
    -> MeetingResult<()> {
        const TOL: f32 = 2e-4;
        let mut seed = 0xD1CE_5EED_2026_0011_u64;

        // Empty and edge cases.
        let mut empty_out = [0.0_f32; 4];
        assert_eq!(cross_correlate_lags_safe(&[], &[1.0], &mut empty_out)?, 0);
        assert_eq!(cross_correlate_lags_vdsp(&[], &[1.0], &mut empty_out)?, 0);
        assert_eq!(cross_correlate_lags_safe(&[1.0], &[], &mut empty_out)?, 0);
        assert_eq!(cross_correlate_lags_vdsp(&[1.0], &[], &mut empty_out)?, 0);
        assert_eq!(
            cross_correlate_lags_safe(&[1.0, 2.0], &[1.0, 2.0, 3.0], &mut empty_out)?,
            0
        );
        assert_eq!(
            cross_correlate_lags_vdsp(&[1.0, 2.0], &[1.0, 2.0, 3.0], &mut empty_out)?,
            0
        );

        // Tail lengths 1..=63 and unaligned slice offsets.
        for template_len in [1_usize, 2, 3, 7, 15, 31, 63, 256] {
            for extra in [0_usize, 1, 5, 17, 64] {
                seed = seed.wrapping_add(17);
                let signal_len = template_len + extra;
                let signal = xorshift_signal(signal_len + 3, seed);
                let template = xorshift_signal(template_len + 3, seed ^ 0xA5A5_5A5A);

                for offset in 0..=3 {
                    let sig = &signal[offset..offset + signal_len];
                    let tpl = &template[offset..offset + template_len];
                    let out_len = cross_correlate_output_len(sig.len(), tpl.len());
                    let mut out_safe = vec![0.0_f32; out_len];
                    let mut out_vdsp = vec![0.0_f32; out_len];

                    let n_safe = cross_correlate_lags_safe(sig, tpl, &mut out_safe)?;
                    let n_vdsp = cross_correlate_lags_vdsp(sig, tpl, &mut out_vdsp)?;
                    assert_eq!(n_safe, out_len);
                    assert_eq!(n_vdsp, out_len);

                    for (a, b) in out_safe.iter().zip(out_vdsp.iter()) {
                        assert!(
                            (a - b).abs() <= TOL,
                            "mismatch for template_len={template_len} extra={extra} offset={offset}: safe={a} vdsp={b}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn speaker_bleed_gate_suppresses_delayed_ch1_bleed_on_builtin_speakers() -> MeetingResult<()> {
        let frame_len = 256_usize; // 16 ms @ 16 kHz
        let mut gate = SpeakerBleedGate::new(
            BleedGuardConfig::default(),
            TransportType::BuiltIn,
            frame_len,
        )?;
        assert!(gate.is_active());

        // Synthesize 400 ms broadband speech-like `Ch1` signal and copy it into `Ch0` delayed by 35 ms (560 samples) at 0.35 gain.
        let delay_samples = 560_usize; // 35 ms @ 16 kHz
        let total_frames = 25;
        let ch1 = xorshift_signal(total_frames * frame_len, 0x1122_3344_5566_7788);

        let mut suppressed_after_warmup = 0_usize;
        let mut checked_after_warmup = 0_usize;

        for f in 0..total_frames {
            let start = f * frame_len;
            let end = start + frame_len;
            gate.push_ch1_reference(&ch1[start..end])?;

            let mut ch0_frame = vec![0.0_f32; frame_len];
            for (i, dst) in ch0_frame.iter_mut().enumerate() {
                let global_idx = start + i;
                if global_idx >= delay_samples {
                    *dst = 0.35 * ch1[global_idx - delay_samples];
                }
            }

            let decision = gate.process_ch0_frame(&mut ch0_frame)?;
            if start >= delay_samples + frame_len {
                checked_after_warmup += 1;
                if decision.suppressed {
                    suppressed_after_warmup += 1;
                    assert!(ch0_frame.iter().all(|&s| s == 0.0));
                    assert!(
                        (decision.estimated_lag_ms - 35.0).abs() <= 2.0,
                        "expected lag ~35 ms, got {}",
                        decision.estimated_lag_ms
                    );
                }
            }
        }

        assert_eq!(
            suppressed_after_warmup, checked_after_warmup,
            "pure delayed built-in speaker bleed must be suppressed cleanly"
        );
        Ok(())
    }

    #[test]
    fn speaker_bleed_gate_preserves_near_field_double_talk_and_bypasses_headphones()
    -> MeetingResult<()> {
        let frame_len = 256_usize;
        let delay_samples = 400_usize; // 25 ms
        let ch1 = xorshift_signal(20 * frame_len, 0xAAAA_BBBB_CCCC_DDDD);
        let me_voice = xorshift_signal(20 * frame_len, 0x9999_8888_7777_6666);

        // 1. Built-in speakers with loud simultaneous uncorrelated `Me` voice + weak `Ch1` bleed.
        let mut builtin_gate = SpeakerBleedGate::new(
            BleedGuardConfig::default(),
            TransportType::BuiltIn,
            frame_len,
        )?;
        let mut passed_double_talk = 0_usize;
        for f in 0..20 {
            let start = f * frame_len;
            let end = start + frame_len;
            builtin_gate.push_ch1_reference(&ch1[start..end])?;

            let mut ch0_frame = vec![0.0_f32; frame_len];
            for (i, dst) in ch0_frame.iter_mut().enumerate() {
                let g = start + i;
                let bleed = if g >= delay_samples {
                    0.15 * ch1[g - delay_samples]
                } else {
                    0.0
                };
                *dst = bleed + 0.65 * me_voice[g];
            }
            let decision = builtin_gate.process_ch0_frame(&mut ch0_frame)?;
            if !decision.suppressed {
                passed_double_talk += 1;
            }
        }
        assert!(
            passed_double_talk >= 18,
            "simultaneous near-field Me speech must pass double-talk guard (passed {passed_double_talk}/20)"
        );

        // 2. Headphones / AirPods (`TransportType::Bluetooth`) bypass completely with zero modification.
        let mut airpods_gate = SpeakerBleedGate::new(
            BleedGuardConfig::default(),
            TransportType::Bluetooth,
            frame_len,
        )?;
        assert!(!airpods_gate.is_active());
        airpods_gate.push_ch1_reference(&ch1[..frame_len])?;
        let mut frame = ch1[..frame_len].to_vec();
        let snapshot = frame.clone();
        let decision = airpods_gate.process_ch0_frame(&mut frame)?;
        assert!(decision.bypassed);
        assert!(!decision.suppressed);
        assert_eq!(frame, snapshot);

        // 3. Hot-switching BuiltIn -> Bluetooth -> BuiltIn preserves pre-allocated delay-line lengths
        //    and continues suppressing delayed speaker bleed without panicking or losing capacity.
        builtin_gate.set_output_transport(TransportType::Bluetooth);
        assert!(!builtin_gate.is_active());
        builtin_gate.set_output_transport(TransportType::BuiltIn);
        assert!(builtin_gate.is_active());
        for f in 0..10 {
            let start = f * frame_len;
            let end = start + frame_len;
            builtin_gate.push_ch1_reference(&ch1[start..end])?;
            let mut ch0_bleed = vec![0.0_f32; frame_len];
            for (i, dst) in ch0_bleed.iter_mut().enumerate() {
                let g = start + i;
                if g >= delay_samples {
                    *dst = 0.35 * ch1[g - delay_samples];
                }
            }
            let dec = builtin_gate.process_ch0_frame(&mut ch0_bleed)?;
            if start >= delay_samples + frame_len {
                assert!(
                    dec.suppressed,
                    "gate must still suppress bleed after transport toggle"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn transcript_deduplicator_suppresses_echoed_bleed_within_500ms_but_keeps_distinct_crosstalk()
    -> MeetingResult<()> {
        let dedup = TranscriptBleedDeduplicator::new(BleedGuardConfig::default())?;

        // Exact or lightly punctuation-shifted bleed within ±500 ms -> duplicate bleed.
        assert!(dedup.is_duplicate_bleed(
            1_240,
            3_100,
            "Let's ship the release on Friday!",
            1_200,
            3_050,
            "Let's ship the release on Friday."
        ));

        // Partial tail bleed caught by mic within ±500 ms -> duplicate bleed.
        assert!(dedup.is_duplicate_bleed(
            2_100,
            3_200,
            "release on Friday",
            1_200,
            3_050,
            "Let's ship the release on Friday."
        ));

        // Simultaneous distinct speech by `Me` -> NOT duplicate bleed.
        assert!(!dedup.is_duplicate_bleed(
            1_250,
            2_900,
            "I can handle the database migration tomorrow.",
            1_200,
            3_050,
            "Let's ship the release on Friday."
        ));

        // Identical text spoken 2 seconds later (outside ±500 ms) -> genuine echo/agreement by `Me`.
        assert!(!dedup.is_duplicate_bleed(
            5_500,
            6_200,
            "Sounds good to me",
            1_000,
            2_000,
            "Sounds good to me"
        ));
        Ok(())
    }
}
