//! Low-latency local Voice Activity Detection (`VadEngine` trait) at 16 kHz mono:
//! - Primary: `EarshotVad` (pure-Rust SIMD minGRU, 16 ms / 256-sample frames, zero ONNX/C deps)
//! - Fallback: `EnergySpectralVad` (zero-allocation energy + spectral-flatness VAD)

use crate::config::TARGET_SAMPLE_RATE_HZ;
use crate::error::{AudioError, AudioResult};

/// Canonical 16 ms VAD frame length at 16 kHz mono (`256` samples, matching `earshot::FRAME_SIZE`).
pub const VAD_FRAME_SAMPLES: usize = earshot::FRAME_SIZE;

/// Default speech probability threshold (`0.5` matches `earshot::Score::is_voice`).
pub const DEFAULT_VAD_THRESHOLD: f32 = 0.5;

/// Default RMS energy floor for [`EnergySpectralVad`] (~`-36 dBFS`).
const DEFAULT_FALLBACK_MIN_RMS: f32 = 0.015;

/// Default maximum spectral flatness (Wiener entropy in `0.0..=1.0`) for tonal/formant speech.
/// White noise sits near `1.0`, whereas voiced speech formants sit well below `0.65`.
const DEFAULT_FALLBACK_MAX_FLATNESS: f32 = 0.65;

/// Voice-band Goertzel analysis frequencies (Hz) spanning speech formants F1-F3.
const VOICE_BAND_FREQS_HZ: [f32; 6] = [250.0, 500.0, 850.0, 1_300.0, 2_100.0, 3_200.0];

/// Sub-speech rumble reference frequencies (Hz) used to reject desk vibration and AC hum.
const RUMBLE_BAND_FREQS_HZ: [f32; 2] = [50.0, 80.0];

/// Per-frame VAD output emitted by any [`VadEngine`] implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadDecision {
    /// `true` when the frame contains active speech above the engine's threshold.
    pub is_speech: bool,
    /// Estimated speech probability in `0.0..=1.0`.
    pub probability: f32,
}

/// Trait implemented by streaming 16 kHz mono Voice Activity Detectors.
pub trait VadEngine: Send {
    /// Evaluates one contiguous 16 kHz mono frame of length [`Self::frame_samples`].
    fn process_frame(&mut self, frame: &[f32]) -> AudioResult<VadDecision>;

    /// Required number of 16 kHz mono samples per [`Self::process_frame`] call.
    fn frame_samples(&self) -> usize;

    /// Resets internal recurrent or smoothing state between dictation sessions.
    fn reset(&mut self);
}

/// Primary local VAD powered by `earshot` (pure-Rust SIMD minGRU, 16 ms / 256-sample frames).
pub struct EarshotVad {
    detector: Box<earshot::Detector>,
    threshold: f32,
}

impl std::fmt::Debug for EarshotVad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EarshotVad")
            .field("frame_samples", &VAD_FRAME_SAMPLES)
            .field("threshold", &self.threshold)
            .finish()
    }
}

impl EarshotVad {
    /// Creates an [`EarshotVad`] with the default `0.5` probability threshold.
    pub fn new() -> Self {
        Self {
            detector: earshot::Detector::default_boxed(),
            threshold: DEFAULT_VAD_THRESHOLD,
        }
    }

    /// Creates an [`EarshotVad`] with a validated custom threshold in `(0.0, 1.0)`.
    pub fn with_threshold(threshold: f32) -> AudioResult<Self> {
        if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
            return Err(AudioError::InvalidConfig {
                field: "vad_threshold",
                reason: format!("{threshold} must be finite and in (0.0, 1.0)"),
            });
        }
        Ok(Self {
            detector: earshot::Detector::default_boxed(),
            threshold,
        })
    }
}

impl Default for EarshotVad {
    fn default() -> Self {
        Self::new()
    }
}

impl VadEngine for EarshotVad {
    fn process_frame(&mut self, frame: &[f32]) -> AudioResult<VadDecision> {
        validate_vad_frame(frame, VAD_FRAME_SAMPLES, "EarshotVad::process_frame")?;
        let score = self.detector.predict(frame);
        let probability = score.as_f32().clamp(0.0, 1.0);
        let is_speech = if (self.threshold - DEFAULT_VAD_THRESHOLD).abs() < f32::EPSILON {
            score.is_voice()
        } else {
            probability >= self.threshold
        };
        Ok(VadDecision {
            is_speech,
            probability,
        })
    }

    fn frame_samples(&self) -> usize {
        VAD_FRAME_SAMPLES
    }

    fn reset(&mut self) {
        self.detector.reset();
    }
}

/// Zero-allocation deterministic fallback VAD using frame RMS energy, voice-vs-rumble
/// band dominance, and spectral flatness (Wiener entropy).
#[derive(Debug, Clone)]
pub struct EnergySpectralVad {
    min_rms: f32,
    max_flatness: f32,
    voice_coeffs: [f32; VOICE_BAND_FREQS_HZ.len()],
    rumble_coeffs: [f32; RUMBLE_BAND_FREQS_HZ.len()],
    smoothed_prob: f32,
}

impl EnergySpectralVad {
    /// Creates a fallback energy + spectral-flatness VAD with tuned speech defaults.
    pub fn new() -> Self {
        Self {
            min_rms: DEFAULT_FALLBACK_MIN_RMS,
            max_flatness: DEFAULT_FALLBACK_MAX_FLATNESS,
            voice_coeffs: goertzel_coeffs(&VOICE_BAND_FREQS_HZ),
            rumble_coeffs: goertzel_coeffs(&RUMBLE_BAND_FREQS_HZ),
            smoothed_prob: 0.0,
        }
    }

    /// Creates a fallback VAD with validated custom energy and spectral-flatness thresholds.
    pub fn with_thresholds(min_rms: f32, max_flatness: f32) -> AudioResult<Self> {
        if !min_rms.is_finite() || min_rms <= 0.0 || min_rms >= 1.0 {
            return Err(AudioError::InvalidConfig {
                field: "min_rms",
                reason: format!("{min_rms} must be finite and in (0.0, 1.0)"),
            });
        }
        if !max_flatness.is_finite() || max_flatness <= 0.0 || max_flatness >= 1.0 {
            return Err(AudioError::InvalidConfig {
                field: "max_flatness",
                reason: format!("{max_flatness} must be finite and in (0.0, 1.0)"),
            });
        }
        Ok(Self {
            min_rms,
            max_flatness,
            voice_coeffs: goertzel_coeffs(&VOICE_BAND_FREQS_HZ),
            rumble_coeffs: goertzel_coeffs(&RUMBLE_BAND_FREQS_HZ),
            smoothed_prob: 0.0,
        })
    }
}

impl Default for EnergySpectralVad {
    fn default() -> Self {
        Self::new()
    }
}

impl VadEngine for EnergySpectralVad {
    fn process_frame(&mut self, frame: &[f32]) -> AudioResult<VadDecision> {
        validate_vad_frame(frame, VAD_FRAME_SAMPLES, "EnergySpectralVad::process_frame")?;

        let mut energy_sum = 0.0_f32;
        for &s in frame {
            energy_sum += s * s;
        }
        let rms = (energy_sum / (frame.len() as f32)).sqrt();

        // Compute stack-only Goertzel bin powers for voice formants and sub-80 Hz rumble.
        let mut voice_powers = [0.0_f32; VOICE_BAND_FREQS_HZ.len()];
        let mut voice_sum = 0.0_f32;
        let mut log_sum = 0.0_f32;
        const EPS: f32 = 1e-12;

        for (i, &coeff) in self.voice_coeffs.iter().enumerate() {
            let p = goertzel_power(frame, coeff).max(EPS);
            voice_powers[i] = p;
            voice_sum += p;
            log_sum += p.ln();
        }

        let mut rumble_sum = 0.0_f32;
        for &coeff in &self.rumble_coeffs {
            rumble_sum += goertzel_power(frame, coeff);
        }

        let n_bins = voice_powers.len() as f32;
        let arith_mean = voice_sum / n_bins;
        let geom_mean = (log_sum / n_bins).exp();
        let flatness = (geom_mean / arith_mean.max(EPS)).clamp(0.0, 1.0);
        let voice_ratio = voice_sum / (voice_sum + rumble_sum + EPS);

        // Energy factor ramps smoothly from 0 below `min_rms` toward 1 above `4 * min_rms`.
        let energy_score = ((rms - self.min_rms) / (self.min_rms * 3.0)).clamp(0.0, 1.0);
        // Speech exhibits structured formants (low flatness) and strong voice-band dominance.
        let tonality_score = ((self.max_flatness - flatness) / self.max_flatness).clamp(0.0, 1.0);
        let band_score = ((voice_ratio - 0.55) / 0.35).clamp(0.0, 1.0);

        let raw_prob = (energy_score * (0.45 + 0.55 * tonality_score) * band_score).clamp(0.0, 1.0);

        // Asymmetric attack/release smoothing prevents single-frame glitches without adding lag.
        let alpha = if raw_prob > self.smoothed_prob {
            0.75
        } else {
            0.35
        };
        self.smoothed_prob =
            (alpha * raw_prob + (1.0 - alpha) * self.smoothed_prob).clamp(0.0, 1.0);

        Ok(VadDecision {
            is_speech: self.smoothed_prob >= DEFAULT_VAD_THRESHOLD,
            probability: self.smoothed_prob,
        })
    }

    fn frame_samples(&self) -> usize {
        VAD_FRAME_SAMPLES
    }

    fn reset(&mut self) {
        self.smoothed_prob = 0.0;
    }
}

fn validate_vad_frame(frame: &[f32], expected: usize, context: &'static str) -> AudioResult<()> {
    if frame.len() != expected {
        return Err(AudioError::InvalidFrameLength {
            expected,
            actual: frame.len(),
        });
    }
    if frame.iter().any(|s| !s.is_finite()) {
        return Err(AudioError::NonFiniteSample { context });
    }
    Ok(())
}

fn goertzel_coeffs<const N: usize>(freqs_hz: &[f32; N]) -> [f32; N] {
    let mut coeffs = [0.0_f32; N];
    let sr = TARGET_SAMPLE_RATE_HZ as f32;
    for (dst, &f) in coeffs.iter_mut().zip(freqs_hz.iter()) {
        let omega = 2.0 * std::f32::consts::PI * f / sr;
        *dst = 2.0 * omega.cos();
    }
    coeffs
}

#[inline]
fn goertzel_power(frame: &[f32], coeff: f32) -> f32 {
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    for &sample in frame {
        let s0 = sample + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let norm = (frame.len() as f32) * (frame.len() as f32);
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0) / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthesizes a 16 kHz voiced vowel-like signal (glottal harmonic series shaped by
    /// human vocal-tract formants F1=520 Hz, F2=1350 Hz, F3=2550 Hz with syllabic envelope).
    fn synth_speech_16k(num_samples: usize) -> Vec<f32> {
        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        let f0 = 135.0_f32;
        (0..num_samples)
            .map(|n| {
                let t = n as f32 / sr;
                // Natural pitch contour + syllabic amplitude modulation (~4 Hz).
                let f_inst = f0 * (1.0 + 0.04 * (2.0 * std::f32::consts::PI * 2.5 * t).sin());
                let env = 0.65 + 0.35 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
                let mut acc = 0.0_f32;
                for h in 1..=22 {
                    let freq = f_inst * (h as f32);
                    // Three Gaussian-shaped vocal tract formants around F1, F2, F3.
                    let g1 = (-((freq - 520.0) / 140.0).powi(2)).exp();
                    let g2 = 0.75 * (-((freq - 1_350.0) / 220.0).powi(2)).exp();
                    let g3 = 0.40 * (-((freq - 2_550.0) / 300.0).powi(2)).exp();
                    let gain = (g1 + g2 + g3) / (h as f32).sqrt();
                    acc += gain * (2.0 * std::f32::consts::PI * freq * t).sin();
                }
                (acc * env * 0.22).clamp(-0.95, 0.95)
            })
            .collect()
    }

    fn synth_rumble_16k(num_samples: usize) -> Vec<f32> {
        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        (0..num_samples)
            .map(|n| {
                let t = n as f32 / sr;
                0.20 * (2.0 * std::f32::consts::PI * 55.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 75.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn earshot_and_fallback_vads_validate_frame_length_and_non_finite_samples() {
        let mut earshot = EarshotVad::new();
        let mut fallback = EnergySpectralVad::new();

        for vad in [&mut earshot as &mut dyn VadEngine, &mut fallback] {
            assert_eq!(vad.frame_samples(), 256);

            let short = [0.0_f32; 255];
            assert!(matches!(
                vad.process_frame(&short),
                Err(AudioError::InvalidFrameLength {
                    expected: 256,
                    actual: 255
                })
            ));

            let mut nan_frame = [0.0_f32; 256];
            nan_frame[42] = f32::NAN;
            assert!(matches!(
                vad.process_frame(&nan_frame),
                Err(AudioError::NonFiniteSample { .. })
            ));
        }
    }

    #[test]
    fn earshot_and_fallback_vads_separate_speech_from_silence_and_rumble() -> AudioResult<()> {
        let silence = vec![0.0_f32; VAD_FRAME_SAMPLES * 20];
        let rumble = synth_rumble_16k(VAD_FRAME_SAMPLES * 20);
        let speech = synth_speech_16k(VAD_FRAME_SAMPLES * 30);

        let mut engines: Vec<(&str, Box<dyn VadEngine>)> = vec![
            ("earshot", Box::new(EarshotVad::new())),
            ("energy_spectral", Box::new(EnergySpectralVad::new())),
        ];

        for (name, vad) in &mut engines {
            // Silence must never trigger speech.
            vad.reset();
            let silence_hits = silence
                .as_chunks::<VAD_FRAME_SAMPLES>()
                .0
                .iter()
                .map(|f| vad.process_frame(f))
                .collect::<AudioResult<Vec<_>>>()?
                .into_iter()
                .filter(|d| d.is_speech)
                .count();
            assert_eq!(silence_hits, 0, "{name} triggered on silence");

            // Sub-80 Hz rumble must stay rejected.
            vad.reset();
            let rumble_hits = rumble
                .as_chunks::<VAD_FRAME_SAMPLES>()
                .0
                .iter()
                .map(|f| vad.process_frame(f))
                .collect::<AudioResult<Vec<_>>>()?
                .into_iter()
                .filter(|d| d.is_speech)
                .count();
            assert!(
                rumble_hits <= 2,
                "{name} false-triggered {rumble_hits}/20 frames on sub-80 Hz rumble"
            );

            // Synthetic voiced formant speech must confidently trigger speech detection.
            vad.reset();
            let speech_decisions = speech
                .as_chunks::<VAD_FRAME_SAMPLES>()
                .0
                .iter()
                .map(|f| vad.process_frame(f))
                .collect::<AudioResult<Vec<_>>>()?;
            let speech_hits = speech_decisions.iter().filter(|d| d.is_speech).count();
            assert!(
                speech_hits >= 10,
                "{name} detected only {speech_hits}/30 speech frames (max prob: {:.3})",
                speech_decisions
                    .iter()
                    .map(|d| d.probability)
                    .fold(0.0_f32, f32::max)
            );
        }
        Ok(())
    }

    #[test]
    fn fallback_vad_rejects_flat_white_noise() -> AudioResult<()> {
        let mut vad = EnergySpectralVad::new();
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let mut noise = vec![0.0_f32; VAD_FRAME_SAMPLES * 15];
        for sample in &mut noise {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *sample = (((seed >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0) * 0.08;
        }
        let hits = noise
            .as_chunks::<VAD_FRAME_SAMPLES>()
            .0
            .iter()
            .map(|f| vad.process_frame(f))
            .collect::<AudioResult<Vec<_>>>()?
            .into_iter()
            .filter(|d| d.is_speech)
            .count();
        assert!(
            hits <= 2,
            "fallback VAD false-triggered {hits}/15 frames on flat broadband white noise"
        );
        Ok(())
    }
}
