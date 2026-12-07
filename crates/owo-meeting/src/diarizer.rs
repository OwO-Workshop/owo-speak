//! Local Apple Silicon multi-speaker diarization for Meeting Mode (`Ch1: Others`).
//!
//! Provides:
//! - [`SpeakerDiarizer`] and [`SpeakerEmbedder`] narrow seams (`PROG-038`) with zero network linkage.
//! - [`OnlineSpeakerClusterer`]: deterministic L2-normalized cosine-similarity clustering that
//!   assigns session-scoped `SpeakerLabel::Speaker(1)`, `SpeakerLabel::Speaker(2)`, … and wipes
//!   cached centroids on reset/drop.
//! - [`AcousticSpeakerEmbedder`]: zero-weight, 100% local 16 kHz pitch + log-mel + spectral
//!   voiceprint extractor for offline multi-speaker attribution when no CoreML bundle is installed.
//! - [`NoopDiarizer`]: graceful fallback returning [`SpeakerLabel::Others`].
//! - [`probe_diarizer_bundle`]: fail-closed `.mlmodelc` bundle readiness check for `owo-speak doctor`.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use owo_asr::{ApprovedModelRoot, ModelBundleLimits, validate_mlmodelc_bundle};
use owo_audio::TARGET_SAMPLE_RATE_HZ;
use owo_core::SpeakerLabel;
use zeroize::Zeroizing;

use crate::error::{MeetingError, MeetingResult};

/// Default canonical model identifier for an optional CoreML `.mlmodelc` diarizer bundle.
pub const DEFAULT_DIARIZER_MODEL_ID: &str = "sortformer-diarizer";

/// Default cosine similarity threshold for matching an utterance to an existing speaker cluster.
pub const DEFAULT_DIARIZER_SIMILARITY_THRESHOLD: f32 = 0.80;

/// Default maximum distinct remote speakers tracked in one meeting session.
pub const DEFAULT_DIARIZER_MAX_SPEAKERS: u8 = 16;

/// Hard upper bound on distinct remote speakers tracked in one meeting session.
pub const MAX_DIARIZER_SPEAKERS: u8 = 64;

/// Default minimum utterance duration (ms) required before attempting speaker attribution.
pub const DEFAULT_DIARIZER_MIN_VOICED_MS: u64 = 250;

/// Minimum configurable `min_voiced_ms` (100 ms).
pub const MIN_DIARIZER_VOICED_MS: u64 = 100;

/// Maximum configurable `min_voiced_ms` (30 s, matching the ASR segment cap).
pub const MAX_DIARIZER_VOICED_MS: u64 = 30_000;

/// Default exponential moving-average weight when updating an existing speaker centroid.
pub const DEFAULT_CENTROID_UPDATE_WEIGHT: f32 = 0.25;

/// Validated configuration for local Meeting Mode speaker diarization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiarizerConfig {
    /// Cosine similarity threshold in `(0.0, 1.0)` above which an embedding joins an existing speaker.
    pub similarity_threshold: f32,
    /// Maximum distinct remote speakers (`1..=64`, default `16`) before assigning the closest cluster.
    pub max_speakers: u8,
    /// Minimum remote segment duration in milliseconds (`>= 100 ms`) required to assign a speaker slot.
    pub min_voiced_ms: u64,
    /// Centroid exponential moving-average blend weight in `(0.0, 1.0]` (`0.25` default).
    pub centroid_update_weight: f32,
    /// Opt-in flag to use lightweight zero-weight local acoustic clustering when no CoreML diarizer
    /// bundle is installed. Defaults to `false` (degrades gracefully to [`SpeakerLabel::Others`]).
    pub acoustic_fallback_enabled: bool,
}

impl Default for DiarizerConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: DEFAULT_DIARIZER_SIMILARITY_THRESHOLD,
            max_speakers: DEFAULT_DIARIZER_MAX_SPEAKERS,
            min_voiced_ms: DEFAULT_DIARIZER_MIN_VOICED_MS,
            centroid_update_weight: DEFAULT_CENTROID_UPDATE_WEIGHT,
            acoustic_fallback_enabled: false,
        }
    }
}

impl DiarizerConfig {
    /// Validates diarizer thresholds and speaker bounds fail-closed.
    pub fn validate(&self) -> MeetingResult<()> {
        if !self.similarity_threshold.is_finite()
            || self.similarity_threshold <= 0.0
            || self.similarity_threshold >= 1.0
        {
            return Err(MeetingError::InvalidConfig {
                field: "diarizer.similarity_threshold",
                reason: format!(
                    "{} must be finite and in (0.0, 1.0)",
                    self.similarity_threshold
                ),
            });
        }
        if self.max_speakers == 0 || self.max_speakers > MAX_DIARIZER_SPEAKERS {
            return Err(MeetingError::InvalidConfig {
                field: "diarizer.max_speakers",
                reason: format!(
                    "{} must be in 1..={MAX_DIARIZER_SPEAKERS}",
                    self.max_speakers
                ),
            });
        }
        if !(MIN_DIARIZER_VOICED_MS..=MAX_DIARIZER_VOICED_MS).contains(&self.min_voiced_ms) {
            return Err(MeetingError::InvalidConfig {
                field: "diarizer.min_voiced_ms",
                reason: format!(
                    "{} ms must be in {MIN_DIARIZER_VOICED_MS}..={MAX_DIARIZER_VOICED_MS} ms",
                    self.min_voiced_ms
                ),
            });
        }
        if !self.centroid_update_weight.is_finite()
            || self.centroid_update_weight <= 0.0
            || self.centroid_update_weight > 1.0
        {
            return Err(MeetingError::InvalidConfig {
                field: "diarizer.centroid_update_weight",
                reason: format!(
                    "{} must be finite and in (0.0, 1.0]",
                    self.centroid_update_weight
                ),
            });
        }
        Ok(())
    }
}

/// Narrow seam (`PROG-038`) for local session-scoped speaker attribution on remote (`Ch1`) audio.
///
/// Implementations must be 100% local (zero network), deterministic, and must never persist raw PCM.
pub trait SpeakerDiarizer: Send {
    /// Assigns a consistent session-scoped speaker label (`Speaker(1)`, `Speaker(2)`, …, or
    /// `Others` when diarization is unavailable or the segment is too short/unvoiced).
    fn identify_speaker(
        &mut self,
        samples_16k: &[f32],
        start_ms: u64,
        end_ms: u64,
    ) -> MeetingResult<SpeakerLabel>;

    /// Clears all session-scoped speaker clusters and wipes any cached voiceprint state from RAM.
    fn reset(&mut self);

    /// Short non-PII backend identifier for diagnostics and telemetry.
    fn backend_name(&self) -> &'static str;
}

/// Narrow seam for extracting a fixed-dimension speaker voiceprint embedding from 16 kHz mono PCM.
///
/// Backed either by a CoreML/ANE `.mlmodelc` speaker-embedding bundle, [`AcousticSpeakerEmbedder`],
/// or a deterministic test fixture.
pub trait SpeakerEmbedder: Send {
    /// Extracts an embedding vector for `samples_16k`, or `Ok(None)` if no voiced speech is present.
    fn extract_embedding(&mut self, samples_16k: &[f32]) -> MeetingResult<Option<Vec<f32>>>;

    /// Resets any internal state between sessions.
    fn reset(&mut self) {}

    /// Short non-PII backend identifier.
    fn backend_name(&self) -> &'static str;
}

/// Graceful fallback diarizer that labels every remote segment as [`SpeakerLabel::Others`].
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopDiarizer;

impl SpeakerDiarizer for NoopDiarizer {
    fn identify_speaker(
        &mut self,
        _samples_16k: &[f32],
        _start_ms: u64,
        _end_ms: u64,
    ) -> MeetingResult<SpeakerLabel> {
        Ok(SpeakerLabel::Others)
    }

    fn reset(&mut self) {}

    fn backend_name(&self) -> &'static str {
        "none"
    }
}

/// Session-scoped speaker centroid wiped from RAM on drop/reset via [`Zeroizing`].
struct SpeakerCluster {
    speaker_id: u8,
    centroid: Zeroizing<Vec<f32>>,
}

/// Deterministic online cosine-similarity clusterer assigning `Speaker(1)`, `Speaker(2)`, …
pub struct OnlineSpeakerClusterer {
    config: DiarizerConfig,
    clusters: Vec<SpeakerCluster>,
}

impl OnlineSpeakerClusterer {
    /// Creates a validated online clusterer with empty session state.
    pub fn new(config: DiarizerConfig) -> MeetingResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            clusters: Vec::new(),
        })
    }

    /// Assigns `embedding` to an existing or newly allocated `Speaker(1..=max_speakers)` cluster.
    ///
    /// Returns [`SpeakerLabel::Others`] when `embedding` is empty or has near-zero norm. Fails on
    /// non-finite values or mismatched embedding dimensionality across calls.
    pub fn assign(&mut self, embedding: &[f32]) -> MeetingResult<SpeakerLabel> {
        if embedding.is_empty() {
            return Ok(SpeakerLabel::Others);
        }
        let Some(normed) = l2_normalize(embedding)? else {
            return Ok(SpeakerLabel::Others);
        };

        if let Some(first) = self.clusters.first()
            && first.centroid.len() != normed.len()
        {
            return Err(MeetingError::InvalidConfig {
                field: "diarizer.embedding_dim",
                reason: format!(
                    "embedding length {} does not match session dimension {}",
                    normed.len(),
                    first.centroid.len()
                ),
            });
        }

        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, cluster) in self.clusters.iter().enumerate() {
            let sim = dot_product(&cluster.centroid, &normed);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx
            && best_sim >= self.config.similarity_threshold
        {
            let cluster = &mut self.clusters[idx];
            update_centroid_ema(
                &mut cluster.centroid,
                &normed,
                self.config.centroid_update_weight,
            );
            return Ok(SpeakerLabel::Speaker(cluster.speaker_id));
        }

        if self.clusters.len() < usize::from(self.config.max_speakers) {
            let speaker_id = u8::try_from(self.clusters.len() + 1).map_err(|_| {
                MeetingError::ArithmeticOverflow {
                    context: "OnlineSpeakerClusterer::assign",
                }
            })?;
            self.clusters.push(SpeakerCluster {
                speaker_id,
                centroid: normed,
            });
            return Ok(SpeakerLabel::Speaker(speaker_id));
        }

        if let Some(idx) = best_idx {
            return Ok(SpeakerLabel::Speaker(self.clusters[idx].speaker_id));
        }

        Ok(SpeakerLabel::Others)
    }

    /// Number of distinct speakers observed so far in this session.
    #[must_use]
    pub fn speaker_count(&self) -> usize {
        self.clusters.len()
    }

    /// Wipes all cached speaker centroids from RAM.
    pub fn reset(&mut self) {
        self.clusters.clear();
    }
}

/// Composes any [`SpeakerEmbedder`] with [`OnlineSpeakerClusterer`] to implement [`SpeakerDiarizer`].
pub struct EmbeddingSpeakerDiarizer<E: SpeakerEmbedder> {
    embedder: E,
    clusterer: OnlineSpeakerClusterer,
    min_voiced_samples: usize,
}

impl<E: SpeakerEmbedder> EmbeddingSpeakerDiarizer<E> {
    /// Builds a diarizer pairing `embedder` with an online clusterer configured by `config`.
    pub fn new(embedder: E, config: DiarizerConfig) -> MeetingResult<Self> {
        let clusterer = OnlineSpeakerClusterer::new(config)?;
        let scaled = config
            .min_voiced_ms
            .checked_mul(u64::from(TARGET_SAMPLE_RATE_HZ))
            .ok_or(MeetingError::ArithmeticOverflow {
                context: "EmbeddingSpeakerDiarizer::new",
            })?;
        let min_voiced_samples =
            usize::try_from(scaled / 1_000).map_err(|_| MeetingError::ArithmeticOverflow {
                context: "EmbeddingSpeakerDiarizer::new",
            })?;
        Ok(Self {
            embedder,
            clusterer,
            min_voiced_samples,
        })
    }

    /// Number of distinct remote speakers discovered in the current session.
    #[must_use]
    pub fn speaker_count(&self) -> usize {
        self.clusterer.speaker_count()
    }
}

impl<E: SpeakerEmbedder> SpeakerDiarizer for EmbeddingSpeakerDiarizer<E> {
    fn identify_speaker(
        &mut self,
        samples_16k: &[f32],
        _start_ms: u64,
        _end_ms: u64,
    ) -> MeetingResult<SpeakerLabel> {
        if samples_16k.len() < self.min_voiced_samples {
            return Ok(SpeakerLabel::Others);
        }
        let Some(embedding) = self.embedder.extract_embedding(samples_16k)? else {
            return Ok(SpeakerLabel::Others);
        };
        let embedding = Zeroizing::new(embedding);
        self.clusterer.assign(&embedding)
    }

    fn reset(&mut self) {
        self.clusterer.reset();
        self.embedder.reset();
    }

    fn backend_name(&self) -> &'static str {
        self.embedder.backend_name()
    }
}

/// Zero-weight local acoustic voiceprint embedder over 16 kHz mono PCM.
///
/// Extracts a compact 16-dimensional speaker-discriminative vector combining fundamental pitch
/// (`F0` via normalized autocorrelation), harmonicity, 12 log-spaced spectral band energies
/// spanning `120 Hz..=6400 Hz`, spectral centroid, and zero-crossing rate across voiced frames.
#[derive(Debug, Default, Clone, Copy)]
pub struct AcousticSpeakerEmbedder;

/// Log-spaced center frequencies (Hz) spanning speech fundamental & formant bands (`120..=6400 Hz`).
const ACOUSTIC_BAND_CENTERS_HZ: [f32; 12] = [
    120.0, 175.0, 255.0, 370.0, 540.0, 780.0, 1130.0, 1640.0, 2380.0, 3450.0, 4800.0, 6400.0,
];

/// Frame length (32 ms @ 16 kHz) for acoustic voiceprint analysis.
const ACOUSTIC_FRAME_LEN: usize = 512;

/// Frame hop (16 ms @ 16 kHz) for acoustic voiceprint analysis.
const ACOUSTIC_FRAME_HOP: usize = 256;

/// Minimum RMS energy for a frame to count as voiced speech.
const ACOUSTIC_VOICED_RMS_FLOOR: f32 = 0.01;

impl SpeakerEmbedder for AcousticSpeakerEmbedder {
    fn extract_embedding(&mut self, samples_16k: &[f32]) -> MeetingResult<Option<Vec<f32>>> {
        if samples_16k.iter().any(|s| !s.is_finite()) {
            return Err(MeetingError::NonFiniteSample {
                context: "AcousticSpeakerEmbedder::extract_embedding",
            });
        }
        if samples_16k.len() < ACOUSTIC_FRAME_LEN {
            return Ok(None);
        }

        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        let mut band_acc = [0.0_f32; ACOUSTIC_BAND_CENTERS_HZ.len()];
        let mut f0_acc = 0.0_f32;
        let mut harm_acc = 0.0_f32;
        let mut centroid_acc = 0.0_f32;
        let mut zcr_acc = 0.0_f32;
        let mut voiced_frames = 0_usize;

        let mut start = 0_usize;
        while start + ACOUSTIC_FRAME_LEN <= samples_16k.len() {
            let frame = &samples_16k[start..start + ACOUSTIC_FRAME_LEN];
            start += ACOUSTIC_FRAME_HOP;

            let rms = frame_rms(frame);
            if rms < ACOUSTIC_VOICED_RMS_FLOOR {
                continue;
            }

            let (f0_hz, harmonicity) = estimate_pitch_autocorr(frame, sr);
            let mut total_band_energy = 1e-12_f32;
            let mut weighted_freq = 0.0_f32;

            for (i, &freq_hz) in ACOUSTIC_BAND_CENTERS_HZ.iter().enumerate() {
                let mag = goertzel_magnitude(frame, freq_hz, sr);
                let log_mag = (1.0 + mag / (rms * (ACOUSTIC_FRAME_LEN as f32) + 1e-6)).ln();
                band_acc[i] += log_mag;
                total_band_energy += mag;
                weighted_freq += freq_hz * mag;
            }

            f0_acc += (f0_hz.max(60.0) / 60.0).log2();
            harm_acc += harmonicity;
            centroid_acc += (weighted_freq / total_band_energy) / (sr * 0.5);
            zcr_acc += zero_crossing_rate(frame);
            voiced_frames += 1;
        }

        if voiced_frames == 0 {
            return Ok(None);
        }

        let inv = 1.0 / (voiced_frames as f32);
        let mean_band: f32 =
            band_acc.iter().map(|v| v * inv).sum::<f32>() / (ACOUSTIC_BAND_CENTERS_HZ.len() as f32);

        let mut features = Vec::with_capacity(ACOUSTIC_BAND_CENTERS_HZ.len() + 4);
        features.push((f0_acc * inv - 1.5) * 1.4);
        features.push((harm_acc * inv - 0.5) * 0.8);
        features.push((centroid_acc * inv - 0.2) * 2.0);
        features.push((zcr_acc * inv - 0.1) * 2.0);
        for &b in &band_acc {
            features.push((b * inv - mean_band) * 2.5);
        }

        Ok(Some(features))
    }

    fn backend_name(&self) -> &'static str {
        "acoustic-cluster"
    }
}

/// Convenience alias for the zero-weight local acoustic multi-speaker diarizer.
pub type AcousticSpeakerDiarizer = EmbeddingSpeakerDiarizer<AcousticSpeakerEmbedder>;

/// Constructs an [`AcousticSpeakerDiarizer`] from `config`.
pub fn new_acoustic_diarizer(config: DiarizerConfig) -> MeetingResult<AcousticSpeakerDiarizer> {
    EmbeddingSpeakerDiarizer::new(AcousticSpeakerEmbedder, config)
}

/// Non-PII readiness status reported by [`probe_diarizer_bundle`] for `owo-speak doctor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiarizerProbeStatus {
    /// Requested canonical diarizer model ID (e.g. `sortformer-diarizer`).
    pub model_id: String,
    /// Validated `.mlmodelc` bundle path when installed and verified on disk.
    pub bundle_path: Option<PathBuf>,
    /// `true` when a valid local `.mlmodelc` diarizer bundle is ready for CoreML/ANE loading.
    pub ready: bool,
    /// Human-readable explanation when degrading gracefully to `Others` / acoustic fallback.
    pub fallback_reason: Option<String>,
}

/// Probes `models_dir` for a precompiled `<model_id>.mlmodelc` diarizer bundle fail-closed.
///
/// Reuses `owo_asr::validate_mlmodelc_bundle` so symlinks, `/tmp` paths, `..` traversal, and
/// pickle artifacts are rejected identically to Parakeet TDT ASR bundles.
#[must_use]
pub fn probe_diarizer_bundle(models_dir: Option<&Path>, model_id: &str) -> DiarizerProbeStatus {
    let Some(dir) = models_dir else {
        return DiarizerProbeStatus {
            model_id: model_id.to_owned(),
            bundle_path: None,
            ready: false,
            fallback_reason: Some(
                "no local models directory configured; Meeting Mode degrades to Others".to_owned(),
            ),
        };
    };

    let rel = PathBuf::from(format!("{model_id}.mlmodelc"));
    let candidate = dir.join(&rel);
    if !candidate.exists() && candidate.symlink_metadata().is_err() {
        return DiarizerProbeStatus {
            model_id: model_id.to_owned(),
            bundle_path: None,
            ready: false,
            fallback_reason: Some(format!(
                "optional diarizer bundle `{model_id}.mlmodelc` not installed in {} (degrades gracefully to Others; optional local acoustic clustering available)",
                dir.display()
            )),
        };
    }

    let approved_root = ApprovedModelRoot::SecurityScopedDirectory(dir.to_path_buf());
    match validate_mlmodelc_bundle(&approved_root, &rel, &ModelBundleLimits::default()) {
        Ok(validated) => DiarizerProbeStatus {
            model_id: model_id.to_owned(),
            bundle_path: Some(validated.canonical_path),
            ready: true,
            fallback_reason: None,
        },
        Err(err) => DiarizerProbeStatus {
            model_id: model_id.to_owned(),
            bundle_path: None,
            ready: false,
            fallback_reason: Some(format!(
                "diarizer bundle `{model_id}.mlmodelc` rejected ({err}); degrading to Others"
            )),
        },
    }
}

/// L2-normalizes `vec` into a zeroizing unit vector, returning `Ok(None)` for near-zero vectors
/// and `MeetingError::NonFiniteSample` if any element is NaN or infinite.
fn l2_normalize(vec: &[f32]) -> MeetingResult<Option<Zeroizing<Vec<f32>>>> {
    let mut sum_sq = 0.0_f64;
    for &v in vec {
        if !v.is_finite() {
            return Err(MeetingError::NonFiniteSample {
                context: "OnlineSpeakerClusterer::l2_normalize",
            });
        }
        sum_sq += f64::from(v) * f64::from(v);
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Ok(None);
    }
    let normed: Vec<f32> = vec.iter().map(|&v| (f64::from(v) / norm) as f32).collect();
    Ok(Some(Zeroizing::new(normed)))
}

/// Computes the dot product of two equal-length unit embeddings (cosine similarity).
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<f32>()
}

/// Blends `sample` into `centroid` with EMA weight `alpha` and re-normalizes in place; leaves
/// `centroid` unchanged if the blended vector collapses near zero.
fn update_centroid_ema(centroid: &mut [f32], sample: &[f32], alpha: f32) {
    let keep = f64::from(1.0 - alpha);
    let alpha_f64 = f64::from(alpha);
    let mut next = Zeroizing::new(Vec::with_capacity(centroid.len()));
    let mut sum_sq = 0.0_f64;
    for (&c, &s) in centroid.iter().zip(sample.iter()) {
        let updated = keep * f64::from(c) + alpha_f64 * f64::from(s);
        next.push(updated);
        sum_sq += updated * updated;
    }
    let norm = sum_sq.sqrt();
    if norm.is_finite() && norm > 1e-12 {
        for (dst, &val) in centroid.iter_mut().zip(next.iter()) {
            *dst = (val / norm) as f32;
        }
    }
}

/// Returns the root-mean-square amplitude of `frame` (or `0.0` when empty).
fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (frame.len() as f64)).sqrt() as f32
}

/// Returns the fraction of adjacent sample pairs in `frame` that cross zero.
fn zero_crossing_rate(frame: &[f32]) -> f32 {
    if frame.len() < 2 {
        return 0.0;
    }
    let crossings = frame
        .windows(2)
        .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
        .count();
    (crossings as f32) / ((frame.len() - 1) as f32)
}

/// Computes the Hann-windowed Goertzel spectral magnitude at `freq_hz` for `frame`.
fn goertzel_magnitude(frame: &[f32], freq_hz: f32, sample_rate_hz: f32) -> f32 {
    let omega = 2.0 * PI * freq_hz / sample_rate_hz;
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0_f32;
    let mut s_prev2 = 0.0_f32;
    for (i, &sample) in frame.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / ((frame.len() - 1) as f32)).cos());
        let s = sample * w + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    let power = (s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2).max(0.0);
    power.sqrt()
}

/// Estimates fundamental pitch (Hz, bounded to 70–420 Hz) and normalized autocorrelation
/// periodicity (`0.0..=1.0`) for `frame`; returns `(150.0, 0.0)` for silent frames.
fn estimate_pitch_autocorr(frame: &[f32], sample_rate_hz: f32) -> (f32, f32) {
    let min_lag = ((sample_rate_hz / 420.0).floor() as usize).max(1);
    let max_lag = ((sample_rate_hz / 70.0).ceil() as usize).min(frame.len() / 2);

    let energy: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    if !energy.is_finite() || energy <= 1e-12 {
        return (150.0, 0.0);
    }

    let mut best_lag = min_lag;
    let mut best_corr = 0.0_f64;
    for lag in min_lag..=max_lag {
        let mut dot = 0.0_f64;
        let mut e0 = 0.0_f64;
        let mut e1 = 0.0_f64;
        let len = frame.len() - lag;
        for i in 0..len {
            let a = f64::from(frame[i]);
            let b = f64::from(frame[i + lag]);
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let denom = (e0 * e1).sqrt();
        if denom.is_finite() && denom > 1e-12 {
            let corr = dot / denom;
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
    }

    let f0 = sample_rate_hz / (best_lag as f32);
    (f0, (best_corr as f32).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static PROBE_TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn synth_voice_16k(num_samples: usize, f0: f32, f1: f32, f2: f32) -> Vec<f32> {
        let sr = TARGET_SAMPLE_RATE_HZ as f32;
        (0..num_samples)
            .map(|n| {
                let t = (n as f32) / sr;
                let f_inst = f0 * (1.0 + 0.02 * (2.0 * PI * 3.0 * t).sin());
                let mut acc = 0.0_f32;
                for h in 1..=16 {
                    let freq = f_inst * (h as f32);
                    let g1 = (-((freq - f1) / 140.0).powi(2)).exp();
                    let g2 = 0.8 * (-((freq - f2) / 220.0).powi(2)).exp();
                    let gain = (g1 + g2) / (h as f32).sqrt();
                    acc += gain * (2.0 * PI * freq * t).sin();
                }
                (acc * 0.45).clamp(-0.95, 0.95)
            })
            .collect()
    }

    #[test]
    fn diarizer_config_validation_rejects_out_of_bounds_values() {
        assert!(DiarizerConfig::default().validate().is_ok());

        let bad_sim = DiarizerConfig {
            similarity_threshold: 1.0,
            ..DiarizerConfig::default()
        };
        assert!(bad_sim.validate().is_err());

        let bad_speakers = DiarizerConfig {
            max_speakers: 0,
            ..DiarizerConfig::default()
        };
        assert!(bad_speakers.validate().is_err());

        let bad_voiced = DiarizerConfig {
            min_voiced_ms: 50,
            ..DiarizerConfig::default()
        };
        assert!(bad_voiced.validate().is_err());

        let too_long_voiced = DiarizerConfig {
            min_voiced_ms: MAX_DIARIZER_VOICED_MS + 1,
            ..DiarizerConfig::default()
        };
        assert!(too_long_voiced.validate().is_err());

        let bad_weight = DiarizerConfig {
            centroid_update_weight: 0.0,
            ..DiarizerConfig::default()
        };
        assert!(bad_weight.validate().is_err());
    }

    #[test]
    fn online_clusterer_assigns_consistent_speaker_slots_and_respects_cap() -> MeetingResult<()> {
        let cfg = DiarizerConfig {
            similarity_threshold: 0.85,
            max_speakers: 3,
            ..DiarizerConfig::default()
        };
        let mut clusterer = OnlineSpeakerClusterer::new(cfg)?;

        assert_eq!(
            clusterer.assign(&[1.0, 0.0, 0.0])?,
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            clusterer.assign(&[0.0, 1.0, 0.0])?,
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(
            clusterer.assign(&[0.0, 0.0, 1.0])?,
            SpeakerLabel::Speaker(3)
        );

        assert_eq!(
            clusterer.assign(&[0.98, 0.15, 0.0])?,
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            clusterer.assign(&[0.05, 0.99, 0.05])?,
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(clusterer.speaker_count(), 3);

        let capped = clusterer.assign(&[0.2, 0.2, 0.95])?;
        assert_eq!(capped, SpeakerLabel::Speaker(3));
        assert_eq!(clusterer.speaker_count(), 3);

        assert_eq!(clusterer.assign(&[0.0, 0.0, 0.0])?, SpeakerLabel::Others);
        assert!(clusterer.assign(&[f32::NAN, 1.0, 0.0]).is_err());

        clusterer.reset();
        assert_eq!(clusterer.speaker_count(), 0);
        Ok(())
    }

    #[test]
    fn acoustic_diarizer_separates_three_distinct_speakers_consistently() -> MeetingResult<()> {
        let mut diarizer = new_acoustic_diarizer(DiarizerConfig::default())?;

        let spk_a_1 = synth_voice_16k(12_800, 105.0, 420.0, 1_100.0);
        let spk_b_1 = synth_voice_16k(12_800, 195.0, 720.0, 1_850.0);
        let spk_c_1 = synth_voice_16k(12_800, 295.0, 950.0, 2_600.0);
        let spk_a_2 = synth_voice_16k(11_200, 108.0, 430.0, 1_120.0);
        let spk_b_2 = synth_voice_16k(11_200, 192.0, 710.0, 1_830.0);

        assert_eq!(
            diarizer.identify_speaker(&spk_a_1, 0, 800)?,
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            diarizer.identify_speaker(&spk_b_1, 1_000, 1_800)?,
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(
            diarizer.identify_speaker(&spk_c_1, 2_000, 2_800)?,
            SpeakerLabel::Speaker(3)
        );
        assert_eq!(
            diarizer.identify_speaker(&spk_a_2, 3_000, 3_700)?,
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            diarizer.identify_speaker(&spk_b_2, 4_000, 4_700)?,
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(diarizer.speaker_count(), 3);

        assert_eq!(
            diarizer.identify_speaker(&vec![0.0_f32; 8_000], 5_000, 5_500)?,
            SpeakerLabel::Others
        );
        assert_eq!(
            diarizer.identify_speaker(&spk_a_1[..1_000], 5_500, 5_560)?,
            SpeakerLabel::Others
        );
        Ok(())
    }

    #[test]
    fn noop_diarizer_falls_back_to_others() -> MeetingResult<()> {
        let mut diarizer = NoopDiarizer;
        let audio = synth_voice_16k(8_000, 150.0, 500.0, 1_400.0);
        assert_eq!(
            diarizer.identify_speaker(&audio, 0, 500)?,
            SpeakerLabel::Others
        );
        assert_eq!(diarizer.backend_name(), "none");
        Ok(())
    }

    #[test]
    fn probe_diarizer_bundle_handles_missing_valid_and_symlink_bundles()
    -> Result<(), Box<dyn std::error::Error>> {
        let raw_base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tmp")
            .join(format!(
                "owo-diarizer-probe-{}-{}",
                std::process::id(),
                PROBE_TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
        if raw_base.exists() {
            fs::remove_dir_all(&raw_base)?;
        }
        fs::create_dir_all(&raw_base)?;
        let base = fs::canonicalize(&raw_base)?;

        let missing = probe_diarizer_bundle(Some(&base), DEFAULT_DIARIZER_MODEL_ID);
        assert!(!missing.ready);
        assert!(missing.bundle_path.is_none());
        assert!(missing.fallback_reason.is_some());

        let bundle = base.join(format!("{DEFAULT_DIARIZER_MODEL_ID}.mlmodelc"));
        fs::create_dir_all(&bundle)?;
        fs::write(bundle.join("coremldata.bin"), b"compiled-coreml-data")?;
        let ok = probe_diarizer_bundle(Some(&base), DEFAULT_DIARIZER_MODEL_ID);
        assert!(ok.ready);
        assert!(ok.bundle_path.is_some());
        assert!(ok.fallback_reason.is_none());

        let target = base.join("real-target");
        fs::create_dir_all(&target)?;
        fs::write(target.join("coremldata.bin"), b"compiled-coreml-data")?;
        let link = base.join("symlink-diarizer.mlmodelc");
        symlink(&target, &link)?;
        let rejected = probe_diarizer_bundle(Some(&base), "symlink-diarizer");
        assert!(!rejected.ready);
        assert!(rejected.fallback_reason.is_some());

        fs::remove_dir_all(&base)?;
        Ok(())
    }
}
