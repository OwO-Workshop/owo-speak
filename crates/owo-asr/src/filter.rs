//! Pre-ASR silence/non-speech gating and post-ASR Bag-of-Hallucinations & repetition-loop suppression.

use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use owo_audio::{peak_magnitude_safe, rms_safe};
use owo_core::SensitiveText;
use zeroize::Zeroizing;

use crate::error::{AsrError, AsrResult};
use crate::types::{
    AsrSegment, AsrTranscript, FilterDiagnosticFlag, WordSpan, samples_to_duration_ms,
};

/// Default minimum fraction of VAD-active speech frames required before invoking ASR (`8%`).
pub const DEFAULT_MIN_SPEECH_RATIO: f32 = 0.08;

/// Default minimum voiced-frame RMS amplitude floor (~`-50 dBFS`) required to pass pre-ASR silence gate.
pub const DEFAULT_MIN_RMS_FLOOR: f32 = 0.003;

/// Default minimum cumulative speech duration (`48 ms`, 3 × 16 ms frames) to reject clicks/taps
/// while preserving crisp short monosyllabic utterances.
pub const DEFAULT_MIN_SPEECH_MS: u64 = 48;

/// Default short-clip duration ceiling (`4_000 ms`) where standalone ambiguous BoH phrases are gated.
pub const DEFAULT_SHORT_CLIP_GATE_MS: u64 = 4_000;

/// Default speech ratio below which ambiguous standalone BoH phrases are treated as hallucinations.
pub const DEFAULT_LOW_SPEECH_RATIO_GATE: f32 = 0.35;

/// Default minimum segment confidence below which low-speech/BoH outputs are suppressed.
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.25;

/// Default consecutive n-gram (`n >= 3`) repeat threshold matching `owo-eval` S2 (`3`).
pub const DEFAULT_MAX_TRIGRAM_REPEATS: usize = 3;

/// Default single-word / bigram consecutive runaway repeat threshold (`5`).
pub const DEFAULT_MAX_SHORT_NGRAM_REPEATS: usize = 5;

/// Default zlib compression ratio ceiling (`2.4`) matching `owo-eval` S2.
pub const DEFAULT_MAX_COMPRESSION_RATIO: f64 = 2.4;

/// Minimum UTF-8 byte length (`48` bytes) before zlib compression-ratio loop checks apply.
pub const DEFAULT_MIN_COMPRESSION_BYTES: usize = 48;

/// Maximum n-gram phrase length (in words) checked for consecutive decoder repetition loops.
const MAX_LOOP_NGRAM_WORDS: usize = 16;

/// Unambiguous subtitle/caption metadata hallucinations suppressed wherever they appear.
const UNAMBIGUOUS_BOH_SUBSTRINGS: &[&str] = &[
    "subtitles by",
    "subtitles provided by",
    "amara.org",
    "captioned by",
    "transcribed by",
    "mbc 뉴스",
];

/// Curated Whisper/ASR Bag-of-Hallucinations outro phrases (Barański et al., arXiv:2501.11378).
/// Matched against whole short/standalone segments so real sentences containing these words pass.
const STANDALONE_OUTRO_BOH: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subscribe",
    "all rights reserved",
    "copyright",
];

/// Ambiguous short phrases Parakeet/Whisper frequently hallucinate on silence/non-speech audio.
/// Gated on short/low-speech or low-confidence acoustic signals to avoid false drops in speech.
const ACOUSTIC_GATED_BOH: &[&str] = &[
    "thank you",
    "thanks",
    "bye",
    "you",
    "goodbye",
    "thank you so much",
    "mm-hmm",
    "mm hmm",
    "mhm",
    "uh-huh",
    "uh huh",
];

/// Non-speech bracketed or symbolic phantom tokens emitted by ASR models on noise.
const PHANTOM_MARKER_TOKENS: &[&str] = &[
    "[blank_audio]",
    "[music]",
    "[applause]",
    "[silence]",
    "[inaudible]",
    "[laughter]",
    "[noise]",
    "(music)",
    "(applause)",
    "(silence)",
    "(inaudible)",
    "♪",
    "♫",
];

/// Acoustic summary of an audio segment evaluated by [`HallucinationFilter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticSummary {
    /// Total frames observed in this segment.
    pub total_frames: usize,
    /// Number of frames flagged as speech by VAD.
    pub speech_frames: usize,
    /// Segment RMS amplitude across all samples.
    pub rms: f32,
    /// RMS amplitude computed strictly over VAD-active voiced frames so leading pre-speech
    /// lookback and trailing silence padding do not dilute quiet speech energy.
    pub voiced_rms: f32,
    /// Peak absolute sample amplitude across all samples.
    pub peak: f32,
    /// Total segment duration in milliseconds.
    pub duration_ms: u64,
    /// Cumulative VAD-active speech duration in milliseconds.
    pub speech_duration_ms: u64,
}

impl AcousticSummary {
    /// Computes an [`AcousticSummary`] from raw 16 kHz samples and VAD frame counts.
    #[must_use]
    pub fn from_samples(
        samples_16k: &[f32],
        total_frames: usize,
        speech_frames: usize,
        speech_duration_ms: u64,
    ) -> Self {
        let clamped_speech = speech_frames.min(total_frames);
        let rms = rms_safe(samples_16k);
        let voiced_rms = if clamped_speech > 0 { rms } else { 0.0 };
        Self {
            total_frames,
            speech_frames: clamped_speech,
            rms,
            voiced_rms,
            peak: peak_magnitude_safe(samples_16k),
            duration_ms: samples_to_duration_ms(samples_16k.len()),
            speech_duration_ms,
        }
    }

    /// Computes an [`AcousticSummary`] from raw 16 kHz samples paired with an explicit
    /// voiced-only RMS amplitude computed across VAD-active speech frames.
    #[must_use]
    pub fn from_samples_with_voiced_rms(
        samples_16k: &[f32],
        voiced_rms: f32,
        total_frames: usize,
        speech_frames: usize,
        speech_duration_ms: u64,
    ) -> Self {
        let clamped_speech = speech_frames.min(total_frames);
        Self {
            total_frames,
            speech_frames: clamped_speech,
            rms: rms_safe(samples_16k),
            voiced_rms: if clamped_speech > 0 { voiced_rms } else { 0.0 },
            peak: peak_magnitude_safe(samples_16k),
            duration_ms: samples_to_duration_ms(samples_16k.len()),
            speech_duration_ms,
        }
    }

    /// Fraction of frames marked as active speech in `0.0..=1.0`.
    #[must_use]
    pub fn speech_ratio(&self) -> f32 {
        if self.total_frames == 0 {
            return 0.0;
        }
        (self.speech_frames as f32) / (self.total_frames as f32)
    }
}

/// Validated thresholds controlling pre-ASR and post-ASR hallucination filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct HallucinationFilterConfig {
    /// Minimum VAD speech-frame ratio (`0.0..=1.0`) to pass pre-ASR gate.
    pub min_speech_ratio: f32,
    /// Minimum RMS amplitude floor to pass pre-ASR gate.
    pub min_rms_floor: f32,
    /// Minimum cumulative speech milliseconds to pass pre-ASR gate.
    pub min_speech_ms: u64,
    /// Maximum duration (ms) for short-clip acoustic gating of ambiguous standalone BoH phrases.
    pub short_clip_gate_ms: u64,
    /// Speech ratio below which ambiguous standalone BoH phrases are treated as hallucinations.
    pub low_speech_ratio_gate: f32,
    /// Minimum average confidence floor for low-speech/BoH suppression.
    pub min_confidence: f32,
    /// Consecutive 3+ word n-gram repeat count triggering loop truncation/suppression.
    pub max_trigram_repeats: usize,
    /// Consecutive 1-2 word n-gram repeat count triggering runaway loop truncation.
    pub max_short_ngram_repeats: usize,
    /// Zlib compression ratio ceiling (`raw_len / compressed_len`) for loop detection.
    pub max_compression_ratio: f64,
    /// Minimum UTF-8 byte length before zlib compression ratio checks apply.
    pub min_compression_bytes: usize,
}

impl Default for HallucinationFilterConfig {
    fn default() -> Self {
        Self {
            min_speech_ratio: DEFAULT_MIN_SPEECH_RATIO,
            min_rms_floor: DEFAULT_MIN_RMS_FLOOR,
            min_speech_ms: DEFAULT_MIN_SPEECH_MS,
            short_clip_gate_ms: DEFAULT_SHORT_CLIP_GATE_MS,
            low_speech_ratio_gate: DEFAULT_LOW_SPEECH_RATIO_GATE,
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            max_trigram_repeats: DEFAULT_MAX_TRIGRAM_REPEATS,
            max_short_ngram_repeats: DEFAULT_MAX_SHORT_NGRAM_REPEATS,
            max_compression_ratio: DEFAULT_MAX_COMPRESSION_RATIO,
            min_compression_bytes: DEFAULT_MIN_COMPRESSION_BYTES,
        }
    }
}

impl HallucinationFilterConfig {
    /// Validates all filter thresholds before constructing [`HallucinationFilter`] (`PROG-075`).
    pub fn validate(&self) -> AsrResult<()> {
        if !self.min_speech_ratio.is_finite() || !(0.0..=1.0).contains(&self.min_speech_ratio) {
            return Err(AsrError::InvalidConfig {
                field: "min_speech_ratio",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        if !self.min_rms_floor.is_finite() || self.min_rms_floor < 0.0 {
            return Err(AsrError::InvalidConfig {
                field: "min_rms_floor",
                reason: "must be finite and >= 0.0".to_owned(),
            });
        }
        if !self.low_speech_ratio_gate.is_finite()
            || !(0.0..=1.0).contains(&self.low_speech_ratio_gate)
        {
            return Err(AsrError::InvalidConfig {
                field: "low_speech_ratio_gate",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        if !self.min_confidence.is_finite() || !(0.0..=1.0).contains(&self.min_confidence) {
            return Err(AsrError::InvalidConfig {
                field: "min_confidence",
                reason: "must be finite and in 0.0..=1.0".to_owned(),
            });
        }
        if self.max_trigram_repeats < 2 {
            return Err(AsrError::InvalidConfig {
                field: "max_trigram_repeats",
                reason: "must be >= 2".to_owned(),
            });
        }
        if self.max_short_ngram_repeats < 3 {
            return Err(AsrError::InvalidConfig {
                field: "max_short_ngram_repeats",
                reason: "must be >= 3".to_owned(),
            });
        }
        if !self.max_compression_ratio.is_finite() || self.max_compression_ratio <= 1.0 {
            return Err(AsrError::InvalidConfig {
                field: "max_compression_ratio",
                reason: "must be finite and > 1.0".to_owned(),
            });
        }
        Ok(())
    }
}

/// Decision returned by [`HallucinationFilter::check_pre_asr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreAsrGateDecision {
    /// Audio contains sufficient speech energy and VAD activity to run ASR.
    Allow,
    /// Audio is silence or non-speech noise; short-circuit immediately with empty output.
    Suppress(FilterDiagnosticFlag),
}

/// Pre-ASR silence/non-speech gate and post-ASR Bag-of-Hallucinations & repetition-loop suppressor.
#[derive(Debug, Clone, Default)]
pub struct HallucinationFilter {
    config: HallucinationFilterConfig,
}

impl HallucinationFilter {
    /// Creates a validated [`HallucinationFilter`].
    pub fn new(config: HallucinationFilterConfig) -> AsrResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active filter configuration.
    #[must_use]
    pub fn config(&self) -> &HallucinationFilterConfig {
        &self.config
    }

    /// Evaluates whether an audio segment should bypass ASR entirely as silence/non-speech.
    ///
    /// Guarantees 0.0% emitted text on pure silence, sub-RMS-floor ambient hum, and brief
    /// non-speech transients (such as keyboard taps or breathing).
    #[must_use]
    pub fn check_pre_asr(&self, acoustic: &AcousticSummary) -> PreAsrGateDecision {
        if acoustic.total_frames == 0
            || acoustic.speech_frames == 0
            || !acoustic.voiced_rms.is_finite()
            || acoustic.voiced_rms < self.config.min_rms_floor
        {
            return PreAsrGateDecision::Suppress(FilterDiagnosticFlag::SilenceGated);
        }
        if acoustic.speech_ratio() < self.config.min_speech_ratio
            || acoustic.speech_duration_ms < self.config.min_speech_ms
        {
            return PreAsrGateDecision::Suppress(FilterDiagnosticFlag::NonSpeechGated);
        }
        PreAsrGateDecision::Allow
    }

    /// Filters a raw backend [`AsrTranscript`], stripping or suppressing BoH phrases,
    /// bracketed non-speech tokens, punctuation-only phantoms, and repetition loops.
    #[must_use]
    pub fn filter_transcript(
        &self,
        mut transcript: AsrTranscript,
        acoustic: &AcousticSummary,
    ) -> AsrTranscript {
        let initial_non_empty = !transcript.is_empty();
        let mut kept_segments = Vec::with_capacity(transcript.segments.len());
        let mut flags = std::mem::take(&mut transcript.metrics.diagnostic_flags);

        for segment in transcript.segments.drain(..) {
            if let Some(clean_seg) = self.filter_segment(segment, acoustic, &mut flags) {
                kept_segments.push(clean_seg);
            }
        }

        if initial_non_empty && kept_segments.is_empty() {
            transcript.metrics.clauses_suppressed =
                transcript.metrics.clauses_suppressed.saturating_add(1);
        }
        dedup_flags(&mut flags);
        transcript.segments = kept_segments;
        transcript.metrics.diagnostic_flags = flags;
        transcript
    }

    fn filter_segment(
        &self,
        mut segment: AsrSegment,
        acoustic: &AcousticSummary,
        flags: &mut Vec<FilterDiagnosticFlag>,
    ) -> Option<AsrSegment> {
        let raw_text = Zeroizing::new(segment.text.expose().trim().to_owned());
        if raw_text.is_empty() {
            return None;
        }

        // 1. Strip bracketed non-speech phantom tokens ([BLANK_AUDIO], [MUSIC], etc.).
        let (stripped_raw, stripped_any) = strip_phantom_markers(raw_text.as_str());
        let stripped_text = Zeroizing::new(stripped_raw);
        if stripped_any {
            flags.push(FilterDiagnosticFlag::ArtifactTokenStripped);
        }
        if stripped_text.is_empty() || !stripped_text.chars().any(char::is_alphanumeric) {
            flags.push(FilterDiagnosticFlag::ArtifactTokenStripped);
            return None;
        }

        // 2. Normalized Bag-of-Hallucinations check.
        let normalized = Zeroizing::new(normalize_for_boh(stripped_text.as_str()));
        if normalized.is_empty() {
            flags.push(FilterDiagnosticFlag::ArtifactTokenStripped);
            return None;
        }

        if UNAMBIGUOUS_BOH_SUBSTRINGS
            .iter()
            .any(|marker| normalized.contains(marker))
        {
            flags.push(FilterDiagnosticFlag::BagOfHallucinationsSuppressed);
            return None;
        }

        if is_standalone_outro_boh(&normalized) {
            flags.push(FilterDiagnosticFlag::BagOfHallucinationsSuppressed);
            return None;
        }

        let is_short_or_low_speech = (acoustic.duration_ms <= self.config.short_clip_gate_ms
            && acoustic.speech_ratio() < self.config.low_speech_ratio_gate)
            || segment.avg_confidence < self.config.min_confidence;

        if is_short_or_low_speech && ACOUSTIC_GATED_BOH.contains(&normalized.as_str()) {
            flags.push(FilterDiagnosticFlag::BagOfHallucinationsSuppressed);
            return None;
        }

        // 3. Low-confidence gate under weak acoustic signal.
        if segment.avg_confidence < self.config.min_confidence
            && acoustic.speech_ratio() < self.config.low_speech_ratio_gate
        {
            flags.push(FilterDiagnosticFlag::LowConfidenceSuppressed);
            return None;
        }

        // 4. Degenerate n-gram repetition loop detection & truncation.
        let mut words_vec: Vec<&str> = stripped_text.split_whitespace().collect();
        let mut truncated = false;

        if let Some(loop_cut) = find_repetition_loop_cut(
            &words_vec,
            self.config.max_trigram_repeats,
            self.config.max_short_ngram_repeats,
        ) {
            words_vec.truncate(loop_cut.keep_words);
            truncated = true;
            if loop_cut.started_at_beginning && segment.avg_confidence < 0.5 {
                flags.push(FilterDiagnosticFlag::RepetitionLoopSuppressed);
                return None;
            }
            flags.push(FilterDiagnosticFlag::RepetitionLoopTruncated);
        }

        let mut final_text = Zeroizing::new(words_vec.join(" "));

        // 5. Zlib compression ratio loop check on sufficiently long segments.
        if final_text.len() >= self.config.min_compression_bytes {
            let ratio = zlib_compression_ratio(final_text.as_bytes());
            if ratio > self.config.max_compression_ratio {
                flags.push(FilterDiagnosticFlag::CompressionRatioExceeded);
                if !truncated {
                    flags.push(FilterDiagnosticFlag::RepetitionLoopSuppressed);
                    return None;
                }
            }
        }

        if stripped_any || truncated {
            let kept_count = words_vec.len();
            segment.words = trim_word_spans(segment.words, kept_count);
            if let Some(last_word) = segment.words.last() {
                segment.end_ms = segment.end_ms.min(last_word.end_ms).max(segment.start_ms);
            }
            let owned = std::mem::take(&mut *final_text);
            segment.text = SensitiveText::new(owned);
        }

        Some(segment)
    }
}

struct LoopCut {
    keep_words: usize,
    started_at_beginning: bool,
}

/// Finds the earliest consecutive n-gram repetition loop in `words` and returns how many
/// leading words to keep (retaining any legitimate prefix plus one copy of the phrase).
fn find_repetition_loop_cut(
    words: &[&str],
    max_trigram_repeats: usize,
    max_short_ngram_repeats: usize,
) -> Option<LoopCut> {
    if words.len() < 3 {
        return None;
    }
    let norm: Vec<String> = words.iter().map(|w| normalize_word(w)).collect();
    let mut earliest: Option<(usize, usize)> = None; // (loop_start, n)

    // Check 3..=MAX_LOOP_NGRAM_WORDS first, then 1..=2 with stricter repeat count.
    for n in 1..=MAX_LOOP_NGRAM_WORDS.min(norm.len() / 2) {
        let required_repeats = if n >= 3 {
            max_trigram_repeats
        } else {
            max_short_ngram_repeats
        };
        if norm.len() < n * required_repeats {
            continue;
        }
        for start in 0..=(norm.len() - n * required_repeats) {
            let pattern = &norm[start..start + n];
            if pattern.iter().all(String::is_empty) {
                continue;
            }
            let mut repeats = 1usize;
            let mut pos = start + n;
            while pos + n <= norm.len() && &norm[pos..pos + n] == pattern {
                repeats += 1;
                pos += n;
            }
            if repeats >= required_repeats {
                match earliest {
                    None => earliest = Some((start, n)),
                    Some((best_start, best_n))
                        if start < best_start || (start == best_start && n > best_n) =>
                    {
                        earliest = Some((start, n));
                    }
                    _ => {}
                }
                break;
            }
        }
    }

    earliest.map(|(start, n)| LoopCut {
        keep_words: start + n,
        started_at_beginning: start == 0,
    })
}

fn strip_phantom_markers(input: &str) -> (String, bool) {
    let mut stripped_any = false;
    let mut kept_tokens = Vec::new();
    for token in input.split_whitespace() {
        let lower = token.to_lowercase();
        let trimmed = lower.trim_matches(|c: char| matches!(c, ',' | '.' | '!' | '?' | ';' | ':'));
        if PHANTOM_MARKER_TOKENS.contains(&trimmed)
            || PHANTOM_MARKER_TOKENS.contains(&lower.as_str())
        {
            stripped_any = true;
            continue;
        }
        kept_tokens.push(token);
    }
    (kept_tokens.join(" "), stripped_any)
}

fn normalize_word(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

fn normalize_for_boh(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        let clean = word
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '\'')
            .trim_end_matches('.')
            .to_lowercase();
        if clean.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&clean);
    }
    out
}

fn is_standalone_outro_boh(normalized: &str) -> bool {
    if STANDALONE_OUTRO_BOH.contains(&normalized) {
        return true;
    }
    // Catch minor trailing-word outro variants like "thank you for watching everyone" (<= 6 words).
    let word_count = normalized.split_whitespace().count();
    word_count <= 6
        && (normalized.starts_with("thank you for watching")
            || normalized.starts_with("thanks for watching")
            || normalized.starts_with("please like and subscribe"))
}

fn zlib_compression_ratio(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if encoder.write_all(bytes).is_err() {
        return 0.0;
    }
    match encoder.finish() {
        Ok(compressed) if !compressed.is_empty() => {
            (bytes.len() as f64) / (compressed.len() as f64)
        }
        _ => 0.0,
    }
}

fn trim_word_spans(mut words: Vec<WordSpan>, kept_word_count: usize) -> Vec<WordSpan> {
    if words.len() > kept_word_count {
        words.truncate(kept_word_count);
    }
    words
}

fn dedup_flags(flags: &mut Vec<FilterDiagnosticFlag>) {
    let mut unique = Vec::with_capacity(flags.len());
    for flag in flags.drain(..) {
        if !unique.contains(&flag) {
            unique.push(flag);
        }
    }
    *flags = unique;
}
