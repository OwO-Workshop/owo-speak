//! Narrow `AsrBackend` contract and redacted, zeroizing ASR request/transcript domain types.

use std::fmt;

use owo_audio::TARGET_SAMPLE_RATE_HZ;
use owo_core::SensitiveText;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{AsrError, AsrResult};

/// Redaction sentinel emitted by `Debug` on sensitive audio and transcript wrappers.
const REDACTED: &str = "[REDACTED]";

/// Canonical sample rate (16 kHz mono) required by all [`AsrBackend`] implementations.
pub const ASR_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;

/// Maximum duration of a single [`AsrRequest`] segment in seconds (`30 s`).
pub const MAX_SEGMENT_DURATION_SECS: usize = 30;

/// Maximum sample count in a single [`AsrRequest`] (`30 s * 16_000 Hz = 480_000` samples).
pub const MAX_SEGMENT_SAMPLES: usize = (ASR_SAMPLE_RATE_HZ as usize) * MAX_SEGMENT_DURATION_SECS;

/// Maximum number of hotword entries permitted in [`HotwordHints`].
pub const MAX_HOTWORD_ENTRIES: usize = 256;

/// Maximum UTF-8 character length of a single hotword term or alias.
pub const MAX_HOTWORD_TERM_CHARS: usize = 128;

/// Maximum phonetic aliases attached to a single hotword entry.
pub const MAX_HOTWORD_ALIASES: usize = 8;

/// Maximum UTF-8 byte length of an optional BCP-47 language tag (e.g., `"en-US"`).
pub const MAX_LANGUAGE_TAG_BYTES: usize = 32;

/// Structured diagnostic flag attached to [`AsrMetrics`] whenever the silence/hallucination
/// filter gates, strips, or truncates degenerate ASR output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FilterDiagnosticFlag {
    /// Pre-ASR gate short-circuited pure silence or sub-RMS-floor audio.
    SilenceGated,
    /// Pre-ASR gate short-circuited non-speech noise (e.g., keyboard clicks, breathing).
    NonSpeechGated,
    /// Post-ASR filter removed a known Whisper/ASR Bag-of-Hallucinations artifact.
    BagOfHallucinationsSuppressed,
    /// Post-ASR filter removed a bracketed non-speech or punctuation-only phantom emission.
    ArtifactTokenStripped,
    /// Post-ASR filter truncated a runaway n-gram repetition loop while preserving prefix.
    RepetitionLoopTruncated,
    /// Post-ASR filter suppressed a segment consisting purely of a repetition loop.
    RepetitionLoopSuppressed,
    /// Post-ASR filter flagged abnormal zlib compression ratio relative to segment text.
    CompressionRatioExceeded,
    /// Post-ASR filter suppressed an ultra-low-confidence phantom segment.
    LowConfidenceSuppressed,
}

/// Custom vocabulary term with optional phonetic spellings for ASR biasing.
#[derive(Clone, PartialEq, Eq)]
pub struct HotwordEntry {
    term: Zeroizing<String>,
    aliases: Vec<Zeroizing<String>>,
}

impl HotwordEntry {
    /// Creates a validated hotword entry with optional phonetic aliases.
    pub fn new(
        term: impl Into<String>,
        aliases: impl IntoIterator<Item = String>,
    ) -> AsrResult<Self> {
        let trimmed = term.into().trim().to_owned();
        if trimmed.is_empty() || trimmed.chars().count() > MAX_HOTWORD_TERM_CHARS {
            return Err(AsrError::InvalidConfig {
                field: "hotwords.term",
                reason: format!(
                    "term must be non-empty and <= {MAX_HOTWORD_TERM_CHARS} characters"
                ),
            });
        }
        if trimmed.chars().any(char::is_control) {
            return Err(AsrError::InvalidConfig {
                field: "hotwords.term",
                reason: "term must not contain control characters".to_owned(),
            });
        }

        let mut validated_aliases = Vec::new();
        for alias in aliases {
            let clean = alias.trim().to_owned();
            if clean.is_empty() {
                continue;
            }
            if clean.chars().count() > MAX_HOTWORD_TERM_CHARS || clean.chars().any(char::is_control)
            {
                return Err(AsrError::InvalidConfig {
                    field: "hotwords.aliases",
                    reason: format!(
                        "alias must be <= {MAX_HOTWORD_TERM_CHARS} chars without control characters"
                    ),
                });
            }
            if validated_aliases.len() >= MAX_HOTWORD_ALIASES {
                return Err(AsrError::InvalidConfig {
                    field: "hotwords.aliases",
                    reason: format!("at most {MAX_HOTWORD_ALIASES} aliases per hotword entry"),
                });
            }
            validated_aliases.push(Zeroizing::new(clean));
        }

        Ok(Self {
            term: Zeroizing::new(trimmed),
            aliases: validated_aliases,
        })
    }

    /// Returns the canonical hotword term.
    #[must_use]
    pub fn term(&self) -> &str {
        self.term.as_str()
    }

    /// Returns validated phonetic aliases for this term.
    pub fn aliases(&self) -> impl Iterator<Item = &str> {
        self.aliases.iter().map(|alias| alias.as_str())
    }
}

impl ZeroizeOnDrop for HotwordEntry {}

impl fmt::Debug for HotwordEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HotwordEntry")
            .field("term", &REDACTED)
            .field("alias_count", &self.aliases.len())
            .finish()
    }
}

/// Bounded custom-vocabulary / phonetic-bias list passed to ASR backends.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct HotwordHints {
    entries: Vec<HotwordEntry>,
}

impl HotwordHints {
    /// Creates a validated [`HotwordHints`] collection bounded by [`MAX_HOTWORD_ENTRIES`].
    pub fn new(entries: Vec<HotwordEntry>) -> AsrResult<Self> {
        if entries.len() > MAX_HOTWORD_ENTRIES {
            return Err(AsrError::InvalidConfig {
                field: "hotwords",
                reason: format!(
                    "entry count {} exceeds limit {MAX_HOTWORD_ENTRIES}",
                    entries.len()
                ),
            });
        }
        Ok(Self { entries })
    }

    /// Returns the slice of hotword entries.
    #[must_use]
    pub fn entries(&self) -> &[HotwordEntry] {
        &self.entries
    }

    /// Returns the number of configured hotword entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no hotword entries are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Collects up to `limit` unique canonical terms (and aliases when space remains)
    /// for backends with fixed contextual-string caps (such as macOS 26 `DictationTranscriber`).
    #[must_use]
    pub fn flattened_terms(&self, limit: usize) -> Vec<String> {
        let mut out = Vec::with_capacity(limit.min(self.entries.len()));
        for entry in &self.entries {
            if out.len() >= limit {
                break;
            }
            if !out.iter().any(|existing| existing == entry.term()) {
                out.push(entry.term().to_owned());
            }
        }
        for entry in &self.entries {
            for alias in entry.aliases() {
                if out.len() >= limit {
                    return out;
                }
                if !out.iter().any(|existing| existing == alias) {
                    out.push(alias.to_owned());
                }
            }
        }
        out
    }
}

impl ZeroizeOnDrop for HotwordHints {}

impl fmt::Debug for HotwordHints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HotwordHints")
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

/// Validated, zeroizing 16 kHz mono PCM transcription request for [`AsrBackend`].
pub struct AsrRequest {
    samples_16k: Zeroizing<Vec<f32>>,
    hotwords: Option<HotwordHints>,
    language_tag: Option<String>,
    start_host_time: u64,
    progressive_chunk: bool,
}

impl AsrRequest {
    /// Validates and constructs an [`AsrRequest`] from 16 kHz mono `f32` PCM samples.
    ///
    /// Rejects empty buffers, buffers exceeding [`MAX_SEGMENT_SAMPLES`], any non-finite
    /// (`NaN` / `±Inf`) sample, and malformed language tags without panicking.
    pub fn new(
        samples_16k: Vec<f32>,
        hotwords: Option<HotwordHints>,
        language_tag: Option<String>,
        start_host_time: u64,
    ) -> AsrResult<Self> {
        let mut guarded = Zeroizing::new(samples_16k);
        if guarded.is_empty() {
            return Err(AsrError::InvalidAudio {
                reason: "audio segment must not be empty".to_owned(),
            });
        }
        if guarded.len() > MAX_SEGMENT_SAMPLES {
            return Err(AsrError::InvalidAudio {
                reason: format!(
                    "audio segment length {} samples exceeds maximum {} ({} s @ {} Hz)",
                    guarded.len(),
                    MAX_SEGMENT_SAMPLES,
                    MAX_SEGMENT_DURATION_SECS,
                    ASR_SAMPLE_RATE_HZ
                ),
            });
        }
        if let Some((index, sample)) = guarded
            .iter()
            .enumerate()
            .find(|(_, sample)| !sample.is_finite())
        {
            return Err(AsrError::InvalidAudio {
                reason: format!("non-finite sample {sample} at index {index}"),
            });
        }

        let validated_lang = match language_tag {
            Some(tag) => Some(validate_language_tag(tag)?),
            None => None,
        };

        let samples = std::mem::take(&mut *guarded);
        Ok(Self {
            samples_16k: Zeroizing::new(samples),
            hotwords,
            language_tag: validated_lang,
            start_host_time,
            progressive_chunk: false,
        })
    }

    /// Marks whether this segment came from progressive pause/window splitting.
    #[must_use]
    pub fn with_progressive_chunk(mut self, progressive: bool) -> Self {
        self.progressive_chunk = progressive;
        self
    }

    /// Returns `true` when this request is a progressively split chunk rather than a standalone turn.
    #[must_use]
    pub fn is_progressive_chunk(&self) -> bool {
        self.progressive_chunk
    }

    /// Returns the validated 16 kHz mono PCM samples.
    #[must_use]
    pub fn samples_16k(&self) -> &[f32] {
        self.samples_16k.as_slice()
    }

    /// Returns the duration of the audio segment in whole milliseconds (rounded up to at least 1 ms).
    #[must_use]
    pub fn duration_ms(&self) -> u64 {
        samples_to_duration_ms(self.samples_16k.len())
    }

    /// Returns optional custom-vocabulary hotword hints.
    #[must_use]
    pub fn hotwords(&self) -> Option<&HotwordHints> {
        self.hotwords.as_ref()
    }

    /// Returns optional validated BCP-47 language tag.
    #[must_use]
    pub fn language_tag(&self) -> Option<&str> {
        self.language_tag.as_deref()
    }

    /// Returns the Mach host-time anchor (`mHostTime`) of the first sample in this segment.
    #[must_use]
    pub fn start_host_time(&self) -> u64 {
        self.start_host_time
    }
}

impl ZeroizeOnDrop for AsrRequest {}

impl fmt::Debug for AsrRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrRequest")
            .field("sample_count", &self.samples_16k.len())
            .field("duration_ms", &self.duration_ms())
            .field("samples_16k", &REDACTED)
            .field(
                "hotword_count",
                &self.hotwords.as_ref().map(HotwordHints::len),
            )
            .field("language_tag", &self.language_tag)
            .field("start_host_time", &self.start_host_time)
            .finish()
    }
}

/// Word-level timed span inside an [`AsrSegment`] with redacted `Debug` and drop zeroization.
pub struct WordSpan {
    /// Redacted, zeroizing word text.
    pub text: SensitiveText,
    /// Word start offset in milliseconds relative to transcript/segment origin.
    pub start_ms: u64,
    /// Word end offset in milliseconds (`>= start_ms`).
    pub end_ms: u64,
    /// Normalized model confidence in `0.0..=1.0`.
    pub confidence: f32,
}

impl WordSpan {
    /// Constructs a validated [`WordSpan`], ensuring `end_ms >= start_ms` and finite confidence.
    pub fn new(
        text: impl Into<String>,
        start_ms: u64,
        end_ms: u64,
        confidence: f32,
    ) -> AsrResult<Self> {
        if end_ms < start_ms {
            return Err(AsrError::InvalidConfig {
                field: "word_span.end_ms",
                reason: format!("end_ms ({end_ms}) must be >= start_ms ({start_ms})"),
            });
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(AsrError::InvalidConfig {
                field: "word_span.confidence",
                reason: format!("confidence ({confidence}) must be finite and within 0.0..=1.0"),
            });
        }
        Ok(Self {
            text: SensitiveText::new(text.into()),
            start_ms,
            end_ms,
            confidence,
        })
    }

    /// Exposes the word text to authorized callers (never pass to logs).
    #[must_use]
    pub fn text(&self) -> &str {
        self.text.expose()
    }
}

impl ZeroizeOnDrop for WordSpan {}

impl fmt::Debug for WordSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WordSpan")
            .field("text", &REDACTED)
            .field("start_ms", &self.start_ms)
            .field("end_ms", &self.end_ms)
            .field("confidence", &self.confidence)
            .finish()
    }
}

/// Single ordered clause or utterance segment returned by an [`AsrBackend`].
pub struct AsrSegment {
    /// Redacted, zeroizing segment text.
    pub text: SensitiveText,
    /// Segment start offset in milliseconds.
    pub start_ms: u64,
    /// Segment end offset in milliseconds (`>= start_ms`).
    pub end_ms: u64,
    /// Word-level timed spans inside this segment.
    pub words: Vec<WordSpan>,
    /// Mean normalized confidence in `0.0..=1.0`.
    pub avg_confidence: f32,
}

impl AsrSegment {
    /// Constructs a validated [`AsrSegment`].
    pub fn new(
        text: impl Into<String>,
        start_ms: u64,
        end_ms: u64,
        words: Vec<WordSpan>,
        avg_confidence: f32,
    ) -> AsrResult<Self> {
        if end_ms < start_ms {
            return Err(AsrError::InvalidConfig {
                field: "segment.end_ms",
                reason: format!("end_ms ({end_ms}) must be >= start_ms ({start_ms})"),
            });
        }
        if !avg_confidence.is_finite() || !(0.0..=1.0).contains(&avg_confidence) {
            return Err(AsrError::InvalidConfig {
                field: "segment.avg_confidence",
                reason: format!(
                    "avg_confidence ({avg_confidence}) must be finite and within 0.0..=1.0"
                ),
            });
        }
        Ok(Self {
            text: SensitiveText::new(text.into()),
            start_ms,
            end_ms,
            words,
            avg_confidence,
        })
    }

    /// Exposes the segment text to authorized callers (never pass to logs).
    #[must_use]
    pub fn text(&self) -> &str {
        self.text.expose()
    }
}

impl ZeroizeOnDrop for AsrSegment {}

impl fmt::Debug for AsrSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrSegment")
            .field("text", &REDACTED)
            .field("start_ms", &self.start_ms)
            .field("end_ms", &self.end_ms)
            .field("word_count", &self.words.len())
            .field("avg_confidence", &self.avg_confidence)
            .finish()
    }
}

/// Non-PII timing, throughput, and filter diagnostic telemetry for an [`AsrTranscript`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AsrMetrics {
    /// Total duration of audio processed in milliseconds.
    pub audio_duration_ms: u64,
    /// Cumulative backend inference wall time in milliseconds.
    pub inference_ms: f64,
    /// Real-Time Factor inverse (`audio_seconds / inference_seconds`; higher is faster).
    pub rtfx: f64,
    /// Number of clauses dispatched to the ASR backend.
    pub clauses_dispatched: usize,
    /// Number of clauses gated or suppressed by [`crate::HallucinationFilter`].
    pub clauses_suppressed: usize,
    /// Post-release `finalize()` wall time in milliseconds (populated by progressive sessions).
    pub finalize_ms: f64,
    /// Non-PII diagnostic flags emitted during pre/post-ASR filtering.
    pub diagnostic_flags: Vec<FilterDiagnosticFlag>,
}

impl AsrMetrics {
    /// Computes `RTFx = audio_ms / inference_ms` safely without division-by-zero or NaN.
    #[must_use]
    pub fn compute_rtfx(audio_duration_ms: u64, inference_ms: f64) -> f64 {
        if audio_duration_ms == 0 || !inference_ms.is_finite() || inference_ms <= 0.0 {
            return 0.0;
        }
        (audio_duration_ms as f64) / inference_ms
    }
}

/// Ordered, redacted transcription result returned by [`AsrBackend`] or [`crate::ProgressiveAsrSession`].
pub struct AsrTranscript {
    /// Chronologically ordered transcribed segments.
    pub segments: Vec<AsrSegment>,
    /// Non-PII latency, throughput, and filter metrics.
    pub metrics: AsrMetrics,
}

impl AsrTranscript {
    /// Constructs an empty transcript with non-PII metrics.
    #[must_use]
    pub fn empty(metrics: AsrMetrics) -> Self {
        Self {
            segments: Vec::new(),
            metrics,
        }
    }

    /// Returns `true` when there are no non-empty transcribed segments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.segments
            .iter()
            .all(|seg| seg.text.expose().trim().is_empty())
    }

    /// Returns the total count of word spans across all segments.
    #[must_use]
    pub fn total_words(&self) -> usize {
        self.segments.iter().map(|seg| seg.words.len()).sum()
    }

    /// Joins all non-empty segments with normalized single spaces inside a zeroizing [`SensitiveText`].
    #[must_use]
    pub fn full_text(&self) -> SensitiveText {
        let mut joined = Zeroizing::new(String::new());
        for segment in &self.segments {
            let trimmed = segment.text.expose().trim();
            if trimmed.is_empty() {
                continue;
            }
            if !joined.is_empty() {
                joined.push(' ');
            }
            joined.push_str(trimmed);
        }
        let owned = std::mem::take(&mut *joined);
        SensitiveText::new(owned)
    }
}

impl Drop for AsrTranscript {
    fn drop(&mut self) {
        self.segments.clear();
        self.metrics.diagnostic_flags.clear();
    }
}

impl fmt::Debug for AsrTranscript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrTranscript")
            .field("segment_count", &self.segments.len())
            .field("total_words", &self.total_words())
            .field("text", &REDACTED)
            .field("metrics", &self.metrics)
            .finish()
    }
}

impl fmt::Display for AsrTranscript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(REDACTED)
    }
}

/// Narrow contract implemented by all local Apple Silicon ASR backends.
///
/// Backends are `Send` and take `&mut self` on [`Self::transcribe_segment`] so stateful
/// accelerators (such as CoreML `MLState`) naturally serialize single-writer access.
pub trait AsrBackend: Send {
    /// Transcribes a single validated 16 kHz mono PCM segment.
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript>;

    /// Reports whether this backend actively uses [`HotwordHints`] during decoding.
    fn supports_hotwords(&self) -> bool;

    /// Returns the static identifier for this backend (safe for non-PII diagnostics).
    fn backend_name(&self) -> &'static str;
}

/// Converts a 16 kHz sample count to whole milliseconds cleanly without overflow.
#[must_use]
pub fn samples_to_duration_ms(sample_count: usize) -> u64 {
    if sample_count == 0 {
        return 0;
    }
    let samples = sample_count as u128;
    let ms = (samples * 1_000) / u128::from(ASR_SAMPLE_RATE_HZ);
    u64::try_from(ms.max(1)).unwrap_or(u64::MAX)
}

/// Validates an optional BCP-47-like ASCII language tag (e.g., `"en"`, `"en-US"`, `"zh-Hans-CN"`).
fn validate_language_tag(tag: String) -> AsrResult<String> {
    let trimmed = tag.trim().to_owned();
    if trimmed.is_empty() || trimmed.len() > MAX_LANGUAGE_TAG_BYTES {
        return Err(AsrError::InvalidConfig {
            field: "language_tag",
            reason: format!("must be 1..={MAX_LANGUAGE_TAG_BYTES} ASCII bytes"),
        });
    }
    let valid_chars = trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    let valid_edges = !trimmed.starts_with('-')
        && !trimmed.ends_with('-')
        && !trimmed.starts_with('_')
        && !trimmed.ends_with('_');
    if !valid_chars || !valid_edges {
        return Err(AsrError::InvalidConfig {
            field: "language_tag",
            reason: "must contain only ASCII letters, digits, '-' or '_'".to_owned(),
        });
    }
    Ok(trimmed)
}

/// Explicit zeroization helper for temporary `Vec<f32>` PCM buffers.
pub(crate) fn zeroize_f32_vec(buf: &mut Vec<f32>) {
    for sample in buf.iter_mut() {
        *sample = 0.0;
    }
    buf.zeroize();
    buf.clear();
}
