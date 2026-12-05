//! Local Apple Silicon speech-to-text (`owo-asr`) for OwO Speak.
//!
//! Provides the narrow [`AsrBackend`] trait, progressive VAD-segmented clause commit engine
//! ([`ProgressiveAsrSession`]), silence and Bag-of-Hallucinations / repetition-loop suppressor
//! ([`HallucinationFilter`]), fail-closed `.mlmodelc` path validator, deterministic headless
//! [`FixtureAsrBackend`], and feature-gated Apple Silicon CoreML ANE & macOS 26 backends.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("owo-asr targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Feature-gated macOS 26 `SpeechAnalyzer` + `DictationTranscriber` fallback backend.
#[cfg(feature = "apple-speech-macos26")]
pub mod apple_speech;
/// Feature-gated CoreML ANE Parakeet TDT 0.6B backend (`MLComputeUnits.cpuAndNeuralEngine`).
#[cfg(feature = "coreml-ane")]
pub mod coreml_ane;
/// Typed domain errors for `owo-asr`.
pub mod error;
/// Pre-ASR silence/non-speech gate and post-ASR BoH & repetition-loop suppressor.
pub mod filter;
/// Always-compiled deterministic fixture backend for headless CI and `owo-eval`.
pub mod fixture;
/// Fail-closed `.mlmodelc` path validation honoring App Sandbox `com.apple.aned.read-only`.
pub mod model_path;
/// Progressive VAD-segmented clause commit session with sub-100 ms release flush.
pub mod session;
/// Narrow `AsrBackend` contract and redacted, zeroizing request/transcript domain types.
pub mod types;

#[cfg(feature = "apple-speech-macos26")]
pub use apple_speech::{
    AppleSpeechAvailability, AppleSpeechBackend, AppleSpeechConfig, AppleSpeechRuntime,
    MAX_APPLE_CONTEXTUAL_STRINGS,
};
#[cfg(feature = "coreml-ane")]
pub use coreml_ane::{
    COREML_COMPUTE_UNITS_CPU_AND_ANE, CoreMlComputeUnits, CoreMlOptimizationStrategy,
    CoreMlParakeetBackend, CoreMlParakeetConfig, CoreMlRuntime, PARAKEET_FRAME_STRIDE_MS,
    TdtEmittedToken, ValidatedParakeetBundles, coreml_sdk_cpu_and_ane_raw, decode_tdt_tokens,
    parse_parakeet_vocab_json,
};
pub use error::{AsrError, AsrResult};
pub use filter::{
    AcousticSummary, DEFAULT_LOW_SPEECH_RATIO_GATE, DEFAULT_MAX_COMPRESSION_RATIO,
    DEFAULT_MAX_SHORT_NGRAM_REPEATS, DEFAULT_MAX_TRIGRAM_REPEATS, DEFAULT_MIN_COMPRESSION_BYTES,
    DEFAULT_MIN_CONFIDENCE, DEFAULT_MIN_RMS_FLOOR, DEFAULT_MIN_SPEECH_MS, DEFAULT_MIN_SPEECH_RATIO,
    DEFAULT_SHORT_CLIP_GATE_MS, HallucinationFilter, HallucinationFilterConfig, PreAsrGateDecision,
};
pub use fixture::{FixtureAsrBackend, FixtureErrorKind, FixtureResponse};
pub use model_path::{
    ApprovedModelRoot, DEFAULT_MAX_MODEL_DEPTH, DEFAULT_MAX_MODEL_FILES,
    DEFAULT_MAX_MODEL_TOTAL_BYTES, ModelBundleLimits, ValidatedModelBundle,
    validate_mlmodelc_bundle,
};
pub use session::{
    DEFAULT_CLAUSE_PAUSE_MS, DEFAULT_MAX_SPEECH_WINDOW_MS, DEFAULT_PRE_SPEECH_LOOKBACK_MS,
    DEFAULT_SPLIT_SEARCH_WINDOW_MS, MAX_CLAUSE_PAUSE_MS, MAX_MAX_SPEECH_WINDOW_MS,
    MAX_WINDOW_SPLIT_OVERLAP_MS, MIN_CLAUSE_PAUSE_MS, MIN_MAX_SPEECH_WINDOW_MS,
    ProgressiveAsrSession, ProgressiveConfig, SessionProgress, TRAILING_SILENCE_PAD_MS,
    VAD_CONTINUE_THRESHOLD, VAD_HANGOVER_MS, VAD_START_THRESHOLD,
};
pub use types::{
    ASR_SAMPLE_RATE_HZ, AsrBackend, AsrMetrics, AsrRequest, AsrSegment, AsrTranscript,
    FilterDiagnosticFlag, HotwordEntry, HotwordHints, MAX_HOTWORD_ALIASES, MAX_HOTWORD_ENTRIES,
    MAX_HOTWORD_TERM_CHARS, MAX_LANGUAGE_TAG_BYTES, MAX_SEGMENT_DURATION_SECS, MAX_SEGMENT_SAMPLES,
    WordSpan, samples_to_duration_ms,
};
