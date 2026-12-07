//! Feature-gated (`--features coreml-ane`) Apple Silicon CoreML ANE Parakeet TDT backend.
//!
//! Enforces:
//! - `MLComputeUnits.cpuAndNeuralEngine` (`= 3`), keeping Metal GPU uncontended.
//! - `MLOptimizationHints.specializationStrategy = .fastPrediction` on macOS 15+.
//! - One transcription at a time per model set via `&mut self` + `Mutex` + Swift `NSLock`
//!   (decoder LSTM state is explicit `h`/`c` tensors, fresh per call).
//! - App Sandbox `com.apple.aned.read-only` path compliance via [`validate_mlmodelc_bundle`].
//! - Public `CoreML.framework` exclusively (zero private ANE APIs, zero runtime `.mlmodel` compile).

use std::ffi::{CString, c_char, c_float, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use zeroize::Zeroizing;

use crate::error::{AsrError, AsrResult};
use crate::model_path::{
    ApprovedModelRoot, ModelBundleLimits, ValidatedModelBundle, validate_mlmodelc_bundle,
};
use crate::types::{
    AsrBackend, AsrMetrics, AsrRequest, AsrSegment, AsrTranscript, HotwordHints, WordSpan,
};

/// Apple `MLComputeUnits.cpuAndNeuralEngine` raw integer value (`MLModelConfiguration.h`).
pub const COREML_COMPUTE_UNITS_CPU_AND_ANE: i32 = 3;

/// FastConformer encoder frame stride in milliseconds (`8x` subsampling × `10 ms` mel hop).
pub const PARAKEET_FRAME_STRIDE_MS: u64 = 80;

/// Maximum decoded TDT token budget per 30 s segment (`30_000 ms / 80 ms * 4` headroom).
const MAX_TDT_OUTPUT_TOKENS: usize = 2_048;

/// Error buffer capacity passed across Swift FFI boundary.
const FFI_ERR_BUF_LEN: usize = 512;

/// Compute-unit routing policy for [`CoreMlParakeetBackend`].
///
/// Only `CpuAndNeuralEngine` (`= 3`) is permitted so Metal GPU remains uncontended
/// for local LLM cleanup and 120 Hz `OwO Pill` rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreMlComputeUnits {
    /// `MLComputeUnits.cpuAndNeuralEngine` (`rawValue == 3`).
    CpuAndNeuralEngine,
}

impl CoreMlComputeUnits {
    /// Returns the Apple CoreML SDK raw enum value (`3`).
    #[must_use]
    pub const fn raw_value(self) -> i32 {
        match self {
            Self::CpuAndNeuralEngine => COREML_COMPUTE_UNITS_CPU_AND_ANE,
        }
    }
}

/// CoreML `MLOptimizationHints.specializationStrategy` policy (macOS 15+).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreMlOptimizationStrategy {
    /// Minimizes steady-state ANE inference latency (`MLSpecializationStrategy.fastPrediction`).
    FastPrediction,
    /// Default CoreML specialization balancing load time and latency.
    Default,
}

/// Validated configuration for [`CoreMlParakeetBackend`].
#[derive(Debug, Clone)]
pub struct CoreMlParakeetConfig {
    /// Approved App Sandbox `com.apple.aned.read-only` root containing precompiled `.mlmodelc` bundles.
    pub approved_root: ApprovedModelRoot,
    /// Relative path to the precompiled mel preprocessor `.mlmodelc`.
    pub preprocessor_rel: PathBuf,
    /// Relative path to the precompiled FastConformer encoder `.mlmodelc`.
    pub encoder_rel: PathBuf,
    /// Relative path to the precompiled TDT prediction-network (LSTM) `.mlmodelc`.
    pub decoder_rel: PathBuf,
    /// Relative path to the precompiled TDT joint `.mlmodelc` (emits arg-maxed token + duration).
    pub joint_rel: PathBuf,
    /// Compute-unit routing policy (locked to [`CoreMlComputeUnits::CpuAndNeuralEngine`]).
    pub compute_units: CoreMlComputeUnits,
    /// `MLOptimizationHints` specialization strategy (defaults to [`CoreMlOptimizationStrategy::FastPrediction`]).
    pub optimization_strategy: CoreMlOptimizationStrategy,
    /// Resource bounds enforced during `.mlmodelc` directory validation.
    pub bundle_limits: ModelBundleLimits,
    /// SentencePiece pieces indexed by TDT token ID; the blank ID is `vocab.len()` (NeMo convention).
    pub vocab: Vec<String>,
}

impl CoreMlParakeetConfig {
    /// Creates a production-default configuration targeting `MLComputeUnits.cpuAndNeuralEngine`
    /// with `.fastPrediction` optimization hints.
    #[must_use]
    pub fn new(
        approved_root: ApprovedModelRoot,
        preprocessor_rel: PathBuf,
        encoder_rel: PathBuf,
        decoder_rel: PathBuf,
        joint_rel: PathBuf,
        vocab: Vec<String>,
    ) -> Self {
        Self {
            approved_root,
            preprocessor_rel,
            encoder_rel,
            decoder_rel,
            joint_rel,
            compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
            optimization_strategy: CoreMlOptimizationStrategy::FastPrediction,
            bundle_limits: ModelBundleLimits::default(),
            vocab,
        }
    }

    /// Validates configuration invariants before touching disk or FFI (`PROG-075`).
    pub fn validate(&self) -> AsrResult<()> {
        if self.vocab.is_empty() {
            return Err(AsrError::InvalidConfig {
                field: "vocab",
                reason: "Parakeet TDT vocabulary must not be empty".to_owned(),
            });
        }
        Ok(())
    }
}

/// Validated set of precompiled `.mlmodelc` bundles for a Parakeet TDT pipeline.
#[derive(Debug, Clone)]
pub struct ValidatedParakeetBundles {
    /// Verified mel preprocessor bundle.
    pub preprocessor: ValidatedModelBundle,
    /// Verified FastConformer encoder bundle.
    pub encoder: ValidatedModelBundle,
    /// Verified TDT prediction-network bundle.
    pub decoder: ValidatedModelBundle,
    /// Verified TDT joint bundle.
    pub joint: ValidatedModelBundle,
}

/// Single emitted token frame from a Parakeet TDT greedy decode pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdtEmittedToken {
    /// Vocabulary token ID (`< 0` or `>= vocab.len()` ignored as blank).
    pub token_id: i32,
    /// Encoder frame (80 ms) at which the joint emitted this token, counted from segment start.
    pub start_frame: i32,
    /// Encoder frames the TDT duration head advanced after this token (`0` = more tokens on this frame).
    pub duration_steps: i32,
    /// Normalized token probability in `0.0..=1.0`.
    pub confidence: f32,
}

/// Runtime seam abstracting CoreML ANE model execution (`PROG-042`: real Swift FFI + sim adapter).
pub trait CoreMlRuntime: Send {
    /// Reports the active `MLComputeUnits` raw value configured on the loaded models.
    fn compute_units_raw(&self) -> i32;

    /// Executes one strictly serialized inference pass over 16 kHz mono PCM samples.
    fn run_serialized_prediction(&mut self, samples_16k: &[f32])
    -> AsrResult<Vec<TdtEmittedToken>>;
}

/// CoreML ANE Parakeet TDT 0.6B [`AsrBackend`] implementation.
pub struct CoreMlParakeetBackend {
    config: CoreMlParakeetConfig,
    bundles: ValidatedParakeetBundles,
    runtime: Mutex<Box<dyn CoreMlRuntime>>,
}

impl CoreMlParakeetBackend {
    /// Validates all `.mlmodelc` bundles under `config.approved_root` and opens the live
    /// Apple Silicon CoreML ANE runtime via the public `CoreML.framework` Swift shim.
    pub fn open(config: CoreMlParakeetConfig) -> AsrResult<Self> {
        config.validate()?;
        let bundles = validate_parakeet_bundles(&config)?;
        let runtime = SwiftCoreMlRuntime::open(
            &bundles,
            config.vocab.len(),
            config.compute_units,
            config.optimization_strategy,
        )?;
        Ok(Self {
            config,
            bundles,
            runtime: Mutex::new(Box::new(runtime)),
        })
    }

    /// Validates all `.mlmodelc` bundles and attaches a caller-provided [`CoreMlRuntime`]
    /// adapter (used by headless unit/integration tests without 650 MB model weights).
    pub fn with_runtime(
        config: CoreMlParakeetConfig,
        runtime: Box<dyn CoreMlRuntime>,
    ) -> AsrResult<Self> {
        config.validate()?;
        let bundles = validate_parakeet_bundles(&config)?;
        if runtime.compute_units_raw() != COREML_COMPUTE_UNITS_CPU_AND_ANE {
            return Err(AsrError::InvalidConfig {
                field: "compute_units",
                reason: format!(
                    "CoreML compute units must be cpuAndNeuralEngine ({COREML_COMPUTE_UNITS_CPU_AND_ANE}), got {}",
                    runtime.compute_units_raw()
                ),
            });
        }
        Ok(Self {
            config,
            bundles,
            runtime: Mutex::new(runtime),
        })
    }

    /// Returns the validated canonical `.mlmodelc` bundle descriptors.
    #[must_use]
    pub fn validated_bundles(&self) -> &ValidatedParakeetBundles {
        &self.bundles
    }
}

impl AsrBackend for CoreMlParakeetBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let duration_ms = request.duration_ms();
        let start = Instant::now();

        // One transcription at a time: the Swift handle owns per-call decoder state.
        let tokens = {
            let mut guard = self.runtime.lock().map_err(|_| AsrError::InferenceFailed {
                backend: self.backend_name(),
                detail: "CoreML runtime mutex poisoned".to_owned(),
            })?;
            guard.run_serialized_prediction(request.samples_16k())?
        };

        let segments =
            decode_tdt_tokens(&tokens, &self.config.vocab, request.hotwords(), duration_ms)?;
        let inference_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let rtfx = AsrMetrics::compute_rtfx(duration_ms, inference_ms);

        Ok(AsrTranscript {
            segments,
            metrics: AsrMetrics {
                audio_duration_ms: duration_ms,
                inference_ms,
                rtfx,
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        // Greedy TDT has no decode-time biasing; hotwords only canonicalize decoded words.
        false
    }

    fn backend_name(&self) -> &'static str {
        "coreml-ane-parakeet-tdt"
    }
}

/// Validates all Parakeet TDT `.mlmodelc` bundles against `com.apple.aned.read-only` rules.
fn validate_parakeet_bundles(config: &CoreMlParakeetConfig) -> AsrResult<ValidatedParakeetBundles> {
    let preprocessor = validate_mlmodelc_bundle(
        &config.approved_root,
        &config.preprocessor_rel,
        &config.bundle_limits,
    )?;
    let encoder = validate_mlmodelc_bundle(
        &config.approved_root,
        &config.encoder_rel,
        &config.bundle_limits,
    )?;
    let decoder = validate_mlmodelc_bundle(
        &config.approved_root,
        &config.decoder_rel,
        &config.bundle_limits,
    )?;
    let joint = validate_mlmodelc_bundle(
        &config.approved_root,
        &config.joint_rel,
        &config.bundle_limits,
    )?;
    Ok(ValidatedParakeetBundles {
        preprocessor,
        encoder,
        decoder,
        joint,
    })
}

/// Parses an upstream FluidAudio `parakeet_vocab.json` (`{"<id>": "<piece>"}`) into pieces
/// indexed by token ID, so the TDT blank ID is `vocab.len()`.
///
/// Accepts the two Parakeet TDT 0.6B tokenizers: v3 (8192 pieces) and v2 (1024 pieces, whose
/// upstream JSON carries 7 stray entries, IDs 1024..=1030, that the joint can never emit; they
/// are dropped). Other sizes, ID gaps and non-object JSON fail closed.
pub fn parse_parakeet_vocab_json(json: &str) -> AsrResult<Vec<String>> {
    let invalid = |reason: String| AsrError::InvalidConfig {
        field: "vocab",
        reason,
    };
    let map: std::collections::HashMap<String, String> =
        serde_json::from_str(json).map_err(|err| {
            invalid(format!(
                "parakeet_vocab.json is not an id->piece object: {err}"
            ))
        })?;
    let mut pairs = map
        .into_iter()
        .map(|(id, piece)| {
            id.parse::<usize>()
                .map(|id| (id, piece))
                .map_err(|_| invalid(format!("non-numeric vocab id `{id}`")))
        })
        .collect::<AsrResult<Vec<_>>>()?;
    pairs.sort_unstable_by_key(|(id, _)| *id);
    if pairs.iter().enumerate().any(|(idx, (id, _))| idx != *id) {
        return Err(invalid("vocab ids are not contiguous from 0".to_owned()));
    }
    let size = match pairs.len() {
        1_024 | 1_031 => 1_024,
        8_192 => 8_192,
        n => {
            return Err(invalid(format!(
                "vocab has {n} entries; expected a Parakeet TDT 0.6B v2 (1024) or v3 (8192) tokenizer"
            )));
        }
    };
    Ok(pairs
        .into_iter()
        .take(size)
        .map(|(_, piece)| piece)
        .collect())
}

/// One word being assembled from its SentencePiece pieces.
struct WordAcc {
    /// Word text so far, boundary markers stripped.
    text: Zeroizing<String>,
    /// Start of the word's first piece.
    start_ms: u64,
    /// End of the word's latest piece.
    end_ms: u64,
    /// Sum of piece confidences, averaged by `token_count` at the end.
    conf_sum: f32,
    /// Pieces merged into this word.
    token_count: usize,
}

/// Decodes Parakeet TDT `(token_id, start_frame, duration_steps, confidence)` emissions into
/// word-timed [`AsrSegment`] spans with monotonic timestamps and optional hotword canonicalization.
pub fn decode_tdt_tokens(
    tokens: &[TdtEmittedToken],
    vocab: &[String],
    hotwords: Option<&HotwordHints>,
    audio_duration_ms: u64,
) -> AsrResult<Vec<AsrSegment>> {
    let mut words_acc: Vec<WordAcc> = Vec::new();
    let mut pending_boundary = false;

    for emitted in tokens {
        let start_frame = u64::try_from(emitted.start_frame).unwrap_or(0);
        let dur_frames = u64::try_from(emitted.duration_steps.max(1)).unwrap_or(1);
        let tok_start_ms = start_frame
            .saturating_mul(PARAKEET_FRAME_STRIDE_MS)
            .min(audio_duration_ms);
        let tok_end_ms = start_frame
            .saturating_add(dur_frames)
            .saturating_mul(PARAKEET_FRAME_STRIDE_MS)
            .min(audio_duration_ms)
            .max(tok_start_ms);

        let Ok(token_idx) = usize::try_from(emitted.token_id) else {
            continue;
        };
        let Some(piece) = vocab.get(token_idx) else {
            continue;
        };
        if piece.is_empty() {
            continue;
        }

        let conf = if emitted.confidence.is_finite() {
            emitted.confidence.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let starts_new_word =
            std::mem::take(&mut pending_boundary) || piece.starts_with(['▁', ' ']);
        let clean_piece = piece.trim_start_matches(['▁', ' ']);
        if clean_piece.is_empty() {
            // A bare boundary piece carries no text but starts the next word.
            pending_boundary = true;
            continue;
        }

        if starts_new_word || words_acc.is_empty() {
            words_acc.push(WordAcc {
                text: Zeroizing::new(clean_piece.to_owned()),
                start_ms: tok_start_ms,
                end_ms: tok_end_ms,
                conf_sum: conf,
                token_count: 1,
            });
        } else if let Some(last) = words_acc.last_mut() {
            last.text.push_str(clean_piece);
            last.end_ms = tok_end_ms.max(last.end_ms);
            last.conf_sum += conf;
            last.token_count = last.token_count.saturating_add(1);
        }
    }

    if words_acc.is_empty() {
        return Ok(Vec::new());
    }

    let words_acc = merge_and_canonicalize_words(words_acc, hotwords);

    let mut spans = Vec::with_capacity(words_acc.len());
    let mut full = Zeroizing::new(String::new());
    let mut total_conf = 0.0_f32;
    let mut prev_end = 0_u64;

    for acc in words_acc {
        let avg_conf = (acc.conf_sum / (acc.token_count.max(1) as f32)).clamp(0.0, 1.0);
        let start_ms = acc.start_ms.max(prev_end);
        let end_ms = acc.end_ms.max(start_ms);
        prev_end = end_ms;
        total_conf += avg_conf;
        if !full.is_empty() {
            full.push(' ');
        }
        full.push_str(acc.text.as_str());
        spans.push(WordSpan::new(
            acc.text.as_str(),
            start_ms,
            end_ms,
            avg_conf,
        )?);
    }

    let seg_start = spans.first().map_or(0, |w| w.start_ms);
    let seg_end = spans.last().map_or(audio_duration_ms, |w| w.end_ms);
    let seg_conf = (total_conf / (spans.len() as f32)).clamp(0.0, 1.0);
    let segment = AsrSegment::new(full.as_str(), seg_start, seg_end, spans, seg_conf)?;
    Ok(vec![segment])
}

/// Leading/trailing wrapper punctuation stripped when matching hotwords against punctuated tokens.
const WRAPPER_PUNCT: &[char] = &[
    '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']', '{', '}', '“', '”', '‘', '’',
];

/// Sentence/clause boundary punctuation that blocks merging adjacent words into a hotword phrase.
const CLAUSE_BOUNDARY_PUNCT: &[char] = &['.', ',', '!', '?', ';', ':'];

/// Splits `word` into `(leading_wrapper, core, trailing_wrapper)` slices.
fn split_wrapper_punct(word: &str) -> (&str, &str, &str) {
    let after_lead = word.trim_start_matches(WRAPPER_PUNCT);
    let lead_len = word.len() - after_lead.len();
    let core = after_lead.trim_end_matches(WRAPPER_PUNCT);
    let trail_start = lead_len + core.len();
    (&word[..lead_len], core, &word[trail_start..])
}

/// Returns the canonical hotword term matching `candidate` (ASCII case-insensitive), if any.
fn match_hotword_term<'a>(candidate: &str, hints: &'a HotwordHints) -> Option<&'a str> {
    for entry in hints.entries() {
        if candidate.eq_ignore_ascii_case(entry.term())
            || entry
                .aliases()
                .any(|alias| candidate.eq_ignore_ascii_case(alias))
        {
            return Some(entry.term());
        }
    }
    None
}

/// Returns the hotword's canonical term when `word` matches a term or alias
/// (ASCII case-insensitive), preserving outer wrapper punctuation when stripped to match.
fn apply_hotword_canonicalization(word: &str, hotwords: Option<&HotwordHints>) -> String {
    let Some(hints) = hotwords else {
        return word.to_owned();
    };
    if let Some(term) = match_hotword_term(word, hints) {
        return term.to_owned();
    }
    let (lead, core, trail) = split_wrapper_punct(word);
    if !core.is_empty()
        && (!lead.is_empty() || !trail.is_empty())
        && let Some(term) = match_hotword_term(core, hints)
    {
        return format!("{lead}{term}{trail}");
    }
    word.to_owned()
}

/// Attempts to match a 2- or 3-word slice against a multi-word hotword term/alias,
/// refusing to cross clause-boundary punctuation on non-final words and preserving
/// outer wrapper punctuation on the first and last words.
fn try_match_hotword_phrase(window: &[WordAcc], hints: &HotwordHints) -> Option<String> {
    if window.len() < 2 {
        return None;
    }

    let raw_joined = window
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(term) = match_hotword_term(&raw_joined, hints) {
        return Some(term.to_owned());
    }

    if window[..window.len() - 1]
        .iter()
        .any(|w| w.text.as_str().ends_with(CLAUSE_BOUNDARY_PUNCT))
    {
        return None;
    }

    let (lead, first_core, first_trail) = split_wrapper_punct(window[0].text.as_str());
    let (last_lead, last_core, trail) = split_wrapper_punct(window[window.len() - 1].text.as_str());
    if (lead.is_empty() && trail.is_empty())
        || first_core.is_empty()
        || last_core.is_empty()
        || !first_trail.is_empty()
        || !last_lead.is_empty()
    {
        return None;
    }

    let mut stripped_joined = String::from(first_core);
    for mid in &window[1..window.len() - 1] {
        stripped_joined.push(' ');
        stripped_joined.push_str(mid.text.as_str());
    }
    stripped_joined.push(' ');
    stripped_joined.push_str(last_core);

    match_hotword_term(&stripped_joined, hints).map(|term| format!("{lead}{term}{trail}"))
}

/// Runs a greedy 3-word -> 2-word hotword phrase merge pass over `words_acc`, falling back to
/// single-word canonicalization for unmatched tokens.
fn merge_and_canonicalize_words(
    words_acc: Vec<WordAcc>,
    hotwords: Option<&HotwordHints>,
) -> Vec<WordAcc> {
    let Some(hints) = hotwords else {
        return words_acc;
    };
    if hints.entries().is_empty() {
        return words_acc;
    }

    let mut out = Vec::with_capacity(words_acc.len());
    let mut i = 0;
    while i < words_acc.len() {
        let mut matched = false;
        for span_len in [3_usize, 2_usize] {
            if i + span_len <= words_acc.len()
                && let Some(merged_text) =
                    try_match_hotword_phrase(&words_acc[i..i + span_len], hints)
            {
                let window = &words_acc[i..i + span_len];
                let start_ms = window[0].start_ms;
                let end_ms = window
                    .iter()
                    .map(|w| w.end_ms)
                    .max()
                    .unwrap_or(start_ms)
                    .max(start_ms);
                let conf_sum = window.iter().map(|w| w.conf_sum).sum();
                let token_count = window
                    .iter()
                    .fold(0_usize, |acc, w| acc.saturating_add(w.token_count));
                out.push(WordAcc {
                    text: Zeroizing::new(merged_text),
                    start_ms,
                    end_ms,
                    conf_sum,
                    token_count,
                });
                i += span_len;
                matched = true;
                break;
            }
        }
        if !matched {
            let acc = &words_acc[i];
            out.push(WordAcc {
                text: Zeroizing::new(apply_hotword_canonicalization(
                    acc.text.as_str(),
                    Some(hints),
                )),
                start_ms: acc.start_ms,
                end_ms: acc.end_ms,
                conf_sum: acc.conf_sum,
                token_count: acc.token_count,
            });
            i += 1;
        }
    }
    out
}

/// Queries the live linked Apple `CoreML.framework` for `MLComputeUnits.cpuAndNeuralEngine` (`3`).
#[must_use]
pub fn coreml_sdk_cpu_and_ane_raw() -> i32 {
    // SAFETY: `owo_coreml_compute_units_cpu_and_ane` takes no pointers and returns a pure enum constant.
    unsafe { owo_coreml_compute_units_cpu_and_ane() }
}

/// Live Swift FFI runtime wrapping the four public `CoreML.framework` `MLModel`s.
struct SwiftCoreMlRuntime {
    /// Retained `CoreMlParakeetHandle` from `owo_coreml_parakeet_open`; released once in `Drop`.
    handle: *mut c_void,
    /// Compute units the models were loaded with (always CPU + Neural Engine).
    compute_units: CoreMlComputeUnits,
}

// SAFETY: `SwiftCoreMlRuntime` exclusively accesses its opaque handle via `&mut self`
// (and inside `CoreMlParakeetBackend`, additionally under a `Mutex`), and the Swift shim
// serializes every transcription on the handle with `NSLock`.
unsafe impl Send for SwiftCoreMlRuntime {}

impl SwiftCoreMlRuntime {
    /// Loads the four validated bundles through the Swift shim with `blank_id` = vocab size.
    ///
    /// Fails with `InvalidModelPath` for a path holding NUL, `InvalidConfig` when `blank_id`
    /// exceeds `i32`, or `InferenceFailed` carrying the shim's load error.
    fn open(
        bundles: &ValidatedParakeetBundles,
        blank_id: usize,
        compute_units: CoreMlComputeUnits,
        optimization_strategy: CoreMlOptimizationStrategy,
    ) -> AsrResult<Self> {
        let prep_c = path_to_cstring(&bundles.preprocessor.canonical_path)?;
        let enc_c = path_to_cstring(&bundles.encoder.canonical_path)?;
        let dec_c = path_to_cstring(&bundles.decoder.canonical_path)?;
        let joint_c = path_to_cstring(&bundles.joint.canonical_path)?;
        let blank_id = i32::try_from(blank_id).map_err(|_| AsrError::InvalidConfig {
            field: "vocab",
            reason: "vocabulary size exceeds i32 blank id".to_owned(),
        })?;
        let fast_pred: u8 = match optimization_strategy {
            CoreMlOptimizationStrategy::FastPrediction => 1,
            CoreMlOptimizationStrategy::Default => 0,
        };
        let mut err_buf = [0_u8; FFI_ERR_BUF_LEN];

        // SAFETY: All CString pointers remain valid for the duration of this synchronous FFI call;
        // `err_buf` is a valid writable byte buffer of length `FFI_ERR_BUF_LEN`.
        let handle = unsafe {
            owo_coreml_parakeet_open(
                prep_c.as_ptr(),
                enc_c.as_ptr(),
                dec_c.as_ptr(),
                joint_c.as_ptr(),
                blank_id,
                compute_units.raw_value(),
                fast_pred,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if handle.is_null() {
            return Err(AsrError::InferenceFailed {
                backend: "coreml-ane-parakeet-tdt",
                detail: read_c_err_buf(&err_buf),
            });
        }
        Ok(Self {
            handle,
            compute_units,
        })
    }
}

impl Drop for SwiftCoreMlRuntime {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `owo_coreml_parakeet_open` and is released once.
            unsafe {
                owo_coreml_parakeet_close(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl CoreMlRuntime for SwiftCoreMlRuntime {
    fn compute_units_raw(&self) -> i32 {
        self.compute_units.raw_value()
    }

    fn run_serialized_prediction(
        &mut self,
        samples_16k: &[f32],
    ) -> AsrResult<Vec<TdtEmittedToken>> {
        let mut out_tokens = Zeroizing::new(vec![0_i32; MAX_TDT_OUTPUT_TOKENS]);
        let mut out_frames = Zeroizing::new(vec![0_i32; MAX_TDT_OUTPUT_TOKENS]);
        let mut out_durations = Zeroizing::new(vec![0_i32; MAX_TDT_OUTPUT_TOKENS]);
        let mut out_confidences = Zeroizing::new(vec![0.0_f32; MAX_TDT_OUTPUT_TOKENS]);
        let mut out_len: usize = 0;
        let mut err_buf = [0_u8; FFI_ERR_BUF_LEN];

        // SAFETY: `self.handle` is a live `CoreMlParakeetHandle` owned by `self`; `samples_16k`
        // and all output buffers are valid, non-aliasing slices of their passed lengths.
        let rc = unsafe {
            owo_coreml_parakeet_transcribe(
                self.handle,
                samples_16k.as_ptr(),
                samples_16k.len(),
                out_tokens.as_mut_ptr(),
                out_frames.as_mut_ptr(),
                out_durations.as_mut_ptr(),
                out_confidences.as_mut_ptr(),
                MAX_TDT_OUTPUT_TOKENS,
                &mut out_len,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            return Err(AsrError::InferenceFailed {
                backend: "coreml-ane-parakeet-tdt",
                detail: read_c_err_buf(&err_buf),
            });
        }

        let count = out_len.min(MAX_TDT_OUTPUT_TOKENS);
        let mut result = Vec::with_capacity(count);
        for idx in 0..count {
            result.push(TdtEmittedToken {
                token_id: out_tokens[idx],
                start_frame: out_frames[idx],
                duration_steps: out_durations[idx],
                confidence: out_confidences[idx],
            });
        }
        Ok(result)
    }
}

/// Converts a canonical bundle path for FFI; fails with `InvalidModelPath` on an interior NUL.
fn path_to_cstring(path: &Path) -> AsrResult<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| AsrError::InvalidModelPath {
        reason: "canonical model path contains interior NUL byte".to_owned(),
    })
}

/// Reads the shim's NUL-terminated error message (lossy UTF-8, trimmed), with a fallback
/// when it is empty.
fn read_c_err_buf(buf: &[u8]) -> String {
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let msg = String::from_utf8_lossy(&buf[..nul_pos]).trim().to_owned();
    if msg.is_empty() {
        "CoreML shim returned unspecified error".to_owned()
    } else {
        msg
    }
}

// SAFETY: Signatures match the `@_cdecl` entry points compiled in `swift/coreml_ane_shim.swift`
// and statically linked by `build.rs` when feature `coreml-ane` is enabled.
unsafe extern "C" {
    /// Apple SDK raw value of `MLComputeUnits.cpuAndNeuralEngine`.
    fn owo_coreml_compute_units_cpu_and_ane() -> i32;

    /// Loads the four models; returns a retained handle, or null with a message in `err_buf`.
    fn owo_coreml_parakeet_open(
        preprocessor_path: *const c_char,
        encoder_path: *const c_char,
        decoder_path: *const c_char,
        joint_path: *const c_char,
        blank_id: i32,
        compute_units: i32,
        fast_prediction: u8,
        err_buf: *mut u8,
        err_buf_len: usize,
    ) -> *mut c_void;

    /// Transcribes `sample_count` samples into the parallel output buffers; returns 0 or a
    /// negative status with a message in `err_buf`.
    fn owo_coreml_parakeet_transcribe(
        raw_handle: *mut c_void,
        samples_ptr: *const c_float,
        sample_count: usize,
        out_tokens: *mut i32,
        out_frames: *mut i32,
        out_durations: *mut i32,
        out_confidences: *mut c_float,
        out_capacity: usize,
        out_len: *mut usize,
        err_buf: *mut u8,
        err_buf_len: usize,
    ) -> i32;

    /// Releases a handle from `owo_coreml_parakeet_open`; must be called exactly once.
    fn owo_coreml_parakeet_close(raw_handle: *mut c_void);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HotwordEntry;

    fn make_hints(entries: &[(&str, &[&str])]) -> Result<HotwordHints, AsrError> {
        let mut built = Vec::with_capacity(entries.len());
        for &(term, aliases) in entries {
            let alias_vec: Vec<String> = aliases.iter().map(|s| (*s).to_owned()).collect();
            built.push(HotwordEntry::new(term, alias_vec)?);
        }
        HotwordHints::new(built)
    }

    fn emit_word_tokens(words: &[(&str, i32, i32, f32)]) -> (Vec<String>, Vec<TdtEmittedToken>) {
        let mut vocab = Vec::with_capacity(words.len());
        let mut tokens = Vec::with_capacity(words.len());
        for (idx, &(piece, start_frame, duration_steps, confidence)) in words.iter().enumerate() {
            vocab.push(piece.to_owned());
            tokens.push(TdtEmittedToken {
                token_id: i32::try_from(idx).unwrap_or(0),
                start_frame,
                duration_steps,
                confidence,
            });
        }
        (vocab, tokens)
    }

    #[test]
    fn canonicalizes_punctuated_single_words_and_intrinsic_punctuation() -> Result<(), AsrError> {
        let hints = make_hints(&[
            ("Parakeet", &["para keet"]),
            ("C++", &[]),
            ("@guard.rs", &[]),
        ])?;

        assert_eq!(
            apply_hotword_canonicalization("parakeet.", Some(&hints)),
            "Parakeet."
        );
        assert_eq!(
            apply_hotword_canonicalization("(parakeet),", Some(&hints)),
            "(Parakeet),"
        );
        assert_eq!(
            apply_hotword_canonicalization("“parakeet”?", Some(&hints)),
            "“Parakeet”?"
        );
        assert_eq!(apply_hotword_canonicalization("c++", Some(&hints)), "C++");
        assert_eq!(
            apply_hotword_canonicalization("(c++),", Some(&hints)),
            "(C++),"
        );
        assert_eq!(
            apply_hotword_canonicalization("@guard.rs", Some(&hints)),
            "@guard.rs"
        );
        assert_eq!(
            apply_hotword_canonicalization("@guard.rs.", Some(&hints)),
            "@guard.rs."
        );
        Ok(())
    }

    #[test]
    fn merges_three_word_and_two_word_hotword_phrases_with_timing_and_confidence()
    -> Result<(), AsrError> {
        let hints = make_hints(&[
            ("ticket runbook", &["ticket run book"]),
            ("OwO Speak", &["owo speak"]),
        ])?;

        let (vocab, tokens) = emit_word_tokens(&[
            ("▁Run", 0, 2, 0.90),
            ("▁(ticket", 2, 2, 0.60),
            ("▁run", 4, 2, 0.80),
            ("▁book).", 6, 3, 1.00),
            ("▁In", 10, 1, 0.95),
            ("▁owo", 12, 2, 0.70),
            ("▁speak,", 14, 2, 0.90),
            ("▁now.", 17, 2, 0.85),
        ]);

        let segments = decode_tdt_tokens(&tokens, &vocab, Some(&hints), 2_000)?;
        assert_eq!(segments.len(), 1);
        let seg = &segments[0];
        assert_eq!(
            seg.text.expose(),
            "Run (ticket runbook). In OwO Speak, now."
        );
        assert_eq!(seg.words.len(), 5);

        let phrase3 = &seg.words[1];
        assert_eq!(phrase3.text.expose(), "(ticket runbook).");
        assert_eq!(phrase3.start_ms, 2 * PARAKEET_FRAME_STRIDE_MS);
        assert_eq!(phrase3.end_ms, 9 * PARAKEET_FRAME_STRIDE_MS);
        assert!((phrase3.confidence - 0.80).abs() < 1e-4);

        let phrase2 = &seg.words[3];
        assert_eq!(phrase2.text.expose(), "OwO Speak,");
        assert_eq!(phrase2.start_ms, 12 * PARAKEET_FRAME_STRIDE_MS);
        assert_eq!(phrase2.end_ms, 16 * PARAKEET_FRAME_STRIDE_MS);
        assert!((phrase2.confidence - 0.80).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn does_not_merge_phrases_across_clause_boundaries() -> Result<(), AsrError> {
        let hints = make_hints(&[
            ("ticket runbook", &["ticket run book"]),
            ("OwO Speak", &["owo speak"]),
            ("Dr. Smith", &["dr. smith"]),
        ])?;

        let (vocab, tokens) = emit_word_tokens(&[
            ("▁ticket", 0, 1, 0.9),
            ("▁run,", 1, 1, 0.9),
            ("▁book", 2, 1, 0.9),
            ("▁owo.", 4, 1, 0.9),
            ("▁speak", 5, 1, 0.9),
            ("▁dr.", 6, 1, 0.9),
            ("▁smith", 7, 1, 0.9),
        ]);

        let segments = decode_tdt_tokens(&tokens, &vocab, Some(&hints), 1_000)?;
        assert_eq!(segments.len(), 1);
        assert_eq!(
            segments[0].text.expose(),
            "ticket run, book owo. speak Dr. Smith"
        );
        assert_eq!(segments[0].words.len(), 6);
        Ok(())
    }
}
