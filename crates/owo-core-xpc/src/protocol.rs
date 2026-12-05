//! Typed, size-bounded, redacted XPC IPC protocol between `owo-ui` and `owo-core.xpc`.

use std::fmt;
use std::path::PathBuf;

use owo_asr::{AsrMetrics, AsrResult, AsrSegment, AsrTranscript, MAX_SEGMENT_SAMPLES, WordSpan};
use owo_core::{AppContext, CleanupProvider};
use owo_dictation::{PhoneticCategory, ProfileSignalsOwned, RetrievedCandidate};
use owo_llm::RamState;
use owo_store::TranscriptSummary;
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{XpcCoreError, XpcCoreResult};

/// Maximum serialized IPC frame size (`256 KiB`).
pub const MAX_XPC_FRAME_BYTES: usize = 256 * 1024;

/// Maximum PCM samples accepted in an inline `DictatePcm` fallback request (`10 s @ 16 kHz`).
pub const MAX_INLINE_PCM_SAMPLES: usize = 160_000;

/// Maximum `owo_pcm` sidecar size: one ASR segment of `f32` little-endian samples.
pub const MAX_XPC_PCM_BYTES: usize = MAX_SEGMENT_SAMPLES * 4;

/// Redaction sentinel for `Debug` formatting on sensitive payloads.
const REDACTED: &str = "[REDACTED]";

/// Request sent from `owo-ui` (or the in-process test harness) to `owo-core.xpc`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum CoreRequest {
    /// Health and sandbox verification probe.
    Ping,
    /// Executes local dictation cleanup (`owo-dictation` + `owo-llm` + optional `owo-store`).
    DictateText {
        /// Validated transcript record ID when `persist = true`.
        record_id: String,
        /// Raw ASR transcript text.
        raw_asr: String,
        /// Frontmost application context metadata.
        app_context: AppContext,
        /// Active IDE/repo code symbols for Phonetic RAG.
        #[serde(default)]
        code_symbols: Vec<String>,
        /// Optional Accessibility profile signals (`browser_host`, `ax_subrole`, `ax_placeholder`).
        #[serde(default)]
        profile_signals: Box<ProfileSignalsOwned>,
        /// Optional up to 64 chars before the active caret for spacing/casing stitching.
        #[serde(default)]
        cursor_before: Option<String>,
        /// Optional up to 64 chars after the active caret for spacing stitching.
        #[serde(default)]
        cursor_after: Option<String>,
        /// Whether Command Mode was active.
        #[serde(default)]
        is_command_mode: bool,
        /// Whether to persist the cleaned dictation encrypted in `owo-store`.
        #[serde(default = "default_true")]
        persist: bool,
    },
    /// Executes full audio-to-cleaned-text dictation (`owo-audio` -> `owo-asr` -> `owo-dictation`
    /// -> `owo-llm` -> optional `owo-store`) over a mono PCM clip.
    DictatePcm {
        /// Validated transcript record ID.
        record_id: String,
        /// Native sample rate of `pcm_samples` (`8_000..=192_000` Hz).
        sample_rate_hz: u32,
        /// Mono `f32` PCM samples (bounded by `MAX_INLINE_PCM_SAMPLES`).
        pcm_samples: Vec<f32>,
        /// Frontmost application context metadata.
        app_context: AppContext,
        /// Active IDE/repo code symbols for Phonetic RAG.
        #[serde(default)]
        code_symbols: Vec<String>,
        /// Whether to persist the cleaned dictation encrypted in `owo-store`.
        #[serde(default = "default_true")]
        persist: bool,
    },
    /// Lists encrypted transcript summaries from `owo-store` (`index.enc`).
    ListTranscripts {
        /// Pagination offset.
        #[serde(default)]
        offset: usize,
        /// Pagination page limit (`1..=100`).
        #[serde(default = "default_limit")]
        limit: usize,
    },
    /// Loads a single decrypted transcript by ID.
    GetTranscript {
        /// Validated transcript slug ID.
        id: String,
    },
    /// (Re)opens the live ASR and cleanup backends; a no-op when nothing changed. Replies `Pong`.
    Configure(BackendConfig),
    /// Transcribes one 16 kHz mono segment carried in the `owo_pcm` sidecar (never in JSON).
    TranscribeSegment {
        /// Custom-vocabulary hotwords.
        #[serde(default)]
        hotwords: Vec<WireHotword>,
        /// Optional BCP-47 language tag.
        #[serde(default)]
        language_tag: Option<String>,
        /// Mach host-time anchor of the first sample.
        start_host_time: u64,
        /// Whether the segment is a progressive pause/window split chunk.
        #[serde(default)]
        progressive_chunk: bool,
    },
    /// Warms the static system-prompt KV prefix. Replies `PrefixWarmed`.
    CleanupWarm {
        /// Static system prompt.
        system_prompt: String,
    },
    /// Rewrites one user turn, warming `system_prompt` first if the prefix is cold. Replies
    /// `CleanupText`.
    CleanupRewrite {
        /// Static system prompt (re-warmed after an XPC relaunch or deep sleep).
        system_prompt: String,
        /// Dynamic user turn.
        user_turn: String,
        /// Raw ASR transcript haystack for Prompt Lookup Decoding.
        transcript: String,
        /// Retrieved Phonetic RAG candidates.
        #[serde(default)]
        phonetic_candidates: Vec<WireCandidate>,
        /// Optional explicit output token ceiling.
        #[serde(default)]
        max_tokens: Option<usize>,
    },
    /// Rolls the cleanup KV cache back to `keep_tokens`. Replies `CleanupAck`.
    CleanupTruncate {
        /// Tokens to keep.
        keep_tokens: usize,
    },
    /// Zeroes the whole cleanup KV cache. Replies `CleanupAck`.
    CleanupZeroKv,
    /// Moves the cleanup backend between RAM states. Replies `CleanupAck`.
    CleanupLifecycle {
        /// Target transition.
        action: CleanupLifecycleAction,
    },
}

/// Live backend selection carried by [`CoreRequest::Configure`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendConfig {
    /// Preferred ASR model id (e.g. `parakeet-tdt-0.6b-v2`).
    pub asr_model_id: String,
    /// Cleanup provider selector.
    pub cleanup_provider: CleanupProvider,
    /// Qwen3 cleanup model id.
    pub cleanup_model_id: String,
    /// Optional LoRA adapter path.
    #[serde(default)]
    pub lora_adapter_path: Option<PathBuf>,
}

/// Cleanup RAM lifecycle transition requested by [`CoreRequest::CleanupLifecycle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupLifecycleAction {
    /// Enter [`RamState::Standby`].
    Standby,
    /// Enter [`RamState::DeepSleep`].
    DeepSleep,
    /// Ensure [`RamState::Active`].
    EnsureActive,
}

/// Wire form of [`RamState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireRamState {
    /// [`RamState::Active`].
    Active,
    /// [`RamState::Standby`].
    Standby,
    /// [`RamState::DeepSleep`].
    DeepSleep,
}

impl From<RamState> for WireRamState {
    fn from(state: RamState) -> Self {
        match state {
            RamState::Active => Self::Active,
            RamState::Standby => Self::Standby,
            RamState::DeepSleep => Self::DeepSleep,
        }
    }
}

impl From<WireRamState> for RamState {
    fn from(state: WireRamState) -> Self {
        match state {
            WireRamState::Active => Self::Active,
            WireRamState::Standby => Self::Standby,
            WireRamState::DeepSleep => Self::DeepSleep,
        }
    }
}

/// Wire form of an `owo_asr::HotwordEntry` (zeroized on drop, redacted in `Debug`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireHotword {
    /// Canonical term.
    pub term: String,
    /// Phonetic aliases.
    #[serde(default)]
    pub aliases: Vec<String>,
}

impl Drop for WireHotword {
    fn drop(&mut self) {
        self.term.zeroize();
        self.aliases.iter_mut().for_each(Zeroize::zeroize);
    }
}

impl fmt::Debug for WireHotword {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WireHotword")
            .field("term", &REDACTED)
            .field("alias_count", &self.aliases.len())
            .finish()
    }
}

/// Wire form of an `owo_dictation::RetrievedCandidate` (zeroized on drop, redacted in `Debug`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireCandidate {
    /// Canonical spelling.
    pub canonical: String,
    /// Partition category.
    pub category: PhoneticCategory,
    /// Hybrid rerank score.
    pub score: f32,
    /// Matched normalized n-gram.
    pub matched_ngram: String,
    /// Whether exact casing is enforced.
    pub case_sensitive: bool,
}

impl From<&RetrievedCandidate> for WireCandidate {
    fn from(c: &RetrievedCandidate) -> Self {
        Self {
            canonical: c.canonical.clone(),
            category: c.category,
            score: c.score,
            matched_ngram: c.matched_ngram.clone(),
            case_sensitive: c.case_sensitive,
        }
    }
}

impl From<&WireCandidate> for RetrievedCandidate {
    fn from(c: &WireCandidate) -> Self {
        Self {
            canonical: c.canonical.clone(),
            category: c.category,
            score: c.score,
            matched_ngram: c.matched_ngram.clone(),
            case_sensitive: c.case_sensitive,
        }
    }
}

impl Drop for WireCandidate {
    fn drop(&mut self) {
        self.canonical.zeroize();
        self.matched_ngram.zeroize();
    }
}

impl fmt::Debug for WireCandidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WireCandidate")
            .field("canonical", &REDACTED)
            .field("category", &self.category)
            .field("score", &self.score)
            .finish()
    }
}

/// Wire form of an `owo_asr::WordSpan` (zeroized on drop).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireWord {
    /// Word text.
    pub text: String,
    /// Start offset in ms.
    pub start_ms: u64,
    /// End offset in ms.
    pub end_ms: u64,
    /// Confidence in `0.0..=1.0`.
    pub confidence: f32,
}

impl Drop for WireWord {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

/// Wire form of an `owo_asr::AsrSegment` (zeroized on drop).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireSegment {
    /// Segment text.
    pub text: String,
    /// Start offset in ms.
    pub start_ms: u64,
    /// End offset in ms.
    pub end_ms: u64,
    /// Mean confidence in `0.0..=1.0`.
    pub avg_confidence: f32,
    /// Word spans.
    #[serde(default)]
    pub words: Vec<WireWord>,
}

impl Drop for WireSegment {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

/// Wire form of an `owo_asr::AsrTranscript` (text zeroized on drop, redacted in `Debug`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireTranscript {
    /// Ordered segments.
    pub segments: Vec<WireSegment>,
    /// Audio duration in ms.
    pub audio_duration_ms: u64,
    /// Backend inference wall time in ms.
    pub inference_ms: f64,
}

impl WireTranscript {
    /// Copies an [`AsrTranscript`] into its wire form.
    #[must_use]
    pub fn from_transcript(t: &AsrTranscript) -> Self {
        Self {
            segments: t
                .segments
                .iter()
                .map(|seg| WireSegment {
                    text: seg.text().to_owned(),
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    avg_confidence: seg.avg_confidence,
                    words: seg
                        .words
                        .iter()
                        .map(|w| WireWord {
                            text: w.text().to_owned(),
                            start_ms: w.start_ms,
                            end_ms: w.end_ms,
                            confidence: w.confidence,
                        })
                        .collect(),
                })
                .collect(),
            audio_duration_ms: t.metrics.audio_duration_ms,
            inference_ms: t.metrics.inference_ms,
        }
    }

    /// Rebuilds an [`AsrTranscript`] through the validating `owo-asr` constructors.
    pub fn to_transcript(&self) -> AsrResult<AsrTranscript> {
        let segments = self
            .segments
            .iter()
            .map(|seg| {
                let words = seg
                    .words
                    .iter()
                    .map(|w| WordSpan::new(w.text.as_str(), w.start_ms, w.end_ms, w.confidence))
                    .collect::<AsrResult<Vec<_>>>()?;
                AsrSegment::new(
                    seg.text.as_str(),
                    seg.start_ms,
                    seg.end_ms,
                    words,
                    seg.avg_confidence,
                )
            })
            .collect::<AsrResult<Vec<_>>>()?;
        Ok(AsrTranscript {
            segments,
            metrics: AsrMetrics {
                audio_duration_ms: self.audio_duration_ms,
                inference_ms: self.inference_ms,
                rtfx: AsrMetrics::compute_rtfx(self.audio_duration_ms, self.inference_ms),
                ..AsrMetrics::default()
            },
        })
    }
}

impl fmt::Debug for WireTranscript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WireTranscript")
            .field("segment_count", &self.segments.len())
            .field("text", &REDACTED)
            .field("audio_duration_ms", &self.audio_duration_ms)
            .field("inference_ms", &self.inference_ms)
            .finish()
    }
}

/// Cleaned text returned by [`CoreResponse::CleanupText`] (zeroized on drop, redacted in `Debug`).
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupTextReply {
    /// Cleaned text.
    pub text: String,
}

impl Drop for CleanupTextReply {
    fn drop(&mut self) {
        self.text.zeroize();
    }
}

impl fmt::Debug for CleanupTextReply {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CleanupTextReply")
            .field("text", &REDACTED)
            .finish()
    }
}

impl fmt::Debug for CoreRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ping => write!(f, "CoreRequest::Ping"),
            Self::DictateText {
                record_id,
                is_command_mode,
                persist,
                ..
            } => f
                .debug_struct("CoreRequest::DictateText")
                .field("record_id", record_id)
                .field("raw_asr", &REDACTED)
                .field("is_command_mode", is_command_mode)
                .field("persist", persist)
                .finish(),
            Self::DictatePcm {
                record_id,
                sample_rate_hz,
                pcm_samples,
                persist,
                ..
            } => f
                .debug_struct("CoreRequest::DictatePcm")
                .field("record_id", record_id)
                .field("sample_rate_hz", sample_rate_hz)
                .field("pcm_sample_count", &pcm_samples.len())
                .field("persist", persist)
                .finish(),
            Self::ListTranscripts { offset, limit } => f
                .debug_struct("CoreRequest::ListTranscripts")
                .field("offset", offset)
                .field("limit", limit)
                .finish(),
            Self::GetTranscript { id } => f
                .debug_struct("CoreRequest::GetTranscript")
                .field("id", id)
                .finish(),
            Self::Configure(config) => f
                .debug_tuple("CoreRequest::Configure")
                .field(config)
                .finish(),
            Self::TranscribeSegment {
                hotwords,
                language_tag,
                start_host_time,
                progressive_chunk,
            } => f
                .debug_struct("CoreRequest::TranscribeSegment")
                .field("hotword_count", &hotwords.len())
                .field("language_tag", language_tag)
                .field("start_host_time", start_host_time)
                .field("progressive_chunk", progressive_chunk)
                .finish(),
            Self::CleanupWarm { system_prompt } => f
                .debug_struct("CoreRequest::CleanupWarm")
                .field("system_prompt_len", &system_prompt.len())
                .finish(),
            Self::CleanupRewrite {
                phonetic_candidates,
                max_tokens,
                ..
            } => f
                .debug_struct("CoreRequest::CleanupRewrite")
                .field("user_turn", &REDACTED)
                .field("transcript", &REDACTED)
                .field("phonetic_candidate_count", &phonetic_candidates.len())
                .field("max_tokens", max_tokens)
                .finish(),
            Self::CleanupTruncate { keep_tokens } => f
                .debug_struct("CoreRequest::CleanupTruncate")
                .field("keep_tokens", keep_tokens)
                .finish(),
            Self::CleanupZeroKv => write!(f, "CoreRequest::CleanupZeroKv"),
            Self::CleanupLifecycle { action } => f
                .debug_struct("CoreRequest::CleanupLifecycle")
                .field("action", action)
                .finish(),
        }
    }
}

/// Response returned from `owo-core.xpc` to `owo-ui`.
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CoreResponse {
    /// Health response.
    Pong {
        /// Canonical XPC service identifier.
        service_id: String,
        /// Package version.
        version: String,
        /// Whether `setrlimit(RLIMIT_CORE, 0)` succeeded at startup.
        core_dumps_disabled: bool,
        /// Total LLM KV-cache wipes performed since launch.
        kv_cache_clears: u64,
        /// Active local ASR backend identifier (e.g. `coreml-ane-parakeet-tdt` / `apple-on-device-speech`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asr_backend: Option<String>,
        /// Active local cleanup backend identifier (`qwen3-metal` or `deterministic`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cleanup_backend: Option<String>,
        /// Why the preferred ASR backend is not the active one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asr_fallback_reason: Option<String>,
        /// Why the preferred cleanup backend is not the active one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cleanup_fallback_reason: Option<String>,
        /// Whether the active ASR backend uses hotwords.
        #[serde(default)]
        asr_supports_hotwords: bool,
    },
    /// ASR result for [`CoreRequest::TranscribeSegment`].
    Transcript(WireTranscript),
    /// Static prefix warmed by [`CoreRequest::CleanupWarm`].
    PrefixWarmed {
        /// Prefix length in KV tokens.
        token_len: usize,
    },
    /// Cleaned text for [`CoreRequest::CleanupRewrite`].
    CleanupText(CleanupTextReply),
    /// Cleanup KV/lifecycle op done; carries the resulting RAM state.
    CleanupAck {
        /// Cleanup backend RAM state after the op.
        ram_state: WireRamState,
    },
    /// Cleaned dictation response (sensitive text redacted in `Debug`).
    Dictation(DictationReply),
    /// Paginated encrypted transcript summaries.
    TranscriptList {
        /// Total number of stored transcripts.
        total: usize,
        /// Summaries in the requested page.
        entries: Vec<TranscriptSummary>,
    },
    /// Decrypted transcript payload.
    TranscriptDetail {
        /// Transcript slug ID.
        id: String,
        /// Optional title.
        title: Option<String>,
        /// Clean transcript text.
        clean_text: String,
        /// Rendered timestamped Markdown.
        markdown: String,
    },
    /// Typed fail-closed error response.
    Error {
        /// Stable machine-readable error code.
        code: String,
        /// Non-sensitive diagnostic message.
        message: String,
    },
}

/// Cleaned dictation payload returned by [`CoreResponse::Dictation`].
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictationReply {
    /// Transcript record ID.
    pub record_id: String,
    /// Final verified, post-processed, snippet-hydrated text ready for cursor injection.
    pub clean_text: String,
    /// Execution path name (e.g., `llm_accepted`, `guard_fallback`, `clean_fast_path`).
    pub execution_path: String,
    /// Count of 7-layer guard violations detected (0 on clean accept/bypass).
    pub guard_violation_count: usize,
    /// Whether the dictation was persisted AEAD-encrypted into `owo-store`.
    pub persisted: bool,
    /// Whether the cleanup LLM's KV cache was explicitly wiped after this turn.
    pub kv_cache_cleared: bool,
    /// Optional post-sentinel cleanup input (redacted in `Debug`, zeroized on drop, `None` when
    /// hydrated snippet payloads are present).
    #[serde(default)]
    pub cleanup_input: Option<String>,
    /// Optional raw cleanup LLM output before hydration (redacted in `Debug`, zeroized on drop).
    #[serde(default)]
    pub cleanup_output: Option<String>,
    /// Names of any 7-layer guard violations recorded on this turn.
    #[serde(default)]
    pub guard_violations: Vec<String>,
    /// Whether Sentinel Snippet hydration substituted a personal snippet payload.
    #[serde(default)]
    pub used_snippet_hydration: bool,
    /// Cleanup stage (`S3`) latency in milliseconds.
    #[serde(default)]
    pub cleanup_latency_ms: u64,
}

impl ZeroizeOnDrop for DictationReply {}

impl Drop for DictationReply {
    fn drop(&mut self) {
        self.clean_text.zeroize();
        if let Some(s) = &mut self.cleanup_input {
            s.zeroize();
        }
        if let Some(s) = &mut self.cleanup_output {
            s.zeroize();
        }
    }
}

impl fmt::Debug for DictationReply {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationReply")
            .field("record_id", &self.record_id)
            .field("clean_text", &REDACTED)
            .field("execution_path", &self.execution_path)
            .field("guard_violation_count", &self.guard_violation_count)
            .field("persisted", &self.persisted)
            .field("kv_cache_cleared", &self.kv_cache_cleared)
            .field(
                "cleanup_input",
                &self.cleanup_input.as_ref().map(|_| REDACTED),
            )
            .field(
                "cleanup_output",
                &self.cleanup_output.as_ref().map(|_| REDACTED),
            )
            .field("guard_violations", &self.guard_violations)
            .field("used_snippet_hydration", &self.used_snippet_hydration)
            .field("cleanup_latency_ms", &self.cleanup_latency_ms)
            .finish()
    }
}

impl fmt::Debug for CoreResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pong {
                service_id,
                version,
                core_dumps_disabled,
                kv_cache_clears,
                asr_backend,
                cleanup_backend,
                asr_fallback_reason,
                cleanup_fallback_reason,
                asr_supports_hotwords,
            } => f
                .debug_struct("CoreResponse::Pong")
                .field("service_id", service_id)
                .field("version", version)
                .field("core_dumps_disabled", core_dumps_disabled)
                .field("kv_cache_clears", kv_cache_clears)
                .field("asr_backend", asr_backend)
                .field("cleanup_backend", cleanup_backend)
                .field("asr_fallback_reason", asr_fallback_reason)
                .field("cleanup_fallback_reason", cleanup_fallback_reason)
                .field("asr_supports_hotwords", asr_supports_hotwords)
                .finish(),
            Self::Transcript(t) => f.debug_tuple("CoreResponse::Transcript").field(t).finish(),
            Self::PrefixWarmed { token_len } => f
                .debug_struct("CoreResponse::PrefixWarmed")
                .field("token_len", token_len)
                .finish(),
            Self::CleanupText(reply) => f
                .debug_tuple("CoreResponse::CleanupText")
                .field(reply)
                .finish(),
            Self::CleanupAck { ram_state } => f
                .debug_struct("CoreResponse::CleanupAck")
                .field("ram_state", ram_state)
                .finish(),
            Self::Dictation(reply) => f
                .debug_tuple("CoreResponse::Dictation")
                .field(reply)
                .finish(),
            Self::TranscriptList { total, entries } => f
                .debug_struct("CoreResponse::TranscriptList")
                .field("total", total)
                .field("entry_count", &entries.len())
                .finish(),
            Self::TranscriptDetail { id, title, .. } => f
                .debug_struct("CoreResponse::TranscriptDetail")
                .field("id", id)
                .field("title", title)
                .field("clean_text", &REDACTED)
                .field("markdown", &REDACTED)
                .finish(),
            Self::Error { code, message } => f
                .debug_struct("CoreResponse::Error")
                .field("code", code)
                .field("message", message)
                .finish(),
        }
    }
}

/// Encodes a [`CoreRequest`] into bounded JSON bytes.
pub fn encode_request(req: &CoreRequest) -> XpcCoreResult<Vec<u8>> {
    let bytes = serde_json::to_vec(req).map_err(|err| XpcCoreError::Codec {
        context: "encode CoreRequest",
        message: err.to_string(),
    })?;
    if bytes.len() > MAX_XPC_FRAME_BYTES {
        return Err(XpcCoreError::FrameTooLarge {
            actual: bytes.len(),
            max: MAX_XPC_FRAME_BYTES,
        });
    }
    Ok(bytes)
}

/// Decodes a [`CoreRequest`] from bounded JSON bytes.
pub fn decode_request(bytes: &[u8]) -> XpcCoreResult<CoreRequest> {
    if bytes.len() > MAX_XPC_FRAME_BYTES {
        return Err(XpcCoreError::FrameTooLarge {
            actual: bytes.len(),
            max: MAX_XPC_FRAME_BYTES,
        });
    }
    // Serde's internally-tagged enum `deny_unknown_fields` skips extra keys on unit variants
    // such as `Ping`, so verify object key count explicitly for unit ops.
    let val: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|err| XpcCoreError::Codec {
            context: "decode CoreRequest",
            message: err.to_string(),
        })?;
    if let Some(obj) = val.as_object()
        && let Some(op @ ("ping" | "cleanup_zero_kv")) =
            obj.get("op").and_then(serde_json::Value::as_str)
        && obj.len() > 1
    {
        return Err(XpcCoreError::Codec {
            context: "decode CoreRequest",
            message: format!("unknown field in {op} request"),
        });
    }
    serde_json::from_value(val).map_err(|err| XpcCoreError::Codec {
        context: "decode CoreRequest",
        message: err.to_string(),
    })
}

/// Encodes a [`CoreResponse`] into bounded JSON bytes.
pub fn encode_response(resp: &CoreResponse) -> XpcCoreResult<Vec<u8>> {
    let bytes = serde_json::to_vec(resp).map_err(|err| XpcCoreError::Codec {
        context: "encode CoreResponse",
        message: err.to_string(),
    })?;
    if bytes.len() > MAX_XPC_FRAME_BYTES {
        return Err(XpcCoreError::FrameTooLarge {
            actual: bytes.len(),
            max: MAX_XPC_FRAME_BYTES,
        });
    }
    Ok(bytes)
}

/// Decodes a [`CoreResponse`] from bounded JSON bytes.
pub fn decode_response(bytes: &[u8]) -> XpcCoreResult<CoreResponse> {
    if bytes.len() > MAX_XPC_FRAME_BYTES {
        return Err(XpcCoreError::FrameTooLarge {
            actual: bytes.len(),
            max: MAX_XPC_FRAME_BYTES,
        });
    }
    serde_json::from_slice(bytes).map_err(|err| XpcCoreError::Codec {
        context: "decode CoreResponse",
        message: err.to_string(),
    })
}

/// Serde default for fields that are on unless a caller turns them off.
fn default_true() -> bool {
    true
}

/// Serde default page size for `list_transcripts`.
fn default_limit() -> usize {
    50
}

/// Encodes 16 kHz `f32` samples as the little-endian `owo_pcm` sidecar.
#[must_use]
pub fn encode_pcm_sidecar(samples: &[f32]) -> Zeroizing<Vec<u8>> {
    Zeroizing::new(samples.iter().flat_map(|s| s.to_le_bytes()).collect())
}

/// Decodes the `owo_pcm` sidecar: non-empty, a whole number of `f32`s, at most
/// [`MAX_XPC_PCM_BYTES`]. Finite-sample checks happen in `AsrRequest::new`.
pub fn decode_pcm_sidecar(bytes: &[u8]) -> XpcCoreResult<Zeroizing<Vec<f32>>> {
    if bytes.is_empty() || bytes.len() > MAX_XPC_PCM_BYTES || !bytes.len().is_multiple_of(4) {
        return Err(XpcCoreError::InvalidArgument {
            field: "pcm",
            reason: format!(
                "sidecar is {} bytes; must be a non-zero multiple of 4 up to {MAX_XPC_PCM_BYTES}",
                bytes.len()
            ),
        });
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(Zeroizing::new(
        chunks.iter().map(|c| f32::from_le_bytes(*c)).collect(),
    ))
}
