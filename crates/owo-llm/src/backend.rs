//! Narrow, backend-agnostic `CleanupBackend` and `TokenStepBackend` traits,
//! redacted request/response types, and static Qwen3 `/no_think` chat formatting.

use std::fmt;

use owo_dictation::{ASSISTANT_PREFILL, PromptBundle, RetrievedCandidate};
use zeroize::Zeroizing;

use crate::error::{LlmError, LlmResult};

/// Redaction sentinel emitted by `Debug` on sensitive prompt and output wrappers.
const REDACTED: &str = "[REDACTED]";

/// Default context window length for local dictation cleanup (`2,048` tokens,
/// ~56–112 MiB Q8_0 KV footprint on Qwen3-0.6B/1.7B).
pub const DEFAULT_CONTEXT_TOKENS: usize = 2048;

/// Mandatory greedy decoding temperature (`0.0`) required for lossless PLD.
pub const DEFAULT_TEMPERATURE: f32 = 0.0;

/// Mandatory neutral repetition penalty (`1.0`) so technical identifiers are never corrupted.
pub const DEFAULT_REPEAT_PENALTY: f32 = 1.0;

/// Numerator for dynamic `max_tokens = ceil(input_tokens * 1.35) + 16`.
const MAX_TOKENS_NUMERATOR: usize = 135;

/// Denominator for dynamic `max_tokens = ceil(input_tokens * 1.35) + 16`.
const MAX_TOKENS_DENOMINATOR: usize = 100;

/// Fixed additive headroom tokens for dynamic `max_tokens`.
const MAX_TOKENS_HEADROOM: usize = 16;

/// Opening XML delimiter enforced on assistant cleanup outputs.
pub const CLEANED_OPEN_TAG: &str = "<cleaned>";

/// Closing XML stop sequence terminating cleanup outputs.
pub const CLEANED_CLOSE_TAG: &str = "</cleaned>";

/// Three-state unified memory residency lifecycle for 16 GB Apple Silicon Macs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RamState {
    /// Active (`0–90 s` after last dictation): weights mapped and hot, static KV prefix warm.
    Active,
    /// Standby (`90 s – 5 min` idle or `.warning` pressure): transient KV released, weights
    /// marked `MADV_DONTNEED` (16 KB aligned) and Metal buffers `MTLPurgeableState::Volatile`.
    Standby,
    /// Deep sleep (`> 5 min` idle or `.critical` pressure): weights and context dropped so RSS
    /// returns to ~35–60 MB.
    DeepSleep,
}

/// Handle returned by [`CleanupBackend::warm_static_prefix`] identifying the cached
/// static system-prompt prefix length in KV cache tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixHandle {
    /// Number of tokens occupied by the static system prompt prefix in KV cache.
    pub token_len: usize,
}

/// Redacted, zeroizing cleanup request submitted to [`CleanupBackend::rewrite_with_pld`].
pub struct CleanupRequest {
    /// Dynamic user turn (style header, vocabulary, spotlighted transcript/context).
    user_turn: Zeroizing<String>,
    /// Sanitized raw ASR transcript used as the Prompt Lookup Decoding n-gram haystack.
    raw_asr_transcript: Zeroizing<String>,
    /// Fixed assistant prefill (defaults to `<cleaned>`).
    assistant_prefill: &'static str,
    /// Optional explicit output token ceiling; when `None`, derived as
    /// `ceil(input_tokens * 1.35) + 16`.
    max_tokens: Option<usize>,
    /// Retrieved Phonetic RAG candidates for deterministic high-confidence alias substitution.
    phonetic_candidates: Vec<RetrievedCandidate>,
}

impl CleanupRequest {
    /// Builds a cleanup request from an explicit dynamic user turn and raw ASR transcript.
    #[must_use]
    pub fn new(user_turn: impl Into<String>, raw_asr_transcript: impl Into<String>) -> Self {
        Self {
            user_turn: Zeroizing::new(user_turn.into()),
            raw_asr_transcript: Zeroizing::new(raw_asr_transcript.into()),
            assistant_prefill: ASSISTANT_PREFILL,
            max_tokens: None,
            phonetic_candidates: Vec::new(),
        }
    }

    /// Builds a cleanup request directly from an `owo-dictation` [`PromptBundle`], extracting
    /// the spotlighted post-sentinel transcript inside `<{transcript_tag}>...</{transcript_tag}>`
    /// (or `<SELECTED_TEXT_*>` in Command Mode so PLD accelerates editing selected text) as the
    /// Prompt Lookup Decoding n-gram haystack.
    #[must_use]
    pub fn from_prompt_bundle(bundle: &PromptBundle) -> Self {
        let user_turn_str = bundle.user_turn.expose();
        let haystack_tag = if bundle.transcript_tag.starts_with("INSTRUCTION_")
            && let Some(sel_tag) = bundle.untrusted_data_tag.as_deref()
            && sel_tag.starts_with("SELECTED_TEXT_")
        {
            sel_tag
        } else {
            bundle.transcript_tag.as_str()
        };
        let open = format!("<{haystack_tag}>");
        let close = format!("</{haystack_tag}>");
        let extracted = user_turn_str
            .find(&open)
            .and_then(|start| {
                let after = &user_turn_str[start + open.len()..];
                after.find(&close).map(|end| after[..end].trim())
            })
            .unwrap_or(user_turn_str);

        Self {
            user_turn: Zeroizing::new(user_turn_str.to_owned()),
            raw_asr_transcript: Zeroizing::new(extracted.to_owned()),
            assistant_prefill: bundle.assistant_prefill,
            max_tokens: Some(bundle.max_tokens),
            phonetic_candidates: bundle.phonetic_candidates.clone(),
        }
    }

    /// Builds a cleanup request from an `owo-dictation` [`PromptBundle`] and an explicit
    /// raw ASR transcript haystack.
    #[must_use]
    pub fn from_prompt_bundle_with_transcript(
        bundle: &PromptBundle,
        raw_asr_transcript: &str,
    ) -> Self {
        Self {
            user_turn: Zeroizing::new(bundle.user_turn.expose().to_owned()),
            raw_asr_transcript: Zeroizing::new(raw_asr_transcript.to_owned()),
            assistant_prefill: bundle.assistant_prefill,
            max_tokens: Some(bundle.max_tokens),
            phonetic_candidates: bundle.phonetic_candidates.clone(),
        }
    }

    /// Attaches retrieved Phonetic RAG candidates for deterministic alias substitution.
    #[must_use]
    pub fn with_phonetic_candidates(mut self, candidates: Vec<RetrievedCandidate>) -> Self {
        self.phonetic_candidates = candidates;
        self
    }

    /// Overrides the dynamic output token ceiling.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Returns the dynamic user-turn text.
    #[must_use]
    pub fn user_turn(&self) -> &str {
        self.user_turn.as_str()
    }

    /// Returns the raw ASR transcript haystack used for Prompt Lookup Decoding.
    #[must_use]
    pub fn raw_asr_transcript(&self) -> &str {
        self.raw_asr_transcript.as_str()
    }

    /// Returns the fixed assistant turn prefill (`"<cleaned>"`).
    #[must_use]
    pub fn assistant_prefill(&self) -> &'static str {
        self.assistant_prefill
    }

    /// Returns the optional explicit `max_tokens` ceiling.
    #[must_use]
    pub fn max_tokens(&self) -> Option<usize> {
        self.max_tokens
    }

    /// Returns retrieved Phonetic RAG candidates attached to this turn.
    #[must_use]
    pub fn phonetic_candidates(&self) -> &[RetrievedCandidate] {
        self.phonetic_candidates.as_slice()
    }
}

impl fmt::Debug for CleanupRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CleanupRequest")
            .field("user_turn", &REDACTED)
            .field("raw_asr_transcript", &REDACTED)
            .field("assistant_prefill", &self.assistant_prefill)
            .field("max_tokens", &self.max_tokens)
            .field("phonetic_candidate_count", &self.phonetic_candidates.len())
            .finish()
    }
}

/// Per-turn non-sensitive latency and speculative-decoding telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanupTelemetry {
    /// Dynamic prompt tokens evaluated during prefill (excludes cached static prefix).
    pub prefill_tokens: usize,
    /// Output tokens produced during decode.
    pub decode_tokens: usize,
    /// Total model forward passes executed during decode (`<= decode_tokens` under PLD).
    pub forward_steps: usize,
    /// Fraction of proposed PLD draft tokens accepted (`0.0..=1.0`).
    pub pld_accept_rate: f64,
    /// Prefill wall-clock latency in milliseconds.
    pub prefill_ms: f64,
    /// Decode wall-clock latency in milliseconds.
    pub decode_ms: f64,
}

/// Redacted, zeroizing output returned by [`CleanupBackend::rewrite_with_pld`].
pub struct CleanupResponse {
    /// Cleaned transcript text (stripped of closing `</cleaned>` tag), zeroized on drop.
    pub text: Zeroizing<String>,
    /// Non-sensitive performance telemetry for the rewrite turn.
    pub telemetry: CleanupTelemetry,
}

impl fmt::Debug for CleanupResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CleanupResponse")
            .field("text", &REDACTED)
            .field("telemetry", &self.telemetry)
            .finish()
    }
}

/// Computes the dynamic generation token ceiling `ceil(input_tokens * 1.35) + 16`
/// using checked integer arithmetic (`PROG-072`).
pub fn compute_max_tokens(input_tokens: usize) -> LlmResult<usize> {
    let scaled =
        input_tokens
            .checked_mul(MAX_TOKENS_NUMERATOR)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "compute_max_tokens scale",
            })?;
    let rounded =
        scaled
            .checked_add(MAX_TOKENS_DENOMINATOR - 1)
            .ok_or(LlmError::ArithmeticOverflow {
                context: "compute_max_tokens ceil",
            })?;
    let quotient = rounded / MAX_TOKENS_DENOMINATOR;
    quotient
        .checked_add(MAX_TOKENS_HEADROOM)
        .ok_or(LlmError::ArithmeticOverflow {
            context: "compute_max_tokens headroom",
        })
}

/// Formats the static Qwen3 system turn prefix strictly in safe Rust without ever reading
/// untrusted GGUF `tokenizer.chat_template` Jinja metadata.
#[must_use]
pub fn format_qwen3_system_prefix(system_prompt: &str) -> Zeroizing<String> {
    let mut out = String::with_capacity(system_prompt.len() + 32);
    out.push_str("<|im_start|>system\n");
    out.push_str(system_prompt);
    out.push_str("<|im_end|>\n");
    Zeroizing::new(out)
}

/// Formats the dynamic Qwen3 `/no_think` user turn and assistant prefill strictly in safe Rust.
///
/// Injects an empty `<think>\n\n</think>\n` block so Qwen3 never wastes latency on hidden
/// chain-of-thought reasoning tokens, followed by `assistant_prefill` (`<cleaned>`).
#[must_use]
pub fn format_qwen3_user_turn_and_prefill(
    user_turn: &str,
    assistant_prefill: &str,
) -> Zeroizing<String> {
    let mut out = String::with_capacity(user_turn.len() + assistant_prefill.len() + 80);
    out.push_str("<|im_start|>user\n");
    out.push_str(user_turn);
    out.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n");
    out.push_str(assistant_prefill);
    Zeroizing::new(out)
}

/// Formats a complete Qwen3 `/no_think` prompt from static system prefix + dynamic user turn
/// + assistant prefill strictly in safe Rust.
#[must_use]
pub fn format_qwen3_full_prompt(
    system_prompt: &str,
    user_turn: &str,
    assistant_prefill: &str,
) -> Zeroizing<String> {
    let prefix = format_qwen3_system_prefix(system_prompt);
    let suffix = format_qwen3_user_turn_and_prefill(user_turn, assistant_prefill);
    let mut out = String::with_capacity(prefix.len() + suffix.len());
    out.push_str(prefix.as_str());
    out.push_str(suffix.as_str());
    Zeroizing::new(out)
}

/// Narrow, backend-agnostic seam consumed by `owo-core-xpc`, `owo-eval`, and `owo-speak`.
///
/// Allows swapping the `llama-metal` prototype for the pure-Rust + custom MSL `owo-qwen3-metal`
/// engine (`SPEAK-13`) with zero caller changes.
pub trait CleanupBackend: Send {
    /// Evaluates the static system prompt into the persistent KV prefix once so subsequent
    /// turns incur `0 ms` static-prefix prefill cost.
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle>;

    /// Rolls the KV cache back in O(1) to `keep_tokens` (used between turns and during
    /// speculative draft rejection).
    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()>;

    /// Prefills only the dynamic user turn + assistant prefill and decodes greedily via
    /// Prompt Lookup Decoding.
    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse>;

    /// Explicitly clears and zeros user-turn (or full) KV cache state so prior dictation
    /// never lingers in unified RAM or bleeds across turns.
    fn zero_kv_cache(&mut self) -> LlmResult<()>;

    /// Returns the backend's current unified-memory residency state.
    fn ram_state(&self) -> RamState;

    /// Transitions the backend to [`RamState::Standby`] (releases transient KV/compute state).
    fn enter_standby(&mut self) -> LlmResult<()>;

    /// Transitions the backend to [`RamState::DeepSleep`] (drops model weights and KV state).
    fn enter_deep_sleep(&mut self) -> LlmResult<()>;

    /// Ensures weights are loaded and ready in [`RamState::Active`].
    fn ensure_active(&mut self) -> LlmResult<()>;

    /// Returns a human-readable non-PII backend identifier (e.g. `"qwen3-metal"` or `"deterministic"`).
    fn backend_name(&self) -> &'static str {
        "unknown"
    }
}

/// Low-level token-step inference seam shared by both `--features llama-metal` and the
/// future `owo-qwen3-metal` engine (`SPEAK-13`) so both reuse the exact same pure-Rust
/// Prompt Lookup Decoding implementation (`RULE-027`).
pub trait TokenStepBackend: Send {
    /// Tokenizes UTF-8 text into model token IDs.
    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>>;

    /// Detokenizes a sequence of model token IDs into a zeroizing UTF-8 string.
    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>>;

    /// Evaluates `tokens` sequentially starting at KV position `start_pos` and returns the
    /// greedy argmax next-token prediction for every position in `tokens` (`output.len() == tokens.len()`).
    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>>;

    /// Truncates the KV cache to `keep_tokens`, discarding any speculative tail positions.
    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()>;

    /// Returns all End-of-Sequence token IDs that terminate generation immediately.
    fn eos_token_ids(&self) -> &[u32];
}
