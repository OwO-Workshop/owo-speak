//! Typed, size-bounded, redacted XPC IPC protocol between `owo-ui` and `owo-core.xpc`.

use std::fmt;

use owo_core::AppContext;
use owo_dictation::ProfileSignalsOwned;
use owo_store::TranscriptSummary;
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::error::{XpcCoreError, XpcCoreResult};

/// Maximum serialized IPC frame size (`256 KiB`).
pub const MAX_XPC_FRAME_BYTES: usize = 256 * 1024;

/// Maximum PCM samples accepted in an inline `DictatePcm` fallback request (`10 s @ 16 kHz`).
pub const MAX_INLINE_PCM_SAMPLES: usize = 160_000;

/// Redaction sentinel for `Debug` formatting on sensitive payloads.
const REDACTED: &str = "[REDACTED]";

/// Request sent from `owo-ui` (or CLI / in-process test harness) to `owo-core.xpc`.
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
            } => f
                .debug_struct("CoreResponse::Pong")
                .field("service_id", service_id)
                .field("version", version)
                .field("core_dumps_disabled", core_dumps_disabled)
                .field("kv_cache_clears", kv_cache_clears)
                .field("asr_backend", asr_backend)
                .field("cleanup_backend", cleanup_backend)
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
        && obj.get("op").and_then(serde_json::Value::as_str) == Some("ping")
        && obj.len() > 1
    {
        return Err(XpcCoreError::Codec {
            context: "decode CoreRequest",
            message: "unknown field in ping request".to_owned(),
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

fn default_true() -> bool {
    true
}

fn default_limit() -> usize {
    50
}
