//! Zero-network local cleanup LLM orchestration and inference engine for OwO Speak.
//!
//! Defines the narrow, backend-agnostic [`CleanupBackend`] and [`TokenStepBackend`] seams,
//! a generic pure-Rust Prompt Lookup Decoding (PLD) engine, an always-available zero-weight
//! [`DeterministicCleanupBackend`], a safe-Rust GGUF pre-validator, a feature-gated
//! `--features llama-metal` Metal prototype backend, and the 3-state 16 GB Apple Silicon
//! unified-memory lifecycle coordinator wired to macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Narrow `CleanupBackend` and `TokenStepBackend` traits, redacted request/response types,
/// and static Qwen3 `/no_think` prompt formatting.
pub mod backend;
/// Always-available zero-weight deterministic cleanup backend for CI and smoke tests.
pub mod deterministic;
/// Typed domain errors for `owo-llm`.
pub mod error;
/// Safe-Rust GGUF binary header/tensor/SHA-256 pre-validator and pickle ban.
pub mod gguf_validate;
/// Three-state 16 GB Apple Silicon RAM lifecycle coordinator and macOS memory-pressure source.
pub mod lifecycle;
/// Feature-gated (`--features llama-metal`) security-hardened `llama.cpp` Metal backend.
#[cfg(feature = "llama-metal")]
pub mod llama_metal;
/// Generic pure-Rust zero-extra-RAM Prompt Lookup Decoding (PLD) engine.
pub mod pld;

pub use backend::{
    CLEANED_CLOSE_TAG, CLEANED_OPEN_TAG, CleanupBackend, CleanupRequest, CleanupResponse,
    CleanupTelemetry, DEFAULT_CONTEXT_TOKENS, DEFAULT_REPEAT_PENALTY, DEFAULT_TEMPERATURE,
    PrefixHandle, RamState, TokenStepBackend, compute_max_tokens, format_qwen3_full_prompt,
    format_qwen3_system_prefix, format_qwen3_user_turn_and_prefill,
};
pub use deterministic::{
    DeterministicCleanupBackend, apply_deterministic_command_transform,
    clean_transcript_deterministic, clean_transcript_deterministic_with_candidates,
};
pub use error::{LlmError, LlmResult};
pub use gguf_validate::{
    BANNED_PICKLE_EXTENSIONS, DEFAULT_GGUF_ALIGNMENT, DEFAULT_MAX_ARRAY_LEN,
    DEFAULT_MAX_HEADER_BYTES, DEFAULT_MAX_METADATA_KV_COUNT, DEFAULT_MAX_STRING_BYTES,
    DEFAULT_MAX_TENSOR_COUNT, DEFAULT_MAX_TENSOR_DIMS, GGUF_MAGIC, GGUF_MAX_VERSION,
    GGUF_MIN_VERSION, GgufLimits, MAX_GGUF_ALIGNMENT, ModelManifestPin, ValidatedGguf,
    reject_pickle_extension, validate_gguf_bytes, validate_gguf_file,
};
pub use lifecycle::{
    APPLE_SILICON_PAGE_SIZE, DEFAULT_DEEP_SLEEP_IDLE_MS, DEFAULT_STANDBY_IDLE_MS,
    GcdUserInitiatedDispatcher, LifecycleClock, LifecycleConfig, MappedWeightRegion,
    MemoryAdviceHook, MemoryLifecycleCoordinator, MemoryPressureLevel, MemoryPressureMonitor,
    MetalPurgeableState, OsMemoryAdvice, ReloadDispatcher, SystemLifecycleClock,
    align_madvise_range, decode_pressure_flags,
};
#[cfg(feature = "llama-metal")]
pub use llama_metal::{
    DynamicLibLlama, KvCacheQuant, LlamaMetalBackend, LlamaMetalConfig, LlamaRuntimeOps,
};
pub use pld::{
    DEFAULT_DRAFT_K, MAX_DRAFT_K, MIN_DRAFT_K, PLD_MAX_NGRAM, PLD_MIN_NGRAM, PldConfig, PldOutput,
    decode_vanilla_greedy, decode_with_pld, find_pld_draft,
};
