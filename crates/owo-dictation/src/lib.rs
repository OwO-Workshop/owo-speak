//! Local dictation intelligence for OwO Speak: two-phase Sentinel Snippets,
//! sub-millisecond Phonetic RAG, app tone profiles, clean-utterance fast-path,
//! KV-cache-preserving spotlighting prompt assembly, and a 7-layer anti-chatbot /
//! prompt-injection verification gate.

#![forbid(unsafe_code)]

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Pure-Rust Developer & Code Mode formatter (`IdeCode` / `Terminal` flags, paths, casing, `@file`).
pub mod code_format;
/// Local auto-dictionary learner from observed post-paste user corrections.
pub mod dict_learn;
/// Typed domain errors for dictation pre-pass, prompt assembly, and verification.
pub mod error;
/// Sub-millisecond deterministic clean-utterance LLM bypass classifier.
pub mod fast_path;
/// Critical-path (`PROG-099`) pure 7-layer anti-chatbot and prompt-injection guard.
pub mod guard;
/// Pure-Rust hybrid Inverse Text Normalization (ITN) and conservative spoken punctuation.
pub mod itn;
/// Sub-millisecond Double Metaphone + SymSpell Phonetic RAG retriever.
pub mod phonetic_rag;
/// End-to-end `DictationPipeline` orchestrator with zeroizing redacted wrappers.
pub mod pipeline;
/// Frontmost application classification, compact `STYLE:` headers, and deterministic post-rules.
pub mod profiles;
/// Real-time VAD pause-triggered clause formatter with 1-clause self-repair holdback.
pub mod progressive;
/// Static KV-cacheable system prompt, Unicode hygiene, and per-request XML spotlighting.
pub mod prompt;
/// Two-phase `aho-corasick` Sentinel Snippets with bounded template hydration.
pub mod snippets;
/// Pure deterministic voice-command parser and undo-strategy sizing.
pub mod voice_commands;

pub use code_format::{BUILTIN_SLASH_COMMANDS, format_code_mode, format_code_mode_with_commands};
pub use dict_learn::{
    DICT_CANDIDATE_LEDGER_VERSION, DictCandidateLedger, DictCandidateRecord, LearnedCorrection,
    MAX_CANDIDATE_SPAN_WORDS, MAX_LCS_TOKENS, MAX_LEDGER_CANDIDATES, MIN_LEARN_HYBRID_SCORE,
    MIN_LEARN_JARO_WINKLER, PromotionOutcome, WordSubstitution, diff_word_substitutions,
    evaluate_substitution, extract_dictionary_candidates, looks_like_secret, merge_into_dictionary,
};
pub use error::{DictationError, DictationResult};
pub use fast_path::{FastPathDecision, FastPathReason, MAX_FAST_PATH_WORDS, classify_fast_path};
pub use guard::{
    GuardConfig, GuardInput, GuardOutcome, GuardViolation, is_all_filler_utterance,
    verify_and_clean,
};
pub use itn::{apply_spoken_punctuation, is_spoken_number_word, normalize_itn_pre_llm};
pub use phonetic_rag::{
    DEFAULT_MAX_PHONETIC_CANDIDATES, DEFAULT_MIN_PHONETIC_SCORE,
    HIGH_CONFIDENCE_PHONETIC_THRESHOLD, PhoneticCategory, PhoneticEntry, PhoneticIndex,
    PhoneticRetrieval, RetrievedCandidate, apply_high_confidence_phonetic_substitutions,
    decompound_identifier, double_metaphone, jaro_winkler, levenshtein,
};
pub use pipeline::{
    DictationPipeline, ExecutionPath, FinalizedUtterance, LlmTurn, PipelineConfig, PreparedTurn,
};
pub use profiles::{
    AppProfile, CODING_AGENT_PROCESS_NAMES, ProfileSignals, ProfileSignalsOwned, apply_post_rules,
    apply_style_preset, classify_profile, classify_profile_with_agent,
    is_known_coding_agent_process, resolve_style_preset, stitch_at_caret,
};
pub use progressive::{
    ProgressiveClauseFormatter, is_cross_clause_repair, join_dedup_clauses,
    strip_overlapping_prefix,
};
pub use prompt::{
    ASSISTANT_PREFILL, MAX_RECENT_STYLE_EXAMPLES, MAX_STYLE_EXAMPLE_CHARS,
    MAX_UNTRUSTED_CONTEXT_CHARS, OsRandomSource, PromptBundle, RandomSource, STATIC_SYSTEM_PROMPT,
    SpotlightingConfig, build_prompt_bundle, build_prompt_bundle_with_mode,
    build_prompt_bundle_with_style_examples, cap_untrusted_context, sanitize_dictionary_term,
    sanitize_style_example_text, strip_ansi_and_control_output, strip_chatml_and_think_tokens,
    strip_invisible_and_control,
};
pub use snippets::{
    Clock, FixedClock, SnippetEngine, SnippetHydrationTable, SnippetPrePass,
    SnippetTemplateContext, SystemClock, parse_snippets_toml,
};
pub use voice_commands::{
    MAX_TERMINAL_BACKSPACE_UNDO_CHARS, UndoStrategy, VoiceCommand, parse_voice_command,
    select_undo_strategy,
};
