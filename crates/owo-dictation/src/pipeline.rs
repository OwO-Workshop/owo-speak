//! End-to-end `DictationPipeline` orchestrator with zeroizing redacted wrappers.

use std::fmt;
use std::sync::Arc;

use owo_core::{AppContext, SensitiveText};
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::code_format::format_code_mode;
use crate::error::{DictationError, DictationResult};
use crate::fast_path::{FastPathDecision, classify_fast_path};
use crate::guard::{GuardConfig, GuardInput, GuardOutcome, GuardViolation, verify_and_clean};
use crate::itn::{apply_spoken_punctuation, normalize_itn_pre_llm};
use crate::phonetic_rag::{
    DEFAULT_MAX_PHONETIC_CANDIDATES, DEFAULT_MIN_PHONETIC_SCORE, PhoneticIndex, PhoneticRetrieval,
    RetrievedCandidate,
};
use crate::profiles::{AppProfile, ProfileSignals, apply_post_rules, classify_from_context};
use crate::prompt::{
    OsRandomSource, PromptBundle, RandomSource, SpotlightingConfig, build_prompt_bundle_with_mode,
    strip_chatml_and_think_tokens, strip_invisible_and_control,
};
use crate::snippets::{Clock, SnippetEngine, SnippetHydrationTable, SnippetPrePass, SystemClock};

/// Maximum raw ASR input length in characters accepted per turn (`16,384`).
pub const MAX_RAW_ASR_CHARS: usize = 16_384;
/// Maximum LLM output length in characters accepted per turn (`32,768`).
pub const MAX_LLM_OUTPUT_CHARS: usize = 32_768;

/// Redaction sentinel emitted by `Debug` on sensitive pipeline types.
const REDACTED: &str = "[REDACTED]";

/// Configuration tuning `DictationPipeline` thresholds and safety options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineConfig {
    /// Maximum retrieved phonetic candidates injected into the user turn (`<= 12`).
    pub max_phonetic_candidates: usize,
    /// Minimum hybrid phonetic score threshold (`>= 0.65`).
    pub min_phonetic_score: f32,
    /// Spotlighting and datamarking configuration.
    pub spotlighting: SpotlightingConfig,
    /// 7-layer post-LLM guard thresholds.
    pub guard: GuardConfig,
    /// Whether `Terminal` profile bypasses prose LLM by default (`true`).
    pub bypass_llm_for_terminal: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            max_phonetic_candidates: DEFAULT_MAX_PHONETIC_CANDIDATES,
            min_phonetic_score: DEFAULT_MIN_PHONETIC_SCORE,
            spotlighting: SpotlightingConfig::default(),
            guard: GuardConfig::default(),
            bypass_llm_for_terminal: true,
        }
    }
}

/// Which path produced a [`FinalizedUtterance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionPath {
    /// Phase 1a standalone snippet matched and bypassed LLM in `<1 ms`.
    StandaloneSnippet,
    /// Clean-utterance fast-path bypassed LLM in `<1 ms`.
    CleanFastPath,
    /// App profile (`Search` or `Terminal`) bypassed LLM directly.
    ProfileBypass,
    /// Cleanup LLM output passed all 7 guard layers.
    LlmAccepted,
    /// Cleanup LLM output failed one or more guard layers; deterministic fallback returned.
    GuardFallback,
}

/// Finalized, verified, post-processed, and hydrated utterance ready for cursor injection.
pub struct FinalizedUtterance {
    /// Final safe text wrapped in a zeroizing redacted container.
    pub text: SensitiveText,
    /// Execution path taken for this turn.
    pub path: ExecutionPath,
    /// Classified application profile applied to this turn.
    pub profile: AppProfile,
    /// Violations recorded if [`ExecutionPath::GuardFallback`] ran (empty otherwise).
    pub violations: Vec<GuardViolation>,
}

impl ZeroizeOnDrop for FinalizedUtterance {}

impl FinalizedUtterance {
    /// Exposes the final text string slice for cursor injection.
    pub fn expose_text(&self) -> &str {
        self.text.expose()
    }
}

impl fmt::Debug for FinalizedUtterance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FinalizedUtterance")
            .field("text", &REDACTED)
            .field("path", &self.path)
            .field("profile", &self.profile)
            .field("violations", &self.violations)
            .finish()
    }
}

/// Prepared LLM turn state carried across local model inference into [`DictationPipeline::finalize_turn`].
pub struct LlmTurn {
    /// Assembled KV-cache-preserving spotlighted prompt bundle.
    pub prompt: PromptBundle,
    /// Classified application profile.
    pub profile: AppProfile,
    /// Active phonetic candidates retrieved for this turn.
    pub phonetic: PhoneticRetrieval,
    /// Sanitized raw ASR transcript retained for 7-layer guard grounding.
    pub(crate) raw_asr_sanitized: Zeroizing<String>,
    /// Post-sentinel raw ASR transcript retained for deterministic fallback.
    pub(crate) post_sentinel_asr: Zeroizing<String>,
    /// Turn-local snippet hydration table.
    pub(crate) snippet_table: SnippetHydrationTable,
    /// Optional untrusted selected text snapshot for Layer 4 entity checks.
    pub(crate) selected_text: Option<Zeroizing<String>>,
    /// Optional untrusted surrounding context snapshot for Layer 4 injection checks.
    pub(crate) surrounding_context: Option<Zeroizing<String>>,
    /// Whether Command Mode was active.
    pub(crate) is_command_mode: bool,
}

impl ZeroizeOnDrop for LlmTurn {}

impl fmt::Debug for LlmTurn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmTurn")
            .field("prompt", &self.prompt)
            .field("profile", &self.profile)
            .field("raw_asr_sanitized", &REDACTED)
            .field("post_sentinel_asr", &REDACTED)
            .field("snippet_table", &self.snippet_table)
            .field(
                "selected_text",
                &self.selected_text.as_ref().map(|_| REDACTED),
            )
            .field(
                "surrounding_context",
                &self.surrounding_context.as_ref().map(|_| REDACTED),
            )
            .finish()
    }
}

/// Result of [`DictationPipeline::prepare_turn`].
#[derive(Debug)]
pub enum PreparedTurn {
    /// Turn bypassed the LLM completely in `<1 ms`.
    Bypassed(FinalizedUtterance),
    /// Turn requires local cleanup LLM inference followed by [`DictationPipeline::finalize_turn`].
    NeedsLlm(Box<LlmTurn>),
}

/// End-to-end local dictation intelligence pipeline.
pub struct DictationPipeline {
    snippets: SnippetEngine,
    phonetic: PhoneticIndex,
    clock: Arc<dyn Clock>,
    rng: Arc<dyn RandomSource>,
    config: PipelineConfig,
}

impl DictationPipeline {
    /// Creates a new [`DictationPipeline`] with production clock and OS CSPRNG.
    pub fn new(snippets: SnippetEngine, phonetic: PhoneticIndex, config: PipelineConfig) -> Self {
        Self {
            snippets,
            phonetic,
            clock: Arc::new(SystemClock),
            rng: Arc::new(OsRandomSource),
            config,
        }
    }

    /// Creates a [`DictationPipeline`] with injectable clock and randomness seams for tests.
    pub fn with_seams(
        snippets: SnippetEngine,
        phonetic: PhoneticIndex,
        clock: Arc<dyn Clock>,
        rng: Arc<dyn RandomSource>,
        config: PipelineConfig,
    ) -> Self {
        Self {
            snippets,
            phonetic,
            clock,
            rng,
            config,
        }
    }

    /// Runs deterministic pre-pass (snippets, profile classification, phonetic RAG, fast-path,
    /// and spotlighted prompt assembly).
    pub fn prepare_turn(&self, raw_asr: &str, ctx: &AppContext) -> DictationResult<PreparedTurn> {
        self.prepare_turn_with_signals(raw_asr, ctx, &ProfileSignals::default(), &[], false)
    }

    /// Runs deterministic pre-pass with explicit Accessibility signals, active IDE code symbols,
    /// and optional Command Mode routing.
    pub fn prepare_turn_with_signals(
        &self,
        raw_asr: &str,
        ctx: &AppContext,
        signals: &ProfileSignals<'_>,
        code_symbols: &[String],
        is_command_mode: bool,
    ) -> DictationResult<PreparedTurn> {
        let raw_char_len = raw_asr.chars().count();
        if raw_char_len > MAX_RAW_ASR_CHARS {
            return Err(DictationError::InputTooLarge {
                field: "raw_asr",
                actual: raw_char_len,
                max: MAX_RAW_ASR_CHARS,
            });
        }
        ctx.validate()?;

        let profile = classify_from_context(ctx, signals);
        let sanitized_raw = Zeroizing::new(strip_chatml_and_think_tokens(
            &strip_invisible_and_control(raw_asr),
        ));

        // 1. Two-phase Sentinel Snippets pre-pass (Phase 1a standalone / Phase 1b inline).
        let (post_sentinel_asr, snippet_table) = match self
            .snippets
            .pre_pass(sanitized_raw.as_str(), self.clock.as_ref())
        {
            SnippetPrePass::StandaloneBypass { hydrated } => {
                let final_text = if profile == AppProfile::Terminal {
                    apply_post_rules(profile, hydrated.as_str())
                } else {
                    hydrated.as_str().to_owned()
                };
                return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                    text: SensitiveText::new(final_text),
                    path: ExecutionPath::StandaloneSnippet,
                    profile,
                    violations: Vec::new(),
                }));
            }
            SnippetPrePass::InlineSubstituted { text, table } => (text, table),
        };

        // 2. Sub-millisecond Phonetic RAG over personal dictionary + active IDE code symbols.
        let phonetic = self.phonetic.retrieve(
            post_sentinel_asr.as_str(),
            code_symbols,
            self.config.max_phonetic_candidates,
            self.config.min_phonetic_score,
        );

        // 3. Profile bypass (`Search`, and `Terminal` unless explicitly opted into LLM cleanup).
        let should_profile_bypass = !is_command_mode
            && (profile == AppProfile::Search
                || (profile == AppProfile::Terminal && self.config.bypass_llm_for_terminal));
        if should_profile_bypass {
            let formatted = if profile == AppProfile::Terminal {
                format_code_mode(
                    &normalize_itn_pre_llm(post_sentinel_asr.as_str()),
                    profile,
                    code_symbols,
                    code_symbols,
                )
            } else {
                post_sentinel_asr.as_str().to_owned()
            };
            let hydrated = self
                .snippets
                .hydrate(&formatted, &snippet_table, self.clock.as_ref());
            let ruled = apply_post_rules(profile, hydrated.as_str());
            return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                text: SensitiveText::new(ruled),
                path: ExecutionPath::ProfileBypass,
                profile,
                violations: Vec::new(),
            }));
        }

        // 4. Clean-Utterance Fast-Path Bypass (<1 ms).
        if classify_fast_path(
            post_sentinel_asr.as_str(),
            profile,
            &phonetic,
            is_command_mode,
        ) == FastPathDecision::Bypass
        {
            let hydrated = self.snippets.hydrate(
                post_sentinel_asr.as_str(),
                &snippet_table,
                self.clock.as_ref(),
            );
            let ruled = apply_post_rules(profile, hydrated.as_str());
            return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                text: SensitiveText::new(ruled),
                path: ExecutionPath::CleanFastPath,
                profile,
                violations: Vec::new(),
            }));
        }

        // 4b. Pre-LLM deterministic Tier-A ITN + spoken punctuation + developer code formatting
        //     (for Dictation Mode only; Command Mode instructions stay verbatim).
        let normalized_for_llm = if is_command_mode {
            post_sentinel_asr.as_str().to_owned()
        } else {
            let itn = apply_spoken_punctuation(&normalize_itn_pre_llm(post_sentinel_asr.as_str()));
            format_code_mode(&itn, profile, code_symbols, code_symbols)
        };

        // 5. Assemble KV-cache-preserving, spotlighted prompt bundle.
        let prompt = build_prompt_bundle_with_mode(
            &normalized_for_llm,
            ctx,
            profile,
            &phonetic,
            self.config.spotlighting,
            self.rng.as_ref(),
            is_command_mode,
        )?;

        Ok(PreparedTurn::NeedsLlm(Box::new(LlmTurn {
            prompt,
            profile,
            phonetic,
            raw_asr_sanitized: sanitized_raw,
            post_sentinel_asr,
            snippet_table,
            selected_text: ctx
                .selected_text
                .as_ref()
                .map(|s| Zeroizing::new(strip_invisible_and_control(s))),
            surrounding_context: ctx
                .surrounding_context
                .as_ref()
                .map(|s| Zeroizing::new(strip_invisible_and_control(s))),
            is_command_mode,
        })))
    }

    /// Verifies `llm_output` through all 7 guard layers, applies app-profile post-rules,
    /// and hydrates any `«SNIP_N»` sentinels.
    pub fn finalize_turn(
        &self,
        prepared: PreparedTurn,
        llm_output: &str,
    ) -> DictationResult<FinalizedUtterance> {
        let turn = match prepared {
            PreparedTurn::Bypassed(utterance) => return Ok(utterance),
            PreparedTurn::NeedsLlm(turn) => turn,
        };

        let out_char_len = llm_output.chars().count();
        if out_char_len > MAX_LLM_OUTPUT_CHARS {
            return Err(DictationError::InputTooLarge {
                field: "llm_output",
                actual: out_char_len,
                max: MAX_LLM_OUTPUT_CHARS,
            });
        }

        let active_candidates: Vec<RetrievedCandidate> =
            turn.phonetic.all_candidates().cloned().collect();
        let expected_sentinels = turn.snippet_table.sentinels();
        let snippet_payloads = turn.snippet_table.payloads();

        let guard_input = GuardInput {
            raw_asr_sanitized: turn.raw_asr_sanitized.as_str(),
            post_sentinel_asr: turn.post_sentinel_asr.as_str(),
            profile: turn.profile,
            active_candidates: &active_candidates,
            expected_sentinels: &expected_sentinels,
            snippet_payloads: &snippet_payloads,
            selected_text: turn.selected_text.as_deref().map(String::as_str),
            surrounding_context: turn.surrounding_context.as_deref().map(String::as_str),
            is_command_mode: turn.is_command_mode,
        };

        let (verified_text, path, violations) =
            match verify_and_clean(&guard_input, llm_output, self.config.guard) {
                GuardOutcome::Accepted(text) => (text, ExecutionPath::LlmAccepted, Vec::new()),
                GuardOutcome::FallbackUsed { text, violations } => {
                    (text, ExecutionPath::GuardFallback, violations)
                }
            };

        // Apply deterministic app-profile post-rules before hydration so snippet payloads
        // (e.g. multi-line signatures or URLs) stay exact, while Terminal ALWAYS re-strips newlines.
        let ruled = apply_post_rules(turn.profile, verified_text.as_str());
        let hydrated = self
            .snippets
            .hydrate(&ruled, &turn.snippet_table, self.clock.as_ref());
        let final_text = if turn.profile == AppProfile::Terminal {
            apply_post_rules(turn.profile, hydrated.as_str())
        } else {
            hydrated.as_str().to_owned()
        };

        Ok(FinalizedUtterance {
            text: SensitiveText::new(final_text),
            path,
            profile: turn.profile,
            violations,
        })
    }
}
