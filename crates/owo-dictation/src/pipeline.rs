//! End-to-end `DictationPipeline` orchestrator with zeroizing redacted wrappers.

use std::fmt;
use std::sync::Arc;

use owo_core::{AppContext, CleanupLevel, SensitiveText, SpeakConfig, StylePreset, StyleSettings};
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
use crate::profiles::{
    AppProfile, ProfileSignals, apply_post_rules, apply_style_preset, classify_from_context,
    is_cli_command, resolve_style_preset,
};
use crate::prompt::{
    MAX_RECENT_STYLE_EXAMPLES, OsRandomSource, PromptBundle, RandomSource, SpotlightingConfig,
    build_prompt_bundle_with_style_examples, strip_chatml_and_think_tokens,
    strip_invisible_and_control,
};
use crate::snippets::{
    Clock, SnippetEngine, SnippetHydrationTable, SnippetPrePass, SnippetTemplateContext,
    SystemClock,
};

/// Maximum raw ASR input length in characters accepted per turn (`16,384`).
pub const MAX_RAW_ASR_CHARS: usize = 16_384;
/// Maximum LLM output length in characters accepted per turn (`32,768`).
pub const MAX_LLM_OUTPUT_CHARS: usize = 32_768;

/// Redaction sentinel emitted by `Debug` on sensitive pipeline types.
const REDACTED: &str = "[REDACTED]";

/// Configuration tuning `DictationPipeline` thresholds and safety options.
#[derive(Debug, Clone, PartialEq)]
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
    /// Cleanup aggressiveness level (`Verbatim`, `Light`, or `Medium`).
    pub cleanup_level: CleanupLevel,
    /// Context-aware style presets and per-app overrides from `[style]` in `speak.toml`.
    pub style: StyleSettings,
    /// Optional 2–3 shot recent personal style correction examples `(before, after)` injected
    /// strictly into the dynamic user turn (`RECENT_STYLE:`), preserving `STATIC_SYSTEM_PROMPT`.
    pub recent_style_examples: Vec<(String, String)>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            max_phonetic_candidates: DEFAULT_MAX_PHONETIC_CANDIDATES,
            min_phonetic_score: DEFAULT_MIN_PHONETIC_SCORE,
            spotlighting: SpotlightingConfig::default(),
            guard: GuardConfig::default(),
            bypass_llm_for_terminal: true,
            cleanup_level: CleanupLevel::Medium,
            style: StyleSettings::default(),
            recent_style_examples: Vec::new(),
        }
    }
}

impl PipelineConfig {
    /// Derives a [`PipelineConfig`] honoring `cleanup_level` and `[style]` presets from [`SpeakConfig`].
    #[must_use]
    pub fn from_speak_config(speak_config: &SpeakConfig) -> Self {
        Self {
            cleanup_level: speak_config.runtime.dictation.cleanup_level,
            style: speak_config.runtime.style.clone(),
            ..Self::default()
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
    /// Whether Sentinel Snippet hydration substituted a personal snippet payload on this turn.
    pub used_snippet_hydration: bool,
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
            .field("used_snippet_hydration", &self.used_snippet_hydration)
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
    /// Dynamic repository template variables (`{{branch}}`, `{{repo}}`, `{{active_file}}`).
    pub(crate) snippet_template_ctx: SnippetTemplateContext,
    /// Optional untrusted selected text snapshot for Layer 4 entity checks.
    pub(crate) selected_text: Option<Zeroizing<String>>,
    /// Optional untrusted surrounding context snapshot for Layer 4 injection checks.
    pub(crate) surrounding_context: Option<Zeroizing<String>>,
    /// Whether Command Mode was active.
    pub(crate) is_command_mode: bool,
    /// Resolved user [`StylePreset`] applied during [`DictationPipeline::finalize_turn`].
    pub(crate) style_preset: StylePreset,
}

impl ZeroizeOnDrop for LlmTurn {}

impl LlmTurn {
    /// Returns the post-sentinel sanitized ASR input (guaranteed free of hydrated snippet payloads).
    #[must_use]
    pub fn post_sentinel_asr_str(&self) -> &str {
        self.post_sentinel_asr.as_str()
    }

    /// Returns `true` when this turn contains inline Sentinel Snippet placeholders.
    #[must_use]
    pub fn has_inline_snippets(&self) -> bool {
        !self.snippet_table.sentinels().is_empty()
    }
}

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

    /// Returns the active [`PipelineConfig`].
    #[must_use]
    pub const fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Updates the active [`CleanupLevel`] (`Verbatim`, `Light`, or `Medium`).
    pub fn set_cleanup_level(&mut self, cleanup_level: CleanupLevel) {
        self.config.cleanup_level = cleanup_level;
    }

    /// Updates the active [`StyleSettings`] presets and per-app overrides.
    pub fn set_style_settings(&mut self, style: StyleSettings) {
        self.config.style = style;
    }

    /// Updates dynamic 2–3 shot personal style correction examples (capped at [`MAX_RECENT_STYLE_EXAMPLES`]).
    pub fn set_recent_style_examples(&mut self, examples: Vec<(String, String)>) {
        self.config.recent_style_examples = examples
            .into_iter()
            .take(MAX_RECENT_STYLE_EXAMPLES)
            .collect();
    }

    /// Applies `cleanup_level` and `style` from a validated [`SpeakConfig`].
    pub fn apply_speak_config(&mut self, speak_config: &SpeakConfig) {
        self.config.cleanup_level = speak_config.runtime.dictation.cleanup_level;
        self.config.style = speak_config.runtime.style.clone();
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
        let style_preset = resolve_style_preset(
            &self.config.style,
            &ctx.bundle_id,
            profile,
            signals.browser_host,
        );
        let snippet_template_ctx = SnippetTemplateContext {
            branch: signals.repo_branch.map(ToOwned::to_owned),
            repo: signals.repo_name.map(ToOwned::to_owned),
            active_file: signals.active_file.map(ToOwned::to_owned),
        };
        let sanitized_raw = Zeroizing::new(strip_chatml_and_think_tokens(
            &strip_invisible_and_control(raw_asr),
        ));

        // 1. Two-phase Sentinel Snippets pre-pass (Phase 1a standalone / Phase 1b inline).
        let (post_sentinel_asr, snippet_table) = match self.snippets.pre_pass_with_context(
            sanitized_raw.as_str(),
            self.clock.as_ref(),
            &snippet_template_ctx,
        ) {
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
                    used_snippet_hydration: true,
                }));
            }
            SnippetPrePass::InlineSubstituted { text, table } => (text, table),
        };

        let profile = if profile == AppProfile::Terminal
            && !is_command_mode
            && !looks_like_shell_command(post_sentinel_asr.as_str())
        {
            AppProfile::AgentPrompt
        } else {
            profile
        };

        // 1b. Honor `CleanupLevel::Verbatim` and `CleanupLevel::Light` for Dictation Mode
        //     (Command Mode rewrite instructions always route through the cleanup LLM).
        if !is_command_mode {
            match self.config.cleanup_level {
                CleanupLevel::Verbatim => {
                    let used_snippet_hydration = !snippet_table.sentinels().is_empty();
                    let hydrated = self.snippets.hydrate_with_context(
                        post_sentinel_asr.as_str(),
                        &snippet_table,
                        self.clock.as_ref(),
                        &snippet_template_ctx,
                    );
                    let final_text = if profile == AppProfile::Terminal {
                        apply_post_rules(profile, hydrated.as_str())
                    } else {
                        hydrated.as_str().trim().to_owned()
                    };
                    return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                        text: SensitiveText::new(final_text),
                        path: ExecutionPath::ProfileBypass,
                        profile,
                        violations: Vec::new(),
                        used_snippet_hydration,
                    }));
                }
                CleanupLevel::Light => {
                    let used_snippet_hydration = !snippet_table.sentinels().is_empty();
                    let light_cleaned = apply_light_cleanup(post_sentinel_asr.as_str(), profile);
                    let styled = apply_style_preset(style_preset, profile, &light_cleaned);
                    let hydrated = self.snippets.hydrate_with_context(
                        &styled,
                        &snippet_table,
                        self.clock.as_ref(),
                        &snippet_template_ctx,
                    );
                    let final_text = if profile == AppProfile::Terminal {
                        apply_post_rules(profile, hydrated.as_str())
                    } else {
                        hydrated.as_str().to_owned()
                    };
                    return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                        text: SensitiveText::new(final_text),
                        path: ExecutionPath::CleanFastPath,
                        profile,
                        violations: Vec::new(),
                        used_snippet_hydration,
                    }));
                }
                CleanupLevel::Medium => {}
            }
        }

        // 2. Sub-millisecond Phonetic RAG over personal dictionary + active IDE code symbols.
        let phonetic = self.phonetic.retrieve(
            post_sentinel_asr.as_str(),
            code_symbols,
            self.config.max_phonetic_candidates,
            self.config.min_phonetic_score,
        );

        // 3. Profile bypass (`Search`, and raw shell `Terminal` unless explicitly opted into LLM
        //    cleanup; `AgentPrompt` intentionally skips bypass for full cleanup + code formatting).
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
            let used_snippet_hydration = !snippet_table.sentinels().is_empty();
            let hydrated = self.snippets.hydrate_with_context(
                &formatted,
                &snippet_table,
                self.clock.as_ref(),
                &snippet_template_ctx,
            );
            let ruled = apply_post_rules(profile, hydrated.as_str());
            return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                text: SensitiveText::new(ruled),
                path: ExecutionPath::ProfileBypass,
                profile,
                violations: Vec::new(),
                used_snippet_hydration,
            }));
        }

        // 4a. Pre-LLM deterministic Tier-A ITN + spoken punctuation + developer code formatting
        //     (for Dictation Mode only; Command Mode instructions stay verbatim).
        let normalized_for_llm = if is_command_mode {
            post_sentinel_asr.as_str().to_owned()
        } else {
            let itn = apply_spoken_punctuation(&normalize_itn_pre_llm(post_sentinel_asr.as_str()));
            format_code_mode(&itn, profile, code_symbols, code_symbols)
        };

        // 4b. Clean-Utterance Fast-Path Bypass (<1 ms) evaluated after ITN + code-mode formatting.
        if classify_fast_path(&normalized_for_llm, profile, &phonetic, is_command_mode)
            == FastPathDecision::Bypass
        {
            let used_snippet_hydration = !snippet_table.sentinels().is_empty();
            let styled = apply_style_preset(style_preset, profile, &normalized_for_llm);
            let hydrated = self.snippets.hydrate_with_context(
                &styled,
                &snippet_table,
                self.clock.as_ref(),
                &snippet_template_ctx,
            );
            let final_text = if profile == AppProfile::Terminal {
                apply_post_rules(profile, hydrated.as_str())
            } else {
                hydrated.as_str().to_owned()
            };
            return Ok(PreparedTurn::Bypassed(FinalizedUtterance {
                text: SensitiveText::new(final_text),
                path: ExecutionPath::CleanFastPath,
                profile,
                violations: Vec::new(),
                used_snippet_hydration,
            }));
        }

        // 5. Assemble KV-cache-preserving, spotlighted prompt bundle.
        let prompt = build_prompt_bundle_with_style_examples(
            &normalized_for_llm,
            ctx,
            profile,
            &phonetic,
            self.config.spotlighting,
            self.rng.as_ref(),
            is_command_mode,
            &self.config.recent_style_examples,
        )?;

        Ok(PreparedTurn::NeedsLlm(Box::new(LlmTurn {
            prompt,
            profile,
            phonetic,
            raw_asr_sanitized: sanitized_raw,
            post_sentinel_asr,
            snippet_table,
            snippet_template_ctx,
            selected_text: ctx
                .selected_text
                .as_ref()
                .map(|s| Zeroizing::new(strip_invisible_and_control(s))),
            surrounding_context: ctx
                .surrounding_context
                .as_ref()
                .map(|s| Zeroizing::new(strip_invisible_and_control(s))),
            is_command_mode,
            style_preset,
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

        let used_snippet_hydration = !expected_sentinels.is_empty();
        // Apply deterministic app-profile post-rules and user style preset before hydration so
        // snippet payloads (e.g. multi-line signatures or URLs) stay exact, while Terminal ALWAYS
        // re-strips newlines.
        let ruled = apply_style_preset(turn.style_preset, turn.profile, verified_text.as_str());
        let hydrated = self.snippets.hydrate_with_context(
            &ruled,
            &turn.snippet_table,
            self.clock.as_ref(),
            &turn.snippet_template_ctx,
        );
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
            used_snippet_hydration,
        })
    }
}

/// Maximum word count for a `Terminal` utterance to be treated as a short shell command.
const TERMINAL_SHELL_MAX_WORDS: usize = 12;

/// Returns `true` when `text` looks like a short CLI shell command, flag, path, or env assignment
/// rather than natural English prose dictated into a terminal.
fn looks_like_shell_command(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let mut words = trimmed.split_whitespace();
    let Some(first) = words.next() else {
        return true;
    };
    if 1 + words.count() > TERMINAL_SHELL_MAX_WORDS {
        return false;
    }
    if first.starts_with('-')
        || first.starts_with("./")
        || first.starts_with("../")
        || first.starts_with('/')
        || first.starts_with("~/")
        || first.starts_with('$')
        || first.starts_with('|')
        || first.starts_with('>')
        || first.starts_with('<')
        || first.starts_with(';')
        || first.starts_with('`')
    {
        return true;
    }
    if let Some((lhs, _)) = first.split_once('=')
        && !lhs.is_empty()
        && lhs
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return true;
    }
    let bare = first.trim_end_matches('.');
    is_cli_command(bare)
}

/// Hard filled-pause tokens stripped in [`CleanupLevel::Light`] mode.
const LIGHT_FILLED_PAUSES: &[&str] = &[
    "um", "uh", "er", "erm", "ah", "hmm", "uhh", "umm", "mm-hmm", "mhm", "mm", "uh-huh", "uhhuh",
];

/// Applies [`CleanupLevel::Light`] polish: strips filled pauses and immediate single-word stutters,
/// and fixes leading capitalization and terminal punctuation for prose profiles while preserving
/// `«SNIP_N»` sentinels verbatim and avoiding ITN or self-repair rewrites.
fn apply_light_cleanup(raw: &str, profile: AppProfile) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let mut out_tokens: Vec<&str> = Vec::new();
    let mut prev_norm: Option<String> = None;

    for token in trimmed.split_whitespace() {
        if token.starts_with('«') && token.ends_with('»') {
            out_tokens.push(token);
            prev_norm = None;
            continue;
        }
        let norm = token
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_ascii_lowercase();
        let is_metric_mm = norm == "mm"
            && prev_norm.as_deref().is_some_and(|p| {
                !p.is_empty() && p.chars().all(|c| c.is_ascii_digit() || c == '.')
            });
        if !is_metric_mm && LIGHT_FILLED_PAUSES.contains(&norm.as_str()) {
            continue;
        }
        if !norm.is_empty() && prev_norm.as_deref() == Some(norm.as_str()) {
            continue;
        }
        prev_norm = if norm.is_empty() { None } else { Some(norm) };
        out_tokens.push(token);
    }

    let mut joined = out_tokens.join(" ");
    if joined.is_empty()
        || matches!(
            profile,
            AppProfile::Terminal | AppProfile::Search | AppProfile::IdeCode
        )
    {
        return joined;
    }

    // Capitalize first alphabetic character unless the utterance begins with a sentinel.
    if !joined.starts_with('«') {
        let mut cap = String::with_capacity(joined.len());
        let mut done = false;
        for ch in joined.chars() {
            if !done && ch.is_alphabetic() {
                for up in ch.to_uppercase() {
                    cap.push(up);
                }
                done = true;
            } else {
                cap.push(ch);
            }
        }
        joined = cap;
    }

    // Ensure terminal punctuation on prose profiles.
    if !joined
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | ':' | ';' | '»'))
    {
        joined.push('.');
    }
    joined
}
