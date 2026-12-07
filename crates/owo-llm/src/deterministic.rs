//! Always-available zero-weight deterministic cleanup backend (`DeterministicCleanupBackend`).
//!
//! Compiled by default with zero model files and zero C++ dependencies so CI, workspace tests,
//! and zero-model offline smoke tests pass out of the box while honoring `CleanupBackend`
//! KV-prefix, post-turn zeroization, and 3-state `RamState` semantics.

use std::time::Instant;

use owo_dictation::{
    RetrievedCandidate, apply_high_confidence_phonetic_substitutions, double_metaphone,
    is_spoken_number_word, jaro_winkler,
};
use zeroize::{Zeroize, Zeroizing};

use crate::backend::{
    CleanupBackend, CleanupRequest, CleanupResponse, CleanupTelemetry, PrefixHandle, RamState,
};
use crate::error::{LlmError, LlmResult};

/// Hard spoken filled-pause tokens removed unconditionally.
const HARD_FILLERS: &[&str] = &[
    "um", "uh", "er", "ah", "erm", "hmm", "uhh", "umm", "mm-hmm", "mhm", "mm", "uh-huh", "uhhuh",
];

/// Soft single-word discourse fillers stripped when used as filler prose.
const SOFT_DISCOURSE_FILLERS: &[&str] = &["basically", "honestly", "literally"];

/// Preceding words that mark `"honestly"` or `"literally"` as literal rather than a filler.
const LITERAL_SOFT_FILLER_PRECEDING: &[&str] = &["not", "speak", "speaking", "answer", "answering"];

/// Following words that mark `"actually"` as a self-repair cue handled by `apply_self_repairs`.
const REPAIR_ACTUALLY_FOLLOWING: &[&str] = &["make", "no", "wait", "never", "nevermind"];

/// Words that indicate a following `"like"` is semantic rather than a discourse filler.
const SEMANTIC_LIKE_PRECEDING: &[&str] = &[
    "looks",
    "look",
    "looked",
    "looking",
    "feel",
    "feels",
    "felt",
    "would",
    "sound",
    "sounds",
    "seems",
    "seem",
    "really",
    "something",
    "anything",
    "nothing",
    "just",
    "more",
    "acts",
    "is",
    "was",
    "are",
    "were",
    "be",
    "i",
    "we",
    "they",
    "you",
    "she",
    "he",
    "dont",
    "don't",
];

/// Following words indicating `"like"` is a semantic comparison rather than a discourse filler.
const SEMANTIC_LIKE_FOLLOWING: &[&str] = &[
    "a", "an", "the", "this", "that", "mine", "yours", "him", "her", "them", "us", "me", "crazy",
    "magic", "home",
];

/// Words immediately preceding `"you know"` that indicate literal meaning (not a filler).
const LITERAL_YOU_KNOW_PRECEDING: &[&str] = &["do", "did", "dont", "don't", "if", "that"];

/// Words immediately preceding `"sort of"` / `"kind of"` indicating literal noun classification.
const LITERAL_KIND_OF_PRECEDING: &[&str] = &["a", "what", "this", "that", "any", "some"];

/// Leading question words used to select `?` vs `.` when terminal punctuation is absent.
const QUESTION_LEADS: &[&str] = &[
    "what", "who", "where", "when", "why", "how", "is", "are", "can", "could", "would", "should",
    "do", "does", "did", "will",
];

/// Units after which a preceding spoken small number is normalized to digits (basic ITN).
const NUMERIC_UNIT_FOLLOWERS: &[&str] = &[
    "am", "pm", "a.m.", "p.m.", "minute", "minutes", "hour", "hours", "second", "seconds", "day",
    "days", "week", "weeks", "month", "months", "year", "years", "percent", "dollars", "bucks",
    "gb", "mb", "kb", "ms", "hz", "khz",
];

/// Prepositions after which a trailing spoken small number is normalized to digits (e.g. `at three`).
const NUMERIC_PREPOSITIONS: &[&str] = &["at", "by", "around", "for", "of", "to"];

/// Zero-weight deterministic [`CleanupBackend`] compiled by default for CI, smoke tests,
/// and zero-model offline environments.
#[derive(Debug)]
pub struct DeterministicCleanupBackend {
    /// Current lifecycle state; any rewrite moves it back to `Active`.
    ram_state: RamState,
    /// The warmed static system prompt, zeroized on drop; `None` until warmed or after a full
    /// KV truncate.
    cached_prefix: Option<Zeroizing<String>>,
    /// Whitespace-token length of `cached_prefix`, the KV position a turn rolls back to.
    prefix_token_len: usize,
    /// Simulated KV cache position (prefix plus the current turn's tokens), so callers exercise
    /// the same truncate/rollback contract as a real backend.
    kv_pos: usize,
    /// Copy of the current user turn, wiped right after each rewrite and on standby/drop.
    scratch_turn: Zeroizing<String>,
}

impl Default for DeterministicCleanupBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl DeterministicCleanupBackend {
    /// Creates a new active deterministic cleanup backend.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ram_state: RamState::Active,
            cached_prefix: None,
            prefix_token_len: 0,
            kv_pos: 0,
            scratch_turn: Zeroizing::new(String::new()),
        }
    }

    /// Returns whether the cached static system prefix is currently warm.
    #[must_use]
    pub fn has_warm_prefix(&self) -> bool {
        self.cached_prefix.is_some() && self.prefix_token_len > 0
    }

    /// Returns the current logical KV position.
    #[must_use]
    pub fn kv_position(&self) -> usize {
        self.kv_pos
    }
}

impl Drop for DeterministicCleanupBackend {
    fn drop(&mut self) {
        self.scratch_turn.zeroize();
        if let Some(prefix) = self.cached_prefix.as_mut() {
            prefix.zeroize();
        }
    }
}

impl CleanupBackend for DeterministicCleanupBackend {
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle> {
        self.ensure_active()?;
        let token_len = system_prompt.split_whitespace().count();
        self.cached_prefix = Some(Zeroizing::new(system_prompt.to_owned()));
        self.prefix_token_len = token_len;
        self.kv_pos = token_len;
        Ok(PrefixHandle { token_len })
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if keep_tokens > self.kv_pos {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: keep_tokens,
                current_pos: self.kv_pos,
            });
        }
        self.kv_pos = keep_tokens;
        if keep_tokens < self.prefix_token_len {
            self.prefix_token_len = keep_tokens;
            if keep_tokens == 0 {
                self.cached_prefix = None;
            }
        }
        Ok(())
    }

    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse> {
        self.ensure_active()?;

        let prefill_start = Instant::now();
        self.scratch_turn.zeroize();
        self.scratch_turn.push_str(request.user_turn());
        let prefill_tokens = request.user_turn().split_whitespace().count();
        self.kv_pos = self.prefix_token_len.checked_add(prefill_tokens).ok_or(
            LlmError::ArithmeticOverflow {
                context: "deterministic prefill kv_pos",
            },
        )?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;

        let decode_start = Instant::now();
        let cleaned = if let Some((selected, instruction)) =
            extract_command_mode_sections(request.user_turn())
        {
            apply_deterministic_command_transform(selected, instruction).unwrap_or_else(|| {
                clean_transcript_deterministic_with_candidates(
                    selected,
                    request.phonetic_candidates(),
                )
            })
        } else {
            clean_transcript_deterministic_with_candidates(
                request.raw_asr_transcript(),
                request.phonetic_candidates(),
            )
        };
        let decode_tokens = cleaned.split_whitespace().count();
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1_000.0;

        // Roll back transient user-turn KV state and wipe scratch buffer immediately.
        self.scratch_turn.zeroize();
        self.kv_pos = self.prefix_token_len;

        Ok(CleanupResponse {
            text: cleaned,
            telemetry: CleanupTelemetry {
                prefill_tokens,
                decode_tokens,
                forward_steps: usize::from(decode_tokens > 0),
                pld_accept_rate: if decode_tokens > 0 { 1.0 } else { 0.0 },
                prefill_ms,
                decode_ms,
            },
        })
    }

    fn zero_kv_cache(&mut self) -> LlmResult<()> {
        self.scratch_turn.zeroize();
        if let Some(prefix) = self.cached_prefix.as_mut() {
            prefix.zeroize();
        }
        self.cached_prefix = None;
        self.prefix_token_len = 0;
        self.kv_pos = 0;
        Ok(())
    }

    fn ram_state(&self) -> RamState {
        self.ram_state
    }

    fn enter_standby(&mut self) -> LlmResult<()> {
        self.scratch_turn.zeroize();
        self.kv_pos = self.prefix_token_len;
        self.ram_state = RamState::Standby;
        Ok(())
    }

    fn enter_deep_sleep(&mut self) -> LlmResult<()> {
        self.zero_kv_cache()?;
        self.ram_state = RamState::DeepSleep;
        Ok(())
    }

    fn ensure_active(&mut self) -> LlmResult<()> {
        self.ram_state = RamState::Active;
        Ok(())
    }

    fn backend_name(&self) -> &'static str {
        "deterministic"
    }
}

/// Applies deterministic Command Mode transforms (`bullets`, `numbered list`, `snake_case`,
/// `camelCase`, `code block`) to `source_text` when `instruction` matches a known transform.
///
/// Returns `None` when `instruction` does not match a deterministic transform so callers can
/// fall back to local LLM or standard deterministic cleanup.
#[must_use]
pub fn apply_deterministic_command_transform(
    source_text: &str,
    instruction: &str,
) -> Option<Zeroizing<String>> {
    let source = source_text.trim();
    let instr_lower = instruction.trim().to_ascii_lowercase();
    if source.is_empty() || instr_lower.is_empty() {
        return None;
    }

    if instr_lower.contains("snake_case") || instr_lower.contains("snake case") {
        let words = split_identifier_words(source);
        if words.is_empty() {
            return None;
        }
        return Some(Zeroizing::new(words.join("_")));
    }

    if instr_lower.contains("camelcase") || instr_lower.contains("camel case") {
        let words = split_identifier_words(source);
        if words.is_empty() {
            return None;
        }
        let mut out = String::new();
        for (idx, word) in words.iter().enumerate() {
            if idx == 0 {
                out.push_str(word);
            } else {
                out.push_str(&capitalize_word_ascii(word));
            }
        }
        return Some(Zeroizing::new(out));
    }

    if instr_lower.contains("code block")
        || instr_lower.contains("codeblock")
        || instr_lower.contains("fenced code")
    {
        if source.starts_with("```") && source.ends_with("```") {
            return Some(Zeroizing::new(source.to_owned()));
        }
        let lang = detect_code_block_language(&instr_lower).unwrap_or("");
        return Some(Zeroizing::new(format!("```{lang}\n{source}\n```")));
    }

    if instr_lower.contains("numbered list")
        || instr_lower.contains("numbered item")
        || instr_lower.contains("number list")
        || instr_lower == "numbered"
    {
        let items = split_list_items(source);
        if items.is_empty() {
            return None;
        }
        let formatted = items
            .iter()
            .enumerate()
            .map(|(idx, item)| format!("{}. {item}", idx + 1))
            .collect::<Vec<_>>()
            .join("\n");
        return Some(Zeroizing::new(formatted));
    }

    if instr_lower.contains("bullet") {
        let items = split_list_items(source);
        if items.is_empty() {
            return None;
        }
        let formatted = items
            .iter()
            .map(|item| format!("- {item}"))
            .collect::<Vec<_>>()
            .join("\n");
        return Some(Zeroizing::new(formatted));
    }

    None
}

/// Extracts `(<SELECTED_TEXT_*>, <INSTRUCTION_*>)` sections from a spotlighted Command Mode user turn.
fn extract_command_mode_sections(user_turn: &str) -> Option<(&str, &str)> {
    let selected = extract_prefixed_xml_section(user_turn, "SELECTED_TEXT_")?;
    let instruction = extract_prefixed_xml_section(user_turn, "INSTRUCTION_")?;
    Some((selected, instruction))
}

/// Returns the trimmed body of the first `<{tag_prefix}...>...</{tag_prefix}...>` element in
/// `text`, matching the close tag to the full opened tag name, or `None` when either tag is
/// missing.
fn extract_prefixed_xml_section<'a>(text: &'a str, tag_prefix: &str) -> Option<&'a str> {
    let open_needle = format!("<{tag_prefix}");
    let start_idx = text.find(&open_needle)?;
    let after_lt = &text[start_idx + 1..];
    let close_bracket = after_lt.find('>')?;
    let tag_name = &after_lt[..close_bracket];
    let body_start = start_idx + 1 + close_bracket + 1;
    let close_tag = format!("</{tag_name}>");
    let body_end_rel = text[body_start..].find(&close_tag)?;
    Some(text[body_start..body_start + body_end_rel].trim())
}

/// Splits `source` into lowercase words at non-alphanumerics and at lower-to-upper camelCase
/// boundaries (`fooBar baz` -> `foo`, `bar`, `baz`).
fn split_identifier_words(source: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut prev_was_lower = false;

    for ch in source.chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_was_lower && !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            current.push(ch.to_ascii_lowercase());
            prev_was_lower = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
            prev_was_lower = false;
        } else {
            prev_was_lower = false;
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// Uppercases the first character of `word` (empty stays empty).
fn capitalize_word_ascii(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(word.len());
    for up in first.to_uppercase() {
        out.push(up);
    }
    out.push_str(chars.as_str());
    out
}

/// Returns the first known code-fence language named as a word in lowercased `instr_lower`, or
/// `None`.
fn detect_code_block_language(instr_lower: &str) -> Option<&'static str> {
    /// Fence languages the deterministic `code block` transform recognizes.
    const LANGS: &[&str] = &[
        "rust",
        "python",
        "typescript",
        "javascript",
        "bash",
        "zsh",
        "json",
        "toml",
        "yaml",
        "sql",
        "swift",
        "go",
        "html",
        "css",
        "diff",
        "markdown",
        "metal",
    ];
    for word in instr_lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(&lang) = LANGS.iter().find(|&&l| l == word) {
            return Some(lang);
        }
    }
    None
}

/// Splits `source` into list items by the strongest separator present: newlines, then `;`, then
/// sentence ends, then commas, then ` and `.
///
/// Each item loses its list marker, a leading `and` and trailing `.`/`,`/`;`, and is capitalized;
/// empty items are dropped.
fn split_list_items(source: &str) -> Vec<String> {
    let raw_parts: Vec<String> = if source.contains('\n') {
        source.lines().map(str::to_owned).collect()
    } else if source.contains(';') {
        source.split(';').map(str::to_owned).collect()
    } else if source.contains(". ") || source.contains("! ") || source.contains("? ") {
        let mut parts = Vec::new();
        let mut current = String::new();
        let chars: Vec<char> = source.chars().collect();
        for i in 0..chars.len() {
            let ch = chars[i];
            if matches!(ch, '.' | '!' | '?') && chars.get(i + 1) == Some(&' ') {
                if !current.trim().is_empty() {
                    parts.push(std::mem::take(&mut current));
                }
            } else {
                current.push(ch);
            }
        }
        if !current.trim().is_empty() {
            parts.push(current);
        }
        parts
    } else if source.contains(',') {
        source.split(',').map(str::to_owned).collect()
    } else if source.to_ascii_lowercase().contains(" and ") {
        split_on_case_insensitive_and(source)
    } else {
        vec![source.to_owned()]
    };

    let mut items = Vec::with_capacity(raw_parts.len());
    for part in raw_parts {
        let stripped = strip_list_marker(part.trim());
        let without_and = strip_leading_conjunction_and(stripped);
        let cleaned = without_and.trim().trim_end_matches(['.', ',', ';']).trim();
        if cleaned.is_empty() {
            continue;
        }
        let mut item = cleaned.to_owned();
        capitalize_leading_prose(&mut item);
        items.push(item);
    }
    items
}

/// Strips one leading bullet (`- `, `* `, `•`) or a 1-3 digit `1. ` / `1) ` marker from `s`.
fn strip_list_marker(s: &str) -> &str {
    if let Some(rest) = s
        .strip_prefix("- ")
        .or_else(|| s.strip_prefix("* "))
        .or_else(|| s.strip_prefix("• "))
    {
        return rest.trim_start();
    }
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0
        && digits <= 3
        && let Some(after) = s[digits..]
            .strip_prefix(". ")
            .or_else(|| s[digits..].strip_prefix(") "))
    {
        return after.trim_start();
    }
    s
}

/// Strips a leading `and ` (any case) from `s`.
fn strip_leading_conjunction_and(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("and ") {
        s[4..].trim_start()
    } else {
        s
    }
}

/// Splits `source` at every ` and ` (any case), keeping the original casing of each part.
fn split_on_case_insensitive_and(source: &str) -> Vec<String> {
    let lower = source.to_ascii_lowercase();
    let mut parts = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(" and ") {
        let split_at = cursor + rel;
        parts.push(source[cursor..split_at].to_owned());
        cursor = split_at + 5;
    }
    parts.push(source[cursor..].to_owned());
    parts
}

/// Applies deterministic filler stripping (2-sided contextual `"like"`, `"you know"`, `"i mean"`,
/// `"sort of"`/`"kind of"`, soft discourse fillers), 1/2/3-word restart & phonetic stutter collapse,
/// mid-sentence self-repair resolution, basic ITN/contractions, and paragraph-preserving
/// capitalization/punctuation while preserving `«SNIP_N»` sentinel tokens verbatim.
#[must_use]
pub fn clean_transcript_deterministic(raw: &str) -> Zeroizing<String> {
    clean_transcript_deterministic_with_candidates(raw, &[])
}

/// Same as [`clean_transcript_deterministic`], additionally applying high-confidence
/// (`score >= 0.85`) retrieved Phonetic RAG alias substitutions and canonical casing repairs.
#[must_use]
pub fn clean_transcript_deterministic_with_candidates(
    raw: &str,
    phonetic_candidates: &[RetrievedCandidate],
) -> Zeroizing<String> {
    clean_transcript_with_options(raw, phonetic_candidates, true)
}

/// Same as [`clean_transcript_deterministic_with_candidates`], but skips naive
/// `apply_self_repairs` so a downstream LLM (Qwen3) resolves self-repairs with full context.
#[must_use]
pub fn clean_transcript_pre_llm_with_candidates(
    raw: &str,
    phonetic_candidates: &[RetrievedCandidate],
) -> Zeroizing<String> {
    clean_transcript_with_options(raw, phonetic_candidates, false)
}

/// Shared implementation for deterministic cleanup with optional mid-sentence self-repair removal.
fn clean_transcript_with_options(
    raw: &str,
    phonetic_candidates: &[RetrievedCandidate],
    apply_repairs: bool,
) -> Zeroizing<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Zeroizing::new(String::new());
    }

    let cleaned_lines: Vec<String> = trimmed
        .split('\n')
        .map(|line| clean_single_line_deterministic(line, phonetic_candidates, apply_repairs))
        .collect();
    let mut joined = cleaned_lines.join("\n");
    if joined.trim().is_empty() {
        return Zeroizing::new(String::new());
    }
    capitalize_leading_prose(&mut joined);
    ensure_terminal_punctuation(&mut joined);
    Zeroizing::new(joined)
}

/// Cleans one line: strips fillers, optionally resolves self-repairs, applies high-confidence
/// phonetic substitutions, collapses stutters, then applies basic number/contraction rewrites.
/// Returns the tokens joined by single spaces (empty for a blank line).
fn clean_single_line_deterministic(
    line: &str,
    phonetic_candidates: &[RetrievedCandidate],
    apply_repairs: bool,
) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let raw_tokens: Vec<String> = trimmed.split_whitespace().map(str::to_owned).collect();
    let without_fillers = strip_fillers(&raw_tokens, !apply_repairs);
    let repaired = if apply_repairs {
        apply_self_repairs(&without_fillers)
    } else {
        without_fillers
    };
    let after_phonetic: Vec<String> = if phonetic_candidates.is_empty() || repaired.is_empty() {
        repaired
    } else {
        let joined_repaired = repaired.join(" ");
        apply_high_confidence_phonetic_substitutions(&joined_repaired, phonetic_candidates)
            .split_whitespace()
            .map(str::to_owned)
            .collect()
    };
    let deduped = collapse_stutters(&after_phonetic);
    let normalized = apply_basic_itn_and_contractions(&deduped);
    normalized.join(" ")
}

/// Whether `token` is a `«SNIP_N»` snippet sentinel, which every pass leaves untouched.
fn is_sentinel(token: &str) -> bool {
    token.starts_with('«') && token.ends_with('»')
}

/// Lowercases `token` after trimming everything but letters, digits and apostrophes from both
/// ends; the key all word matching uses.
fn normalize_word_key(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

/// Drops filled pauses and discourse fillers (`um`, `you know`, `i mean`, `sort of`, filler
/// `actually` and `like`) unless the neighbouring words make them literal. When `preserve_repairs`
/// is true, `"i mean"` and `"actually"` are preserved for downstream LLM self-repair resolution.
/// `"mm"` preceded by a number (`"35 mm"`) is preserved as millimeters. Sentinels are kept.
fn strip_fillers(tokens: &[String], preserve_repairs: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    let mut prev_was_stripped_filler = false;
    while i < tokens.len() {
        let token = &tokens[i];
        if is_sentinel(token) {
            out.push(token.clone());
            prev_was_stripped_filler = false;
            i += 1;
            continue;
        }
        let key = normalize_word_key(token);
        let prev_key = out.last().map(|prev| normalize_word_key(prev));

        if i + 1 < tokens.len() && !is_sentinel(&tokens[i + 1]) {
            let next_key = normalize_word_key(&tokens[i + 1]);
            if key == "you"
                && next_key == "know"
                && !prev_key
                    .as_deref()
                    .is_some_and(|p| LITERAL_YOU_KNOW_PRECEDING.contains(&p))
            {
                prev_was_stripped_filler = true;
                i += 2;
                continue;
            }
            if !preserve_repairs && key == "i" && next_key == "mean" {
                prev_was_stripped_filler = true;
                i += 2;
                continue;
            }
            if (key == "sort" || key == "kind")
                && next_key == "of"
                && !prev_key
                    .as_deref()
                    .is_some_and(|p| LITERAL_KIND_OF_PRECEDING.contains(&p))
            {
                prev_was_stripped_filler = true;
                i += 2;
                continue;
            }
        }

        let is_metric_mm = key == "mm" && prev_key.as_deref().is_some_and(is_spoken_number_word);
        if !is_metric_mm && HARD_FILLERS.contains(&key.as_str()) {
            prev_was_stripped_filler = true;
            i += 1;
            continue;
        }
        if SOFT_DISCOURSE_FILLERS.contains(&key.as_str())
            && !prev_key
                .as_deref()
                .is_some_and(|pk| LITERAL_SOFT_FILLER_PRECEDING.contains(&pk))
        {
            prev_was_stripped_filler = true;
            i += 1;
            continue;
        }
        if !preserve_repairs && key == "actually" {
            let next_key = tokens.get(i + 1).map(|next| normalize_word_key(next));
            let is_repair_cue = next_key
                .as_deref()
                .is_some_and(|nk| REPAIR_ACTUALLY_FOLLOWING.contains(&nk));
            let next_is_filler = next_key.as_deref().is_some_and(|nk| {
                HARD_FILLERS.contains(&nk) || SOFT_DISCOURSE_FILLERS.contains(&nk) || nk == "like"
            });
            let is_comma_discourse =
                token.ends_with(',') || out.last().is_some_and(|prev| prev.ends_with(','));
            let is_trailing_or_solo = i + 1 == tokens.len();
            if !is_repair_cue
                && (prev_was_stripped_filler
                    || next_is_filler
                    || is_comma_discourse
                    || is_trailing_or_solo)
            {
                prev_was_stripped_filler = true;
                i += 1;
                continue;
            }
        }
        if key == "like" {
            let prev_is_semantic = prev_key
                .as_deref()
                .is_some_and(|pk| SEMANTIC_LIKE_PRECEDING.contains(&pk));
            let next_is_semantic = tokens
                .get(i + 1)
                .map(|next| normalize_word_key(next))
                .is_some_and(|nk| SEMANTIC_LIKE_FOLLOWING.contains(&nk.as_str()));
            if !prev_is_semantic && !next_is_semantic {
                prev_was_stripped_filler = true;
                i += 1;
                continue;
            }
        }
        out.push(token.clone());
        prev_was_stripped_filler = false;
        i += 1;
    }
    out
}

/// Resolves common mid-sentence self-repairs:
/// - `"no wait"` / `"wait no"` / `"i meant"`: replaces the immediately preceding target token
///   with the replacement token(s) following the marker.
/// - `"actually make it"` / `"actually make that"`: replaces the preceding short phrase (matching
///   unit overlap such as `"five minutes actually make it ten minutes"`, or single token).
/// - `"scratch that"` / `"never mind"` / `"nevermind"`: drops the preceding clause.
fn apply_self_repairs(tokens: &[String]) -> Vec<String> {
    let keys: Vec<String> = tokens.iter().map(|t| normalize_word_key(t)).collect();
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        if i + 2 < tokens.len()
            && keys[i] == "actually"
            && keys[i + 1] == "make"
            && (keys[i + 2] == "it" || keys[i + 2] == "that")
        {
            let replacement_start = i + 3;
            let drop_count = infer_repair_span(&out, &keys[replacement_start..]);
            for _ in 0..drop_count {
                if out.last().is_some_and(|t| is_sentinel(t)) {
                    break;
                }
                out.pop();
            }
            i = replacement_start;
            continue;
        }

        if i + 1 < tokens.len()
            && ((keys[i] == "no" && keys[i + 1] == "wait")
                || (keys[i] == "wait" && keys[i + 1] == "no")
                || (keys[i] == "i" && keys[i + 1] == "meant"))
        {
            let replacement_start = i + 2;
            let drop_count = infer_repair_span(&out, &keys[replacement_start..]);
            for _ in 0..drop_count {
                if out.last().is_some_and(|t| is_sentinel(t)) {
                    break;
                }
                out.pop();
            }
            i = replacement_start;
            continue;
        }

        if i + 1 < tokens.len()
            && ((keys[i] == "scratch" && keys[i + 1] == "that")
                || (keys[i] == "never" && keys[i + 1] == "mind"))
        {
            drop_preceding_clause(&mut out);
            i += 2;
            continue;
        }

        if keys[i] == "nevermind" {
            drop_preceding_clause(&mut out);
            i += 1;
            continue;
        }

        out.push(tokens[i].clone());
        i += 1;
    }

    out
}

/// Estimates how many trailing words in `out` are being replaced by `replacement_keys`.
///
/// If the trailing word of `out` matches the second word of `replacement_keys` (e.g.
/// `... five minutes` replaced by `ten minutes`), drop 2 tokens; otherwise drop 1 token.
fn infer_repair_span(out: &[String], replacement_keys: &[String]) -> usize {
    if out.is_empty() {
        return 0;
    }
    if out.len() >= 2 && replacement_keys.len() >= 2 {
        let prev_last = normalize_word_key(&out[out.len() - 1]);
        if prev_last == replacement_keys[1] {
            return 2;
        }
    }
    1
}

/// Pops tokens off `out` back to the previous sentence end or sentinel, for `scratch that`.
fn drop_preceding_clause(out: &mut Vec<String>) {
    while let Some(last) = out.last() {
        if is_sentinel(last) {
            break;
        }
        let ends_prior_sentence = last.ends_with('.') || last.ends_with('?') || last.ends_with('!');
        if ends_prior_sentence {
            break;
        }
        out.pop();
    }
}

/// Collapses repeated words and phonetic stutters (`we we`, keeping the better-cased spelling),
/// then 3- and 2-word restarts (`we need we need`). Number words never collapse, so `twenty
/// twenty six` and phone digits survive; sentinels are never merged.
fn collapse_stutters(tokens: &[String]) -> Vec<String> {
    let mut single: Vec<String> = Vec::with_capacity(tokens.len());
    for token in tokens {
        if !is_sentinel(token)
            && let Some(prev) = single.last_mut()
            && !is_sentinel(prev)
        {
            let prev_key = normalize_word_key(prev);
            let cur_key = normalize_word_key(token);
            // Repeated number words are digits (`twenty twenty six`), not stutters.
            if !cur_key.is_empty() && prev_key == cur_key && !is_spoken_number_word(&cur_key) {
                continue;
            }
            if !prev.ends_with(['.', '?', '!', ',', ';', ':'])
                && is_phonetic_stutter(&prev_key, &cur_key)
            {
                *prev = select_preferred_stutter_token(prev, token);
                continue;
            }
        }
        single.push(token.clone());
    }
    let mut current = single;
    for span in [3usize, 2] {
        let mut out: Vec<String> = Vec::with_capacity(current.len());
        let mut i = 0usize;
        while i < current.len() {
            if i + span * 2 <= current.len()
                && !current[i..i + span * 2].iter().any(|t| is_sentinel(t))
            {
                let left: Vec<String> = current[i..i + span]
                    .iter()
                    .map(|t| normalize_word_key(t))
                    .collect();
                let right: Vec<String> = current[i + span..i + span * 2]
                    .iter()
                    .map(|t| normalize_word_key(t))
                    .collect();
                if left == right
                    && left
                        .iter()
                        .all(|w| !w.is_empty() && !is_spoken_number_word(w))
                {
                    out.extend_from_slice(&current[i..i + span]);
                    i += span * 2;
                    continue;
                }
            }
            out.push(current[i].clone());
            i += 1;
        }
        current = out;
    }
    current
}

/// Whether two distinct 4+ letter words sound alike (Double Metaphone match and Jaro-Winkler
/// >= 0.85), so the pair is one stuttered word.
fn is_phonetic_stutter(left_key: &str, right_key: &str) -> bool {
    if left_key.len() < 4 || right_key.len() < 4 || left_key == right_key {
        return false;
    }
    if !left_key.bytes().all(|b| b.is_ascii_alphabetic())
        || !right_key.bytes().all(|b| b.is_ascii_alphabetic())
    {
        return false;
    }
    let (p1, s1) = double_metaphone(left_key);
    let (p2, s2) = double_metaphone(right_key);
    let metaphone_match = (p1.len() >= 3 && p1 == p2)
        || (s1.len() >= 3 && (s1 == p2 || s1 == s2))
        || (p1.len() >= 3 && p1 == s2);
    metaphone_match && jaro_winkler(left_key, right_key) >= 0.85
}

/// Picks which spelling of a stuttered pair to keep: avoids ALL CAPS, prefers mixed case, else
/// the longer (later on a tie). Keeps `cur`'s trailing punctuation.
fn select_preferred_stutter_token(prev: &str, cur: &str) -> String {
    let prev_core = prev.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '\'');
    let cur_core = cur.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '\'');
    let is_all_caps =
        |s: &str| s.len() >= 2 && s.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
    let is_mixed_case =
        |s: &str| s.chars().any(char::is_uppercase) && s.chars().any(char::is_lowercase);
    let prev_all_caps = is_all_caps(prev_core);
    let cur_all_caps = is_all_caps(cur_core);
    let prev_mixed = is_mixed_case(prev_core);
    let cur_mixed = is_mixed_case(cur_core);
    let chosen_core = if prev_all_caps && !cur_all_caps {
        cur_core
    } else if (cur_all_caps && !prev_all_caps) || (prev_mixed && !cur_mixed) {
        prev_core
    } else if (cur_mixed && !prev_mixed) || cur_core.len() >= prev_core.len() {
        cur_core
    } else {
        prev_core
    };
    let punct = trailing_punctuation(cur);
    if punct.is_empty() {
        chosen_core.to_owned()
    } else {
        format!("{chosen_core}{punct}")
    }
}

/// Rewrites a single number word before a time/unit word or after a preposition into digits
/// (`three pm` -> `3 pm`, `at three` -> `at 3`), unless it is half of a spoken compound; then fixes
/// common contractions and a lone `i`.
fn apply_basic_itn_and_contractions(tokens: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        let tok = &tokens[i];
        if is_sentinel(tok) {
            out.push(tok.clone());
            i += 1;
            continue;
        }

        let key = normalize_word_key(tok);
        // Half of a spoken compound (`four` in `at four thirty`) stays a word: its value is
        // ambiguous (4:30, 430, 34).
        let in_compound = out.last().is_some_and(|p| {
            trailing_punctuation(p).is_empty() && is_spoken_number_word(&normalize_word_key(p))
        }) || (trailing_punctuation(tok).is_empty()
            && tokens
                .get(i + 1)
                .is_some_and(|n| is_spoken_number_word(&normalize_word_key(n))));

        if !in_compound
            && let Some(num) = parse_small_number(&key)
            && i + 1 < tokens.len()
        {
            let next_key = normalize_word_key(&tokens[i + 1]);
            if matches!(next_key.as_str(), "am" | "pm" | "a.m." | "p.m.") {
                let suffix = if next_key.starts_with('a') {
                    "am"
                } else {
                    "pm"
                };
                let trailing_punct = trailing_punctuation(&tokens[i + 1]);
                out.push(format!("{num} {suffix}{trailing_punct}"));
                i += 2;
                continue;
            }
            if NUMERIC_UNIT_FOLLOWERS.contains(&next_key.as_str()) {
                out.push(num.to_owned());
                i += 1;
                continue;
            }
        }

        if !in_compound
            && let Some(num) = parse_small_number(&key)
            && out
                .last()
                .map(|p| normalize_word_key(p))
                .is_some_and(|pk| NUMERIC_PREPOSITIONS.contains(&pk.as_str()))
        {
            let trailing_punct = trailing_punctuation(tok);
            out.push(format!("{num}{trailing_punct}"));
            i += 1;
            continue;
        }

        let rewritten = match key.as_str() {
            "lets" => preserve_trailing_punct("let's", tok),
            "dont" => preserve_trailing_punct("don't", tok),
            "cant" => preserve_trailing_punct("can't", tok),
            "wont" => preserve_trailing_punct("won't", tok),
            "im" => preserve_trailing_punct("I'm", tok),
            "ive" => preserve_trailing_punct("I've", tok),
            "i" if tok == "i" => "I".to_owned(),
            _ => tok.clone(),
        };
        out.push(rewritten);
        i += 1;
    }

    out
}

/// Maps the number words the basic rewrite handles to their digits, or `None`.
fn parse_small_number(word: &str) -> Option<&'static str> {
    match word {
        "zero" => Some("0"),
        "one" => Some("1"),
        "two" => Some("2"),
        "three" => Some("3"),
        "four" => Some("4"),
        "five" => Some("5"),
        "six" => Some("6"),
        "seven" => Some("7"),
        "eight" => Some("8"),
        "nine" => Some("9"),
        "ten" => Some("10"),
        "eleven" => Some("11"),
        "twelve" => Some("12"),
        "fifteen" => Some("15"),
        "twenty" => Some("20"),
        "thirty" => Some("30"),
        _ => None,
    }
}

/// Returns the trailing run of `token` after its last letter, digit or apostrophe.
fn trailing_punctuation(token: &str) -> &str {
    let end = token
        .rfind(|c: char| c.is_alphanumeric() || c == '\'')
        .map_or(0, |idx| {
            idx + token[idx..].chars().next().map_or(0, char::len_utf8)
        });
    &token[end..]
}

/// Returns `base` with `original`'s trailing punctuation appended.
fn preserve_trailing_punct(base: &str, original: &str) -> String {
    let punct = trailing_punctuation(original);
    if punct.is_empty() {
        base.to_owned()
    } else {
        format!("{base}{punct}")
    }
}

/// Uppercases the first letter of `text` unless the first word is a sentinel or an identifier
/// (`snake_case`, `camelCase`).
fn capitalize_leading_prose(text: &mut String) {
    // Never alter leading sentinel tokens or snake_case/camelCase identifiers.
    let first_word = text.split_whitespace().next().unwrap_or("");
    if is_sentinel(first_word)
        || first_word.contains('_')
        || first_word.chars().skip(1).any(char::is_uppercase)
    {
        return;
    }
    if let Some((idx, ch)) = text.char_indices().find(|&(_, c)| c.is_alphabetic())
        && ch.is_lowercase()
    {
        let upper: String = ch.to_uppercase().collect();
        text.replace_range(idx..idx + ch.len_utf8(), &upper);
    }
}

/// Appends `?` to a question-shaped `text` and `.` otherwise, unless it already ends in `.`,
/// `?`, `!` or `»`.
fn ensure_terminal_punctuation(text: &mut String) {
    if text
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | '»'))
    {
        return;
    }
    let lead_words: Vec<String> = text
        .split_whitespace()
        .take(3)
        .map(normalize_word_key)
        .collect();
    let first_key = lead_words.first().map(String::as_str).unwrap_or("");
    let is_question = if matches!(first_key, "what" | "who" | "where" | "when" | "why") {
        true
    } else if first_key == "how" {
        lead_words
            .get(1)
            .is_some_and(|w| !matches!(w.as_str(), "nice" | "great" | "cool" | "awesome" | "funny"))
    } else if QUESTION_LEADS.contains(&first_key) || first_key == "have" || first_key == "has" {
        lead_words.get(1).is_some_and(|second| {
            matches!(
                second.as_str(),
                "i" | "we"
                    | "you"
                    | "they"
                    | "he"
                    | "she"
                    | "it"
                    | "this"
                    | "that"
                    | "there"
                    | "the"
                    | "anyone"
                    | "someone"
                    | "everyone"
                    | "rust"
                    | "my"
                    | "our"
                    | "your"
            )
        })
    } else {
        false
    };
    if is_question {
        text.push('?');
    } else {
        text.push('.');
    }
}
