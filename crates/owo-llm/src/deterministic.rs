//! Always-available zero-weight deterministic cleanup backend (`DeterministicCleanupBackend`).
//!
//! Compiled by default with zero model files and zero C++ dependencies so CI, workspace tests,
//! and zero-model offline smoke tests pass out of the box while honoring `CleanupBackend`
//! KV-prefix, post-turn zeroization, and 3-state `RamState` semantics.

use std::time::Instant;

use zeroize::{Zeroize, Zeroizing};

use crate::backend::{
    CleanupBackend, CleanupRequest, CleanupResponse, CleanupTelemetry, PrefixHandle, RamState,
};
use crate::error::{LlmError, LlmResult};

/// Hard spoken filled-pause tokens removed unconditionally.
const HARD_FILLERS: &[&str] = &["um", "uh", "er", "ah", "erm", "hmm", "uhh", "umm"];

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
    ram_state: RamState,
    cached_prefix: Option<Zeroizing<String>>,
    prefix_token_len: usize,
    kv_pos: usize,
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
        let cleaned = clean_transcript_deterministic(request.raw_asr_transcript());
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
}

/// Applies deterministic filler stripping (preserving semantic `"like"`), stutter collapse,
/// mid-sentence self-repair resolution, basic ITN/contractions, and capitalization/punctuation
/// cleanup while preserving `«SNIP_N»` sentinel tokens verbatim.
#[must_use]
pub fn clean_transcript_deterministic(raw: &str) -> Zeroizing<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Zeroizing::new(String::new());
    }

    let raw_tokens: Vec<String> = trimmed.split_whitespace().map(str::to_owned).collect();
    let without_fillers = strip_fillers(&raw_tokens);
    let repaired = apply_self_repairs(&without_fillers);
    let deduped = collapse_stutters(&repaired);
    let normalized = apply_basic_itn_and_contractions(&deduped);

    if normalized.is_empty() {
        return Zeroizing::new(String::new());
    }

    let mut joined = normalized.join(" ");
    capitalize_leading_prose(&mut joined);
    ensure_terminal_punctuation(&mut joined);
    Zeroizing::new(joined)
}

fn is_sentinel(token: &str) -> bool {
    token.starts_with('«') && token.ends_with('»')
}

fn normalize_word_key(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

fn strip_fillers(tokens: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    for token in tokens {
        if is_sentinel(token) {
            out.push(token.clone());
            continue;
        }
        let key = normalize_word_key(token);
        if HARD_FILLERS.contains(&key.as_str()) {
            continue;
        }
        if key == "like" {
            let prev_is_semantic = out
                .last()
                .map(|prev| normalize_word_key(prev))
                .is_some_and(|prev_key| SEMANTIC_LIKE_PRECEDING.contains(&prev_key.as_str()));
            if !prev_is_semantic {
                continue;
            }
        }
        out.push(token.clone());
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
        // 3-word marker: "actually make it" / "actually make that"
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

        // 2-word markers: "no wait" / "wait no" / "i meant"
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

        // 2-word discard markers: "scratch that" / "never mind"
        if i + 1 < tokens.len()
            && ((keys[i] == "scratch" && keys[i + 1] == "that")
                || (keys[i] == "never" && keys[i + 1] == "mind"))
        {
            drop_preceding_clause(&mut out);
            i += 2;
            continue;
        }

        // 1-word discard marker: "nevermind"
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

fn collapse_stutters(tokens: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    for token in tokens {
        if !is_sentinel(token)
            && let Some(prev) = out.last()
            && !is_sentinel(prev)
            && normalize_word_key(prev) == normalize_word_key(token)
            && !normalize_word_key(token).is_empty()
        {
            continue;
        }
        out.push(token.clone());
    }
    out
}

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

        // Spoken time normalization: "three pm" -> "3 pm", "nine am" -> "9 am"
        if let Some(num) = parse_small_number(&key)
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

        // Preposition-led spoken number: "at three" -> "at 3"
        if let Some(num) = parse_small_number(&key)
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

        // Common contractions and standalone "I"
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

fn trailing_punctuation(token: &str) -> &str {
    let end = token
        .rfind(|c: char| c.is_alphanumeric() || c == '\'')
        .map_or(0, |idx| {
            idx + token[idx..].chars().next().map_or(0, char::len_utf8)
        });
    &token[end..]
}

fn preserve_trailing_punct(base: &str, original: &str) -> String {
    let punct = trailing_punctuation(original);
    if punct.is_empty() {
        base.to_owned()
    } else {
        format!("{base}{punct}")
    }
}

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

fn ensure_terminal_punctuation(text: &mut String) {
    if text
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | '»'))
    {
        return;
    }
    let first_key = text
        .split_whitespace()
        .next()
        .map(normalize_word_key)
        .unwrap_or_default();
    if QUESTION_LEADS.contains(&first_key.as_str()) {
        text.push('?');
    } else {
        text.push('.');
    }
}
