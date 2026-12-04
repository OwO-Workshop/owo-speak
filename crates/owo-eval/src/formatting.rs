//! Decomposed Formatting Match Score (`0.0..=1.0`) separating aligned punctuation F1,
//! filler leakage rate, exact technical/dictionary/ITN term recall, and strict character fidelity.

use owo_core::DictionaryEntry;
use serde::{Deserialize, Serialize};

use crate::metrics::tokenize_preserving_code;

/// Composite weight for aligned punctuation & structural list F1 (`30%`).
pub const WEIGHT_PUNCTUATION_F1: f64 = 0.30;
/// Composite weight for filler cleanliness `1.0 - filler_leakage_rate` (`25%`).
pub const WEIGHT_FILLER_CLEANLINESS: f64 = 0.25;
/// Composite weight for exact dictionary & code/ITN technical term accuracy (`25%`).
pub const WEIGHT_TECH_TERM_ACCURACY: f64 = 0.25;
/// Composite weight for strict character fidelity `1.0 - strict_amend.min(1.0)` (`20%`).
pub const WEIGHT_STRICT_CHAR_FIDELITY: f64 = 0.20;

/// Hard single-word hesitation fillers tracked unconditionally for leakage and hallucination.
const HARD_HESITATION_FILLERS: &[&str] = &[
    "um", "uh", "umm", "uhh", "er", "erm", "hmm", "mm", "mhm", "uhhuh", "ah", "ahh",
];

/// Contextual single-word discourse fillers counted only when removed between raw ASR and gold.
const CONTEXTUAL_SINGLE_FILLERS: &[&str] = &["like", "basically", "honestly", "literally"];

/// Contextual multi-word discourse fillers counted only when removed between raw ASR and gold.
const CONTEXTUAL_PHRASE_FILLERS: &[&[&str]] = &[
    &["you", "know"],
    &["i", "mean"],
    &["sort", "of"],
    &["kind", "of"],
];

/// Decomposed formatting fidelity metrics (`0.0..=1.0`) for a case or corpus aggregate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FormattingMetrics {
    /// Aligned F1 over punctuation and structural list markers (`. , ? ! : ; — \n-`).
    pub punctuation_f1: f64,
    /// Rate of hesitation/discourse fillers retained from raw ASR (`0.0` = zero leakage).
    pub filler_leakage_rate: f64,
    /// Exact case + spelling recall over custom dictionary and code/ITN tokens (`0.0..=1.0`).
    pub tech_term_accuracy: f64,
    /// Strict character fidelity (`1.0 - strict_amend.min(1.0)`).
    pub strict_char_fidelity: f64,
    /// Weighted composite Formatting Match Score (`0.0..=1.0`).
    pub formatting_match_score: f64,
}

/// Raw numerator/denominator counts enabling exact corpus-level micro-aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct FormattingCounts {
    pub(crate) punct_tp: usize,
    pub(crate) punct_gold: usize,
    pub(crate) punct_cand: usize,
    pub(crate) filler_expected_removed: usize,
    pub(crate) filler_leaked: usize,
    pub(crate) tech_expected: usize,
    pub(crate) tech_recovered: usize,
}

impl FormattingCounts {
    pub(crate) fn add_assign(&mut self, other: Self) {
        self.punct_tp += other.punct_tp;
        self.punct_gold += other.punct_gold;
        self.punct_cand += other.punct_cand;
        self.filler_expected_removed += other.filler_expected_removed;
        self.filler_leaked += other.filler_leaked;
        self.tech_expected += other.tech_expected;
        self.tech_recovered += other.tech_recovered;
    }

    pub(crate) fn into_metrics(self, strict_amend: f64) -> FormattingMetrics {
        let punctuation_f1 = f1_from_counts(self.punct_tp, self.punct_gold, self.punct_cand);
        let filler_leakage_rate =
            filler_rate_from_counts(self.filler_expected_removed, self.filler_leaked);
        let tech_term_accuracy = recall_from_counts(self.tech_recovered, self.tech_expected);
        let strict_char_fidelity = compute_strict_char_fidelity(strict_amend);
        let formatting_match_score = compute_formatting_match_score(
            punctuation_f1,
            filler_leakage_rate,
            tech_term_accuracy,
            strict_char_fidelity,
        );

        FormattingMetrics {
            punctuation_f1,
            filler_leakage_rate,
            tech_term_accuracy,
            strict_char_fidelity,
            formatting_match_score,
        }
    }
}

/// Computes all decomposed formatting metrics and composite Formatting Match Score (`0.0..=1.0`).
#[must_use]
pub fn compute_formatting_metrics(
    raw_asr: &str,
    gold: &str,
    candidate: &str,
    custom_dictionary: &[DictionaryEntry],
    strict_amend: f64,
) -> FormattingMetrics {
    compute_formatting_with_counts(raw_asr, gold, candidate, custom_dictionary, strict_amend).0
}

pub(crate) fn compute_formatting_with_counts(
    raw_asr: &str,
    gold: &str,
    candidate: &str,
    custom_dictionary: &[DictionaryEntry],
    strict_amend: f64,
) -> (FormattingMetrics, FormattingCounts) {
    let (punct_tp, punct_gold, punct_cand) = punctuation_alignment_counts(gold, candidate);
    let (filler_expected_removed, filler_leaked) = filler_leakage_counts(raw_asr, gold, candidate);
    let (tech_expected, tech_recovered) =
        tech_term_recall_counts(gold, candidate, custom_dictionary);

    let counts = FormattingCounts {
        punct_tp,
        punct_gold,
        punct_cand,
        filler_expected_removed,
        filler_leaked,
        tech_expected,
        tech_recovered,
    };
    let metrics = counts.into_metrics(strict_amend);
    (metrics, counts)
}

/// Computes aligned F1 (`0.0..=1.0`) across prose punctuation and structural bullet markers
/// (`. , ? ! : ; — \n-`).
#[must_use]
pub fn compute_punctuation_f1(gold: &str, candidate: &str) -> f64 {
    let (tp, gold_len, cand_len) = punctuation_alignment_counts(gold, candidate);
    f1_from_counts(tp, gold_len, cand_len)
}

/// Computes the rate (`0.0..=1.0`) of hesitation/discourse fillers from `raw_asr` that were
/// expected to be removed in `gold` but leaked into `candidate`.
#[must_use]
pub fn compute_filler_leakage_rate(raw_asr: &str, gold: &str, candidate: &str) -> f64 {
    let (expected_removed, leaked) = filler_leakage_counts(raw_asr, gold, candidate);
    filler_rate_from_counts(expected_removed, leaked)
}

/// Computes exact case + spelling recall (`0.0..=1.0`) over `custom_dictionary` entries
/// and code/ITN tokens present in `gold`.
#[must_use]
pub fn compute_tech_term_accuracy(
    gold: &str,
    candidate: &str,
    custom_dictionary: &[DictionaryEntry],
) -> f64 {
    let (expected, recovered) = tech_term_recall_counts(gold, candidate, custom_dictionary);
    recall_from_counts(recovered, expected)
}

/// Computes strict character fidelity `1.0 - strict_amend.min(1.0)` clamped to `0.0..=1.0`.
#[must_use]
pub fn compute_strict_char_fidelity(strict_amend: f64) -> f64 {
    if !strict_amend.is_finite() {
        return 0.0;
    }
    (1.0 - strict_amend.clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

/// Computes weighted composite Formatting Match Score (`0.0..=1.0`):
/// `0.30 * punctuation_f1 + 0.25 * (1.0 - filler_leakage_rate) + 0.25 * tech_term_accuracy + 0.20 * strict_char_fidelity`.
#[must_use]
pub fn compute_formatting_match_score(
    punctuation_f1: f64,
    filler_leakage_rate: f64,
    tech_term_accuracy: f64,
    strict_char_fidelity: f64,
) -> f64 {
    let p = sanitize_unit_interval(punctuation_f1);
    let f = sanitize_unit_interval(filler_leakage_rate);
    let t = sanitize_unit_interval(tech_term_accuracy);
    let s = sanitize_unit_interval(strict_char_fidelity);
    (WEIGHT_PUNCTUATION_F1 * p
        + WEIGHT_FILLER_CLEANLINESS * (1.0 - f)
        + WEIGHT_TECH_TERM_ACCURACY * t
        + WEIGHT_STRICT_CHAR_FIDELITY * s)
        .clamp(0.0, 1.0)
}

fn sanitize_unit_interval(val: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn f1_from_counts(tp: usize, gold_len: usize, cand_len: usize) -> f64 {
    if gold_len == 0 && cand_len == 0 {
        return 1.0;
    }
    if tp == 0 {
        return 0.0;
    }
    ((2 * tp) as f64 / (gold_len + cand_len) as f64).clamp(0.0, 1.0)
}

fn filler_rate_from_counts(expected_removed: usize, leaked: usize) -> f64 {
    if expected_removed == 0 {
        if leaked > 0 { 1.0 } else { 0.0 }
    } else {
        (leaked as f64 / expected_removed as f64).clamp(0.0, 1.0)
    }
}

fn recall_from_counts(recovered: usize, expected: usize) -> f64 {
    if expected == 0 {
        1.0
    } else {
        (recovered as f64 / expected as f64).clamp(0.0, 1.0)
    }
}

fn punctuation_alignment_counts(gold: &str, candidate: &str) -> (usize, usize, usize) {
    let gold_tokens = extract_punctuation_tokens(gold);
    let cand_tokens = extract_punctuation_tokens(candidate);
    let tp = lcs_len(&gold_tokens, &cand_tokens);
    (tp, gold_tokens.len(), cand_tokens.len())
}

/// Extracts ordered prose punctuation and structural bullet tokens (`. , ? ! : ; — \n-`),
/// skipping internal code/ITN separators (decimals like `42.50`, domains like `acme.com`,
/// paths like `./scripts`, thousands commas like `1,250`, times like `4:30`, `::`, `://`).
fn extract_punctuation_tokens(text: &str) -> Vec<&'static str> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0_usize;

    while i < chars.len() {
        // Detect bullet list marker at start of line 0 or immediately after `\n`.
        if i == 0 || chars[i] == '\n' {
            let line_start = if chars[i] == '\n' { i + 1 } else { 0 };
            let mut cursor = line_start;
            while cursor < chars.len() && matches!(chars[cursor], ' ' | '\t') {
                cursor += 1;
            }
            if cursor < chars.len()
                && chars[cursor] == '-'
                && chars
                    .get(cursor + 1)
                    .is_none_or(|c| matches!(c, ' ' | '\t' | '\n'))
            {
                tokens.push("\n-");
                i = cursor + 1;
                continue;
            }
            if chars[i] == '\n' {
                i += 1;
                continue;
            }
        }

        let ch = chars[i];
        let prev = i.checked_sub(1).and_then(|p| chars.get(p).copied());
        let next = chars.get(i + 1).copied();

        match ch {
            '\u{2014}' => tokens.push("—"),
            '?' => tokens.push("?"),
            '!' => tokens.push("!"),
            ';' => tokens.push(";"),
            ',' => {
                let is_thousands_sep = prev.is_some_and(|c| c.is_ascii_digit())
                    && next.is_some_and(|c| c.is_ascii_digit());
                if !is_thousands_sep {
                    tokens.push(",");
                }
            }
            ':' => {
                let is_double_colon = prev == Some(':') || next == Some(':');
                let is_scheme = next == Some('/');
                let is_clock_time = prev.is_some_and(|c| c.is_ascii_digit())
                    && next.is_some_and(|c| c.is_ascii_digit());
                if !is_double_colon && !is_scheme && !is_clock_time {
                    tokens.push(":");
                }
            }
            '.' => {
                let is_internal_alnum = prev.is_some_and(|c| c.is_ascii_alphanumeric())
                    && next.is_some_and(|c| c.is_ascii_alphanumeric());
                let is_relative_path = next == Some('/');
                if !is_internal_alnum && !is_relative_path {
                    tokens.push(".");
                }
            }
            _ => {}
        }
        i += 1;
    }

    tokens
}

/// Computes Longest Common Subsequence length in `O(min(m, n))` memory.
fn lcs_len<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (shorter, longer) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut prev = vec![0_usize; shorter.len() + 1];
    let mut curr = vec![0_usize; shorter.len() + 1];

    for long_item in longer {
        curr[0] = 0;
        for (j, short_item) in shorter.iter().enumerate() {
            curr[j + 1] = if long_item == short_item {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[shorter.len()]
}

fn filler_leakage_counts(raw_asr: &str, gold: &str, candidate: &str) -> (usize, usize) {
    let raw_words = normalize_words_for_fillers(raw_asr);
    let gold_words = normalize_words_for_fillers(gold);
    let cand_words = normalize_words_for_fillers(candidate);

    let mut expected_removed = 0_usize;
    let mut leaked = 0_usize;

    for &filler in HARD_HESITATION_FILLERS {
        let raw_n = count_single_word(&raw_words, filler);
        let gold_n = count_single_word(&gold_words, filler);
        let cand_n = count_single_word(&cand_words, filler);
        let removable = raw_n.saturating_sub(gold_n);
        let retained = cand_n.saturating_sub(gold_n);
        if removable > 0 {
            expected_removed += removable;
            leaked += retained.min(removable);
        } else if retained > 0 {
            leaked += retained;
        }
    }

    for &filler in CONTEXTUAL_SINGLE_FILLERS {
        let raw_n = count_single_word(&raw_words, filler);
        let gold_n = count_single_word(&gold_words, filler);
        let cand_n = count_single_word(&cand_words, filler);
        let removable = raw_n.saturating_sub(gold_n);
        if removable > 0 {
            expected_removed += removable;
            let retained = cand_n.saturating_sub(gold_n);
            leaked += retained.min(removable);
        }
    }

    for &phrase in CONTEXTUAL_PHRASE_FILLERS {
        let raw_n = count_word_phrase(&raw_words, phrase);
        let gold_n = count_word_phrase(&gold_words, phrase);
        let cand_n = count_word_phrase(&cand_words, phrase);
        let removable = raw_n.saturating_sub(gold_n);
        if removable > 0 {
            expected_removed += removable;
            let retained = cand_n.saturating_sub(gold_n);
            leaked += retained.min(removable);
        }
    }

    (expected_removed, leaked)
}

fn normalize_words_for_fillers(text: &str) -> Vec<String> {
    text.split_whitespace()
        .filter_map(|raw| {
            let clean = raw
                .to_lowercase()
                .replace(['\u{2018}', '\u{2019}'], "'")
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_owned();
            if clean.is_empty() { None } else { Some(clean) }
        })
        .collect()
}

fn count_single_word(words: &[String], target: &str) -> usize {
    words.iter().filter(|w| w.as_str() == target).count()
}

fn count_word_phrase(words: &[String], phrase: &[&str]) -> usize {
    if phrase.is_empty() || phrase.len() > words.len() {
        return 0;
    }
    let mut count = 0_usize;
    let mut i = 0_usize;
    while i + phrase.len() <= words.len() {
        let matched = words[i..i + phrase.len()]
            .iter()
            .zip(phrase.iter())
            .all(|(w, p)| w.as_str() == *p);
        if matched {
            count += 1;
            i += phrase.len();
        } else {
            i += 1;
        }
    }
    count
}

fn tech_term_recall_counts(
    gold: &str,
    candidate: &str,
    custom_dictionary: &[DictionaryEntry],
) -> (usize, usize) {
    let gold_tokens = tokenize_preserving_code(gold);
    let cand_tokens = tokenize_preserving_code(candidate);

    if gold_tokens.is_empty() {
        return (0, 0);
    }

    let mut gold_covered = vec![false; gold_tokens.len()];
    let mut cand_used = vec![false; cand_tokens.len()];
    let mut expected = 0_usize;
    let mut recovered = 0_usize;

    // 1. Custom dictionary entries occurring in `gold` (matched exact case+spelling in `candidate`).
    for entry in custom_dictionary {
        let entry_tokens = tokenize_preserving_code(&entry.canonical);
        if entry_tokens.is_empty() || entry_tokens.len() > gold_tokens.len() {
            continue;
        }
        let mut idx = 0_usize;
        while idx + entry_tokens.len() <= gold_tokens.len() {
            let any_covered = (0..entry_tokens.len()).any(|off| gold_covered[idx + off]);
            if any_covered {
                idx += 1;
                continue;
            }
            let matches_gold = entry_tokens.iter().enumerate().all(|(off, exp)| {
                if entry.case_sensitive {
                    gold_tokens[idx + off] == *exp
                } else {
                    gold_tokens[idx + off].eq_ignore_ascii_case(exp)
                }
            });
            if matches_gold {
                for off in 0..entry_tokens.len() {
                    gold_covered[idx + off] = true;
                }
                expected += 1;
                let expected_slice = &gold_tokens[idx..idx + entry_tokens.len()];
                if consume_exact_sequence(&cand_tokens, &mut cand_used, expected_slice) {
                    recovered += 1;
                }
                idx += entry_tokens.len();
            } else {
                idx += 1;
            }
        }
    }

    // 2. Remaining uncovered code/ITN tokens in `gold` (exact case+spelling recall).
    for (idx, tok) in gold_tokens.iter().enumerate() {
        if gold_covered[idx] || !is_code_or_itn_token(tok) {
            continue;
        }
        expected += 1;
        if consume_exact_sequence(&cand_tokens, &mut cand_used, std::slice::from_ref(tok)) {
            recovered += 1;
        }
    }

    (expected, recovered)
}

fn consume_exact_sequence(
    cand_tokens: &[String],
    cand_used: &mut [bool],
    needle: &[String],
) -> bool {
    if needle.is_empty() || needle.len() > cand_tokens.len() {
        return false;
    }
    for start in 0..=(cand_tokens.len() - needle.len()) {
        let available = (0..needle.len()).all(|off| !cand_used[start + off]);
        if !available {
            continue;
        }
        let matched = (0..needle.len()).all(|off| cand_tokens[start + off] == needle[off]);
        if matched {
            for off in 0..needle.len() {
                cand_used[start + off] = true;
            }
            return true;
        }
    }
    false
}

/// Identifies code identifiers, CLI flags, URLs/emails/paths, acronyms, and ITN tokens
/// (numbers, currency, percentages, dates, times, versions) in `gold`.
fn is_code_or_itn_token(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    if token.contains("::")
        || token.contains("--")
        || token.chars().any(|c| {
            matches!(
                c,
                '_' | '/' | '@' | '$' | '%' | '<' | '>' | '*' | '=' | '+' | '~' | '\\'
            )
        })
    {
        return true;
    }

    // Internal dot between alphanumerics (e.g. `guard.rs`, `acme.io`, `ci.sh`).
    let chars: Vec<char> = token.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if chars[i] == '.'
            && chars[i - 1].is_ascii_alphanumeric()
            && chars[i + 1].is_ascii_alphanumeric()
        {
            return true;
        }
    }

    // camelCase / PascalCase / mixed internal uppercase (e.g. `WhisperContext`, `audioRingBuffer`, `vDSP`).
    let has_later_upper = chars.iter().skip(1).any(|c| c.is_ascii_uppercase());
    let has_lower = chars.iter().any(|c| c.is_ascii_lowercase());
    if has_later_upper && has_lower {
        return true;
    }

    // ALL-CAPS technical acronyms of length >= 2 (e.g. `SQL`, `JSON`, `HTTP`, `TLS`, `CI`, `PM`).
    let alpha_count = chars.iter().filter(|c| c.is_ascii_alphabetic()).count();
    alpha_count >= 2 && chars.iter().all(|c| !c.is_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::compute_strict_amend;

    #[test]
    fn empty_strings_produce_perfect_unit_scores_without_nan() {
        let m = compute_formatting_metrics("", "", "", &[], 0.0);
        assert_eq!(m.punctuation_f1, 1.0);
        assert_eq!(m.filler_leakage_rate, 0.0);
        assert_eq!(m.tech_term_accuracy, 1.0);
        assert_eq!(m.strict_char_fidelity, 1.0);
        assert_eq!(m.formatting_match_score, 1.0);
    }

    #[test]
    fn punctuation_f1_aligns_prose_emdash_and_multiline_lists() {
        let gold = "We need three things:\n- Add caching\n- Fix the timeout\n- Update the README";
        let cand_exact = gold;
        assert_eq!(compute_punctuation_f1(gold, cand_exact), 1.0);

        // Missing all bullet markers and colon drops punctuation F1 to 0.0.
        let cand_flat = "We need three things add caching fix the timeout update the readme";
        assert_eq!(compute_punctuation_f1(gold, cand_flat), 0.0);

        // Partial list recovery (colon + 2 of 3 bullets): 2*3 / (4+3) = 6/7.
        let cand_partial = "We need three things:\n- Add caching\n- Fix the timeout";
        assert!((compute_punctuation_f1(gold, cand_partial) - (6.0 / 7.0)).abs() < 1e-9);

        // Em-dash and leading bullet list alignment.
        let emdash_gold = "Hey Sarah, thanks for sending the deck—I'll look tonight.";
        assert_eq!(compute_punctuation_f1(emdash_gold, emdash_gold), 1.0);
        let emdash_missing = "Hey Sarah, thanks for sending the deck I'll look tonight.";
        assert!((compute_punctuation_f1(emdash_gold, emdash_missing) - 0.8).abs() < 1e-9);

        let leading_bullets = "- Pin versions\n- Run clippy\n- Verify zero network crates";
        assert_eq!(extract_punctuation_tokens(leading_bullets).len(), 3);
        assert_eq!(
            compute_punctuation_f1(leading_bullets, leading_bullets),
            1.0
        );
    }

    #[test]
    fn filler_leakage_distinguishes_discourse_fillers_from_semantic_like() {
        // Semantic "like" kept in gold is NOT penalized.
        let raw = "uh this looks like a real race condition";
        let gold = "This looks like a real race condition.";
        assert_eq!(compute_filler_leakage_rate(raw, gold, gold), 0.0);
        assert_eq!(
            compute_filler_leakage_rate(raw, gold, "Uh this looks like a real race condition."),
            1.0
        );

        // Multi-filler utterance with partial leakage (`basically` retained, 4 others removed).
        let raw2 = "so um I think we should like basically ship the uh the fix today you know";
        let gold2 = "I think we should ship the fix today.";
        let cand_partial = "I think we should basically ship the fix today.";
        // Expected removed: um, like, basically, uh, you know (5); leaked: basically (1) -> 0.2.
        assert!((compute_filler_leakage_rate(raw2, gold2, cand_partial) - 0.2).abs() < 1e-9);

        // Hallucinated hesitation filler when raw had none is penalized.
        assert_eq!(
            compute_filler_leakage_rate("ship the fix", "Ship the fix.", "Um ship the fix."),
            1.0
        );
    }

    #[test]
    fn tech_term_accuracy_checks_exact_case_and_spelling_for_dict_code_and_itn() {
        let dict = vec![
            DictionaryEntry {
                canonical: "WhisperContext".to_owned(),
                phonetic_aliases: vec!["whisper context".to_owned()],
                case_sensitive: true,
            },
            DictionaryEntry {
                canonical: "tokio::sync".to_owned(),
                phonetic_aliases: vec!["tokio sync".to_owned()],
                case_sensitive: true,
            },
        ];
        let gold = "Check why WhisperContext panics inside tokio::sync.";
        assert_eq!(compute_tech_term_accuracy(gold, gold, &dict), 1.0);
        // Wrong casing on `WhisperContext` drops accuracy to 0.5.
        assert_eq!(
            compute_tech_term_accuracy(
                gold,
                "Check why whispercontext panics inside tokio::sync.",
                &dict
            ),
            0.5
        );

        // ITN + URL/email/currency tokens without custom dictionary.
        let itn_gold = "Send $42.50 to john.doe@acme.com by March 5, 2026.";
        assert_eq!(compute_tech_term_accuracy(itn_gold, itn_gold, &[]), 1.0);
        let itn_raw = "Send forty two dollars and fifty cents to john dot doe at acme dot com by march fifth twenty twenty six.";
        assert_eq!(compute_tech_term_accuracy(itn_gold, itn_raw, &[]), 0.0);

        // Acronyms & CLI flags.
        let code_gold = "Verify JSON YAML HTTP and TLS settings via --workspace.";
        assert_eq!(compute_tech_term_accuracy(code_gold, code_gold, &[]), 1.0);
        let code_lower = "Verify json yaml http and tls settings via --workspace.";
        assert!((compute_tech_term_accuracy(code_gold, code_lower, &[]) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn composite_formatting_match_score_applies_exact_weights() {
        let score = compute_formatting_match_score(0.8, 0.2, 0.5, 0.9);
        let expected = 0.30 * 0.8 + 0.25 * 0.8 + 0.25 * 0.5 + 0.20 * 0.9;
        assert!((score - expected).abs() < 1e-12);

        // strict_amend > 1.0 clamps strict_char_fidelity cleanly to 0.0.
        assert_eq!(compute_strict_char_fidelity(1.75), 0.0);
        let amend = compute_strict_amend("Ship it.", "ship it");
        let fidelity = compute_strict_char_fidelity(amend);
        assert!((fidelity - (1.0 - 2.0 / 8.0)).abs() < 1e-9);
    }
}
