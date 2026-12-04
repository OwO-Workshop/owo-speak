//! Local automatic dictionary learner from observed post-paste user corrections.
//!
//! Computes word-level LCS diffs between pasted dictation text and observed post-paste edits,
//! filters candidate corrections via Double Metaphone + Jaro-Winkler similarity alongside
//! stopword, trap-word, and secret denylists, tracks repeated occurrences in a bounded
//! candidate ledger (`dict-candidates.enc`), and promotes entries meeting
//! `dict_promote_threshold` into [`DictionaryEntry`] records for `dictionary.owoc`.

use std::collections::HashSet;

use owo_core::{
    DictLearningMode, DictionaryEntry, MAX_DICTIONARY_ALIASES, MAX_DICTIONARY_TERM_CHARS,
};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::phonetic_rag::{
    COMMON_ENGLISH_TRAP_WORDS, STOPWORDS, double_metaphone, is_poisoned_dictionary_entry,
    jaro_winkler, levenshtein,
};
use crate::prompt::{sanitize_dictionary_term, strip_invisible_and_control};

/// Maximum tokens per side processed by word-level LCS diffing (bounds DP table memory & time).
pub const MAX_LCS_TOKENS: usize = 512;
/// Maximum word count allowed in a single replacement span (1..=3 words).
pub const MAX_CANDIDATE_SPAN_WORDS: usize = 3;
/// Minimum hybrid similarity score required for non-exact phonetic/surface candidate acceptance.
pub const MIN_LEARN_HYBRID_SCORE: f32 = 0.70;
/// Minimum Jaro-Winkler similarity required when phoneme edit distance is non-zero.
pub const MIN_LEARN_JARO_WINKLER: f32 = 0.68;
/// Maximum candidate entries tracked in the persistent learner ledger.
pub const MAX_LEDGER_CANDIDATES: usize = 1_000;
/// Minimum token length for Shannon-entropy high-entropy secret detection.
const HIGH_ENTROPY_MIN_LEN: usize = 16;
/// Shannon entropy threshold (bits/char) above which mixed-class tokens are treated as secrets.
const HIGH_ENTROPY_THRESHOLD_BITS: f32 = 3.5;

/// Known credential and API-key prefixes always rejected from dictionary learning.
const SECRET_PREFIXES_LOWER: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "sk-",
    "pk_live_",
    "pk_test_",
    "rk_live_",
    "rk_test_",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "akia",
    "asia",
    "aiza",
    "eyj",
    "glpat-",
    "npm_",
    "pypi-",
    "hf_",
    "sq0",
    "-----begin",
];

/// Raw word-span substitution extracted from a word-level LCS diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordSubstitution {
    /// Original dictated phrase before user edit.
    pub pasted: String,
    /// User-edited replacement phrase.
    pub edited: String,
}

/// Scored, filtered dictionary correction candidate ready for ledger tracking.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedCorrection {
    /// Misrecognized spoken/dictated surface form (stored as phonetic alias if distinct).
    pub misrecognized: String,
    /// User-corrected canonical spelling/casing.
    pub canonical: String,
    /// Hybrid phonetic + Jaro-Winkler confidence score in `0.0..=1.0`.
    pub score: f32,
    /// Best Double Metaphone edit distance between `misrecognized` and `canonical`.
    pub phoneme_distance: usize,
    /// Surface Jaro-Winkler similarity in `0.0..=1.0`.
    pub jaro_winkler: f32,
}

/// Persistent candidate entry tracked in encrypted `dict-candidates.enc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictCandidateRecord {
    /// Canonical spelling/casing target.
    pub canonical: String,
    /// Observed misrecognized spoken forms that mapped to `canonical`.
    #[serde(default)]
    pub misrecognized_aliases: Vec<String>,
    /// Number of times this correction was observed across post-paste edits.
    pub occurrences: u32,
    /// First observation timestamp in Unix epoch milliseconds.
    pub first_seen_unix_ms: u64,
    /// Most recent observation timestamp in Unix epoch milliseconds.
    pub last_seen_unix_ms: u64,
    /// Best observed phonetic/surface similarity score.
    pub best_score: f32,
    /// Whether this candidate has already been promoted into `dictionary.owoc`.
    #[serde(default)]
    pub promoted: bool,
    /// Whether the user explicitly dismissed this suggestion.
    #[serde(default)]
    pub dismissed: bool,
}

impl Drop for DictCandidateRecord {
    fn drop(&mut self) {
        self.canonical.zeroize();
        for alias in &mut self.misrecognized_aliases {
            alias.zeroize();
        }
    }
}

impl ZeroizeOnDrop for DictCandidateRecord {}

/// Result of ingesting observed corrections into [`DictCandidateLedger`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromotionOutcome {
    /// Entries newly ready for user approval (`DictLearningMode::Suggest`).
    pub suggested: Vec<DictionaryEntry>,
    /// Entries newly promoted automatically (`DictLearningMode::Auto`).
    pub promoted: Vec<DictionaryEntry>,
}

/// Schema version for [`DictCandidateLedger`] serialized inside `dict-candidates.enc`.
pub const DICT_CANDIDATE_LEDGER_VERSION: u16 = 1;

/// Bounded candidate ledger persisted inside `dict-candidates.enc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DictCandidateLedger {
    /// Schema version (must equal [`DICT_CANDIDATE_LEDGER_VERSION`]).
    pub schema_version: u16,
    /// Tracked dictionary correction candidates.
    #[serde(default)]
    pub candidates: Vec<DictCandidateRecord>,
}

impl Default for DictCandidateLedger {
    fn default() -> Self {
        Self {
            schema_version: DICT_CANDIDATE_LEDGER_VERSION,
            candidates: Vec::new(),
        }
    }
}

impl DictCandidateLedger {
    /// Records filtered `corrections`, enforcing `mode` and `promote_threshold`.
    pub fn record_corrections(
        &mut self,
        corrections: &[LearnedCorrection],
        mode: DictLearningMode,
        promote_threshold: u8,
        now_unix_ms: u64,
    ) -> PromotionOutcome {
        if mode == DictLearningMode::Off || corrections.is_empty() {
            return PromotionOutcome::default();
        }

        let threshold = u32::from(promote_threshold.max(1));
        let mut outcome = PromotionOutcome::default();

        for corr in corrections {
            if let Some(existing) = self
                .candidates
                .iter_mut()
                .find(|c| c.canonical == corr.canonical)
            {
                if existing.dismissed {
                    continue;
                }
                existing.occurrences = existing.occurrences.saturating_add(1);
                existing.last_seen_unix_ms = existing.last_seen_unix_ms.max(now_unix_ms);
                if corr.score > existing.best_score {
                    existing.best_score = corr.score;
                }
                push_unique_alias(
                    &mut existing.misrecognized_aliases,
                    &corr.canonical,
                    &corr.misrecognized,
                );
                maybe_emit_promotion(existing, mode, threshold, &mut outcome);
            } else {
                if self.candidates.len() >= MAX_LEDGER_CANDIDATES {
                    // Evict oldest unpromoted single-occurrence candidate deterministically.
                    if let Some((evict_idx, _)) = self
                        .candidates
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| !c.promoted)
                        .min_by_key(|(_, c)| (c.occurrences, c.last_seen_unix_ms))
                    {
                        self.candidates.remove(evict_idx);
                    } else {
                        continue;
                    }
                }
                let mut aliases = Vec::new();
                push_unique_alias(&mut aliases, &corr.canonical, &corr.misrecognized);
                let mut record = DictCandidateRecord {
                    canonical: corr.canonical.clone(),
                    misrecognized_aliases: aliases,
                    occurrences: 1,
                    first_seen_unix_ms: now_unix_ms,
                    last_seen_unix_ms: now_unix_ms,
                    best_score: corr.score,
                    promoted: false,
                    dismissed: false,
                };
                maybe_emit_promotion(&mut record, mode, threshold, &mut outcome);
                self.candidates.push(record);
            }
        }

        outcome
    }

    /// Dismisses a candidate by canonical form so it is never re-suggested or auto-promoted.
    pub fn dismiss(&mut self, canonical: &str) -> bool {
        if let Some(existing) = self
            .candidates
            .iter_mut()
            .find(|c| c.canonical.eq_ignore_ascii_case(canonical))
        {
            existing.dismissed = true;
            true
        } else {
            false
        }
    }
}

fn push_unique_alias(aliases: &mut Vec<String>, canonical: &str, misrecognized: &str) {
    let trimmed = misrecognized.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(canonical)
        || aliases.len() >= MAX_DICTIONARY_ALIASES
    {
        return;
    }
    if !aliases.iter().any(|a| a.eq_ignore_ascii_case(trimmed)) {
        aliases.push(trimmed.to_owned());
    }
}

fn maybe_emit_promotion(
    record: &mut DictCandidateRecord,
    mode: DictLearningMode,
    threshold: u32,
    outcome: &mut PromotionOutcome,
) {
    if record.promoted || record.dismissed || record.occurrences < threshold {
        return;
    }
    let case_sensitive = has_notable_casing(&record.canonical);
    let Ok(entry) = DictionaryEntry::new(
        record.canonical.clone(),
        record.misrecognized_aliases.clone(),
        case_sensitive,
    ) else {
        return;
    };
    match mode {
        DictLearningMode::Off => {}
        DictLearningMode::Suggest => {
            outcome.suggested.push(entry);
        }
        DictLearningMode::Auto => {
            record.promoted = true;
            outcome.promoted.push(entry);
        }
    }
}

/// Merges promoted [`DictionaryEntry`] records into an existing personal dictionary slice,
/// deduplicating canonical terms and aliases while respecting [`MAX_DICTIONARY_ALIASES`].
///
/// Returns the number of new entries added or existing entries enriched with new aliases.
pub fn merge_into_dictionary(
    existing: &mut Vec<DictionaryEntry>,
    promoted: &[DictionaryEntry],
) -> usize {
    let mut changed = 0_usize;
    for incoming in promoted {
        if incoming.validate().is_err() {
            continue;
        }
        if let Some(target) = existing
            .iter_mut()
            .find(|e| e.canonical.eq_ignore_ascii_case(&incoming.canonical))
        {
            let mut updated = false;
            if target.canonical != incoming.canonical && has_notable_casing(&incoming.canonical) {
                target.canonical = incoming.canonical.clone();
                target.case_sensitive = true;
                updated = true;
            }
            for alias in &incoming.phonetic_aliases {
                if target.phonetic_aliases.len() >= MAX_DICTIONARY_ALIASES {
                    break;
                }
                if !alias.eq_ignore_ascii_case(&target.canonical)
                    && !target
                        .phonetic_aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(alias))
                {
                    target.phonetic_aliases.push(alias.clone());
                    updated = true;
                }
            }
            if updated {
                changed += 1;
            }
        } else {
            existing.push(incoming.clone());
            changed += 1;
        }
    }
    changed
}

/// Computes word-level LCS diffs between `pasted` and `edited` and returns aligned
/// substitution spans (1..=3 words on each side).
pub fn diff_word_substitutions(pasted: &str, edited: &str) -> Vec<WordSubstitution> {
    let left_tokens = tokenize_diff_words(pasted);
    let right_tokens = tokenize_diff_words(edited);
    if left_tokens.is_empty() || right_tokens.is_empty() {
        return Vec::new();
    }

    let left_norm: Vec<String> = left_tokens.iter().map(|w| w.to_ascii_lowercase()).collect();
    let right_norm: Vec<String> = right_tokens
        .iter()
        .map(|w| w.to_ascii_lowercase())
        .collect();

    let n = left_tokens.len();
    let m = right_tokens.len();

    // Standard DP LCS table over exact (case-sensitive) tokens so case corrections
    // (e.g. "kubernetes" -> "Kubernetes") appear as 1-to-1 substitutions.
    let mut dp = vec![vec![0_u16; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if left_tokens[i] == right_tokens[j] {
                dp[i + 1][j + 1].saturating_add(1)
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    // Backtrack LCS anchors `(i, j)` where `left_tokens[i] == right_tokens[j]`.
    let mut anchors: Vec<(usize, usize)> = Vec::new();
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < n && j < m {
        if left_tokens[i] == right_tokens[j] {
            anchors.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    anchors.push((n, m));

    let mut substitutions = Vec::new();
    let mut prev_l = 0_usize;
    let mut prev_r = 0_usize;

    for (anc_l, anc_r) in anchors {
        let l_span = anc_l.saturating_sub(prev_l);
        let r_span = anc_r.saturating_sub(prev_r);

        if l_span > 0
            && r_span > 0
            && l_span <= MAX_CANDIDATE_SPAN_WORDS
            && r_span <= MAX_CANDIDATE_SPAN_WORDS
        {
            if l_span == r_span && l_span > 1 {
                // Check whether pairwise 1-to-1 alignment makes more sense than a phrase swap.
                let all_case_or_close = (0..l_span).all(|k| {
                    left_norm[prev_l + k] == right_norm[prev_r + k]
                        || jaro_winkler(&left_norm[prev_l + k], &right_norm[prev_r + k]) >= 0.72
                });
                if all_case_or_close {
                    for k in 0..l_span {
                        if left_tokens[prev_l + k] != right_tokens[prev_r + k] {
                            substitutions.push(WordSubstitution {
                                pasted: left_tokens[prev_l + k].clone(),
                                edited: right_tokens[prev_r + k].clone(),
                            });
                        }
                    }
                } else {
                    substitutions.push(WordSubstitution {
                        pasted: left_tokens[prev_l..anc_l].join(" "),
                        edited: right_tokens[prev_r..anc_r].join(" "),
                    });
                }
            } else {
                substitutions.push(WordSubstitution {
                    pasted: left_tokens[prev_l..anc_l].join(" "),
                    edited: right_tokens[prev_r..anc_r].join(" "),
                });
            }
        }

        prev_l = anc_l.saturating_add(1);
        prev_r = anc_r.saturating_add(1);
    }

    substitutions
}

/// Extracts and filters candidate dictionary corrections from a `(pasted, edited)` pair.
pub fn extract_dictionary_candidates(pasted: &str, edited: &str) -> Vec<LearnedCorrection> {
    let substitutions = diff_word_substitutions(pasted, edited);
    let mut seen_canonical = HashSet::new();
    let mut out = Vec::new();

    for sub in substitutions {
        if let Some(candidate) = evaluate_substitution(&sub.pasted, &sub.edited)
            && seen_canonical.insert(candidate.canonical.clone())
        {
            out.push(candidate);
        }
    }
    out
}

/// Evaluates a single `(pasted, edited)` substitution through denylists and Double Metaphone +
/// Jaro-Winkler similarity scoring.
pub fn evaluate_substitution(pasted: &str, edited: &str) -> Option<LearnedCorrection> {
    let clean_pasted = sanitize_dictionary_term(&strip_invisible_and_control(pasted));
    let clean_edited = sanitize_dictionary_term(&strip_invisible_and_control(edited));

    if clean_pasted.is_empty()
        || clean_edited.is_empty()
        || clean_pasted == clean_edited
        || clean_edited.chars().count() < 2
        || clean_edited.chars().count() > MAX_DICTIONARY_TERM_CHARS
        || clean_pasted.chars().count() > MAX_DICTIONARY_TERM_CHARS
    {
        return None;
    }

    if is_poisoned_dictionary_entry(&clean_edited) || is_poisoned_dictionary_entry(&clean_pasted) {
        return None;
    }

    if looks_like_secret(&clean_edited) || looks_like_secret(&clean_pasted) {
        return None;
    }

    let edited_lower = clean_edited.to_ascii_lowercase();
    let pasted_lower = clean_pasted.to_ascii_lowercase();

    // Stopword & trap-word denylists: never pollute personal dictionary with ordinary English words.
    if STOPWORDS.contains(&edited_lower.as_str()) {
        return None;
    }
    if COMMON_ENGLISH_TRAP_WORDS.contains(&edited_lower.as_str()) {
        return None;
    }
    if clean_edited
        .split_whitespace()
        .all(|w| STOPWORDS.contains(&w.to_ascii_lowercase().as_str()))
    {
        return None;
    }

    // Reject pure sentence-initial capitalization edits of plain common words (e.g. "hello" -> "Hello")
    // when both words have identical spelling and the edited word has no internal caps, acronyms,
    // digits, or identifier punctuation.
    if pasted_lower == edited_lower && !has_notable_casing(&clean_edited) {
        return None;
    }

    let compact_pasted = compact_alnum_lower(&clean_pasted);
    let compact_edited = compact_alnum_lower(&clean_edited);
    if compact_pasted.is_empty() || compact_edited.is_empty() {
        return None;
    }

    // Exact normalized match (casing/acronym/compound normalization: "core audio" -> "CoreAudio",
    // "fast api" -> "FastAPI", "owo speak" -> "OwO Speak").
    if compact_pasted == compact_edited {
        return Some(LearnedCorrection {
            misrecognized: clean_pasted,
            canonical: clean_edited,
            score: 0.98,
            phoneme_distance: 0,
            jaro_winkler: 1.0,
        });
    }

    let (p_pri, p_sec) = phrase_metaphone_codes(&clean_pasted);
    let (e_pri, e_sec) = phrase_metaphone_codes(&clean_edited);
    let phoneme_distance = best_phoneme_dist(&p_pri, &p_sec, &e_pri, &e_sec);
    let max_phoneme_len = p_pri.len().max(e_pri.len()).max(1);
    let phoneme_sim = (1.0 - (phoneme_distance as f32 / max_phoneme_len as f32)).clamp(0.0, 1.0);
    let jw = jaro_winkler(&compact_pasted, &compact_edited);

    // Length ratio guard: reject drastic length mismatches (e.g. "hi" -> "hippopotamus").
    let min_len = compact_pasted
        .chars()
        .count()
        .min(compact_edited.chars().count());
    let max_len = compact_pasted
        .chars()
        .count()
        .max(compact_edited.chars().count())
        .max(1);
    if (min_len as f32 / max_len as f32) < 0.50 {
        return None;
    }

    let score = (0.60 * phoneme_sim + 0.40 * jw).clamp(0.0, 1.0);

    let phonetic_match = phoneme_distance == 0 && jw >= 0.62;
    let close_phonetic =
        phoneme_distance == 1 && jw >= MIN_LEARN_JARO_WINKLER && score >= MIN_LEARN_HYBRID_SCORE;
    let close_surface = score >= 0.78 && jw >= 0.80 && phoneme_distance <= 2;

    if phonetic_match || close_phonetic || close_surface {
        Some(LearnedCorrection {
            misrecognized: clean_pasted,
            canonical: clean_edited,
            score,
            phoneme_distance,
            jaro_winkler: jw,
        })
    } else {
        None
    }
}

/// Returns `true` when `token` resembles a secret, API key, credential, email, URL, IP,
/// filesystem path, or high-entropy random string that must never enter the dictionary.
pub fn looks_like_secret(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();

    // 1. Known token/key prefixes.
    if SECRET_PREFIXES_LOWER
        .iter()
        .any(|prefix| lower.starts_with(prefix) || lower.contains(&format!(" {prefix}")))
    {
        return true;
    }

    // 2. Emails, URLs, and filesystem paths.
    if lower.contains('@')
        || lower.contains("://")
        || lower.starts_with('/')
        || lower.contains("/users/")
        || lower.contains("/volumes/")
        || lower.contains("private key")
    {
        return true;
    }

    // 3. Pure numeric / phone / credit-card / SSN / IP-like tokens.
    let digit_count = trimmed.chars().filter(char::is_ascii_digit).count();
    let alpha_count = trimmed.chars().filter(char::is_ascii_alphabetic).count();
    if digit_count > 0 && alpha_count == 0 {
        return true;
    }
    if digit_count >= 9
        && trimmed
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | ' ' | '.'))
    {
        return true;
    }

    // 4. High-entropy single-token secrets (e.g. random hex/base64/API keys).
    if !trimmed.contains(char::is_whitespace) && trimmed.len() >= HIGH_ENTROPY_MIN_LEN {
        let has_upper = trimmed.chars().any(|c| c.is_ascii_uppercase());
        let has_lower = trimmed.chars().any(|c| c.is_ascii_lowercase());
        let has_digit = digit_count > 0;
        let char_classes = usize::from(has_upper) + usize::from(has_lower) + usize::from(has_digit);
        let is_hex = trimmed.len() >= 24 && trimmed.chars().all(|c| c.is_ascii_hexdigit());
        if is_hex || (char_classes >= 3 && shannon_entropy(trimmed) >= HIGH_ENTROPY_THRESHOLD_BITS)
        {
            return true;
        }
    }

    false
}

/// Returns `true` when `term` has non-trivial technical/brand casing (camelCase, PascalCase,
/// ALL-CAPS acronym, mixed internal caps like `OwO`, `FastAPI`, `PostgreSQL`, or identifier
/// punctuation like `_`, `-`, `.`).
fn has_notable_casing(term: &str) -> bool {
    let chars: Vec<char> = term.chars().collect();
    if chars.is_empty() {
        return false;
    }
    if term.contains('_') || term.contains('-') || term.contains('.') || term.contains('/') {
        return true;
    }
    let upper_count = chars.iter().filter(|c| c.is_uppercase()).count();
    // Internal uppercase (e.g., camelCase, CoreAudio, FastAPI, OwO) or multi-char acronym (API, SQL).
    let has_internal_upper = chars.iter().skip(1).any(|c| c.is_uppercase());
    let is_acronym =
        upper_count >= 2 && upper_count == chars.iter().filter(|c| c.is_alphabetic()).count();
    has_internal_upper || is_acronym
}

fn tokenize_diff_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .filter_map(|raw| {
            let trimmed = raw.trim_matches(|c: char| {
                matches!(
                    c,
                    ',' | '.' | '!' | '?' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\'' | '`'
                )
            });
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        })
        .take(MAX_LCS_TOKENS)
        .collect()
}

fn compact_alnum_lower(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn phrase_metaphone_codes(phrase: &str) -> (String, String) {
    let mut primary = String::new();
    let mut secondary = String::new();
    for part in phrase.split(|c: char| !c.is_alphanumeric()) {
        if part.is_empty() {
            continue;
        }
        let (p, s) = double_metaphone(part);
        primary.push_str(&p);
        secondary.push_str(&s);
    }
    (primary, secondary)
}

fn best_phoneme_dist(p1: &str, s1: &str, p2: &str, s2: &str) -> usize {
    let mut best = levenshtein(p1, p2);
    if !s2.is_empty() {
        best = best.min(levenshtein(p1, s2));
    }
    if !s1.is_empty() {
        best = best.min(levenshtein(s1, p2));
        if !s2.is_empty() {
            best = best.min(levenshtein(s1, s2));
        }
    }
    best
}

fn shannon_entropy(s: &str) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0_u32; 256];
    let len = s.len() as f32;
    for b in s.bytes() {
        counts[usize::from(b)] += 1;
    }
    let mut entropy = 0.0_f32;
    for &count in &counts {
        if count > 0 {
            let p = count as f32 / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_level_lcs_diff_extracts_single_and_compound_substitutions() {
        let subs = diff_word_substitutions(
            "We deployed surd and kube control on core audio yesterday.",
            "We deployed serde and kubectl on CoreAudio yesterday.",
        );
        assert_eq!(
            subs,
            vec![
                WordSubstitution {
                    pasted: "surd".to_owned(),
                    edited: "serde".to_owned(),
                },
                WordSubstitution {
                    pasted: "kube control".to_owned(),
                    edited: "kubectl".to_owned(),
                },
                WordSubstitution {
                    pasted: "core audio".to_owned(),
                    edited: "CoreAudio".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn phonetic_and_jaro_winkler_filter_accepts_misrecognitions_and_rejects_unrelated_edits() {
        // Phonetically close misrecognition -> accepted.
        let cands = extract_dictionary_candidates(
            "Please check the parakeets encoder and core audio tap.",
            "Please check the Parakeet encoder and CoreAudio tap.",
        );
        let canonicals: Vec<&str> = cands.iter().map(|c| c.canonical.as_str()).collect();
        assert!(canonicals.contains(&"Parakeet"), "got {canonicals:?}");
        assert!(canonicals.contains(&"CoreAudio"), "got {canonicals:?}");

        // Unrelated semantic rewrite ("Tuesday" -> "Wednesday", "apple" -> "banana") -> rejected.
        let unrelated = extract_dictionary_candidates(
            "Let us meet on Tuesday and eat an apple.",
            "Let us meet on Wednesday and eat a banana.",
        );
        assert!(unrelated.is_empty(), "unexpected candidates: {unrelated:?}");
    }

    #[test]
    fn denylists_block_stopwords_trap_words_and_secrets() {
        // Stopwords and trap words are rejected.
        assert!(evaluate_substitution("teh", "the").is_none());
        assert!(evaluate_substitution("survice", "service").is_none());
        assert!(evaluate_substitution("sertain", "certain").is_none());

        // Plain sentence-initial capitalization without notable casing is rejected.
        assert!(evaluate_substitution("hello", "Hello").is_none());

        // Construct secret-like tokens dynamically (ADR-0002 safe).
        let gh_token = format!("{}{}", "ghp_", "AbCdEfGhIjKlMnOpQrStUvWx");
        let ant_key = format!("{}-{}-{}", "sk", "ant", "1234567890abcdef");
        let high_ent = "aB9kL2mN8pQ4rS7tU1vW5xY3zZ";
        assert!(looks_like_secret(&gh_token));
        assert!(looks_like_secret(&ant_key));
        assert!(looks_like_secret(high_ent));
        assert!(looks_like_secret("alice@example.com"));
        assert!(looks_like_secret("https://internal.example/secret"));
        assert!(looks_like_secret("4111-1111-1111-1111"));

        assert!(evaluate_substitution("my token", &gh_token).is_none());
        assert!(evaluate_substitution("my key", &ant_key).is_none());
        assert!(evaluate_substitution("secretval", high_ent).is_none());
    }

    #[test]
    fn candidate_ledger_enforces_threshold_modes_and_dictionary_merge() {
        let corr = extract_dictionary_candidates("run surd now", "run serde now");
        assert_eq!(corr.len(), 1);

        // Mode Off ignores all corrections.
        let mut off_ledger = DictCandidateLedger::default();
        let off_out = off_ledger.record_corrections(&corr, DictLearningMode::Off, 1, 1_000);
        assert!(off_out.suggested.is_empty());
        assert!(off_out.promoted.is_empty());
        assert!(off_ledger.candidates.is_empty());

        // Mode Suggest waits until threshold=2, then emits suggestion without marking promoted.
        let mut suggest_ledger = DictCandidateLedger::default();
        let first = suggest_ledger.record_corrections(&corr, DictLearningMode::Suggest, 2, 1_000);
        assert!(first.suggested.is_empty());
        assert!(first.promoted.is_empty());
        let second = suggest_ledger.record_corrections(&corr, DictLearningMode::Suggest, 2, 2_000);
        assert_eq!(second.suggested.len(), 1);
        assert!(second.promoted.is_empty());
        assert_eq!(second.suggested[0].canonical, "serde");
        assert_eq!(
            second.suggested[0].phonetic_aliases,
            vec!["surd".to_owned()]
        );

        // Mode Auto promotes at threshold=2 and merges cleanly into dictionary without duplicates.
        let mut auto_ledger = DictCandidateLedger::default();
        let auto_1 = auto_ledger.record_corrections(&corr, DictLearningMode::Auto, 2, 1_000);
        assert!(auto_1.promoted.is_empty());
        let auto_2 = auto_ledger.record_corrections(&corr, DictLearningMode::Auto, 2, 2_000);
        assert_eq!(auto_2.promoted.len(), 1);
        // Third occurrence does not re-promote already promoted entry.
        let auto_3 = auto_ledger.record_corrections(&corr, DictLearningMode::Auto, 2, 3_000);
        assert!(auto_3.promoted.is_empty());

        let mut dict: Vec<DictionaryEntry> = Vec::new();
        assert_eq!(merge_into_dictionary(&mut dict, &auto_2.promoted), 1);
        assert_eq!(merge_into_dictionary(&mut dict, &auto_2.promoted), 0);
        assert_eq!(dict.len(), 1);
        assert_eq!(dict[0].canonical, "serde");
        assert_eq!(dict[0].phonetic_aliases, vec!["surd".to_owned()]);
    }
}
