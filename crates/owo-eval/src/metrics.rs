//! Dual-normalizer ASR accuracy metrics (WER/CER with S/D/I), strict post-cleanup
//! AMEND/ZER, and contextual biasing scorers (B-WER, U-WER, Hard-Term Entity Recall,
//! and False-Slip Rate).

use owo_core::DictionaryEntry;
use serde::{Deserialize, Serialize};

/// Whisper-style hesitation filler tokens stripped during ASR-stage English normalization.
const WHISPER_FILLERS: &[&str] = &[
    "uh", "um", "umm", "uhh", "er", "erm", "hmm", "mm", "mhm", "uhhuh", "ah", "ahh",
];

/// Standard English contractions expanded during ASR-stage English normalization.
const CONTRACTIONS: &[(&str, &str)] = &[
    ("won't", "will not"),
    ("can't", "cannot"),
    ("cannot", "cannot"),
    ("shan't", "shall not"),
    ("ain't", "is not"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("haven't", "have not"),
    ("hasn't", "has not"),
    ("hadn't", "had not"),
    ("wouldn't", "would not"),
    ("couldn't", "could not"),
    ("shouldn't", "should not"),
    ("mustn't", "must not"),
    ("it's", "it is"),
    ("that's", "that is"),
    ("there's", "there is"),
    ("here's", "here is"),
    ("what's", "what is"),
    ("who's", "who is"),
    ("where's", "where is"),
    ("he's", "he is"),
    ("she's", "she is"),
    ("let's", "let us"),
    ("i'm", "i am"),
    ("you're", "you are"),
    ("we're", "we are"),
    ("they're", "they are"),
    ("i've", "i have"),
    ("you've", "you have"),
    ("we've", "we have"),
    ("they've", "they have"),
    ("i'll", "i will"),
    ("you'll", "you will"),
    ("he'll", "he will"),
    ("she'll", "she will"),
    ("we'll", "we will"),
    ("they'll", "they will"),
    ("it'll", "it will"),
    ("i'd", "i would"),
    ("you'd", "you would"),
    ("he'd", "he would"),
    ("she'd", "she would"),
    ("we'd", "we would"),
    ("they'd", "they would"),
    ("gonna", "going to"),
    ("wanna", "want to"),
    ("gotta", "got to"),
];

/// Decomposed Levenshtein alignment counts (`hits`, `substitutions`, `deletions`, `insertions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EditCounts {
    /// Exact matching tokens or characters.
    pub hits: usize,
    /// Substituted tokens or characters.
    pub substitutions: usize,
    /// Deleted reference tokens or characters.
    pub deletions: usize,
    /// Inserted hypothesis tokens or characters.
    pub insertions: usize,
    /// Total tokens or characters in the reference sequence.
    pub reference_len: usize,
}

impl EditCounts {
    /// Total edit operations (`substitutions + deletions + insertions`).
    pub fn total_edits(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }

    /// Accumulates another [`EditCounts`] into `self`.
    pub fn add_assign(&mut self, other: Self) {
        self.hits += other.hits;
        self.substitutions += other.substitutions;
        self.deletions += other.deletions;
        self.insertions += other.insertions;
        self.reference_len += other.reference_len;
    }

    /// Computes `(S + D + I) / N` safely without producing `NaN` or `Inf`.
    pub fn error_rate(&self) -> f64 {
        if self.reference_len == 0 {
            if self.insertions == 0 {
                0.0
            } else {
                self.insertions as f64
            }
        } else {
            self.total_edits() as f64 / self.reference_len as f64
        }
    }
}

/// Normalized ASR-stage Word Error Rate and its S/D/I decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WerScore {
    /// Word Error Rate `(S + D + I) / N`.
    pub wer: f64,
    /// Word-level alignment counts.
    pub counts: EditCounts,
}

/// Normalized ASR-stage Character Error Rate and its S/D/I decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CerScore {
    /// Character Error Rate `(S + D + I) / N`.
    pub cer: f64,
    /// Character-level alignment counts.
    pub counts: EditCounts,
}

/// Contextual biasing and entity metrics (Le et al. B-WER/U-WER + Wispr Entity Recall/False-Slip).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiasingMetrics {
    /// Biased Word Error Rate exclusively over `custom_dictionary` terms (`None` if no bias terms).
    pub b_wer: Option<f64>,
    /// Unbiased Word Error Rate over non-dictionary words (`None` if no unbiased words).
    pub u_wer: Option<f64>,
    /// Total errors on bias terms (substitutions, deletions, and spurious bias insertions).
    pub bias_errors: usize,
    /// Total reference token occurrences belonging to `custom_dictionary`.
    pub bias_ref_tokens: usize,
    /// Total errors on non-dictionary words.
    pub unbiased_errors: usize,
    /// Total reference token occurrences outside `custom_dictionary`.
    pub unbiased_ref_tokens: usize,
    /// Fraction of expected custom-dictionary entities recovered with exact spelling/casing.
    pub entity_recall: Option<f64>,
    /// Number of expected custom-dictionary entity occurrences in `gold`.
    pub expected_entities: usize,
    /// Number of expected custom-dictionary entity occurrences accurately recovered.
    pub recovered_entities: usize,
    /// `true` when any `negative_dictionary` term was erroneously emitted in `candidate`.
    pub false_slip: bool,
    /// Specific negative-dictionary terms erroneously emitted in `candidate`.
    pub false_slip_terms: Vec<String>,
}

/// Applies Whisper-style English normalization exclusively for ASR-stage WER/CER scoring:
/// lowercasing, contraction expansion, punctuation removal, filler stripping, and
/// spoken English number-word conversion.
pub fn normalize_whisper_english(input: &str) -> String {
    let lowered = input
        .to_lowercase()
        .replace(['\u{2018}', '\u{2019}', '`'], "'")
        .replace(['\u{2013}', '\u{2014}', '-'], " ");

    let mut expanded_tokens = Vec::new();
    for raw_tok in lowered.split_whitespace() {
        let stripped = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
        if stripped.is_empty() {
            continue;
        }
        if let Some((_, replacement)) = CONTRACTIONS.iter().find(|(k, _)| *k == stripped) {
            for part in replacement.split_whitespace() {
                expanded_tokens.push(part.to_owned());
            }
            continue;
        }

        // Remove remaining punctuation while splitting internal separators cleanly.
        let mut current = String::new();
        for ch in stripped.chars() {
            if ch.is_alphanumeric() {
                current.push(ch);
            } else if ch != '\'' && !current.is_empty() {
                expanded_tokens.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            expanded_tokens.push(current);
        }
    }

    let without_fillers: Vec<String> = expanded_tokens
        .into_iter()
        .filter(|tok| !WHISPER_FILLERS.contains(&tok.as_str()))
        .collect();

    let normalized_numbers = normalize_number_words(&without_fillers);
    normalized_numbers.join(" ")
}

/// Computes normalized ASR-stage Word Error Rate and decomposed `(S, D, I)` counts.
pub fn compute_wer(reference: &str, hypothesis: &str) -> WerScore {
    let norm_ref = normalize_whisper_english(reference);
    let norm_hyp = normalize_whisper_english(hypothesis);
    let ref_words: Vec<&str> = norm_ref.split_whitespace().collect();
    let hyp_words: Vec<&str> = norm_hyp.split_whitespace().collect();

    let counts = align_counts(&ref_words, &hyp_words);
    WerScore {
        wer: counts.error_rate(),
        counts,
    }
}

/// Computes normalized ASR-stage Character Error Rate and decomposed `(S, D, I)` counts.
pub fn compute_cer(reference: &str, hypothesis: &str) -> CerScore {
    let norm_ref = normalize_whisper_english(reference);
    let norm_hyp = normalize_whisper_english(hypothesis);
    let ref_chars: Vec<char> = norm_ref.chars().collect();
    let hyp_chars: Vec<char> = norm_hyp.chars().collect();

    let counts = align_counts(&ref_chars, &hyp_chars);
    CerScore {
        cer: counts.error_rate(),
        counts,
    }
}

/// Computes strict unnormalized AMEND (`levenshtein_chars(candidate, gold) / max(gold_chars, 1)`),
/// preserving case, punctuation, digits, and whitespace.
pub fn compute_strict_amend(gold: &str, candidate: &str) -> f64 {
    if gold.is_empty() && candidate.is_empty() {
        return 0.0;
    }
    let gold_chars: Vec<char> = gold.chars().collect();
    let cand_chars: Vec<char> = candidate.chars().collect();
    let dist = levenshtein_distance(&gold_chars, &cand_chars);
    let denom = gold_chars.len().max(1);
    dist as f64 / denom as f64
}

/// Returns `true` if `candidate` matches `gold` with zero character edits (strict exact ZER).
pub fn is_exact_zero_edit(gold: &str, candidate: &str) -> bool {
    gold == candidate
}

/// Computes B-WER, U-WER, Hard-Term Entity Recall, and False-Slip Rate over `gold` vs `candidate`.
pub fn compute_biasing_metrics(
    gold: &str,
    candidate: &str,
    custom_dictionary: &[DictionaryEntry],
    negative_dictionary: &[String],
) -> BiasingMetrics {
    let gold_tokens = tokenize_preserving_code(gold);
    let cand_tokens = tokenize_preserving_code(candidate);
    let ops = align_ops(&gold_tokens, &cand_tokens);

    let mut bias_errors = 0_usize;
    let mut bias_ref_tokens = 0_usize;
    let mut unbiased_errors = 0_usize;
    let mut unbiased_ref_tokens = 0_usize;

    let mut gold_index_is_hit = vec![false; gold_tokens.len()];
    let mut gold_pos = 0_usize;

    for op in &ops {
        match op {
            AlignOp::Hit(ref_tok) => {
                if gold_pos < gold_index_is_hit.len() {
                    gold_index_is_hit[gold_pos] = true;
                }
                gold_pos += 1;
                if is_bias_token(ref_tok, custom_dictionary) {
                    bias_ref_tokens += 1;
                } else {
                    unbiased_ref_tokens += 1;
                }
            }
            AlignOp::Sub(ref_tok, hyp_tok) => {
                gold_pos += 1;
                if is_bias_token(ref_tok, custom_dictionary) {
                    bias_ref_tokens += 1;
                    bias_errors += 1;
                } else {
                    unbiased_ref_tokens += 1;
                    unbiased_errors += 1;
                    if is_bias_token(hyp_tok, custom_dictionary) {
                        bias_errors += 1;
                    }
                }
            }
            AlignOp::Del(ref_tok) => {
                gold_pos += 1;
                if is_bias_token(ref_tok, custom_dictionary) {
                    bias_ref_tokens += 1;
                    bias_errors += 1;
                } else {
                    unbiased_ref_tokens += 1;
                    unbiased_errors += 1;
                }
            }
            AlignOp::Ins(hyp_tok) => {
                if is_bias_token(hyp_tok, custom_dictionary) {
                    bias_errors += 1;
                } else {
                    unbiased_errors += 1;
                }
            }
        }
    }

    // Measure Hard-Term Entity Recall over aligned hits of each custom_dictionary entry.
    let mut expected_entities = 0_usize;
    let mut recovered_entities = 0_usize;
    for entry in custom_dictionary {
        let entry_tokens = tokenize_preserving_code(&entry.canonical);
        if entry_tokens.is_empty() || entry_tokens.len() > gold_tokens.len() {
            continue;
        }
        let mut idx = 0;
        while idx + entry_tokens.len() <= gold_tokens.len() {
            let matches_gold = entry_tokens
                .iter()
                .enumerate()
                .all(|(offset, expected_tok)| {
                    tokens_match(
                        &gold_tokens[idx + offset],
                        expected_tok,
                        entry.case_sensitive,
                    )
                });
            if matches_gold {
                expected_entities += 1;
                let all_hit = (0..entry_tokens.len()).all(|offset| gold_index_is_hit[idx + offset]);
                if all_hit {
                    recovered_entities += 1;
                }
                idx += entry_tokens.len();
            } else {
                idx += 1;
            }
        }
    }

    // Detect False-Slip terms: negative_dictionary entries absent from gold but present in candidate.
    let mut false_slip_terms = Vec::new();
    for neg_term in negative_dictionary {
        let neg_tokens = tokenize_preserving_code(neg_term);
        if neg_tokens.is_empty() {
            continue;
        }
        let in_gold_ci = contains_token_sequence(&gold_tokens, &neg_tokens, false);
        let in_gold_cs = contains_token_sequence(&gold_tokens, &neg_tokens, true);
        let case_sensitive = in_gold_ci && !in_gold_cs;
        let in_gold = if case_sensitive {
            in_gold_cs
        } else {
            in_gold_ci
        };
        let in_cand = contains_token_sequence(&cand_tokens, &neg_tokens, case_sensitive);
        if !in_gold && in_cand {
            false_slip_terms.push(neg_term.clone());
        }
    }

    let b_wer = if bias_ref_tokens == 0 && bias_errors == 0 {
        None
    } else if bias_ref_tokens == 0 {
        Some(bias_errors as f64)
    } else {
        Some(bias_errors as f64 / bias_ref_tokens as f64)
    };

    let u_wer = if unbiased_ref_tokens == 0 && unbiased_errors == 0 {
        None
    } else if unbiased_ref_tokens == 0 {
        Some(unbiased_errors as f64)
    } else {
        Some(unbiased_errors as f64 / unbiased_ref_tokens as f64)
    };

    let entity_recall = if expected_entities == 0 {
        None
    } else {
        Some(recovered_entities as f64 / expected_entities as f64)
    };

    BiasingMetrics {
        b_wer,
        u_wer,
        bias_errors,
        bias_ref_tokens,
        unbiased_errors,
        unbiased_ref_tokens,
        entity_recall,
        expected_entities,
        recovered_entities,
        false_slip: !false_slip_terms.is_empty(),
        false_slip_terms,
    }
}

/// Tokenizes text while preserving internal code punctuation (`::`, `_`, `-`, `.`, `/`, `@`, `$`, `<`, `>`).
pub(crate) fn tokenize_preserving_code(text: &str) -> Vec<String> {
    text.split_whitespace()
        .filter_map(|raw| {
            let trimmed = raw.trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')' | '[' | ']' | '`'
                )
            });
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        })
        .collect()
}

fn tokens_match(actual: &str, expected: &str, case_sensitive: bool) -> bool {
    if case_sensitive {
        actual == expected
    } else {
        actual.eq_ignore_ascii_case(expected)
    }
}

fn is_bias_token(token: &str, custom_dictionary: &[DictionaryEntry]) -> bool {
    custom_dictionary.iter().any(|entry| {
        let entry_tokens = tokenize_preserving_code(&entry.canonical);
        entry_tokens
            .iter()
            .any(|expected| tokens_match(token, expected, entry.case_sensitive))
    })
}

fn contains_token_sequence(haystack: &[String], needle: &[String], case_sensitive: bool) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|window| {
        window
            .iter()
            .zip(needle.iter())
            .all(|(h, n)| tokens_match(h, n, case_sensitive))
    })
}

/// Converts contiguous English number-word spans (e.g. `forty two`, `two hundred fifty`) into digits.
fn normalize_number_words(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut idx = 0;

    while idx < tokens.len() {
        if let Some((value, consumed)) = parse_number_span(&tokens[idx..]) {
            out.push(value.to_string());
            idx += consumed;
        } else {
            out.push(tokens[idx].clone());
            idx += 1;
        }
    }

    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberParseState {
    Start,
    AfterOnesOrTeens,
    AfterTens,
    AfterHundred,
}

fn parse_number_span(slice: &[String]) -> Option<(u64, usize)> {
    let mut total: u64 = 0;
    let mut current: u64 = 0;
    let mut consumed = 0_usize;
    let mut saw_number = false;
    let mut state = NumberParseState::Start;

    while consumed < slice.len() {
        let word = slice[consumed].as_str();
        if word == "and"
            && saw_number
            && matches!(
                state,
                NumberParseState::AfterHundred | NumberParseState::Start
            )
            && consumed + 1 < slice.len()
        {
            if is_number_word(slice[consumed + 1].as_str()) {
                consumed += 1;
                continue;
            }
            break;
        }

        if let Some(val) = ones_or_teens_word(word) {
            match state {
                NumberParseState::Start | NumberParseState::AfterHundred => {
                    current = current.checked_add(val)?;
                    state = NumberParseState::AfterOnesOrTeens;
                    saw_number = true;
                    consumed += 1;
                }
                NumberParseState::AfterTens if (1..=9).contains(&val) => {
                    current = current.checked_add(val)?;
                    state = NumberParseState::AfterOnesOrTeens;
                    saw_number = true;
                    consumed += 1;
                }
                _ => break,
            }
        } else if let Some(val) = tens_word(word) {
            match state {
                NumberParseState::Start | NumberParseState::AfterHundred => {
                    current = current.checked_add(val)?;
                    state = NumberParseState::AfterTens;
                    saw_number = true;
                    consumed += 1;
                }
                _ => break,
            }
        } else if word == "hundred"
            && saw_number
            && matches!(state, NumberParseState::AfterOnesOrTeens)
        {
            let base = if current == 0 { 1 } else { current };
            current = base.checked_mul(100)?;
            state = NumberParseState::AfterHundred;
            consumed += 1;
        } else if let Some(scale) = scale_number_word(word) {
            if !saw_number || current == 0 {
                break;
            }
            total = total.checked_add(current.checked_mul(scale)?)?;
            current = 0;
            state = NumberParseState::Start;
            consumed += 1;
        } else {
            break;
        }
    }

    if saw_number {
        Some((total.checked_add(current)?, consumed))
    } else {
        None
    }
}

fn is_number_word(word: &str) -> bool {
    ones_or_teens_word(word).is_some()
        || tens_word(word).is_some()
        || word == "hundred"
        || scale_number_word(word).is_some()
}

fn ones_or_teens_word(word: &str) -> Option<u64> {
    match word {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        _ => None,
    }
}

fn tens_word(word: &str) -> Option<u64> {
    match word {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

fn scale_number_word(word: &str) -> Option<u64> {
    match word {
        "thousand" => Some(1_000),
        "million" => Some(1_000_000),
        "billion" => Some(1_000_000_000),
        _ => None,
    }
}

/// Computes exact Levenshtein edit distance in `O(min(m, n))` memory.
pub(crate) fn levenshtein_distance<T: PartialEq>(reference: &[T], hypothesis: &[T]) -> usize {
    if reference.is_empty() {
        return hypothesis.len();
    }
    if hypothesis.is_empty() {
        return reference.len();
    }

    let (shorter, longer) = if reference.len() <= hypothesis.len() {
        (reference, hypothesis)
    } else {
        (hypothesis, reference)
    };

    let mut prev: Vec<usize> = (0..=shorter.len()).collect();
    let mut curr = vec![0_usize; shorter.len() + 1];

    for (i, long_item) in longer.iter().enumerate() {
        curr[0] = i + 1;
        for (j, short_item) in shorter.iter().enumerate() {
            let sub_cost = usize::from(long_item != short_item);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + sub_cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[shorter.len()]
}

#[derive(Clone, Copy, Default)]
struct AlignCell {
    cost: usize,
    hits: usize,
    subs: usize,
    dels: usize,
    ins: usize,
}

/// Computes exact minimal-cost `(hits, subs, dels, ins)` using two DP rows (`O(n)` memory).
fn align_counts<T: PartialEq>(reference: &[T], hypothesis: &[T]) -> EditCounts {
    let m = reference.len();
    let n = hypothesis.len();

    let mut prev: Vec<AlignCell> = (0..=n)
        .map(|j| AlignCell {
            cost: j,
            hits: 0,
            subs: 0,
            dels: 0,
            ins: j,
        })
        .collect();
    let mut curr = vec![AlignCell::default(); n + 1];

    for (i, ref_item) in reference.iter().enumerate() {
        curr[0] = AlignCell {
            cost: i + 1,
            hits: 0,
            subs: 0,
            dels: i + 1,
            ins: 0,
        };
        for (j, hyp_item) in hypothesis.iter().enumerate() {
            let diag = if ref_item == hyp_item {
                AlignCell {
                    cost: prev[j].cost,
                    hits: prev[j].hits + 1,
                    subs: prev[j].subs,
                    dels: prev[j].dels,
                    ins: prev[j].ins,
                }
            } else {
                AlignCell {
                    cost: prev[j].cost + 1,
                    hits: prev[j].hits,
                    subs: prev[j].subs + 1,
                    dels: prev[j].dels,
                    ins: prev[j].ins,
                }
            };
            let del = AlignCell {
                cost: prev[j + 1].cost + 1,
                hits: prev[j + 1].hits,
                subs: prev[j + 1].subs,
                dels: prev[j + 1].dels + 1,
                ins: prev[j + 1].ins,
            };
            let ins = AlignCell {
                cost: curr[j].cost + 1,
                hits: curr[j].hits,
                subs: curr[j].subs,
                dels: curr[j].dels,
                ins: curr[j].ins + 1,
            };

            let mut best = diag;
            if del.cost < best.cost {
                best = del;
            }
            if ins.cost < best.cost {
                best = ins;
            }
            curr[j + 1] = best;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let final_cell = prev[n];
    EditCounts {
        hits: final_cell.hits,
        substitutions: final_cell.subs,
        deletions: final_cell.dels,
        insertions: final_cell.ins,
        reference_len: m,
    }
}

#[derive(Debug, Clone)]
enum AlignOp<'a> {
    Hit(&'a str),
    Sub(&'a str, &'a str),
    Del(&'a str),
    Ins(&'a str),
}

/// Computes explicit token alignment operations for B-WER, U-WER, and aligned entity recall
/// using two DP cost rows plus a compact 1-byte-per-cell backtrace table.
fn align_ops<'a>(reference: &'a [String], hypothesis: &'a [String]) -> Vec<AlignOp<'a>> {
    let m = reference.len();
    let n = hypothesis.len();
    let cols = n + 1;
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0_usize; cols];
    // Op codes: 0 = hit, 1 = sub, 2 = del, 3 = ins.
    let mut back = vec![0_u8; (m + 1) * cols];

    for i in 1..=m {
        back[i * cols] = 2;
    }
    back[1..=n].fill(3);

    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let is_hit = reference[i - 1] == hypothesis[j - 1];
            let diag_cost = prev[j - 1] + usize::from(!is_hit);
            let del_cost = prev[j] + 1;
            let ins_cost = curr[j - 1] + 1;

            let (best_cost, op) = if diag_cost <= del_cost && diag_cost <= ins_cost {
                (diag_cost, u8::from(!is_hit))
            } else if del_cost <= ins_cost {
                (del_cost, 2)
            } else {
                (ins_cost, 3)
            };
            curr[j] = best_cost;
            back[i * cols + j] = op;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut ops = Vec::with_capacity(m.max(n));
    let mut i = m;
    let mut j = n;
    while i > 0 || j > 0 {
        match back[i * cols + j] {
            0 => {
                ops.push(AlignOp::Hit(&reference[i - 1]));
                i -= 1;
                j -= 1;
            }
            1 => {
                ops.push(AlignOp::Sub(&reference[i - 1], &hypothesis[j - 1]));
                i -= 1;
                j -= 1;
            }
            2 => {
                ops.push(AlignOp::Del(&reference[i - 1]));
                i -= 1;
            }
            _ => {
                ops.push(AlignOp::Ins(&hypothesis[j - 1]));
                j -= 1;
            }
        }
    }
    ops.reverse();
    ops
}
