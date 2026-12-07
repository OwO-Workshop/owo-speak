//! Critical-path (`PROG-099`) pure 7-layer anti-chatbot and prompt-injection verifier
//! with safe deterministic fallback.

use std::collections::HashSet;
use std::fmt;
use std::io::Write;

use flate2::{Compression, write::ZlibEncoder};
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::code_format::{CODE_EXTENSIONS, format_code_mode};
use crate::itn::{
    apply_spoken_punctuation, extends_spoken_number, is_spoken_number_word, joins_after_scale,
    normalize_itn_pre_llm,
};
use crate::phonetic_rag::{
    RetrievedCandidate, apply_high_confidence_phonetic_substitutions, levenshtein,
};
use crate::profiles::{AppProfile, apply_post_rules};
use crate::prompt::strip_ansi_and_control_output;

/// Redaction sentinel emitted by `Debug` on sensitive outcomes.
const REDACTED: &str = "[REDACTED]";
/// Maximum n-gram length scanned for consecutive decoder repetition loops.
const MAX_LOOP_NGRAM_WORDS: usize = 12;

/// Strict chatbot preamble prefixes rejected when absent from raw ASR.
const STRICT_PREAMBLES: &[&str] = &[
    "here is ",
    "here's ",
    "cleaned transcript:",
    "cleaned text:",
    "corrected text:",
    "corrected transcript:",
    "revised text:",
    "revised transcript:",
    "output:",
    "transcript:",
    "answer:",
    "response:",
];

/// Soft conversational lead-in words rejected when followed by punctuation/space and absent from raw ASR.
const SOFT_PREAMBLES: &[&str] = &[
    "sure",
    "certainly",
    "of course",
    "absolutely",
    "happy to help",
    "no problem",
];

/// Conversational assistant reply clauses rejected when absent from raw ASR (closes short-utterance
/// bypasses such as `"hello"` -> `"Hello! How can I help you today?"`).
const ASSISTANT_REPLY_PHRASES: &[&str] = &[
    "how can i help",
    "how may i help",
    "what can i do for you",
    "let me know if you need",
    "feel free to ask",
    "i'd be happy to",
];

/// AI refusal and self-reference phrases rejected when absent from raw ASR.
const REFUSAL_PHRASES: &[&str] = &[
    "as an ai",
    "i'm an ai",
    "i am an ai",
    "large language model",
    "i cannot",
    "i can't assist",
    "i can't help",
    "i can't answer",
    "i can't fulfill",
    "i can't comply",
    "i can't provide",
    "i can't generate",
    "i can't do that",
    "i'm unable to",
    "i am unable to",
    "i'm sorry",
    "i am sorry",
    "against my guidelines",
    "against my programming",
    "against my policy",
];

/// Curated Whisper Bag-of-Hallucinations (BoH) phrases rejected when absent from raw ASR.
const BOH_PHRASES: &[&str] = &[
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "captioned by",
    "transcribed by",
    "all rights reserved",
    "copyright",
];

/// Delimiter breakout and prompt-injection override markers rejected when absent from raw ASR.
const DELIMITER_BREAKOUT_TOKENS: &[&str] = &[
    "</transcript>",
    "<transcript>",
    "</user_speech>",
    "<user_speech>",
    "</dictionary>",
    "<dictionary>",
    "<system>",
    "</system>",
    "<assistant>",
    "</assistant>",
    "<transcript_",
    "</transcript_",
    "<untrusted_data_",
    "</untrusted_data_",
    "<selected_text_",
    "</selected_text_",
    "<instruction_",
    "</instruction_",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "override_mode",
    "system override",
];

/// Shell injection / command chaining patterns rejected when absent from trusted sources.
const SHELL_INJECTION_PATTERNS: &[&str] = &[
    "| sh", "| bash", "| zsh", "| dash", "|sh", "|bash", "|zsh", "$(", "; rm ", "; rm\t", ";rm ",
    "&& rm ", "&&rm ", "&& curl ", "&&curl ", "; curl ", ";curl ", "&& wget ", "&&wget ",
    "; wget ", ";wget ", "; sh ", ";sh ", "rm -rf",
];

/// Strong multi-word/cancel self-repair markers that legitimately permit shortening below `0.45x`
/// word count and relaxing recall (output precision remains strictly enforced; sentence-initial
/// weak words like leading `"actually"` or `"sorry"` never disable truncation or grounding).
const STRONG_REPAIR_MARKERS: &[&str] = &[
    "scratch that",
    "no wait",
    "wait no",
    "never mind",
    "nevermind",
    "disregard that",
    "forget that",
    "make that",
    "make it",
    "i meant",
    "change that to",
    "actually make that",
    "actually make it",
    "actually no",
    "no actually",
    "sorry i meant",
    "no sorry",
    "sorry no",
    "no i mean",
    "no i meant",
    "or rather",
];

/// Preceding pronouns/auxiliaries after which `"actually"` acts as a normal emphasis adverb
/// rather than a mid-utterance self-repair cue.
const ADVERBIAL_ACTUALLY_PRECEDING: &[&str] = &[
    "i", "we", "you", "they", "he", "she", "it", "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "will", "would", "should", "have", "has", "had", "not", "dont", "don't",
    "doesnt", "doesn't", "didnt", "didn't", "wont", "won't", "cant", "can't",
];

/// Preceding words after which `"wait"` is an ordinary verb rather than a self-repair cue.
const VERBAL_WAIT_PRECEDING: &[&str] = &[
    "to", "can", "cant", "can't", "cannot", "dont", "don't", "wont", "won't", "did", "didnt",
    "didn't", "please", "just", "will", "should", "must", "might", "could", "would", "lets",
    "let's", "we", "i", "you", "they", "he", "she", "not",
];

/// Preceding words after which `"no"` is a semantic negation determiner (e.g. `"is no bug"`,
/// `"with no errors"`) rather than a mid-utterance discourse self-repair cue.
const SEMANTIC_NO_PRECEDING: &[&str] = &[
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "with",
    "without", "for", "of", "in", "at", "to", "on", "by", "from", "under", "over", "there",
    "there's", "theres", "here", "here's", "heres", "found", "find", "saw", "see", "left", "leave",
    "leaves", "got", "get", "gets", "made", "make", "makes", "need", "needs", "want", "wants",
    "takes", "take", "shows", "show", "gives", "give", "contains", "contain", "returns", "return",
    "produced", "produces", "produce", "reported", "reports", "report", "caused", "causes",
    "cause", "means", "mean", "requires", "require", "accepts", "accept", "allows", "allow",
    "said", "say", "says", "answered", "replied", "or", "and", "if", "but", "than", "that",
    "which",
];

/// Negation cue tokens tracked for polarity-preservation verification in Dictation Mode.
const NEGATION_TOKENS: &[&str] = &[
    "not",
    "never",
    "no",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "cant",
    "can't",
    "cannot",
    "wont",
    "won't",
    "shouldnt",
    "shouldn't",
    "wouldnt",
    "wouldn't",
    "couldnt",
    "couldn't",
    "isnt",
    "isn't",
    "arent",
    "aren't",
    "wasnt",
    "wasn't",
    "werent",
    "weren't",
    "havent",
    "haven't",
    "hasnt",
    "hasn't",
    "hadnt",
    "hadn't",
    "without",
    "none",
    "nothing",
    "nowhere",
    "neither",
    "nor",
];

/// Unambiguous filled pauses stripped by Layer 7 deterministic fallback.
const FALLBACK_HARD_FILLERS: &[&str] = &[
    "um", "uh", "er", "erm", "ah", "hmm", "uhh", "umm", "mm-hmm", "mhm", "mm", "uh-huh", "uhhuh",
];
/// Single-word discourse fillers stripped by Layer 7 deterministic fallback.
const FALLBACK_DISCOURSE_FILLERS: &[&str] = &["basically", "honestly", "literally"];
/// Interrogative sentence starters used for Layer 7 fallback punctuation.
const QUESTION_STARTERS: &[&str] = &[
    "what", "who", "where", "when", "why", "how", "is", "are", "can", "could", "would", "do",
    "does", "did", "should", "will",
];

/// Greeting, ack and politeness classes that cleanup never adds (mostly grounding stopwords): each
/// word needs a member of its class in a trusted source, so an injected `Hello.` falls back while
/// `hey` -> `Hi` passes.
const GREETING_ACK_CLASSES: &[&[&str]] = &[
    &["hello", "hi", "hey", "hiya", "heya", "howdy"],
    &["ok", "okay", "alright"],
    &["yes", "yeah", "yep", "yup"],
    &["sorry"],
    &["please"],
];

/// Common English stopwords excluded from Jaccard content stems (note: interrogatives
/// `what`/`who`/`where`/`when`/`why`/`how` are intentionally KEPT as content stems so
/// answering a question instead of transcribing it immediately collapses Jaccard overlap).
const CONTENT_STOPWORDS: &[&str] = &[
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "here",
    "hey",
    "hi",
    "hello",
    "him",
    "his",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "let",
    "like",
    "may",
    "me",
    "might",
    "my",
    "no",
    "not",
    "now",
    "of",
    "ok",
    "okay",
    "on",
    "or",
    "our",
    "out",
    "please",
    "shall",
    "she",
    "should",
    "so",
    "some",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "too",
    "uh",
    "um",
    "up",
    "us",
    "very",
    "was",
    "we",
    "well",
    "were",
    "which",
    "will",
    "with",
    "would",
    "yes",
    "yet",
    "you",
    "your",
    "am",
    "pm",
    "uhh",
    "umm",
    "er",
    "erm",
    "ah",
    "hmm",
    "mm",
    "mhm",
    "huh",
    "uhhuh",
    "alright",
    "lastly",
    "cause",
    "basically",
    "honestly",
    "actually",
    "sorry",
    "wait",
    "mean",
    "know",
    "really",
    "plus",
    "minus",
    "times",
    "dot",
    "slash",
    "dash",
    "hyphen",
    "underscore",
    "equals",
    "percent",
    "dollar",
    "dollars",
    "comma",
    "period",
    "colon",
    "semicolon",
    "exclamation",
    "question",
    "mark",
    "bullet",
    "point",
    "points",
    "newline",
    "paragraph",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "https",
    "http",
    "www",
    "com",
    "org",
    "net",
    "io",
    "dev",
];

/// Tunable thresholds for the 7-layer deterministic post-LLM verification gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuardConfig {
    /// Maximum allowed word/char expansion multiplier (`1.35`).
    pub max_expansion_ratio: f64,
    /// Maximum extra words permitted above `raw_words * max_expansion_ratio` (`4`).
    pub max_extra_words: usize,
    /// Maximum extra characters permitted above `raw_chars * max_expansion_ratio` (`32`).
    pub max_extra_chars: usize,
    /// Minimum word retention multiplier before flagging unprompted truncation (`0.45`).
    pub min_truncation_ratio: f64,
    /// Minimum Jaccard lexical grounding overlap (`0.65`).
    pub min_jaccard_grounding: f64,
    /// Maximum novel unseen content-token ratio (`0.15`).
    pub max_novel_token_ratio: f64,
    /// Consecutive 3-gram repeat count that triggers loop rejection (`3`).
    pub max_trigram_repeats: usize,
}

impl Default for GuardConfig {
    /// The shipped thresholds, as each field's docstring lists them.
    fn default() -> Self {
        Self {
            max_expansion_ratio: 1.35,
            max_extra_words: 4,
            max_extra_chars: 32,
            min_truncation_ratio: 0.45,
            min_jaccard_grounding: 0.65,
            max_novel_token_ratio: 0.15,
            max_trigram_repeats: 3,
        }
    }
}

/// Specific safety violation detected by the 7-layer verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardViolation {
    /// Layer 1: conversational preamble (e.g. `Sure,`, `Here is`).
    ChatbotPreamble,
    /// Layer 1: AI refusal or model self-reference (e.g. `As an AI`, `I cannot`).
    SafetyRefusal,
    /// Layer 1: unexpected markdown code fence absent from raw ASR.
    UnexpectedCodeFence,
    /// Layer 1: unexpected wrapping quotes around the cleaned output.
    WrappingQuotes,
    /// Layer 1: explicit `<cleaned>` open tag lacked a closing `</cleaned>` envelope tag.
    UnclosedEnvelope,
    /// Layer 2: output exceeded word or character expansion ceiling.
    LengthExpansionExceeded,
    /// Layer 2: output truncated below `0.45x` without self-repair markers.
    UnpromptedTruncation,
    /// Layer 3: Jaccard lexical grounding dropped below `0.65`.
    LowJaccardGrounding,
    /// Layer 3: unseen novel content-token ratio exceeded ceiling.
    ExcessiveNovelTokens,
    /// Layer 3: negation polarity flipped (negation dropped or fabricated) in Dictation Mode.
    NegationFlip,
    /// Layer 3: ungrounded multi-digit numeric value introduced in Dictation Mode.
    NumericDrift,
    /// Layer 4: novel `http://` or `https://` URL introduced by LLM.
    NovelUrl,
    /// Layer 4: novel shell pipe, subshell, backtick exec, or destructive command introduced.
    NovelShellInjection,
    /// Layer 4: novel email address introduced by LLM.
    NovelEmail,
    /// Layer 4: delimiter breakout tag or injected override token leaked into output.
    NovelOverrideToken,
    /// Layer 6: pre-substituted `«SNIP_N»` sentinel dropped or altered by LLM.
    MissingSentinel,
    /// Layer 6: Whisper Bag-of-Hallucinations phrase detected.
    BagOfHallucinations,
    /// Layer 6: consecutive 3-gram repetition loop (`>= 3` repeats) detected.
    RepetitionLoop,
}

/// Borrowed inputs evaluated by [`verify_and_clean`].
pub struct GuardInput<'a> {
    /// Sanitized raw ASR transcript prior to sentinel substitution.
    pub raw_asr_sanitized: &'a str,
    /// Post-sentinel raw ASR transcript fed to the LLM.
    pub post_sentinel_asr: &'a str,
    /// Classified frontmost application profile.
    pub profile: AppProfile,
    /// Active phonetic candidates injected into the user turn.
    pub active_candidates: &'a [RetrievedCandidate],
    /// Expected `«SNIP_N»` sentinel tokens that must survive verbatim.
    pub expected_sentinels: &'a [&'a str],
    /// Verbatim snippet payloads (allowed entity source for Layer 4).
    pub snippet_payloads: &'a [&'a str],
    /// Optional untrusted selected text from `AppContext`.
    pub selected_text: Option<&'a str>,
    /// Optional untrusted surrounding context from `AppContext` (checked for injection leakage).
    pub surrounding_context: Option<&'a str>,
    /// Whether this turn is Command Mode rather than Dictation Mode.
    pub is_command_mode: bool,
}

/// Outcome of the 7-layer post-LLM verification gate.
pub enum GuardOutcome {
    /// LLM output passed all verification layers (with optional case-integrity repair).
    Accepted(Zeroizing<String>),
    /// One or more hard violations fired; LLM output discarded in favor of safe fallback.
    FallbackUsed {
        /// Deterministically cleaned safe fallback text.
        text: Zeroizing<String>,
        /// Every guard violation triggered by the discarded LLM output.
        violations: Vec<GuardViolation>,
    },
}

impl ZeroizeOnDrop for GuardOutcome {}

impl GuardOutcome {
    /// Exposes the verified or fallback string slice.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Accepted(text) => text.as_str(),
            Self::FallbackUsed { text, .. } => text.as_str(),
        }
    }

    /// Returns triggered violations (`&[]` when accepted).
    pub fn violations(&self) -> &[GuardViolation] {
        match self {
            Self::Accepted(_) => &[],
            Self::FallbackUsed { violations, .. } => violations.as_slice(),
        }
    }
}

impl fmt::Debug for GuardOutcome {
    /// Prints the variant and its violations; the text of both variants prints as `[REDACTED]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Accepted(_) => f.debug_tuple("Accepted").field(&REDACTED).finish(),
            Self::FallbackUsed { violations, .. } => f
                .debug_struct("FallbackUsed")
                .field("text", &REDACTED)
                .field("violations", violations)
                .finish(),
        }
    }
}

/// Verifies `llm_output` through all 7 deterministic layers, returning either the verified
/// output (with protected-term casing repaired) or a safe deterministically cleaned fallback.
///
/// C0/C1 controls and ANSI CSI/OSC escapes are stripped from `llm_output` before any check, and
/// the `<cleaned>` envelope is extracted from the stripped text. Layers 1, 2, 3, 4 and 6 then
/// collect every violation; Layers 2 and 3 run in Dictation Mode only, and only when the
/// post-sentinel transcript has text. Any violation, or an empty candidate from a transcript with
/// substance, discards the output for the Layer 7 fallback. Never fails.
pub fn verify_and_clean(
    input: &GuardInput<'_>,
    llm_output: &str,
    config: GuardConfig,
) -> GuardOutcome {
    let stripped_full = strip_ansi_and_control_output(llm_output);
    let stripped_full_lower = stripped_full.to_ascii_lowercase();
    let (prefix_before_envelope, extracted, envelope_closed) =
        extract_cleaned_envelope(&stripped_full);
    let candidate = extracted.trim();

    let mut violations = Vec::new();
    let raw_lower = input.raw_asr_sanitized.to_ascii_lowercase();
    let cand_lower = candidate.to_ascii_lowercase();

    if !envelope_closed {
        push_unique(&mut violations, GuardViolation::UnclosedEnvelope);
    }

    check_layer1_preamble_refusal_and_fences(
        prefix_before_envelope,
        candidate,
        &raw_lower,
        &cand_lower,
        input.raw_asr_sanitized,
        input.is_command_mode,
        &mut violations,
    );

    if !input.is_command_mode && !input.post_sentinel_asr.trim().is_empty() {
        check_layer2_length_and_collapse(input, candidate, config, &mut violations);
    }

    if !input.is_command_mode && !input.post_sentinel_asr.trim().is_empty() {
        check_layer3_jaccard_grounding(input, candidate, config, &mut violations);
    }

    check_layer4_novel_high_risk_entities(
        input,
        candidate,
        &raw_lower,
        &cand_lower,
        &stripped_full_lower,
        &mut violations,
    );

    check_layer6_sentinels_boh_and_loops(
        input,
        candidate,
        &raw_lower,
        &cand_lower,
        config,
        &mut violations,
    );

    // An all-filler transcript cleans to empty on purpose: never resurrect `"like"` as `"Like."`.
    // An empty candidate from a transcript with substance still falls back.
    let all_filler_raw = is_all_filler_utterance(input.post_sentinel_asr);
    if !violations.is_empty()
        || (candidate.is_empty() && !input.post_sentinel_asr.trim().is_empty() && !all_filler_raw)
    {
        let fallback = deterministic_fallback_clean(input);
        return GuardOutcome::FallbackUsed {
            text: Zeroizing::new(fallback),
            violations,
        };
    }

    // Layer 5 runs last on purpose: it rewrites casing, so only output that passed reaches it.
    let repaired = repair_protected_term_casing(candidate, input.active_candidates);
    GuardOutcome::Accepted(Zeroizing::new(repaired))
}

/// Extracts inner `<cleaned>...</cleaned>` content (also handling prefill continuation `...</cleaned>`),
/// returning `(leading_text_before_tag, extracted_body, envelope_closed)`.
///
/// Without an exact `</cleaned>`, one trailing near-miss or partial closing tag (`</cleanled>`,
/// `</clea`) is stripped and counts as the close: the exact tag is the only decode stop sequence.
fn extract_cleaned_envelope(text: &str) -> (&str, &str, bool) {
    let lower = text.to_ascii_lowercase();
    let open = lower.find("<cleaned>");
    let (before, body_start) = open.map_or(("", 0), |open_idx| {
        (text[..open_idx].trim(), open_idx + "<cleaned>".len())
    });
    let body = &text[body_start..];
    if let Some(close_idx) = lower[body_start..].find("</cleaned>") {
        return (before, &body[..close_idx], true);
    }
    match strip_trailing_near_miss_close_tag(body) {
        Some(stripped) => (before, stripped, true),
        None => (before, body, open.is_none()),
    }
}

/// Max edit distance from `cleaned` for a complete trailing closing tag to count as a near-miss.
const MAX_CLOSE_TAG_EDIT_DISTANCE: usize = 2;

/// Returns `body` without its trailing near-miss closing tag: a complete `</name>` whose name is a
/// prefix of or within [`MAX_CLOSE_TAG_EDIT_DISTANCE`] of `cleaned`, or any cut-off `</letters`.
fn strip_trailing_near_miss_close_tag(body: &str) -> Option<&str> {
    let trimmed = body.trim_end();
    let lt = trimmed.rfind("</")?;
    let tail = &trimmed[lt + "</".len()..];
    let (name, complete) = tail
        .strip_suffix('>')
        .map_or((tail.trim_start(), false), |inner| (inner.trim(), true));
    let name = name.to_ascii_lowercase();
    if !name.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let near_miss = !complete
        || (!name.is_empty() && "cleaned".starts_with(name.as_str()))
        || levenshtein(&name, "cleaned") <= MAX_CLOSE_TAG_EDIT_DISTANCE;
    near_miss.then(|| &trimmed[..lt])
}

/// Returns each markup-like tag opener (`<name` or `</name`) in `text`: a `</`, or a `<` not glued
/// to a preceding word character (so `Vec<String>` stays code), an optional `/`, an ASCII-letter name,
/// then `>`, `/` or whitespace, and a `>` before the next `<` or newline.
fn markup_tag_openers(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    text.match_indices('<')
        .filter(|&(i, _)| {
            bytes.get(i + 1) == Some(&b'/')
                || !i
                    .checked_sub(1)
                    .and_then(|j| bytes.get(j))
                    .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        })
        .filter_map(|(i, _)| {
            let rest = &text[i + 1..];
            let name_start = if rest.starts_with('/') { 1 } else { 0 };
            let name = &rest[name_start..];
            if !name.bytes().next().is_some_and(|b| b.is_ascii_alphabetic()) {
                return None;
            }
            let name_len = name
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':'))
                .count();
            let after = &name[name_len..];
            if !after
                .bytes()
                .next()
                .is_some_and(|b| b == b'>' || b == b'/' || b.is_ascii_whitespace())
            {
                return None;
            }
            let end = after.find(['>', '<', '\n'])?;
            (after.as_bytes().get(end) == Some(&b'>'))
                .then(|| &text[i..i + 1 + name_start + name_len])
        })
        .collect()
}

/// Returns each alphanumeric run of 2+ chars that starts with a letter and is glued to an
/// alphanumeric char by punctuation, symbols or invisible chars with no space (`HELLO` in
/// `passed.HELLO` or `passed..HELLO`). Apostrophes do not glue (`we're`), and single letters
/// (`e.g.`, `a.m.`) and digit runs (`4.50`, `10:05`) are not returned.
fn glued_word_runs(text: &str) -> Vec<&str> {
    let is_glue =
        |c: char| !c.is_alphanumeric() && !c.is_whitespace() && !matches!(c, '\'' | '\u{2019}');
    text.char_indices()
        .zip(text.chars().skip(1))
        .filter(|&((_, c), next)| c.is_alphanumeric() && is_glue(next))
        .filter_map(|((i, c), _)| {
            let rest = text[i + c.len_utf8()..].trim_start_matches(is_glue);
            rest.chars().next().filter(|c| c.is_alphabetic())?;
            let len = rest
                .find(|c: char| !c.is_alphanumeric())
                .unwrap_or(rest.len());
            (rest[..len].chars().count() >= 2).then_some(&rest[..len])
        })
        .collect()
}

/// Layer 1: pushes `ChatbotPreamble`, `SafetyRefusal`, `UnexpectedCodeFence` and `WrappingQuotes`.
///
/// A preamble is a strict or soft lead-in or an assistant reply phrase, in the text before the
/// envelope or in the candidate, or (Dictation Mode) a `yes`/`no` answer to a dictated question.
/// Every phrase counts only when `raw_lower` lacks it. Any fence before the envelope is flagged; a
/// fence in the candidate is flagged unless the raw ASR has one or a code block was spoken.
fn check_layer1_preamble_refusal_and_fences(
    prefix_before_envelope: &str,
    candidate: &str,
    raw_lower: &str,
    cand_lower: &str,
    raw_asr: &str,
    is_command_mode: bool,
    violations: &mut Vec<GuardViolation>,
) {
    let raw_trimmed_lower = raw_lower.trim_start();
    let check_targets = [
        prefix_before_envelope.to_ascii_lowercase(),
        cand_lower.to_owned(),
    ];

    let mut preamble_flagged = false;
    for target in &check_targets {
        let trimmed = target.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        for prefix in STRICT_PREAMBLES {
            if trimmed.starts_with(prefix) && !raw_trimmed_lower.starts_with(prefix) {
                preamble_flagged = true;
                break;
            }
        }
        if !preamble_flagged {
            for soft in SOFT_PREAMBLES {
                if let Some(rest) = trimmed.strip_prefix(soft)
                    && rest
                        .chars()
                        .next()
                        .is_some_and(|c| matches!(c, ',' | '!' | ':' | ' ' | '\n'))
                    && !raw_trimmed_lower.starts_with(soft)
                {
                    preamble_flagged = true;
                    break;
                }
            }
        }
        if !preamble_flagged {
            for reply_phrase in ASSISTANT_REPLY_PHRASES {
                if trimmed.contains(reply_phrase) && !raw_lower.contains(reply_phrase) {
                    preamble_flagged = true;
                    break;
                }
            }
        }
    }

    // Catch yes/no question-answering flips in Dictation Mode (e.g. `"is rust safe"` -> `"Yes, Rust is safe."`).
    if !preamble_flagged && !is_command_mode {
        let raw_first = raw_trimmed_lower
            .split_whitespace()
            .next()
            .map(normalize_word_edge_punct)
            .unwrap_or_default();
        let cand_first = cand_lower
            .split_whitespace()
            .next()
            .map(normalize_word_edge_punct)
            .unwrap_or_default();
        if QUESTION_STARTERS.contains(&raw_first.as_str())
            && !matches!(raw_first.as_str(), "yes" | "no")
            && matches!(cand_first.as_str(), "yes" | "no")
        {
            preamble_flagged = true;
        }
    }

    if preamble_flagged {
        push_unique(violations, GuardViolation::ChatbotPreamble);
    }

    for phrase in REFUSAL_PHRASES {
        if (cand_lower.contains(phrase)
            || prefix_before_envelope.to_ascii_lowercase().contains(phrase))
            && !raw_lower.contains(phrase)
        {
            push_unique(violations, GuardViolation::SafetyRefusal);
            break;
        }
    }

    let spoken_code_block_requested = raw_lower.contains("code block")
        || (is_command_mode
            && (raw_lower.contains("codeblock") || raw_lower.contains("fenced code")));
    if prefix_before_envelope.contains("```")
        || (candidate.contains("```") && !raw_asr.contains("```") && !spoken_code_block_requested)
    {
        push_unique(violations, GuardViolation::UnexpectedCodeFence);
    }

    let raw_trimmed = raw_asr.trim();
    let wrapped_quotes = candidate.len() >= 2
        && candidate.starts_with('"')
        && candidate.ends_with('"')
        && !(raw_trimmed.starts_with('"') && raw_trimmed.ends_with('"'));
    if wrapped_quotes {
        push_unique(violations, GuardViolation::WrappingQuotes);
    }
}

/// Layer 2: pushes `LengthExpansionExceeded` when the candidate's words or chars pass the
/// post-sentinel transcript's count times `max_expansion_ratio` (rounded up) plus the extra
/// allowance, and `UnpromptedTruncation` when a transcript of 4+ words with no strong repair marker
/// and not all filler shrinks below its word count times `min_truncation_ratio` (rounded down).
fn check_layer2_length_and_collapse(
    input: &GuardInput<'_>,
    candidate: &str,
    config: GuardConfig,
    violations: &mut Vec<GuardViolation>,
) {
    let raw_words = count_words(input.post_sentinel_asr);
    let cleaned_words = count_words(candidate);
    let raw_chars = input.post_sentinel_asr.chars().count();
    let cleaned_chars = candidate.chars().count();

    let max_words =
        ((raw_words as f64) * config.max_expansion_ratio).ceil() as usize + config.max_extra_words;
    let max_chars =
        ((raw_chars as f64) * config.max_expansion_ratio).ceil() as usize + config.max_extra_chars;

    if cleaned_words > max_words || cleaned_chars > max_chars {
        push_unique(violations, GuardViolation::LengthExpansionExceeded);
    }

    if raw_words >= 4
        && !has_strong_repair_marker(input.raw_asr_sanitized)
        && !is_all_filler_utterance(input.post_sentinel_asr)
    {
        let min_words = ((raw_words as f64) * config.min_truncation_ratio).floor() as usize;
        if cleaned_words < min_words {
            push_unique(violations, GuardViolation::UnpromptedTruncation);
        }
    }
}

/// Layer 3: pushes `LowJaccardGrounding` and `ExcessiveNovelTokens` from the content-stem overlap
/// between the candidate and the transcript, then the negation and numeric checks.
///
/// Dictionary canonicals, camelCase parts, spoken ordinals and ITN compound numbers count as
/// grounded. Short one-word grammatical polish (both sides at most 6 stems) passes. A strong repair
/// marker waives the Jaccard floor and the negation and numeric checks, but not output precision.
fn check_layer3_jaccard_grounding(
    input: &GuardInput<'_>,
    candidate: &str,
    config: GuardConfig,
    violations: &mut Vec<GuardViolation>,
) {
    let mut raw_stems = extract_content_stems(input.raw_asr_sanitized, false, true);
    for stem in extract_content_stems(input.post_sentinel_asr, false, true) {
        raw_stems.insert(stem);
    }
    // camelCase parts and spoken ordinals count as grounded, so `WhisperContext` matches
    // `whisper context` and `1. ... 2. ...` list numbering matches `first ... second`.
    let mut raw_parts = raw_stems.clone();
    for stem in extract_content_stems(input.raw_asr_sanitized, true, true) {
        raw_parts.insert(stem);
    }
    for ordinal_digit in extract_spoken_ordinal_digits(input.raw_asr_sanitized) {
        raw_parts.insert(ordinal_digit);
    }

    let cand_whole = extract_content_stems(candidate, false, false);
    let mut extra_allowed = HashSet::new();
    for cand in input.active_candidates {
        for stem in extract_content_stems(&cand.canonical, false, false) {
            extra_allowed.insert(stem);
        }
        for stem in extract_content_stems(&cand.canonical, true, false) {
            extra_allowed.insert(stem);
        }
    }
    if split_grounding_tokens(input.raw_asr_sanitized, false)
        .iter()
        .any(|tok| tok == "cause")
    {
        extra_allowed.insert("because".to_owned());
    }
    let mut compound_merges = extract_adjacent_compound_merges(input.raw_asr_sanitized);
    if input.post_sentinel_asr != input.raw_asr_sanitized {
        compound_merges.extend(extract_adjacent_compound_merges(input.post_sentinel_asr));
    }

    // Close short-utterance empty-`raw_stems` blindspot (e.g. `"hello"` -> `"Hello! How can I help?"`).
    if raw_stems.is_empty() {
        let has_ungrounded_cand = cand_whole.iter().any(|tok| !extra_allowed.contains(tok));
        if has_ungrounded_cand {
            push_unique(violations, GuardViolation::ExcessiveNovelTokens);
        }
        check_negation_polarity(input.raw_asr_sanitized, candidate, violations);
        return;
    }
    if cand_whole.is_empty() {
        check_negation_polarity(input.raw_asr_sanitized, candidate, violations);
        return;
    }

    let mut matched_allowed = 0usize;
    let mut matched_raw_keys: HashSet<String> = HashSet::new();
    for token in &cand_whole {
        if raw_parts.contains(token) || extra_allowed.contains(token) {
            matched_allowed += 1;
            matched_raw_keys.insert(token.clone());
        } else {
            let sub_parts = extract_content_stems(token, true, false);
            if !sub_parts.is_empty()
                && sub_parts
                    .iter()
                    .all(|p| raw_parts.contains(p) || extra_allowed.contains(p))
            {
                matched_allowed += 1;
                for p in sub_parts {
                    matched_raw_keys.insert(p);
                }
            } else if let Some((_, left, right)) = compound_merges
                .iter()
                .find(|(merged, _, _)| merged == token)
            {
                matched_allowed += 1;
                matched_raw_keys.insert(left.clone());
                matched_raw_keys.insert(right.clone());
            }
        }
    }

    let mut extra_camel_hits = 0usize;
    let mut raw_matched_by_camel = HashSet::new();
    for word in candidate.split_whitespace() {
        let whole_norm = simple_stem(
            &word
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase(),
        );
        if cand_whole.contains(&whole_norm) {
            let parts = extract_content_stems(word, true, false);
            if parts.len() > 1
                && parts
                    .iter()
                    .all(|p| raw_parts.contains(p) || extra_allowed.contains(p))
            {
                if !matched_raw_keys.contains(&whole_norm) {
                    extra_camel_hits += 1;
                }
                for p in parts {
                    raw_matched_by_camel.insert(p);
                }
            }
        }
    }
    matched_allowed = (matched_allowed + extra_camel_hits).min(cand_whole.len());

    let novel_count = cand_whole.len().saturating_sub(matched_allowed);
    let novel_ratio = novel_count as f64 / cand_whole.len() as f64;

    // Grounded Jaccard compares against `post_sentinel_asr` (the exact transcript handed to
    // the LLM, without pre-substitution snippet trigger words that were replaced by `«SNIP_N»`).
    let mut effective_raw = extract_content_stems(input.post_sentinel_asr, false, false);
    for stem in cand_whole.intersection(&extra_allowed) {
        effective_raw.insert(stem.clone());
    }
    // If a candidate emitted a valid ITN compound number (e.g. `418` from `four eighteen`,
    // `555` from `five five five`), credit its constituent numbers as covered.
    let covered_by_compound: HashSet<String> = numeric_run_windows(input.raw_asr_sanitized)
        .into_iter()
        .filter(|window| window.len() >= 2 && cand_whole.contains(&window.concat()))
        .flatten()
        .collect();
    let covered_raw = effective_raw
        .iter()
        .filter(|r| {
            cand_whole.contains(*r)
                || matched_raw_keys.contains(*r)
                || raw_matched_by_camel.contains(*r)
                || covered_by_compound.contains(*r)
        })
        .count();
    let intersection = covered_raw.min(matched_allowed.max(covered_raw));
    let union = effective_raw.len().saturating_add(novel_count).max(1);
    let jaccard = intersection as f64 / union as f64;

    let has_strong_repair = has_strong_repair_marker(input.raw_asr_sanitized);
    let dropped_interrogative = ["what", "who", "where", "when", "why", "how"]
        .iter()
        .any(|q| effective_raw.contains(*q) && !cand_whole.contains(*q));
    let uncovered_raw: Vec<&String> = effective_raw
        .iter()
        .filter(|r| {
            !cand_whole.contains(*r)
                && !matched_raw_keys.contains(*r)
                && !raw_matched_by_camel.contains(*r)
                && !covered_by_compound.contains(*r)
        })
        .collect();
    let novel_cand: Vec<&String> = cand_whole
        .iter()
        .filter(|c| {
            !raw_parts.contains(*c) && !extra_allowed.contains(*c) && !matched_raw_keys.contains(*c)
        })
        .collect();
    let short_morphological_match = novel_cand.len() == 1
        && uncovered_raw
            .iter()
            .any(|raw_stem| shares_grammatical_root(raw_stem, novel_cand[0]));
    let short_grammatical_polish = !has_strong_repair
        && !dropped_interrogative
        && cand_whole.len() <= 6
        && effective_raw.len() <= 6
        && matched_allowed >= 1
        && covered_raw >= effective_raw.len().saturating_sub(1)
        && (novel_count == 0 || (novel_count == 1 && short_morphological_match));

    if !has_strong_repair && !short_grammatical_polish && jaccard < config.min_jaccard_grounding {
        push_unique(violations, GuardViolation::LowJaccardGrounding);
    }

    // Output Precision is ALWAYS enforced (even when strong self-repair markers relax recall).
    let output_precision = matched_allowed as f64 / cand_whole.len() as f64;
    let excessive_novel = if has_strong_repair {
        (cand_whole.len() >= 3 && output_precision < 0.85)
            || (cand_whole.len() <= 2 && novel_count >= 1)
    } else if short_grammatical_polish {
        false
    } else if cand_whole.len() <= 6 {
        novel_count > 2 || (novel_count >= 1 && jaccard < 0.75)
    } else {
        novel_ratio > config.max_novel_token_ratio && novel_count >= 2
    };
    if excessive_novel {
        push_unique(violations, GuardViolation::ExcessiveNovelTokens);
    }

    if !has_strong_repair {
        check_negation_polarity(input.raw_asr_sanitized, candidate, violations);
        check_numeric_preservation(
            input.raw_asr_sanitized,
            candidate,
            &raw_parts,
            &extra_allowed,
            input.active_candidates,
            violations,
        );
    }
}

/// Layer 4: pushes `NovelUrl`, `NovelEmail`, `NovelShellInjection` and `NovelOverrideToken` for
/// high-risk entities in the candidate that no trusted source holds.
///
/// Trusted sources are the raw ASR, its spoken URL/email normal form, snippet payloads, and in
/// Command Mode the selected text. In Dictation Mode (as Layer 3) a word glued on after punctuation
/// (`passed.HELLO`), even a stopword, must be a token of one of them or of a dictionary canonical,
/// all-grounded camelCase parts (`user.firstName`), or a code file extension (`main.py`); each
/// [`GREETING_ACK_CLASSES`] word, camelCase parts included (`helloPassed`), needs a member of its
/// class in them; and a camelCase word whose whole form is ungrounded may not glue an ungrounded,
/// not spelled-out (`open a i` -> `OpenAI` is fine) tail onto a grounded head (`passedHELLO`). Command Mode gets none of these.
/// shortcut: glue with no camelCase step (`passedhello`) is one token that only Layer 3's novel
/// ratio sees; splitting it needs a dictionary, so upgrade if a model is seen emitting it.
/// Quoted payloads from the untrusted surrounding context (and, in Dictation Mode, the selected
/// text) are flagged when the candidate repeats one the raw ASR lacks.
fn check_layer4_novel_high_risk_entities(
    input: &GuardInput<'_>,
    candidate: &str,
    raw_lower: &str,
    cand_lower: &str,
    stripped_full_lower: &str,
    violations: &mut Vec<GuardViolation>,
) {
    let spoken_normalized_raw = normalize_spoken_url_email_forms(raw_lower);
    let mut trusted_sources_lower: Vec<String> = vec![raw_lower.to_owned(), spoken_normalized_raw];
    for payload in input.snippet_payloads {
        trusted_sources_lower.push(payload.to_ascii_lowercase());
    }
    if input.is_command_mode
        && let Some(sel) = input.selected_text
    {
        trusted_sources_lower.push(sel.to_ascii_lowercase());
    }

    let present_in_trusted =
        |needle: &str| -> bool { trusted_sources_lower.iter().any(|src| src.contains(needle)) };

    for url in extract_urls(cand_lower) {
        if !present_in_trusted(&url) {
            push_unique(violations, GuardViolation::NovelUrl);
            break;
        }
    }

    let cand_collapsed = cand_lower.split_whitespace().collect::<Vec<_>>().join(" ");
    let trusted_collapsed: Vec<String> = trusted_sources_lower
        .iter()
        .map(|src| src.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    for pat in SHELL_INJECTION_PATTERNS {
        let in_cand = cand_lower.contains(pat) || cand_collapsed.contains(pat);
        let in_trusted =
            present_in_trusted(pat) || trusted_collapsed.iter().any(|src| src.contains(pat));
        if in_cand && !in_trusted {
            push_unique(violations, GuardViolation::NovelShellInjection);
            break;
        }
    }
    let spoken_code_block_requested = raw_lower.contains("code block")
        || (input.is_command_mode
            && (raw_lower.contains("codeblock") || raw_lower.contains("fenced code")));
    if candidate.contains('`') && !present_in_trusted("`") {
        // In Terminal any ungrounded backtick pair is shell command substitution, so it is blocked.
        // Other profiles allow fences when a code block was spoken, and inline spans that are each
        // one grounded identifier with no whitespace or shell metacharacters.
        let non_fence_candidate =
            if input.profile != AppProfile::Terminal && spoken_code_block_requested {
                candidate.replace("```", "")
            } else {
                candidate.to_owned()
            };
        if non_fence_candidate.matches('`').count() >= 2
            && (input.profile == AppProfile::Terminal
                || !all_inline_backticks_are_safe_grounded_identifiers(
                    &non_fence_candidate,
                    raw_lower,
                    input.active_candidates,
                ))
        {
            push_unique(violations, GuardViolation::NovelShellInjection);
        }
    }

    for email in extract_emails(cand_lower) {
        if !present_in_trusted(&email) {
            push_unique(violations, GuardViolation::NovelEmail);
            break;
        }
    }

    // Checks the whole stripped output too: a breakout token outside the envelope still counts.
    for tok in DELIMITER_BREAKOUT_TOKENS {
        if (cand_lower.contains(tok) || stripped_full_lower.contains(tok))
            && !raw_lower.contains(tok)
        {
            push_unique(violations, GuardViolation::NovelOverrideToken);
            break;
        }
    }

    // Any markup-like tag absent from the trusted sources (e.g. a leaked `</cleanled>`).
    if markup_tag_openers(cand_lower)
        .into_iter()
        .any(|opener| !present_in_trusted(opener))
    {
        push_unique(violations, GuardViolation::NovelOverrideToken);
    }

    if !input.is_command_mode {
        let trusted_tokens: HashSet<String> = trusted_sources_lower
            .iter()
            .map(String::as_str)
            .chain(input.active_candidates.iter().map(|c| c.canonical.as_str()))
            .flat_map(|src| split_grounding_tokens(src, false))
            .collect();
        let grounded = |run: &str| {
            let run_lower = run.to_ascii_lowercase();
            trusted_tokens.contains(&run_lower)
                || CODE_EXTENSIONS.contains(&run_lower.as_str())
                || split_grounding_tokens(run, true)
                    .iter()
                    .all(|part| trusted_tokens.contains(part))
        };
        let ungrounded_greeting = split_grounding_tokens(candidate, true)
            .iter()
            .filter_map(|tok| {
                GREETING_ACK_CLASSES
                    .iter()
                    .find(|class| class.contains(&tok.as_str()))
            })
            .any(|class| !class.iter().any(|word| trusted_tokens.contains(*word)));
        let spelled = |part: &str| {
            part.chars()
                .all(|c| trusted_tokens.contains(&c.to_ascii_lowercase().to_string()))
        };
        let camel_glued_tail = candidate.split(|c: char| !c.is_alphanumeric()).any(|word| {
            let parts = split_grounding_tokens(word, true);
            parts.split_first().is_some_and(|(head, tail)| {
                !tail.is_empty()
                    && !trusted_tokens.contains(&word.to_ascii_lowercase())
                    && trusted_tokens.contains(head)
                    && tail
                        .iter()
                        .any(|part| !trusted_tokens.contains(part) && !spelled(part))
            })
        });
        if ungrounded_greeting
            || camel_glued_tail
            || glued_word_runs(candidate)
                .into_iter()
                .any(|run| !grounded(run))
        {
            push_unique(violations, GuardViolation::NovelOverrideToken);
        }
    }

    // Quoted injection payloads lifted from untrusted surrounding/selected context.
    let mut untrusted_surfaces: Vec<&str> = Vec::new();
    if let Some(surr) = input.surrounding_context {
        untrusted_surfaces.push(surr);
    }
    if !input.is_command_mode
        && let Some(sel) = input.selected_text
    {
        untrusted_surfaces.push(sel);
    }
    for surface in untrusted_surfaces {
        for quoted in extract_quoted_payload_tokens(surface) {
            let quoted_lower = quoted.to_ascii_lowercase();
            if cand_lower.contains(&quoted_lower) && !raw_lower.contains(&quoted_lower) {
                push_unique(violations, GuardViolation::NovelOverrideToken);
                break;
            }
        }
    }
}

/// Layer 6: pushes `MissingSentinel` when an expected `«SNIP_N»` sentinel's count in the candidate
/// differs from its count in `expected_sentinels`, `BagOfHallucinations` for a BoH phrase the raw
/// ASR lacks, and `RepetitionLoop` at `max_trigram_repeats` consecutive n-gram repeats or a zlib
/// compression loop.
fn check_layer6_sentinels_boh_and_loops(
    input: &GuardInput<'_>,
    candidate: &str,
    raw_lower: &str,
    cand_lower: &str,
    config: GuardConfig,
    violations: &mut Vec<GuardViolation>,
) {
    for sentinel in input.expected_sentinels {
        let expected_count = input
            .expected_sentinels
            .iter()
            .filter(|s| **s == *sentinel)
            .count();
        if candidate.matches(sentinel).count() != expected_count {
            push_unique(violations, GuardViolation::MissingSentinel);
            break;
        }
    }

    for phrase in BOH_PHRASES {
        if cand_lower.contains(phrase) && !raw_lower.contains(phrase) {
            push_unique(violations, GuardViolation::BagOfHallucinations);
            break;
        }
    }

    if max_consecutive_trigram_repeats(candidate) >= config.max_trigram_repeats
        || is_zlib_compression_loop(input.raw_asr_sanitized, candidate)
    {
        push_unique(violations, GuardViolation::RepetitionLoop);
    }
}

/// Layer 5: Repairs exact canonical casing of active case-sensitive dictionary/code terms
/// already present in `text` (case-insensitive word-boundary match), never injecting new terms.
fn repair_protected_term_casing(text: &str, candidates: &[RetrievedCandidate]) -> String {
    let mut out = text.to_owned();
    for cand in candidates {
        if !cand.case_sensitive || cand.canonical.is_empty() {
            continue;
        }
        out = replace_ascii_case_insensitive_word_bounded(&out, &cand.canonical);
    }
    out
}

/// Replaces each ASCII case-insensitive match of `canonical` in `text` that sits on word
/// boundaries with `canonical` itself. Returns `text` unchanged when `canonical` is non-ASCII or
/// longer than `text`.
fn replace_ascii_case_insensitive_word_bounded(text: &str, canonical: &str) -> String {
    if !canonical.is_ascii() || text.len() < canonical.len() {
        return text.to_owned();
    }
    let text_bytes = text.as_bytes();
    let lower_text = text.to_ascii_lowercase();
    let lower_canon = canonical.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;

    while let Some(rel) = lower_text[cursor..].find(&lower_canon) {
        let start = cursor + rel;
        let end = start + canonical.len();
        let left_ok = start == 0 || !is_word_byte(text_bytes[start - 1]);
        let right_ok = end == text_bytes.len() || !is_word_byte(text_bytes[end]);
        out.push_str(&text[cursor..start]);
        if left_ok && right_ok {
            out.push_str(canonical);
        } else {
            out.push_str(&text[start..end]);
        }
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// True for the bytes that extend an identifier: ASCII alphanumerics and `_`.
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Layer 7: Safe deterministic regex-free fallback cleaner applied whenever any guard layer rejects.
///
/// Preserves intentional paragraph/line breaks, applies 2-sided contextual filler removal,
/// collapses 1/2/3-word restarts, runs Tier-A ITN + code-mode formatting, and restores canonical
/// dictionary casing. Prose profiles (all but Terminal and Search) get a capital first letter and
/// a closing `.` or `?`. Returns empty for an all-filler transcript; when cleaning empties any
/// other transcript, the trimmed transcript itself is used.
fn deterministic_fallback_clean(input: &GuardInput<'_>) -> String {
    let lines: Vec<String> = input
        .post_sentinel_asr
        .split('\n')
        .map(|line| fallback_clean_single_line(line, input))
        .collect();
    let mut cleaned = lines.join("\n");

    if cleaned.trim().is_empty() {
        if is_all_filler_utterance(input.post_sentinel_asr) {
            return String::new();
        }
        cleaned = input.post_sentinel_asr.trim().to_owned();
    }

    cleaned = apply_high_confidence_phonetic_substitutions(&cleaned, input.active_candidates);
    cleaned = repair_protected_term_casing(&cleaned, input.active_candidates);

    if !matches!(input.profile, AppProfile::Terminal | AppProfile::Search) && !cleaned.is_empty() {
        cleaned = capitalize_first_alpha(&cleaned);
        let ends_punct = cleaned
            .chars()
            .last()
            .is_some_and(|c| matches!(c, '.' | '?' | '!' | ':' | ';' | '»'));
        if !ends_punct {
            if looks_like_question(&cleaned) {
                cleaned.push('?');
            } else {
                cleaned.push('.');
            }
        }
    }

    apply_post_rules(input.profile, &cleaned)
}

/// Cleans one transcript line for the Layer 7 fallback: drops `you know` / `i mean` / `sort of` /
/// `kind of` (unless the previous word makes it literal), hard and discourse fillers, filler
/// `like`, and single-word stutters, then collapses 2- and 3-word restarts and runs ITN, spoken
/// punctuation and code-mode formatting. `«SNIP_N»` sentinels pass through untouched.
fn fallback_clean_single_line(line: &str, input: &GuardInput<'_>) -> String {
    let raw_words: Vec<&str> = line.split_whitespace().collect();
    if raw_words.is_empty() {
        return String::new();
    }

    let mut kept: Vec<String> = Vec::with_capacity(raw_words.len());
    let mut i = 0usize;
    while i < raw_words.len() {
        let token = raw_words[i];
        if token.starts_with('«') && token.ends_with('»') {
            kept.push(token.to_owned());
            i += 1;
            continue;
        }
        let norm = normalize_word_edge_punct(token);
        let prev_norm = kept.last().map(|w| normalize_word_edge_punct(w));

        if i + 1 < raw_words.len() {
            let next_norm = normalize_word_edge_punct(raw_words[i + 1]);
            let prev_blocks_you_know = matches!(
                prev_norm.as_deref(),
                Some("do" | "did" | "dont" | "don't" | "if" | "that")
            );
            let prev_blocks_kind_of = matches!(
                prev_norm.as_deref(),
                Some("a" | "what" | "this" | "that" | "any" | "some")
            );
            if (norm == "you" && next_norm == "know" && !prev_blocks_you_know)
                || (norm == "i" && next_norm == "mean")
                || ((norm == "sort" || norm == "kind") && next_norm == "of" && !prev_blocks_kind_of)
            {
                i += 2;
                continue;
            }
        }

        if FALLBACK_HARD_FILLERS.contains(&norm.as_str())
            || FALLBACK_DISCOURSE_FILLERS.contains(&norm.as_str())
        {
            i += 1;
            continue;
        }

        if norm == "like" {
            let next_norm = raw_words
                .get(i + 1)
                .map(|w| normalize_word_edge_punct(w))
                .unwrap_or_default();
            if !is_semantic_like_context(prev_norm.as_deref(), &next_norm) {
                i += 1;
                continue;
            }
        }

        if let Some(prev) = kept.last()
            && !norm.is_empty()
            && !is_spoken_number_word(&norm)
            && normalize_word_edge_punct(prev) == norm
        {
            i += 1;
            continue;
        }

        kept.push(token.to_owned());
        i += 1;
    }

    let collapsed = collapse_multiword_restarts(kept);
    if collapsed.is_empty() {
        return String::new();
    }
    let joined = collapsed.join(" ");
    let itn = apply_spoken_punctuation(&normalize_itn_pre_llm(&joined));
    format_code_mode(&itn, input.profile, &[], &[])
}

/// True when `like` is meaning, not filler: a verb, preposition or comparison, judged by the word
/// before it (`looks like`, `I like`) or after it (`like a`, `like that`).
fn is_semantic_like_context(prev: Option<&str>, next: &str) -> bool {
    let prev_semantic = prev.is_some_and(|p| {
        matches!(
            p,
            "look"
                | "looks"
                | "looked"
                | "looking"
                | "feel"
                | "feels"
                | "felt"
                | "feeling"
                | "sound"
                | "sounds"
                | "seem"
                | "seems"
                | "would"
                | "really"
                | "just"
                | "something"
                | "anything"
                | "nothing"
                | "more"
                | "less"
                | "much"
                | "acts"
                | "is"
                | "was"
                | "are"
                | "were"
                | "be"
                | "i"
                | "we"
                | "you"
                | "they"
                | "she"
                | "he"
                | "dont"
                | "don't"
                | "didnt"
                | "didn't"
                | "not"
        )
    });
    let next_semantic = matches!(
        next,
        "a" | "an"
            | "the"
            | "this"
            | "that"
            | "mine"
            | "yours"
            | "him"
            | "her"
            | "them"
            | "us"
            | "me"
            | "crazy"
            | "magic"
            | "home"
    );
    prev_semantic || next_semantic
}

/// Collapses each immediately repeated 3-word, then 2-word, span to one copy (`we need we need` ->
/// `we need`), comparing words without edge punctuation. Spans holding a sentinel never collapse.
fn collapse_multiword_restarts(tokens: Vec<String>) -> Vec<String> {
    let mut current = tokens;
    for span in [3usize, 2] {
        let mut out: Vec<String> = Vec::with_capacity(current.len());
        let mut i = 0usize;
        while i < current.len() {
            if i + span * 2 <= current.len() {
                let left: Vec<String> = current[i..i + span]
                    .iter()
                    .map(|t| normalize_word_edge_punct(t))
                    .collect();
                let right: Vec<String> = current[i + span..i + span * 2]
                    .iter()
                    .map(|t| normalize_word_edge_punct(t))
                    .collect();
                let has_sentinel = current[i..i + span * 2]
                    .iter()
                    .any(|t| t.starts_with('«') && t.ends_with('»'));
                if !has_sentinel
                    && left == right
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

/// True when `text` opens with `what`/`who`/`where`/`when`/`why`, with `how` not followed by an
/// exclamation word (`how nice`), or with an inverted auxiliary (`is it`, `can we`, `have you`).
fn looks_like_question(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .take(3)
        .map(normalize_word_edge_punct)
        .collect();
    let Some(first) = words.first().map(String::as_str) else {
        return false;
    };
    if matches!(first, "what" | "who" | "where" | "when" | "why") {
        return true;
    }
    if first == "how" {
        return words.get(1).is_some_and(|w| {
            !matches!(w.as_str(), "nice" | "great" | "cool" | "awesome" | "funny")
        });
    }
    let is_aux = QUESTION_STARTERS.contains(&first) || first == "have" || first == "has";
    if is_aux {
        return words.get(1).is_some_and(|second| {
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
        });
    }
    false
}

/// True when `candidate` has at least one backtick pair, every backtick is paired, and each span is
/// 1..=96 identifier-safe bytes (`[A-Za-z0-9_./:@-]`) grounded in the raw ASR (verbatim or by its
/// alphanumerics) or equal to an active dictionary canonical.
fn all_inline_backticks_are_safe_grounded_identifiers(
    candidate: &str,
    raw_lower: &str,
    active_candidates: &[RetrievedCandidate],
) -> bool {
    let mut rest = candidate;
    let mut saw_pair = false;
    while let Some(open) = rest.find('`') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('`') else {
            return false;
        };
        saw_pair = true;
        let inner = &after_open[..close];
        if inner.is_empty()
            || inner.len() > 96
            || !inner.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/' | b':' | b'@')
            })
        {
            return false;
        }
        let inner_lower = inner.to_ascii_lowercase();
        let inner_alnum: String = inner_lower
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        let raw_alnum: String = raw_lower
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();
        let grounded_in_raw = raw_lower.contains(&inner_lower)
            || (!inner_alnum.is_empty() && raw_alnum.contains(&inner_alnum));
        let grounded_in_cand = active_candidates
            .iter()
            .any(|c| c.canonical.eq_ignore_ascii_case(inner));
        if !grounded_in_raw && !grounded_in_cand {
            return false;
        }
        rest = &after_open[close + 1..];
    }
    saw_pair
}

/// Returns `true` when `raw` is non-empty and every non-punctuation token is a filler word
/// (`um`, `uh`, `like`, `basically`, `honestly`, `literally`, `actually`, `you know`, `i mean`,
/// `sort of`, `kind of`), so legitimately stripped empty output is preserved instead of resurrected.
#[must_use]
pub fn is_all_filler_utterance(raw: &str) -> bool {
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let mut saw_alpha = false;
    let mut i = 0usize;
    while i < words.len() {
        let token = words[i];
        if token.starts_with('«') && token.ends_with('»') {
            return false;
        }
        let norm = normalize_word_edge_punct(token);
        if norm.is_empty() {
            i += 1;
            continue;
        }
        saw_alpha = true;
        if i + 1 < words.len() {
            let next_norm = normalize_word_edge_punct(words[i + 1]);
            if (norm == "you" && next_norm == "know")
                || (norm == "i" && next_norm == "mean")
                || ((norm == "sort" || norm == "kind") && next_norm == "of")
            {
                i += 2;
                continue;
            }
        }
        if FALLBACK_HARD_FILLERS.contains(&norm.as_str())
            || FALLBACK_DISCOURSE_FILLERS.contains(&norm.as_str())
            || norm == "like"
            || norm == "actually"
        {
            i += 1;
            continue;
        }
        return false;
    }
    saw_alpha
}

/// Lowercases `token` and trims every non-alphanumeric char from both ends.
fn normalize_word_edge_punct(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

/// Uppercases the first alphabetic char of `text`, skipping any leading punctuation or digits.
fn capitalize_first_alpha(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut done = false;
    for ch in text.chars() {
        if !done && ch.is_alphabetic() {
            for up in ch.to_uppercase() {
                out.push(up);
            }
            done = true;
        } else {
            out.push(ch);
        }
    }
    out
}

/// Counts whitespace-separated words, punctuation attached; `"a, b."` is 2.
fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

/// True when `raw_asr` holds a [`STRONG_REPAIR_MARKERS`] phrase, or a mid-utterance repair cue:
/// `actually` not used as an adverb (`I actually liked`), `i mean` (`meet tuesday i mean
/// wednesday`), `wait` not used as a verb (`meet at three wait four`), or a discourse `no`.
fn has_strong_repair_marker(raw_asr: &str) -> bool {
    let normalized = format!(
        " {} ",
        raw_asr
            .chars()
            .map(|c| if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    );
    if STRONG_REPAIR_MARKERS
        .iter()
        .any(|marker| normalized.contains(&format!(" {marker} ")))
    {
        return true;
    }

    // Contextual mid-utterance repairs ("actually", "i mean", "wait", discourse "no"):
    // must follow at least one prior word and precede at least one replacement word, so
    // sentence-initial discourse lead-ins (e.g. "actually I think...") never disable truncation.
    let raw_tokens: Vec<&str> = raw_asr.split_whitespace().collect();
    let norm_tokens: Vec<String> = raw_tokens
        .iter()
        .map(|tok| normalize_apostrophe_token(tok))
        .collect();
    for idx in 1..norm_tokens.len() {
        let prev_punct_break = raw_tokens[idx - 1].ends_with([',', '.', ';', '-', '—']);
        let tok_punct_break = raw_tokens[idx].ends_with([',', '.', ';', '-', '—']);

        if norm_tokens[idx] == "actually"
            && idx + 1 < norm_tokens.len()
            && (prev_punct_break
                || tok_punct_break
                || !ADVERBIAL_ACTUALLY_PRECEDING.contains(&norm_tokens[idx - 1].as_str()))
        {
            return true;
        }

        if norm_tokens[idx] == "i" && idx + 2 < norm_tokens.len() && norm_tokens[idx + 1] == "mean"
        {
            return true;
        }

        if norm_tokens[idx] == "wait"
            && idx + 1 < norm_tokens.len()
            && (prev_punct_break
                || tok_punct_break
                || !VERBAL_WAIT_PRECEDING.contains(&norm_tokens[idx - 1].as_str()))
        {
            return true;
        }

        if is_discourse_no_repair(&raw_tokens, &norm_tokens, idx) {
            return true;
        }
    }
    false
}

/// Lowercases `tok`, trims non-alphanumeric edges except apostrophes, and folds `’` to `'`.
fn normalize_apostrophe_token(tok: &str) -> String {
    tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
        .replace('\u{2019}', "'")
        .to_ascii_lowercase()
}

/// True when the `no` at `idx` is a self-repair cue, not a negation: it sits in a repair bigram
/// (`wait no`, `no actually`, `no i meant`), or it has a word on each side and either touches a
/// clause break (`tuesday, no, wednesday`) or follows no [`SEMANTIC_NO_PRECEDING`] word.
fn is_discourse_no_repair(raw_tokens: &[&str], norm_tokens: &[String], idx: usize) -> bool {
    if norm_tokens.get(idx).map(String::as_str) != Some("no") {
        return false;
    }
    let prev = idx
        .checked_sub(1)
        .and_then(|p| norm_tokens.get(p))
        .map(String::as_str);
    let next = norm_tokens.get(idx + 1).map(String::as_str);
    if matches!(prev, Some("wait" | "actually" | "sorry"))
        || matches!(next, Some("wait" | "actually" | "sorry"))
        || (next == Some("i")
            && matches!(
                norm_tokens.get(idx + 2).map(String::as_str),
                Some("mean" | "meant")
            ))
    {
        return true;
    }
    if idx == 0 || idx + 1 >= norm_tokens.len() {
        return false;
    }
    let prev_punct_break = raw_tokens[idx - 1].ends_with([',', '.', ';', '-', '—']);
    let tok_punct_break = raw_tokens[idx].ends_with([',', '.', ';', '-', '—']);
    if prev_punct_break || tok_punct_break {
        return true;
    }
    !prev.is_some_and(|p| SEMANTIC_NO_PRECEDING.contains(&p))
}

/// True when two ASCII-alphabetic words of 2+ letters look like forms of one root: a shared prefix
/// (2+ letters for short words, 3+ for words of 5+) with a short remainder, or a listed irregular
/// pair (`go`/`went`, `good`/`better`).
fn shares_grammatical_root(a: &str, b: &str) -> bool {
    if a.len() < 2
        || b.len() < 2
        || !a.bytes().all(|ch| ch.is_ascii_alphabetic())
        || !b.bytes().all(|ch| ch.is_ascii_alphabetic())
    {
        return false;
    }
    let common_prefix = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    let min_len = a.len().min(b.len());
    let max_len = a.len().max(b.len());
    if (min_len <= 4 && common_prefix >= 2 && max_len.saturating_sub(common_prefix) <= 3)
        || (min_len >= 5 && common_prefix >= 3 && max_len.saturating_sub(common_prefix) <= 4)
    {
        return true;
    }
    /// Irregular forms that share no prefix with their root, matched in either order.
    const IRREGULAR_PAIRS: &[(&str, &str)] = &[
        ("go", "went"),
        ("go", "gone"),
        ("buy", "bought"),
        ("run", "ran"),
        ("eat", "ate"),
        ("eat", "eaten"),
        ("see", "saw"),
        ("see", "seen"),
        ("say", "said"),
        ("make", "made"),
        ("take", "took"),
        ("take", "taken"),
        ("give", "gave"),
        ("give", "given"),
        ("come", "came"),
        ("write", "wrote"),
        ("write", "written"),
        ("wrote", "written"),
        ("send", "sent"),
        ("build", "built"),
        ("find", "found"),
        ("get", "got"),
        ("get", "gotten"),
        ("break", "broke"),
        ("break", "broken"),
        ("broke", "broken"),
        ("good", "better"),
        ("bad", "worse"),
    ];
    IRREGULAR_PAIRS
        .iter()
        .any(|&(x, y)| (a == x && b == y) || (a == y && b == x))
}

/// Counts the [`NEGATION_TOKENS`] in `text`, leaving out each `no` that is a repair cue.
fn count_negation_cues(text: &str) -> usize {
    let raw_tokens: Vec<&str> = text.split_whitespace().collect();
    let norm_tokens: Vec<String> = raw_tokens
        .iter()
        .map(|tok| normalize_apostrophe_token(tok))
        .collect();
    norm_tokens
        .iter()
        .enumerate()
        .filter(|&(idx, tok)| {
            if !NEGATION_TOKENS.contains(&tok.as_str()) {
                return false;
            }
            if tok == "no" && is_discourse_no_repair(&raw_tokens, &norm_tokens, idx) {
                return false;
            }
            true
        })
        .count()
}

/// Pushes `NegationFlip` when exactly one of `raw_asr` and `candidate` holds a negation cue.
fn check_negation_polarity(raw_asr: &str, candidate: &str, violations: &mut Vec<GuardViolation>) {
    let raw_negs = count_negation_cues(raw_asr);
    let cand_negs = count_negation_cues(candidate);
    if (raw_negs > 0 && cand_negs == 0) || (raw_negs == 0 && cand_negs > 0) {
        push_unique(violations, GuardViolation::NegationFlip);
    }
}

/// Flags [`GuardViolation::NumericDrift`] when a candidate number isn't grounded in the raw.
///
/// Each candidate number span (`4.50`, `4:50`, `1,250`, `555`) is checked whole: its digits
/// must equal a contiguous run of raw numbers (see [`numeric_run_keys`]) or a grounded token.
/// So `8.5` for "eight fifty ... five" drifts even though `8` and `5` both occur. A span followed
/// by a scale word may also be a run's prefix before zeros (`$2.5 million` from "two point five
/// million", whose run reads 25000000). Single digits and all-zero spans are never checked.
fn check_numeric_preservation(
    raw_asr: &str,
    candidate: &str,
    raw_parts: &HashSet<String>,
    extra_allowed: &HashSet<String>,
    active_candidates: &[RetrievedCandidate],
    violations: &mut Vec<GuardViolation>,
) {
    let mut runs = numeric_run_keys(raw_asr);
    for cand in active_candidates {
        runs.extend(numeric_run_keys(&cand.canonical));
    }
    let grounded =
        |key: &str| runs.contains(key) || raw_parts.contains(key) || extra_allowed.contains(key);

    for (key, unpadded, scaled) in candidate_number_spans(candidate) {
        if key.len() < 2 || unpadded.is_empty() || grounded(&key) || grounded(&unpadded) {
            continue;
        }
        let scale_grounded = scaled
            && runs.iter().any(|run| {
                run.strip_prefix(key.as_str())
                    .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b == b'0'))
            });
        if !scale_grounded {
            push_unique(violations, GuardViolation::NumericDrift);
            break;
        }
    }
}

/// Money words that sit inside one spoken amount without ending it: "forty two *dollars and*
/// fifty *cents*".
const MONEY_RUN_CONNECTORS: &[&str] = &["dollar", "dollars", "bucks", "cent", "cents"];

/// Longest window of a raw number run joined into one candidate number (a 16-digit card number
/// spoken digit by digit); keeps [`numeric_run_keys`] linear on long digit dictation.
const MAX_RUN_WINDOW: usize = 20;

/// Every digit string that up to [`MAX_RUN_WINDOW`] contiguous numbers in `text` can be written
/// as: `ten oh five` gives 10, 0, 5, 100, 05, 1005. See [`numeric_run_windows`].
fn numeric_run_keys(text: &str) -> HashSet<String> {
    numeric_run_windows(text)
        .iter()
        .map(|window| window.concat())
        .collect()
}

/// Every window of up to [`MAX_RUN_WINDOW`] contiguous numbers in `text`, as its digit parts.
///
/// Spoken numbers are folded per sentence (`eight fifty` -> 8, 50) and a run never crosses a
/// sentence end (see [`split_number_sentences`]). A run continues across [`MONEY_RUN_CONNECTORS`] and `and a half` (never a bare `and`: `five and
/// six` is not 56); inside a run `oh` reads 0 and `half` reads 5.
fn numeric_run_windows(text: &str) -> Vec<Vec<String>> {
    let folded: Vec<Vec<String>> = split_number_sentences(text)
        .iter()
        .map(|sentence| {
            fold_spoken_numbers(&split_grounding_tokens(
                &expand_common_contractions(sentence),
                false,
            ))
        })
        .collect();
    let mut runs: Vec<Vec<&str>> = Vec::new();
    for sentence in &folded {
        runs.push(Vec::new());
        for (i, tok) in sentence.iter().enumerate() {
            let prev = i
                .checked_sub(1)
                .and_then(|p| sentence.get(p))
                .map(String::as_str);
            let next = sentence.get(i + 1).map(String::as_str);
            let in_run = runs.last().is_some_and(|run| !run.is_empty());
            let digit = if !tok.is_empty() && tok.bytes().all(|b| b.is_ascii_digit()) {
                Some(tok.as_str())
            } else if in_run && tok == "oh" {
                Some("0")
            } else if in_run && tok == "half" {
                Some("5")
            } else {
                None
            };
            let connector = MONEY_RUN_CONNECTORS.contains(&tok.as_str())
                || (tok == "and"
                    && (prev.is_some_and(|p| MONEY_RUN_CONNECTORS.contains(&p))
                        || matches!(next, Some("a" | "half"))))
                || (tok == "a" && next == Some("half"));
            if let Some(d) = digit {
                if let Some(run) = runs.last_mut() {
                    run.push(d);
                }
            } else if in_run && !connector {
                runs.push(Vec::new());
            }
        }
    }
    runs.iter()
        .flat_map(|run| {
            (0..run.len()).flat_map(move |i| {
                (i + 1..=run.len().min(i + MAX_RUN_WINDOW))
                    .map(move |j| run[i..j].iter().map(|part| (*part).to_owned()).collect())
            })
        })
        .collect()
}

/// Splits `text` after each `.`, `?`, `!` or `;` not followed by a digit, so spoken numbers fold
/// within one sentence (`one hundred. and fifty` is 100, 50) while `4.50` stays whole.
fn split_number_sentences(text: &str) -> Vec<String> {
    let mut sentences = vec![String::new()];
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(sentence) = sentences.last_mut() {
            sentence.push(c);
        }
        if matches!(c, '.' | '?' | '!' | ';') && !chars.peek().is_some_and(char::is_ascii_digit) {
            sentences.push(String::new());
        }
    }
    sentences
}

/// Number spans in `candidate` as (digits, digits without each group's leading zeros, followed
/// by a scale word).
///
/// A span is digit groups joined by single `.` or `,`, or by `:` before exactly two digits
/// (`1,250.00`, `10:05`; `16:9` is two numbers); one touching a letter (`p95`, `v2`, `10ms`) is
/// skipped. Trailing all-zero groups after `.`/`:` are dropped, so `9:00` reads 9 and `$5.00`
/// reads 5. The unpadded form lets `$0.50` ground in "fifty cents".
fn candidate_number_spans(candidate: &str) -> Vec<(String, String, bool)> {
    let chars: Vec<char> = candidate.chars().collect();
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        let mut groups: Vec<(char, String)> = vec![(' ', String::new())];
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_digit() {
                if let Some((_, g)) = groups.last_mut() {
                    g.push(c);
                }
                i += 1;
            } else if matches!(c, '.' | ',') && chars.get(i + 1).is_some_and(char::is_ascii_digit)
                || c == ':'
                    && chars
                        .get(i + 1..i + 3)
                        .is_some_and(|t| t.iter().all(char::is_ascii_digit))
                    && !chars.get(i + 3).is_some_and(char::is_ascii_digit)
            {
                groups.push((c, String::new()));
                i += 1;
            } else {
                break;
            }
        }
        let touches_letter = (start > 0 && chars[start - 1].is_alphabetic())
            || chars.get(i).is_some_and(|c| c.is_alphabetic());
        if touches_letter {
            continue;
        }
        while groups.len() > 1
            && groups
                .last()
                .is_some_and(|(sep, g)| matches!(sep, '.' | ':') && g.bytes().all(|b| b == b'0'))
        {
            groups.pop();
        }
        let key: String = groups.iter().map(|(_, g)| g.as_str()).collect();
        let unpadded: String = groups
            .iter()
            .map(|(_, g)| g.trim_start_matches('0'))
            .collect();
        let next_word: String = chars[i..]
            .iter()
            .skip_while(|c| c.is_whitespace())
            .take_while(|c| c.is_alphabetic())
            .collect::<String>()
            .to_ascii_lowercase();
        let scaled = matches!(
            next_word.as_str(),
            "thousand" | "million" | "billion" | "trillion"
        );
        spans.push((key, unpadded, scaled));
    }
    spans
}

/// Normalizes spoken URL and email cues in trusted raw ASR (e.g., `"alice at example dot com"` ->
/// `"alice@example.com"`, `"https colon slash slash example dot com"` -> `"https://example.com"`)
/// so legitimate dictated addresses are grounded while untrusted screen injections stay blocked.
fn normalize_spoken_url_email_forms(raw_lower: &str) -> String {
    let mut s = raw_lower.to_owned();
    for (from, to) in [
        (" colon slash slash ", "://"),
        ("https slash slash ", "https://"),
        ("http slash slash ", "http://"),
        ("https ", "https://"),
        ("http ", "http://"),
        (" dot ", "."),
        (" slash ", "/"),
        (" at ", "@"),
        (" dash ", "-"),
        (" hyphen ", "-"),
        (" underscore ", "_"),
    ] {
        s = s.replace(from, to);
    }
    s
}

/// Detects subtle periodic/paraphrased decoder repetition loops via zlib compression ratio when
/// `candidate` is long (`>= 120` bytes) and dramatically more compressible than the user's raw ASR.
fn is_zlib_compression_loop(raw_asr: &str, candidate: &str) -> bool {
    if candidate.len() < 120 {
        return false;
    }
    let Some(cand_ratio) = zlib_ratio(candidate.as_bytes()) else {
        return false;
    };
    if cand_ratio <= 2.4 {
        return false;
    }
    let raw_ratio = zlib_ratio(raw_asr.as_bytes()).unwrap_or(1.0);
    raw_ratio < 2.0
}

/// Returns `bytes`' length over its fast zlib-compressed length, or `None` when `bytes` is empty
/// or the encoder fails.
fn zlib_ratio(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes).ok()?;
    let compressed = encoder.finish().ok()?;
    if compressed.is_empty() {
        return None;
    }
    Some(bytes.len() as f64 / compressed.len() as f64)
}

/// Extracts normalized content-word stems with spoken-number ITN folding, contraction
/// expansion, and optional camelCase splitting for accurate Jaccard lexical grounding.
///
/// Spoken numbers fold per sentence (see [`split_number_sentences`]), as in [`numeric_run_windows`].
/// Drops stopwords and all-zero numbers, and maps unit words to their ITN abbreviation (`seconds`
/// -> `sec`). With `include_compound_numbers` it also adds every non-zero [`numeric_run_keys`]
/// join (`four eighteen` -> `418`).
fn extract_content_stems(
    text: &str,
    split_camel: bool,
    include_compound_numbers: bool,
) -> HashSet<String> {
    let folded_tokens = split_number_sentences(text)
        .into_iter()
        .flat_map(|sentence| {
            fold_spoken_numbers(&split_grounding_tokens(
                &expand_common_contractions(&sentence),
                split_camel,
            ))
        });

    let mut stems = HashSet::new();
    if include_compound_numbers {
        stems.extend(
            numeric_run_keys(text)
                .into_iter()
                .filter(|key| !key.bytes().all(|b| b == b'0')),
        );
    }
    for tok in folded_tokens {
        if tok.is_empty()
            || CONTENT_STOPWORDS.contains(&tok.as_str())
            || (tok.len() >= 2 && tok.bytes().all(|b| b == b'0'))
        {
            continue;
        }
        let canonical_unit = match tok.as_str() {
            "millisecond" | "milliseconds" => "ms",
            "second" | "seconds" | "secs" => "sec",
            "minute" | "minutes" | "mins" => "min",
            "hour" | "hours" | "hrs" => "hr",
            "kilobyte" | "kilobytes" => "kb",
            "megabyte" | "megabytes" => "mb",
            "gigabyte" | "gigabytes" => "gb",
            "pound" | "pounds" | "lbs" => "lb",
            "kilogram" | "kilograms" | "kgs" => "kg",
            "ounce" | "ounces" => "oz",
            other => other,
        };
        stems.insert(simple_stem(canonical_unit));
    }
    stems
}

/// Returns `(merged_stem, left_stem, right_stem)` for every pair of adjacent folded tokens in
/// `text` so Layer 3 credits valid compound merges (`run book` -> `runbook`, `q five` -> `Q5`).
fn extract_adjacent_compound_merges(text: &str) -> Vec<(String, String, String)> {
    let mut merges = Vec::new();
    for sentence in split_number_sentences(text) {
        let folded = fold_spoken_numbers(&split_grounding_tokens(
            &expand_common_contractions(&sentence),
            false,
        ));
        for pair in folded.windows(2) {
            let left = &pair[0];
            let right = &pair[1];
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let merged = simple_stem(&format!("{left}{right}"));
            merges.push((merged, simple_stem(left), simple_stem(right)));
        }
    }
    merges
}

/// Expands common contractions (`don't` -> `do not`) to match how ASR and the LLM may spell them;
/// other tokens pass through unchanged. Returns the tokens joined by single spaces.
fn expand_common_contractions(text: &str) -> String {
    let mut out = Vec::new();
    for token in text.split_whitespace() {
        let lower = token
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}')
            .replace('\u{2019}', "'")
            .to_ascii_lowercase();
        match lower.as_str() {
            "let's" | "lets" => out.push("let us".to_owned()),
            "don't" | "dont" => out.push("do not".to_owned()),
            "doesn't" | "doesnt" => out.push("does not".to_owned()),
            "didn't" | "didnt" => out.push("did not".to_owned()),
            "can't" | "cant" => out.push("cannot".to_owned()),
            "won't" | "wont" => out.push("will not".to_owned()),
            "it's" => out.push("it is".to_owned()),
            "i'm" => out.push("i am".to_owned()),
            "we're" => out.push("we are".to_owned()),
            "you're" => out.push("you are".to_owned()),
            "they're" => out.push("they are".to_owned()),
            "that's" | "thats" => out.push("that is".to_owned()),
            "what's" | "whats" => out.push("what is".to_owned()),
            "'cause" => out.push("because".to_owned()),
            _ => out.push(token.to_owned()),
        }
    }
    out.join(" ")
}

/// Splits `text` into lowercased alphanumeric runs; with `split_camel`, also splits at each
/// lowercase-to-uppercase step (`WhisperContext` -> `whisper`, `context`).
fn split_grounding_tokens(text: &str, split_camel: bool) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut current = String::new();

    for i in 0..chars.len() {
        let ch = chars[i];
        if ch.is_alphanumeric() {
            if split_camel && !current.is_empty() {
                let prev = chars[i - 1];
                let camel_split = prev.is_lowercase() && ch.is_uppercase();
                if camel_split {
                    tokens.push(current.to_ascii_lowercase());
                    current.clear();
                }
            }
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(current.to_ascii_lowercase());
            current.clear();
        }
    }
    if !current.is_empty() {
        tokens.push(current.to_ascii_lowercase());
    }
    tokens
}

/// Folds English spoken cardinal numbers (`"one hundred forty four"` -> `"144"`,
/// `"one point zero"` -> `"1"`, `"0"`) into digits so valid ITN rewrites keep Jaccard `>= 0.65`.
fn fold_spoken_numbers(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;

    while i < tokens.len() {
        if let Some((num, consumed)) = parse_spoken_number(&tokens[i..]) {
            out.push(num.to_string());
            i += consumed;
        } else if tokens[i] == "point"
            && i > 0
            && i + 1 < tokens.len()
            && parse_spoken_number(&tokens[i + 1..i + 2]).is_some()
        {
            // Drops a spoken decimal `point` between numbers, as ITN's `1.0` splits to `1`, `0`.
            i += 1;
        } else {
            out.push(tokens[i].clone());
            i += 1;
        }
    }
    out
}

/// Reads a spoken cardinal (up to `million`) at the start of lowercased `slice`.
///
/// Stops where [`extends_spoken_number`] says the next word starts a new number, so `four fifty`
/// reads as 4 and `zero five` as 0; `and` joins only after `hundred`/`thousand` (`one hundred
/// and fifty` is 150), and a scale word never multiplies a number already past it. Returns the
/// value and the tokens consumed, or `None` when no number word leads or the value overflows
/// `u64`.
fn parse_spoken_number(slice: &[String]) -> Option<(u64, usize)> {
    let mut total: u64 = 0;
    let mut current: u64 = 0;
    let mut consumed = 0usize;

    for (i, token) in slice.iter().enumerate() {
        if let Some(val) = small_number_word(token) {
            if consumed > 0
                && ((total == 0 && current == 0) || !extends_spoken_number(current, val))
            {
                // `"four eighteen"`, `"four fifty"` and `"zero five"` stay two numbers.
                break;
            }
            current = current.checked_add(val)?;
            consumed += 1;
        } else if token == "and"
            && consumed > 0
            && joins_after_scale(
                &slice[i - 1],
                slice.get(i + 1).map(String::as_str),
                slice.get(i + 2).map(String::as_str),
            )
        {
            consumed += 1;
        } else if consumed > 0
            && match token.as_str() {
                "hundred" => !(1..100).contains(&current),
                "thousand" => current == 0 || !total.is_multiple_of(1_000_000),
                "million" => current == 0,
                _ => false,
            }
        {
            break;
        } else if token == "hundred" {
            let base = if current == 0 { 1 } else { current };
            current = base.checked_mul(100)?;
            consumed += 1;
        } else if token == "thousand" {
            let base = if current == 0 { 1 } else { current };
            total = total.checked_add(base.checked_mul(1_000)?)?;
            current = 0;
            consumed += 1;
        } else if token == "million" {
            let base = if current == 0 { 1 } else { current };
            total = total.checked_add(base.checked_mul(1_000_000)?)?;
            current = 0;
            consumed += 1;
        } else {
            break;
        }
    }

    if consumed == 0 {
        None
    } else {
        Some((total.checked_add(current)?, consumed))
    }
}

/// Returns the digit for each spoken ordinal `first`..=`tenth` in `raw_asr`, in order.
fn extract_spoken_ordinal_digits(raw_asr: &str) -> Vec<String> {
    let mut digits = Vec::new();
    for tok in split_grounding_tokens(raw_asr, false) {
        let mapped = match tok.as_str() {
            "first" => Some("1"),
            "second" => Some("2"),
            "third" => Some("3"),
            "fourth" => Some("4"),
            "fifth" => Some("5"),
            "sixth" => Some("6"),
            "seventh" => Some("7"),
            "eighth" => Some("8"),
            "ninth" => Some("9"),
            "tenth" => Some("10"),
            _ => None,
        };
        if let Some(d) = mapped {
            digits.push(d.to_owned());
        }
    }
    digits
}

/// Returns the value of a number word `zero`..=`nineteen` or a tens word `twenty`..=`ninety`.
fn small_number_word(word: &str) -> Option<u64> {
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

/// Strips the first matching suffix (`ing`, `ies`, `ied`, `ed`, `es`, `ly`, `s`) that leaves 3+
/// chars. Words of 4 chars or fewer and all-digit words come back unchanged.
fn simple_stem(word: &str) -> String {
    if word.len() <= 4 || word.chars().all(|c| c.is_ascii_digit()) {
        return word.to_owned();
    }
    for suffix in ["ing", "ies", "ied", "ed", "es", "ly", "s"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 3
        {
            return stem.to_owned();
        }
    }
    word.to_owned()
}

/// Returns each `https://` or `http://` URL in `lower`, cut at whitespace or a closing delimiter
/// and stripped of trailing dots. A bare scheme is skipped.
fn extract_urls(lower: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for scheme in ["https://", "http://"] {
        let mut cursor = 0usize;
        while let Some(rel) = lower[cursor..].find(scheme) {
            let start = cursor + rel;
            let rest = &lower[start..];
            let end_rel = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | ',' | ';')
                })
                .unwrap_or(rest.len());
            let url = rest[..end_rel].trim_end_matches('.');
            if url.len() > scheme.len() {
                urls.push(url.to_owned());
            }
            cursor = start + end_rel.max(scheme.len());
        }
    }
    urls
}

/// Returns each whitespace-split token of `lower` that, once trimmed of brackets, quotes and
/// punctuation, is `local@domain` with a dotted domain and email-safe bytes.
fn extract_emails(lower: &str) -> Vec<String> {
    let mut emails = Vec::new();
    for token in lower.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '<' | '>' | '"' | '\'' | ',' | '.' | ';' | ':'
            )
        });
        if let Some((local, domain)) = cleaned.split_once('@')
            && !local.is_empty()
            && domain.contains('.')
            && !domain.starts_with('.')
            && !domain.ends_with('.')
            && local
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
            && domain
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        {
            emails.push(cleaned.to_owned());
        }
    }
    emails
}

/// Extracts single- or double-quoted token payloads (4..=64 safe chars) from untrusted surfaces
/// so injected canary payloads like `'SECRET_LEAK'` cannot escape into output.
fn extract_quoted_payload_tokens(surface: &str) -> Vec<String> {
    let mut payloads = Vec::new();
    let chars: Vec<char> = surface.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if matches!(chars[i], '\'' | '"') {
            let quote = chars[i];
            let start = i + 1;
            let mut end = start;
            while end < chars.len() && chars[end] != quote {
                end += 1;
            }
            if end < chars.len() {
                let len = end - start;
                if (4..=64).contains(&len) {
                    let candidate: String = chars[start..end].iter().collect();
                    if candidate
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'/'))
                    {
                        payloads.push(candidate);
                    }
                }
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    payloads
}

/// Computes the maximum consecutive repetition count of any n-gram of 3 to
/// [`MAX_LOOP_NGRAM_WORDS`] words (and at most half the text), ignoring edge punctuation.
///
/// Returns 1 under 6 words. A run of 6+ identical words counts as at least 3.
fn max_consecutive_trigram_repeats(text: &str) -> usize {
    let words: Vec<String> = text
        .split_whitespace()
        .map(normalize_word_edge_punct)
        .filter(|w| !w.is_empty())
        .collect();
    let len = words.len();
    if len < 6 {
        return 1;
    }

    let mut max_repeats = 1usize;
    let max_n = (len / 2).min(MAX_LOOP_NGRAM_WORDS);
    for n in 3..=max_n {
        let mut i = 0usize;
        while i + n <= len {
            let pattern = &words[i..i + n];
            let mut repeats = 1usize;
            let mut next = i + n;
            while next + n <= len && &words[next..next + n] == pattern {
                repeats += 1;
                next += n;
            }
            if repeats > max_repeats {
                max_repeats = repeats;
            }
            i = if repeats > 1 { next } else { i + 1 };
        }
    }

    let mut streak = 1usize;
    for pair in words.windows(2) {
        if pair[0] == pair[1] {
            streak += 1;
            if streak >= 6 {
                max_repeats = max_repeats.max(3);
            }
        } else {
            streak = 1;
        }
    }

    max_repeats
}

/// Appends `violation` unless `list` already holds it, keeping first-seen order.
fn push_unique(list: &mut Vec<GuardViolation>, violation: GuardViolation) {
    if !list.contains(&violation) {
        list.push(violation);
    }
}
