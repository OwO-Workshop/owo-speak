//! Deterministic `<1 ms` clean-utterance fast-path classifier.

use crate::itn::is_spoken_number_word;
use crate::phonetic_rag::PhoneticRetrieval;
use crate::profiles::AppProfile;

/// Unambiguous filled-pause tokens that always require cleanup.
const HARD_FILLERS: &[&str] = &[
    "um", "uh", "er", "erm", "ah", "hmm", "uhh", "umm", "mhm", "mm", "uhhuh",
];

/// Multi-word discourse fillers that require cleanup.
const MULTIWORD_FILLERS: &[&str] = &["you know", "i mean"];

/// Single-word discourse fillers that trigger cleanup.
const SOFT_DISCOURSE_FILLERS: &[&str] = &["basically", "honestly", "literally"];

/// Verbs and phrases after which `"like"` is semantic rather than a discourse filler.
const SEMANTIC_LIKE_PRECEDING: &[&str] = &[
    "look",
    "looks",
    "looked",
    "looking",
    "feel",
    "feels",
    "felt",
    "feeling",
    "sound",
    "sounds",
    "sounded",
    "behave",
    "behaves",
    "behaved",
    "seem",
    "seems",
    "seemed",
    "act",
    "acts",
    "taste",
    "tastes",
    "smell",
    "smells",
    "would",
    "really",
    "also",
    "just",
    "something",
    "anything",
    "nothing",
    "someone",
    "more",
    "less",
    "much",
    "i",
    "we",
    "you",
    "they",
    "dont",
    "don't",
    "didnt",
    "didn't",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "not",
    "quite",
];

/// Self-repair interregnum phrases requiring LLM reparandum excision.
const SELF_REPAIR_PHRASES: &[&str] = &[
    "no wait",
    "wait no",
    "scratch that",
    "never mind",
    "nevermind",
    "make that",
    "i meant",
    "actually",
    "sorry",
];

/// Spoken formatting and punctuation directives requiring structural rewriting.
const SPOKEN_FORMATTING_PHRASES: &[&str] = &[
    "new line",
    "newline",
    "new paragraph",
    "bullet point",
    "bullet points",
    "numbered item",
    "code block",
    "number one",
    "first topic",
    "question mark",
    "exclamation mark",
    "exclamation point",
    "open paren",
    "close paren",
    "comma",
    "semicolon",
];

/// Maximum clean word count permitted on the fast-path bypass (`<= 12` words).
pub const MAX_FAST_PATH_WORDS: usize = 12;

/// Email greeting lead-ins that require `\n\n` paragraph structuring when single-line.
const EMAIL_GREETING_LEADS: &[&str] = &["hi", "hello", "dear", "hey"];

/// Reason an utterance cannot bypass the local cleanup LLM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastPathReason {
    /// Utterance is empty or whitespace-only.
    Empty,
    /// First letter is not capitalized in a prose profile.
    NotCapitalized,
    /// Utterance lacks terminal punctuation.
    MissingTerminalPunctuation,
    /// Filled pause or discourse filler detected (`um`, `uh`, `basically`, `you know`, etc.).
    ContainsFiller,
    /// Self-repair interregnum detected (`no wait`, `scratch that`, `actually`, etc.).
    ContainsSelfRepair,
    /// Immediate word stutter or 2-3 word clause restart detected (`I I`, `we need we need`).
    ContainsStutter,
    /// Long unpunctuated run-on utterance requiring clause/sentence punctuation.
    RunOnProse,
    /// Spoken formatting directive detected (`new line`, `bullet point`, etc.).
    ContainsSpokenFormatting,
    /// Active phonetic vocabulary or code-symbol candidate is not yet in canonical form.
    NeedsPhoneticCorrection,
    /// App profile requires structural formatting (e.g. email greeting split or list layout).
    RequiresProfileTransform,
    /// Selected-text Command Mode requires LLM transformation.
    CommandModeSelectedText,
}

/// Result of deterministic clean-utterance fast-path classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastPathDecision {
    /// Utterance is already clean; bypass LLM and apply post-rules + sentinel hydration.
    Bypass,
    /// Route utterance through the spotlighted cleanup LLM.
    NeedsLlm(FastPathReason),
}

/// Classifies whether a post-sentinel utterance can safely bypass the cleanup LLM.
pub fn classify_fast_path(
    post_sentinel_asr: &str,
    profile: AppProfile,
    phonetic: &PhoneticRetrieval,
    is_command_mode: bool,
) -> FastPathDecision {
    if is_command_mode {
        return FastPathDecision::NeedsLlm(FastPathReason::CommandModeSelectedText);
    }

    let trimmed = post_sentinel_asr.trim();
    if trimmed.is_empty() {
        return FastPathDecision::NeedsLlm(FastPathReason::Empty);
    }

    // Check capitalization (skip leading quotes/opening brackets/sentinels).
    if let Some(first_alpha) = trimmed.chars().find(|c| c.is_alphabetic())
        && !first_alpha.is_uppercase()
        && !matches!(profile, AppProfile::Terminal | AppProfile::Search)
    {
        return FastPathDecision::NeedsLlm(FastPathReason::NotCapitalized);
    }

    // Check terminal punctuation for prose profiles.
    if !matches!(profile, AppProfile::Terminal | AppProfile::Search)
        && !trimmed
            .chars()
            .last()
            .is_some_and(|c| matches!(c, '.' | '?' | '!' | '»'))
    {
        return FastPathDecision::NeedsLlm(FastPathReason::MissingTerminalPunctuation);
    }

    let words = extract_lowercase_words(trimmed);
    let joined = words.join(" ");

    // Filled pauses & discourse markers (while preserving semantic "like").
    if has_filler(&words, &joined) {
        return FastPathDecision::NeedsLlm(FastPathReason::ContainsFiller);
    }

    // Self-repair interregnums.
    if contains_any_phrase(&joined, SELF_REPAIR_PHRASES) {
        return FastPathDecision::NeedsLlm(FastPathReason::ContainsSelfRepair);
    }

    // Immediate word stutters or 2-3 word clause restarts (`I I`, `we need we need`).
    if has_immediate_stutter_or_restart(&words) {
        return FastPathDecision::NeedsLlm(FastPathReason::ContainsStutter);
    }

    // Longer prose (> 12 words) routes through the cleanup LLM for full-utterance cadence/punctuation.
    if !matches!(profile, AppProfile::Terminal | AppProfile::Search)
        && words.len() > MAX_FAST_PATH_WORDS
    {
        return FastPathDecision::NeedsLlm(FastPathReason::RunOnProse);
    }

    // Spoken formatting directives.
    if contains_any_phrase(&joined, SPOKEN_FORMATTING_PHRASES) {
        return FastPathDecision::NeedsLlm(FastPathReason::ContainsSpokenFormatting);
    }

    // Any retrieved phonetic term not already present verbatim in canonical spelling needs LLM.
    for cand in phonetic.all_candidates() {
        let already_exact = if cand.case_sensitive {
            trimmed.contains(&cand.canonical)
        } else {
            trimmed
                .to_lowercase()
                .contains(&cand.canonical.to_lowercase())
        };
        if !already_exact {
            return FastPathDecision::NeedsLlm(FastPathReason::NeedsPhoneticCorrection);
        }
    }

    // Structural profile transforms (EmailBody single-line greeting, NotesDocs implicit list).
    if requires_structural_profile_transform(trimmed, &words, &joined, profile) {
        return FastPathDecision::NeedsLlm(FastPathReason::RequiresProfileTransform);
    }

    FastPathDecision::Bypass
}

fn extract_lowercase_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '\'' {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

fn has_filler(words: &[String], joined: &str) -> bool {
    if words.iter().enumerate().any(|(idx, w)| {
        if w == "mm" && idx > 0 && is_spoken_number_word(&words[idx - 1]) {
            return false;
        }
        HARD_FILLERS.contains(&w.as_str()) || SOFT_DISCOURSE_FILLERS.contains(&w.as_str())
    }) {
        return true;
    }
    if contains_any_phrase(joined, MULTIWORD_FILLERS) {
        return true;
    }
    // Check discourse "like" without tripping semantic uses ("looks like", "really like").
    for (idx, word) in words.iter().enumerate() {
        if word == "like" {
            let preceded_by_semantic =
                idx > 0 && SEMANTIC_LIKE_PRECEDING.contains(&words[idx - 1].as_str());
            if !preceded_by_semantic {
                return true;
            }
        }
    }
    false
}

fn has_immediate_stutter_or_restart(words: &[String]) -> bool {
    if words.windows(2).any(|pair| pair[0] == pair[1]) {
        return true;
    }
    // 2-word and 3-word consecutive clause restarts (e.g. `we need we need`, `i think that i think that`).
    for span in [2usize, 3] {
        if words.len() >= span * 2 {
            for i in 0..=words.len() - span * 2 {
                if words[i..i + span] == words[i + span..i + span * 2] {
                    return true;
                }
            }
        }
    }
    false
}

fn contains_any_phrase(joined: &str, phrases: &[&str]) -> bool {
    let padded = format!(" {joined} ");
    phrases
        .iter()
        .any(|phrase| padded.contains(&format!(" {phrase} ")))
}

fn requires_structural_profile_transform(
    trimmed: &str,
    words: &[String],
    joined: &str,
    profile: AppProfile,
) -> bool {
    match profile {
        AppProfile::EmailBody => {
            !trimmed.contains("\n\n")
                && words
                    .first()
                    .is_some_and(|w| EMAIL_GREETING_LEADS.contains(&w.as_str()))
                && words.len() > 3
        }
        AppProfile::NotesDocs => {
            let has_first = contains_any_phrase(joined, &["first"]);
            let has_second = contains_any_phrase(joined, &["second"]);
            has_first && has_second
        }
        AppProfile::AgentPrompt | AppProfile::IdeCode => contains_any_phrase(
            joined,
            &[
                "slash",
                "hash",
                "dash dash",
                "dot slash",
                "tilde slash",
                "camel case",
                "snake case",
                "pascal case",
                "kebab case",
            ],
        ),
        _ => false,
    }
}
