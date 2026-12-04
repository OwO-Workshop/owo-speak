//! Pure deterministic voice-command parser and undo-strategy sizing for OwO Speak.
//!
//! Recognizes explicit standalone voice workflows without invoking an LLM:
//! - `"scratch that"` / `"undo last dictation"` / `"undo that"` -> [`VoiceCommand::UndoLastDictation`]
//! - `"rephrase that: <instruction>"` / `"rewrite that <instruction>"` -> [`VoiceCommand::RephraseLast`]
//! - `"teach this word"` / `"add this word"` -> [`VoiceCommand::TeachSelection`]
//! - `"teach word <term>"` / `"teach the word <term>"` -> [`VoiceCommand::TeachWord`]
//!
//! Mid-sentence self-repairs (e.g. `"meet Tuesday scratch that Wednesday"`) are never captured
//! as standalone undo commands so Levelt repair cleanup continues working normally.

use owo_core::MAX_DICTIONARY_TERM_CHARS;

/// Maximum injected character count eligible for terminal Backspace undo (`<= 240` chars).
pub const MAX_TERMINAL_BACKSPACE_UNDO_CHARS: usize = 240;

/// Leading filled pauses ignored before standalone voice commands.
const LEADING_FILLERS: &[&str] = &["um", "uh", "er", "erm", "ah", "hmm", "please"];

/// Deterministic power voice command parsed from a raw ASR utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceCommand {
    /// Undo the most recent dictation injection (`"scratch that"` / `"undo last dictation"`).
    UndoLastDictation,
    /// Rewrite the most recent dictation injection with an explicit instruction
    /// (`"rephrase that: <instruction>"`).
    RephraseLast {
        /// Spoken rewrite instruction applied to the prior injection.
        instruction: String,
    },
    /// Teach the currently selected text to the personal dictionary (`"teach this word"`).
    TeachSelection,
    /// Teach an explicitly spoken term to the personal dictionary (`"teach word <term>"`).
    TeachWord {
        /// Canonical term to persist in `dictionary.toml`.
        term: String,
    },
}

/// Strategy chosen to undo a previous dictation injection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UndoStrategy {
    /// Send `count` Backspace keystrokes inside a terminal emulator (`1..=240` chars).
    TerminalBackspace {
        /// Exact number of Backspace keystrokes to emit.
        count: usize,
    },
    /// Send layout-aware `Cmd+Z` undo shortcut.
    CmdZ,
}

/// Selects the undo strategy for a previous injection of `injected_char_count` characters.
///
/// Uses [`UndoStrategy::TerminalBackspace`] inside terminals when `1..=240` characters were
/// injected; otherwise uses layout-aware [`UndoStrategy::CmdZ`].
#[must_use]
pub const fn select_undo_strategy(is_terminal: bool, injected_char_count: usize) -> UndoStrategy {
    if is_terminal
        && injected_char_count > 0
        && injected_char_count <= MAX_TERMINAL_BACKSPACE_UNDO_CHARS
    {
        UndoStrategy::TerminalBackspace {
            count: injected_char_count,
        }
    } else {
        UndoStrategy::CmdZ
    }
}

/// Parses a standalone deterministic [`VoiceCommand`] from `raw_asr`, returning `None` for
/// ordinary dictation or mid-sentence self-repairs.
#[must_use]
pub fn parse_voice_command(raw_asr: &str) -> Option<VoiceCommand> {
    let trimmed = strip_leading_fillers(raw_asr.trim());
    if trimmed.is_empty() {
        return None;
    }

    let normalized_full = normalize_phrase(trimmed);
    if matches!(
        normalized_full.as_str(),
        "scratch that" | "undo last dictation" | "undo that"
    ) {
        return Some(VoiceCommand::UndoLastDictation);
    }

    if matches!(
        normalized_full.as_str(),
        "teach this word"
            | "learn this word"
            | "add this word"
            | "add this word to dictionary"
            | "add this word to my dictionary"
    ) {
        return Some(VoiceCommand::TeachSelection);
    }

    for prefix in ["rephrase that", "rewrite that"] {
        if let Some(rest) = strip_command_prefix(trimmed, prefix) {
            let instruction = rest
                .trim_start_matches([':', ',', '-', '—', '–', ' ', '\t'])
                .trim();
            if !instruction.is_empty() {
                return Some(VoiceCommand::RephraseLast {
                    instruction: instruction.to_owned(),
                });
            }
        }
    }

    for prefix in ["teach the word", "teach word", "learn word", "add word"] {
        if let Some(rest) = strip_command_prefix(trimmed, prefix) {
            let candidate = rest
                .trim_start_matches([':', ',', '-', ' ', '\t'])
                .trim_end_matches(['.', '!', '?', ',', ';', ':', ' ', '\t'])
                .trim();
            if !candidate.is_empty()
                && candidate.chars().count() <= MAX_DICTIONARY_TERM_CHARS
                && !candidate.chars().any(char::is_control)
            {
                return Some(VoiceCommand::TeachWord {
                    term: candidate.to_owned(),
                });
            }
        }
    }

    None
}

/// Strips leading filled-pause words (`um`, `uh`, `please`) while preserving original case of
/// the remainder.
fn strip_leading_fillers(mut text: &str) -> &str {
    loop {
        let trimmed = text.trim_start_matches([' ', '\t', ',', '.', '!', '?']);
        let Some(first_end) = trimmed
            .find(|c: char| c.is_whitespace() || matches!(c, ',' | '.' | '!' | '?'))
            .or((!trimmed.is_empty()).then_some(trimmed.len()))
        else {
            return "";
        };
        let first_word = trimmed[..first_end].to_ascii_lowercase();
        if LEADING_FILLERS.contains(&first_word.as_str()) {
            text = &trimmed[first_end..];
        } else {
            return trimmed;
        }
    }
}

/// Strips a case-insensitive multi-word prefix on a word/punctuation boundary.
fn strip_command_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let lower = text.to_ascii_lowercase();
    if !lower.starts_with(prefix) {
        return None;
    }
    let rest = &text[prefix.len()..];
    match rest.chars().next() {
        None => Some(""),
        Some(ch) if ch.is_whitespace() || matches!(ch, ':' | ',' | '-' | '—' | '–') => {
            Some(rest)
        }
        Some(_) => None,
    }
}

fn normalize_phrase(text: &str) -> String {
    text.split_whitespace()
        .map(|tok| {
            tok.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_undo_rephrase_and_teach_commands_without_capturing_mid_sentence_repairs() {
        assert_eq!(
            parse_voice_command("scratch that"),
            Some(VoiceCommand::UndoLastDictation)
        );
        assert_eq!(
            parse_voice_command("Um, undo last dictation!"),
            Some(VoiceCommand::UndoLastDictation)
        );
        assert_eq!(
            parse_voice_command("let's meet Tuesday scratch that Wednesday"),
            None
        );
        assert_eq!(
            parse_voice_command("rephrase that: make it bullet points"),
            Some(VoiceCommand::RephraseLast {
                instruction: "make it bullet points".to_owned(),
            })
        );
        assert_eq!(
            parse_voice_command("Rephrase that as snake_case"),
            Some(VoiceCommand::RephraseLast {
                instruction: "as snake_case".to_owned(),
            })
        );
        assert_eq!(
            parse_voice_command("teach this word."),
            Some(VoiceCommand::TeachSelection)
        );
        assert_eq!(
            parse_voice_command("teach word Parakeet."),
            Some(VoiceCommand::TeachWord {
                term: "Parakeet".to_owned(),
            })
        );
        assert_eq!(
            parse_voice_command("teach the word OwO Speak!"),
            Some(VoiceCommand::TeachWord {
                term: "OwO Speak".to_owned(),
            })
        );
    }

    #[test]
    fn selects_terminal_backspace_up_to_240_chars_and_cmd_z_otherwise() {
        assert_eq!(
            select_undo_strategy(true, 1),
            UndoStrategy::TerminalBackspace { count: 1 }
        );
        assert_eq!(
            select_undo_strategy(true, 240),
            UndoStrategy::TerminalBackspace { count: 240 }
        );
        assert_eq!(select_undo_strategy(true, 241), UndoStrategy::CmdZ);
        assert_eq!(select_undo_strategy(true, 0), UndoStrategy::CmdZ);
        assert_eq!(select_undo_strategy(false, 42), UndoStrategy::CmdZ);
    }
}
