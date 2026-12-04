//! Two-phase Sentinel Snippets (`aho-corasick`) with bounded template hydration.

use std::collections::HashMap;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, Input, MatchKind};
use owo_core::SnippetEntry;
use serde::{Deserialize, Serialize};
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::error::{DictationError, DictationResult};

/// Maximum number of snippets permitted in a compiled engine.
pub const MAX_SNIPPET_ENTRIES: usize = 1_024;
/// Maximum byte length accepted for `snippets.toml` before parsing (256 KiB).
pub const MAX_SNIPPETS_TOML_BYTES: usize = 256 * 1024;

/// Sentinel prefix injected into post-prepass transcripts before LLM cleanup.
const SENTINEL_PREFIX: &str = "«SNIP_";
/// Sentinel closing guillemet.
const SENTINEL_SUFFIX: &str = "»";
/// Base marker used to escape literal `«SNIP_` occurrences in raw user speech.
const LITERAL_ESCAPE_BASE: &str = "«OWO_LIT_SNIP_";
/// Redaction marker emitted by `Debug` on sensitive payloads.
const REDACTED: &str = "[REDACTED]";
/// Seconds per civil day for UTC calendar conversion.
const SECONDS_PER_DAY: u64 = 86_400;

/// Leading/trailing filled pauses ignored during Phase 1a standalone snippet matching.
const STANDALONE_EDGE_FILLERS: &[&str] = &["um", "uh", "er", "erm", "ah", "hmm", "so", "like"];

/// English month names indexed `0..12` for human-readable `{{date}}` hydration.
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Injectable wall-clock seam for deterministic `{{date}}` and `{{iso_date}}` expansion.
pub trait Clock: Send + Sync {
    /// Returns the current calendar date as `(year, month 1..=12, day 1..=31)`.
    fn today_ymd(&self) -> (i32, u8, u8);
}

/// Production clock backed by `std::time::SystemTime` (UTC calendar date).
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn today_ymd(&self) -> (i32, u8, u8) {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let days = (secs / SECONDS_PER_DAY) as i64;
        civil_from_days(days)
    }
}

/// Deterministic clock fixture for unit and integration tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedClock {
    /// Four-digit calendar year.
    pub year: i32,
    /// Calendar month (`1..=12`).
    pub month: u8,
    /// Calendar day of month (`1..=31`).
    pub day: u8,
}

impl Clock for FixedClock {
    fn today_ymd(&self) -> (i32, u8, u8) {
        (self.year, self.month, self.day)
    }
}

/// Converts days since Unix epoch (`1970-01-01`) into `(year, month, day)` using
/// Howard Hinnant's branch-free Gregorian calendar algorithm.
fn civil_from_days(days_since_epoch: i64) -> (i32, u8, u8) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    let year = (y + i64::from(month <= 2)) as i32;
    (year, month, day)
}

/// Bounded local repository metadata for dynamic snippet template hydration
/// (`{{branch}}`, `{{repo}}`, `{{active_file}}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SnippetTemplateContext {
    /// Current git branch name (or detached short SHA) resolved for `{{branch}}`.
    pub branch: Option<String>,
    /// Active repository directory name resolved for `{{repo}}`.
    pub repo: Option<String>,
    /// Active source file path/name resolved for `{{active_file}}`.
    pub active_file: Option<String>,
}

/// Turn-local table holding sentinel-to-payload mappings and literal escape metadata.
#[derive(Clone, Default)]
pub struct SnippetHydrationTable {
    entries: Vec<(String, Zeroizing<String>)>,
    literal_escape_marker: Option<String>,
}

impl ZeroizeOnDrop for SnippetHydrationTable {}

impl SnippetHydrationTable {
    /// Returns the expected sentinel tokens (`«SNIP_0»`, `«SNIP_1»`, ...) for this turn.
    pub fn sentinels(&self) -> Vec<&str> {
        self.entries.iter().map(|(k, _)| k.as_str()).collect()
    }

    /// Returns the verbatim replacement payloads stored for this turn.
    pub fn payloads(&self) -> Vec<&str> {
        self.entries.iter().map(|(_, v)| v.as_str()).collect()
    }

    /// Returns `true` when no inline snippets were substituted.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl fmt::Debug for SnippetHydrationTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnippetHydrationTable")
            .field("count", &self.entries.len())
            .field("payloads", &REDACTED)
            .finish()
    }
}

/// Result of Phase 1 (`snippets` pre-pass) over raw ASR input.
pub enum SnippetPrePass {
    /// Full utterance matched a snippet trigger; bypass LLM immediately.
    StandaloneBypass {
        /// Hydrated verbatim snippet payload.
        hydrated: Zeroizing<String>,
    },
    /// Zero or more inline triggers substituted with `«SNIP_N»` sentinels.
    InlineSubstituted {
        /// Raw transcript with inline triggers replaced by sentinels.
        text: Zeroizing<String>,
        /// Turn-local table required for Phase 2 hydration.
        table: SnippetHydrationTable,
    },
}

/// Normalized word token retaining its exact UTF-8 byte offsets in the source string.
#[derive(Debug, Clone, Copy)]
struct WordSpan {
    norm_start: usize,
    norm_end: usize,
    orig_start: usize,
    orig_end: usize,
}

/// Compiled `aho-corasick` (`MatchKind::LeftmostLongest`) Sentinel Snippet engine.
pub struct SnippetEngine {
    automaton: Option<AhoCorasick>,
    payloads: Vec<Zeroizing<String>>,
    exact_lookup: HashMap<String, usize>,
}

impl fmt::Debug for SnippetEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnippetEngine")
            .field("snippet_count", &self.payloads.len())
            .field("payloads", &REDACTED)
            .finish()
    }
}

impl SnippetEngine {
    /// Compiles validated snippet entries into a `LeftmostLongest` automaton.
    pub fn compile(entries: Vec<SnippetEntry>) -> DictationResult<Self> {
        if entries.len() > MAX_SNIPPET_ENTRIES {
            return Err(DictationError::InputTooLarge {
                field: "snippets",
                actual: entries.len(),
                max: MAX_SNIPPET_ENTRIES,
            });
        }

        let mut normalized_triggers = Vec::with_capacity(entries.len());
        let mut payloads = Vec::with_capacity(entries.len());
        let mut exact_lookup = HashMap::with_capacity(entries.len());

        for entry in entries {
            entry.validate()?;
            let (norm_trigger, _) = normalize_word_stream(&entry.trigger);
            if norm_trigger.is_empty() {
                return Err(DictationError::InvalidInput {
                    field: "snippet.trigger",
                    reason: "trigger must contain at least one alphanumeric word".to_owned(),
                });
            }
            if exact_lookup.contains_key(&norm_trigger) {
                return Err(DictationError::InvalidInput {
                    field: "snippet.trigger",
                    reason: format!("duplicate normalized snippet trigger `{norm_trigger}`"),
                });
            }
            let idx = payloads.len();
            exact_lookup.insert(norm_trigger.clone(), idx);
            normalized_triggers.push(norm_trigger);
            payloads.push(Zeroizing::new(entry.payload.clone()));
        }

        let automaton = if normalized_triggers.is_empty() {
            None
        } else {
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&normalized_triggers)
                .map_err(|err| DictationError::AutomatonBuild {
                    message: err.to_string(),
                })?;
            Some(ac)
        };

        Ok(Self {
            automaton,
            payloads,
            exact_lookup,
        })
    }

    /// Runs Phase 1a (standalone fast-path) and Phase 1b (inline sentinel substitution).
    pub fn pre_pass(&self, raw_asr: &str, clock: &dyn Clock) -> SnippetPrePass {
        self.pre_pass_with_context(raw_asr, clock, &SnippetTemplateContext::default())
    }

    /// Runs Phase 1a (standalone fast-path) and Phase 1b (inline sentinel substitution) with
    /// optional dynamic repository template context (`{{branch}}`, `{{repo}}`, `{{active_file}}`).
    pub fn pre_pass_with_context(
        &self,
        raw_asr: &str,
        clock: &dyn Clock,
        template_ctx: &SnippetTemplateContext,
    ) -> SnippetPrePass {
        let Some(automaton) = &self.automaton else {
            return SnippetPrePass::InlineSubstituted {
                text: Zeroizing::new(raw_asr.to_owned()),
                table: SnippetHydrationTable::default(),
            };
        };

        // Phase 1a: Standalone fast-path bypass (ignore edge punctuation & filled pauses).
        let standalone_key = strip_standalone_edge_fillers(raw_asr);
        if let Some(&idx) = self.exact_lookup.get(&standalone_key) {
            let hydrated = expand_bounded_templates_with_context(
                self.payloads[idx].as_str(),
                clock,
                template_ctx,
            );
            return SnippetPrePass::StandaloneBypass { hydrated };
        }

        // Escape any literal `«SNIP_` in raw user speech so it cannot collide with internal sentinels.
        let (working_text, literal_escape_marker) = escape_literal_sentinels(raw_asr);

        // Phase 1b: Tokenize into normalized word stream preserving exact UTF-8 byte spans.
        let (norm, spans) = normalize_word_stream(&working_text);
        if norm.is_empty() || spans.is_empty() {
            return SnippetPrePass::InlineSubstituted {
                text: Zeroizing::new(working_text),
                table: SnippetHydrationTable {
                    entries: Vec::new(),
                    literal_escape_marker,
                },
            };
        }

        let matches = find_word_boundary_matches(automaton, &norm, &spans);
        if matches.is_empty() {
            return SnippetPrePass::InlineSubstituted {
                text: Zeroizing::new(working_text),
                table: SnippetHydrationTable {
                    entries: Vec::new(),
                    literal_escape_marker,
                },
            };
        }

        let mut substituted = String::with_capacity(working_text.len());
        let mut cursor = 0usize;
        let mut table_entries = Vec::with_capacity(matches.len());

        for (sentinel_idx, (orig_start, orig_end, pattern_idx)) in matches.into_iter().enumerate() {
            if orig_start > cursor {
                substituted.push_str(&working_text[cursor..orig_start]);
            }
            let sentinel = format!("{SENTINEL_PREFIX}{sentinel_idx}{SENTINEL_SUFFIX}");
            substituted.push_str(&sentinel);
            table_entries.push((sentinel, self.payloads[pattern_idx].clone()));
            cursor = orig_end;
        }
        if cursor < working_text.len() {
            substituted.push_str(&working_text[cursor..]);
        }

        SnippetPrePass::InlineSubstituted {
            text: Zeroizing::new(substituted),
            table: SnippetHydrationTable {
                entries: table_entries,
                literal_escape_marker,
            },
        }
    }

    /// Runs Phase 2 deterministic hydration of `«SNIP_N»` tokens and bounded date templates.
    ///
    /// Performs single-pass replacement so snippet payloads containing sentinel-like text are
    /// never re-expanded, then restores any escaped literal `«SNIP_` tokens outside payloads.
    pub fn hydrate(
        &self,
        text: &str,
        table: &SnippetHydrationTable,
        clock: &dyn Clock,
    ) -> Zeroizing<String> {
        self.hydrate_with_context(text, table, clock, &SnippetTemplateContext::default())
    }

    /// Runs Phase 2 deterministic hydration with optional dynamic repository template variables
    /// (`{{branch}}`, `{{repo}}`, `{{active_file}}`).
    pub fn hydrate_with_context(
        &self,
        text: &str,
        table: &SnippetHydrationTable,
        clock: &dyn Clock,
        template_ctx: &SnippetTemplateContext,
    ) -> Zeroizing<String> {
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;

        while cursor < text.len() {
            if let Some(rel_pos) = text[cursor..].find(SENTINEL_PREFIX) {
                let start = cursor + rel_pos;
                if start > cursor {
                    push_unescaped_segment(
                        &mut out,
                        &text[cursor..start],
                        table.literal_escape_marker.as_deref(),
                    );
                }
                if let Some((sentinel_len, payload)) = match_table_sentinel(&text[start..], table) {
                    let expanded =
                        expand_bounded_templates_with_context(payload, clock, template_ctx);
                    out.push_str(expanded.as_str());
                    cursor = start + sentinel_len;
                } else {
                    out.push_str(SENTINEL_PREFIX);
                    cursor = start + SENTINEL_PREFIX.len();
                }
            } else {
                push_unescaped_segment(
                    &mut out,
                    &text[cursor..],
                    table.literal_escape_marker.as_deref(),
                );
                break;
            }
        }

        Zeroizing::new(out)
    }
}

/// Parses and validates a `snippets.toml` payload (`[[snippets]]`).
pub fn parse_snippets_toml(raw: &str) -> DictationResult<Vec<SnippetEntry>> {
    if raw.len() > MAX_SNIPPETS_TOML_BYTES {
        return Err(DictationError::InputTooLarge {
            field: "snippets.toml",
            actual: raw.len(),
            max: MAX_SNIPPETS_TOML_BYTES,
        });
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SnippetsFile {
        #[serde(default)]
        snippets: Vec<SnippetEntry>,
    }

    let parsed: SnippetsFile = toml::from_str(raw).map_err(|err| DictationError::ConfigParse {
        kind: "snippets",
        message: err.to_string(),
    })?;
    if parsed.snippets.len() > MAX_SNIPPET_ENTRIES {
        return Err(DictationError::InputTooLarge {
            field: "snippets",
            actual: parsed.snippets.len(),
            max: MAX_SNIPPET_ENTRIES,
        });
    }
    for entry in &parsed.snippets {
        entry.validate()?;
    }
    Ok(parsed.snippets)
}

/// Escapes literal `«SNIP_` occurrences in `raw` using a marker guaranteed absent from `raw`.
fn escape_literal_sentinels(raw: &str) -> (String, Option<String>) {
    if !raw.contains(SENTINEL_PREFIX) {
        return (raw.to_owned(), None);
    }
    let mut marker = LITERAL_ESCAPE_BASE.to_owned();
    while raw.contains(&marker) {
        marker.push('_');
    }
    (raw.replace(SENTINEL_PREFIX, &marker), Some(marker))
}

/// Appends a non-payload segment, restoring escaped literal `«SNIP_` markers if present.
fn push_unescaped_segment(out: &mut String, segment: &str, escape_marker: Option<&str>) {
    if let Some(marker) = escape_marker {
        out.push_str(&segment.replace(marker, SENTINEL_PREFIX));
    } else {
        out.push_str(segment);
    }
}

/// Matches a sentinel key at the start of `slice` against the turn-local hydration table.
fn match_table_sentinel<'a>(
    slice: &str,
    table: &'a SnippetHydrationTable,
) -> Option<(usize, &'a str)> {
    for (key, payload) in &table.entries {
        if slice.starts_with(key.as_str()) {
            return Some((key.len(), payload.as_str()));
        }
    }
    None
}

/// Tokenizes `raw` into a lowercased, punctuation-stripped space-delimited word stream
/// while tracking exact UTF-8 byte spans in `raw`.
fn normalize_word_stream(raw: &str) -> (String, Vec<WordSpan>) {
    let mut norm = String::with_capacity(raw.len());
    let mut spans = Vec::new();
    let chars: Vec<(usize, char)> = raw.char_indices().collect();
    let mut i = 0usize;

    while i < chars.len() {
        if !chars[i].1.is_alphanumeric() {
            i += 1;
            continue;
        }
        let orig_start = chars[i].0;
        let mut word = String::new();
        let mut orig_end = orig_start + chars[i].1.len_utf8();

        while i < chars.len() {
            let (byte_idx, ch) = chars[i];
            if ch.is_alphanumeric() {
                for lower in ch.to_lowercase() {
                    word.push(lower);
                }
                orig_end = byte_idx + ch.len_utf8();
                i += 1;
            } else if matches!(ch, '\'' | '\u{2019}')
                && i + 1 < chars.len()
                && chars[i + 1].1.is_alphanumeric()
            {
                word.push('\'');
                orig_end = byte_idx + ch.len_utf8();
                i += 1;
            } else {
                break;
            }
        }

        if !word.is_empty() {
            if !norm.is_empty() {
                norm.push(' ');
            }
            let norm_start = norm.len();
            norm.push_str(&word);
            let norm_end = norm.len();
            spans.push(WordSpan {
                norm_start,
                norm_end,
                orig_start,
                orig_end,
            });
        }
    }

    (norm, spans)
}

/// Normalizes an entire utterance for Phase 1a standalone comparison by stripping
/// leading and trailing filled pauses and punctuation.
fn strip_standalone_edge_fillers(raw: &str) -> String {
    let (norm, _) = normalize_word_stream(raw);
    let mut words: Vec<&str> = norm.split_whitespace().collect();
    while words
        .first()
        .is_some_and(|w| STANDALONE_EDGE_FILLERS.contains(w))
    {
        words.remove(0);
    }
    while words
        .last()
        .is_some_and(|w| STANDALONE_EDGE_FILLERS.contains(w))
    {
        words.pop();
    }
    words.join(" ")
}

/// Finds non-overlapping `LeftmostLongest` matches honoring strict word boundaries.
fn find_word_boundary_matches(
    automaton: &AhoCorasick,
    norm: &str,
    spans: &[WordSpan],
) -> Vec<(usize, usize, usize)> {
    let bytes = norm.as_bytes();
    let mut results = Vec::new();
    let mut pos = 0usize;

    while pos < norm.len() {
        let Some(m) = automaton.find(Input::new(norm).span(pos..norm.len())) else {
            break;
        };
        let left_ok = m.start() == 0 || bytes[m.start() - 1] == b' ';
        let right_ok = m.end() == norm.len() || bytes[m.end()] == b' ';

        if left_ok && right_ok {
            if let (Some(first_tok), Some(last_tok)) = (
                spans.iter().find(|s| s.norm_start == m.start()),
                spans.iter().find(|s| s.norm_end == m.end()),
            ) {
                results.push((
                    first_tok.orig_start,
                    last_tok.orig_end,
                    m.pattern().as_usize(),
                ));
            }
            // Advance strictly past the matched span and trailing space.
            pos = m.end().saturating_add(1);
        } else {
            // Advance to the start of the next word strictly after `m.start()` so mid-word
            // false matches never shadow valid matches further right.
            match spans.iter().find(|s| s.norm_start > m.start()) {
                Some(next_word) => pos = next_word.norm_start,
                None => break,
            }
        }
    }

    results
}

/// Resolves strictly bounded local template variables (`{{date}}`, `{{iso_date}}`,
/// `{{branch}}`, `{{repo}}`, `{{active_file}}`).
/// Unknown or unset `{{...}}` tokens remain verbatim; never evaluates expressions or shell syntax.
fn expand_bounded_templates_with_context(
    payload: &str,
    clock: &dyn Clock,
    template_ctx: &SnippetTemplateContext,
) -> Zeroizing<String> {
    if !payload.contains("{{") {
        return Zeroizing::new(payload.to_owned());
    }
    let (year, month, day) = clock.today_ymd();
    let iso_date = format!("{year:04}-{month:02}-{day:02}");
    let month_name = MONTH_NAMES
        .get(usize::from(month.saturating_sub(1)))
        .copied()
        .unwrap_or("January");
    let human_date = format!("{month_name} {day}, {year:04}");
    let branch_val = template_ctx
        .branch
        .as_deref()
        .and_then(sanitize_template_value);
    let repo_val = template_ctx
        .repo
        .as_deref()
        .and_then(sanitize_template_value);
    let active_file_val = template_ctx
        .active_file
        .as_deref()
        .and_then(sanitize_template_value);

    let mut out = String::with_capacity(payload.len() + 16);
    let mut cursor = 0usize;
    while cursor < payload.len() {
        if let Some(rel) = payload[cursor..].find("{{") {
            let start = cursor + rel;
            out.push_str(&payload[cursor..start]);
            let rest = &payload[start..];
            if rest.starts_with("{{iso_date}}") {
                out.push_str(&iso_date);
                cursor = start + "{{iso_date}}".len();
            } else if rest.starts_with("{{date}}") {
                out.push_str(&human_date);
                cursor = start + "{{date}}".len();
            } else if rest.starts_with("{{branch}}")
                && let Some(ref branch) = branch_val
            {
                out.push_str(branch);
                cursor = start + "{{branch}}".len();
            } else if rest.starts_with("{{repo}}")
                && let Some(ref repo) = repo_val
            {
                out.push_str(repo);
                cursor = start + "{{repo}}".len();
            } else if rest.starts_with("{{active_file}}")
                && let Some(ref active_file) = active_file_val
            {
                out.push_str(active_file);
                cursor = start + "{{active_file}}".len();
            } else {
                out.push_str("{{");
                cursor = start + 2;
            }
        } else {
            out.push_str(&payload[cursor..]);
            break;
        }
    }
    Zeroizing::new(out)
}

/// Sanitizes a single-line dynamic template value (strips control chars, caps at 128 chars).
fn sanitize_template_value(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|ch| !ch.is_control())
        .take(128)
        .collect();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}
