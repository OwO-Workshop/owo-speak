//! Real-time pause-triggered clause formatter (`ProgressiveClauseFormatter`).
//!
//! Formats completed VAD pause clauses (`>= 250–320 ms`) on the fly while the user is still
//! speaking so filler words, stutters, ITN, and punctuation are already clean by hotkey release.
//! Holds back the most recent clause (`1-clause self-repair holdback`) so cross-clause verbal
//! repairs (`"meet Tuesday"` [pause] `"actually make that Wednesday"`) can rewrite the previous
//! clause before it is sealed, and deduplicates overlapping clause boundaries.

/// Maximum number of words checked for overlapping boundary deduplication between adjacent clauses.
const MAX_OVERLAP_WORDS: usize = 6;

/// Leading phrases signaling that a newly spoken clause repairs or retracts the immediately
/// preceding held-back clause across a short pause.
const CROSS_CLAUSE_REPAIR_PREFIXES: &[&str] = &[
    "actually",
    "no wait",
    "wait no",
    "wait,",
    "wait ",
    "i mean",
    "sorry",
    "scratch that",
    "never mind",
    "nevermind",
    "make that",
    "correction",
    "or rather",
    "rather,",
    "instead",
];

/// Stateful, pure-Rust streaming clause formatter with 1-clause self-repair holdback.
#[derive(Debug, Default, Clone)]
pub struct ProgressiveClauseFormatter {
    last_seen_seq: Option<u64>,
    ingested_raw_clauses: Vec<String>,
    sealed_segments: Vec<String>,
    pending_raw: Option<String>,
    pending_formatted: Option<String>,
}

impl ProgressiveClauseFormatter {
    /// Creates an empty progressive clause formatter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of non-empty pause clauses ingested so far.
    #[must_use]
    pub fn ingested_count(&self) -> usize {
        self.ingested_raw_clauses.len()
    }

    /// Returns the live formatted preview combining all sealed clauses plus the current
    /// held-back pending clause.
    #[must_use]
    pub fn current_preview(&self) -> String {
        let mut parts: Vec<&str> = self.sealed_segments.iter().map(String::as_str).collect();
        if let Some(pending) = self.pending_formatted.as_deref()
            && !pending.trim().is_empty()
        {
            parts.push(pending);
        }
        join_dedup_clauses(&parts)
    }

    /// Ingests one newly committed VAD pause clause (`seq`, `raw_clause`) in monotonic order.
    ///
    /// Returns `Some(updated_live_preview)` when the clause is newly accepted (triggering an
    /// immediate UI update), or `None` when `seq` was already seen or `raw_clause` is empty.
    pub fn push_clause<F>(&mut self, seq: u64, raw_clause: &str, mut format_fn: F) -> Option<String>
    where
        F: FnMut(&str) -> String,
    {
        if self.last_seen_seq.is_some_and(|prev| seq <= prev) {
            return None;
        }
        let trimmed = raw_clause.trim();
        if trimmed.is_empty() {
            return None;
        }

        self.last_seen_seq = Some(seq);
        self.ingested_raw_clauses.push(trimmed.to_owned());

        match self.pending_raw.take() {
            None => {
                let formatted = format_fn(trimmed).trim().to_owned();
                self.pending_raw = Some(trimmed.to_owned());
                self.pending_formatted = (!formatted.is_empty()).then_some(formatted);
            }
            Some(prev_raw) => {
                if is_cross_clause_repair(trimmed) {
                    let merged_raw = format!("{prev_raw} {trimmed}");
                    let merged_formatted = format_fn(&merged_raw).trim().to_owned();
                    self.pending_raw = Some(merged_raw);
                    self.pending_formatted =
                        (!merged_formatted.is_empty()).then_some(merged_formatted);
                } else {
                    if let Some(prev_fmt) = self.pending_formatted.take() {
                        self.push_sealed_segment(&prev_fmt);
                    }
                    let next_fmt = format_fn(trimmed).trim().to_owned();
                    self.pending_raw = Some(trimmed.to_owned());
                    self.pending_formatted = (!next_fmt.is_empty()).then_some(next_fmt);
                }
            }
        }

        Some(self.current_preview())
    }

    /// Finalizes the utterance on hotkey release given the full stitched ASR text from
    /// `ProgressiveAsrSession::finalize()`.
    ///
    /// - If zero pause clauses were ingested earlier, formats `full_raw` once directly.
    /// - If all clauses were already formatted during pauses (`remaining_tail` is empty), seals
    ///   the pending clause and returns immediately with **zero** additional cleanup passes.
    /// - Otherwise formats only the short remaining tail (merging with the 1 held-back clause
    ///   when the tail begins with a cross-clause self-repair cue).
    pub fn finalize_tail<F>(&mut self, full_raw: &str, mut format_fn: F) -> String
    where
        F: FnMut(&str) -> String,
    {
        let full_trimmed = full_raw.trim();
        if full_trimmed.is_empty() {
            if let Some(pending) = self.pending_formatted.take() {
                self.push_sealed_segment(&pending);
            }
            self.pending_raw = None;
            return join_dedup_clauses(
                &self
                    .sealed_segments
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
            );
        }

        if self.ingested_raw_clauses.is_empty() {
            return format_fn(full_trimmed).trim().to_owned();
        }

        let ingested_joined = self.ingested_raw_clauses.join(" ");
        let remaining_tail = strip_ingested_raw_prefix(full_trimmed, &ingested_joined);
        let tail_trimmed = remaining_tail.trim();

        if tail_trimmed.is_empty() {
            if let Some(pending) = self.pending_formatted.take() {
                self.push_sealed_segment(&pending);
            }
            self.pending_raw = None;
        } else {
            match self.pending_raw.take() {
                Some(prev_raw) if is_cross_clause_repair(tail_trimmed) => {
                    self.pending_formatted = None;
                    let merged_raw = format!("{prev_raw} {tail_trimmed}");
                    let merged_fmt = format_fn(&merged_raw).trim().to_owned();
                    self.push_sealed_segment(&merged_fmt);
                }
                _ => {
                    if let Some(prev_fmt) = self.pending_formatted.take() {
                        self.push_sealed_segment(&prev_fmt);
                    }
                    let tail_fmt = format_fn(tail_trimmed).trim().to_owned();
                    self.push_sealed_segment(&tail_fmt);
                }
            }
        }

        let refs: Vec<&str> = self.sealed_segments.iter().map(String::as_str).collect();
        join_dedup_clauses(&refs)
    }

    fn push_sealed_segment(&mut self, segment: &str) {
        let trimmed = segment.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(prev) = self.sealed_segments.last() {
            let deduped = strip_overlapping_prefix(prev, trimmed);
            if !deduped.is_empty() {
                self.sealed_segments.push(deduped);
            }
        } else {
            self.sealed_segments.push(trimmed.to_owned());
        }
    }
}

/// Returns `true` when `clause` opens with a verbal self-repair cue targeting the previous clause.
#[must_use]
pub fn is_cross_clause_repair(clause: &str) -> bool {
    let lower = clause
        .trim_start_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    for prefix in CROSS_CLAUSE_REPAIR_PREFIXES {
        if let Some(rest) = lower.strip_prefix(prefix)
            && (prefix.ends_with([' ', ','])
                || rest.is_empty()
                || rest.starts_with(|c: char| !c.is_alphanumeric()))
        {
            return true;
        }
    }
    false
}

/// Strips up to `MAX_OVERLAP_WORDS` case- and edge-punctuation-insensitive overlapping boundary
/// words from the start of `next` that already appeared at the end of `prev`.
#[must_use]
pub fn strip_overlapping_prefix(prev: &str, next: &str) -> String {
    let prev_words: Vec<&str> = prev.split_whitespace().collect();
    let next_words: Vec<&str> = next.split_whitespace().collect();
    if prev_words.is_empty() || next_words.is_empty() {
        return next.trim().to_owned();
    }

    let max_k = prev_words
        .len()
        .min(next_words.len())
        .min(MAX_OVERLAP_WORDS);
    for k in (1..=max_k).rev() {
        let tail = &prev_words[prev_words.len() - k..];
        let head = &next_words[..k];
        if tail
            .iter()
            .zip(head.iter())
            .all(|(a, b)| norm_word(a) == norm_word(b) && !norm_word(a).is_empty())
        {
            return next_words[k..].join(" ");
        }
    }

    next.trim().to_owned()
}

/// Joins formatted clause segments cleanly with boundary deduplication and proper spacing.
#[must_use]
pub fn join_dedup_clauses(segments: &[&str]) -> String {
    let mut out = String::new();
    for seg in segments {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(trimmed);
            continue;
        }
        let deduped = strip_overlapping_prefix(&out, trimmed);
        if deduped.is_empty() {
            continue;
        }
        if !out.ends_with('\n') && !deduped.starts_with('\n') {
            out.push(' ');
        }
        out.push_str(&deduped);
    }
    out
}

/// Strips the already-ingested raw ASR word prefix from `full_raw`, returning only the trailing
/// tail words that were not yet formatted during prior VAD pauses.
fn strip_ingested_raw_prefix(full_raw: &str, ingested_raw: &str) -> String {
    let full_words: Vec<&str> = full_raw.split_whitespace().collect();
    let ingested_words: Vec<&str> = ingested_raw.split_whitespace().collect();
    if ingested_words.is_empty() {
        return full_raw.trim().to_owned();
    }
    if full_words.is_empty() {
        return String::new();
    }

    // 1. Exact normalized prefix match.
    if full_words.len() >= ingested_words.len()
        && full_words[..ingested_words.len()]
            .iter()
            .zip(ingested_words.iter())
            .all(|(a, b)| norm_word(a) == norm_word(b))
    {
        return full_words[ingested_words.len()..].join(" ");
    }

    // 2. Shrinking multi-word trailing anchor match (k = min(4, len) down to 2) in case ASR
    //    revised punctuation, spacing, or an earlier word inside the ingested prefix.
    let max_anchor = ingested_words.len().min(4);
    for anchor_len in (2..=max_anchor).rev() {
        let anchor = &ingested_words[ingested_words.len() - anchor_len..];
        if full_words.len() >= anchor_len {
            for idx in (0..=full_words.len() - anchor_len).rev() {
                if full_words[idx..idx + anchor_len]
                    .iter()
                    .zip(anchor.iter())
                    .all(|(a, b)| norm_word(a) == norm_word(b))
                {
                    return full_words[idx + anchor_len..].join(" ");
                }
            }
        }
    }

    // 3. Single-word trailing anchor bounded near the expected prefix boundary so common words
    //    appearing later in the unformatted tail cannot swallow trailing speech.
    if let Some(last_ingested) = ingested_words.last() {
        let last_norm = norm_word(last_ingested);
        if !last_norm.is_empty() {
            let max_idx = ingested_words.len().min(full_words.len() - 1);
            for idx in (0..=max_idx).rev() {
                if norm_word(full_words[idx]) == last_norm {
                    return full_words[idx + 1..].join(" ");
                }
            }
        }
    }

    // 4. Boundary mismatch fallback: strip only the longest common normalized prefix rather than
    //    silently returning `""` and dropping unformatted trailing words.
    let common_prefix = full_words
        .iter()
        .zip(ingested_words.iter())
        .take_while(|(a, b)| norm_word(a) == norm_word(b))
        .count();
    full_words[common_prefix..].join(" ")
}

fn norm_word(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_clean(raw: &str) -> String {
        let mut s = raw
            .replace("um ", "")
            .replace("uh ", "")
            .replace("Um ", "")
            .replace("Uh ", "");
        if let Some(idx) = s.to_ascii_lowercase().find("actually make that ") {
            let replacement = s[idx + "actually make that ".len()..].trim();
            if let Some(before) = s[..idx].trim().rsplit_once(' ') {
                s = format!("{} {replacement}", before.0);
            }
        }
        let trimmed = s.trim();
        let mut chars = trimmed.chars();
        match chars.next() {
            None => String::new(),
            Some(first) => {
                let mut out = format!("{}{}", first.to_uppercase(), chars.as_str());
                if !out.ends_with(['.', '?', '!']) {
                    out.push('.');
                }
                out
            }
        }
    }

    #[test]
    fn multi_clause_pause_streaming_formats_on_the_fly_and_skips_rework_at_release() {
        let mut fmt = ProgressiveClauseFormatter::new();
        let mut calls = 0_usize;

        let p1 = fmt.push_clause(0, "um let's ship tomorrow", |s| {
            calls += 1;
            mock_clean(s)
        });
        assert_eq!(p1.as_deref(), Some("Let's ship tomorrow."));
        assert_eq!(calls, 1);

        // Duplicate seq is ignored idempotently.
        assert_eq!(
            fmt.push_clause(0, "um let's ship tomorrow", mock_clean),
            None
        );

        let p2 = fmt.push_clause(1, "uh bring the release notes", |s| {
            calls += 1;
            mock_clean(s)
        });
        assert_eq!(
            p2.as_deref(),
            Some("Let's ship tomorrow. Bring the release notes.")
        );
        assert_eq!(calls, 2);

        // Release with no extra trailing words executes ZERO extra cleanup passes!
        let final_out =
            fmt.finalize_tail("um let's ship tomorrow uh bring the release notes", |s| {
                calls += 1;
                mock_clean(s)
            });
        assert_eq!(final_out, "Let's ship tomorrow. Bring the release notes.");
        assert_eq!(calls, 2);
    }

    #[test]
    fn cross_clause_self_repair_rewrites_held_back_clause() {
        let mut fmt = ProgressiveClauseFormatter::new();

        let p1 = fmt.push_clause(0, "let's meet on Tuesday", mock_clean);
        assert_eq!(p1.as_deref(), Some("Let's meet on Tuesday."));

        // User pauses >= 280 ms and then says "actually make that Wednesday" -> rewrites pending!
        let p2 = fmt.push_clause(1, "actually make that Wednesday", mock_clean);
        assert_eq!(p2.as_deref(), Some("Let's meet on Wednesday."));

        // Release with final trailing tail formats only the new tail.
        let final_out = fmt.finalize_tail(
            "let's meet on Tuesday actually make that Wednesday at 3 PM",
            mock_clean,
        );
        assert_eq!(final_out, "Let's meet on Wednesday. At 3 PM.");
    }

    #[test]
    fn strip_overlapping_prefix_eliminates_duplicate_boundary_words() {
        assert_eq!(
            strip_overlapping_prefix("Meet on Tuesday.", "on Tuesday at 3 PM."),
            "at 3 PM."
        );
        assert_eq!(
            join_dedup_clauses(&["Deploy the build.", "the build works great."]),
            "Deploy the build. works great."
        );
    }

    #[test]
    fn single_shot_finalize_when_zero_pause_clauses_occurred() {
        let mut fmt = ProgressiveClauseFormatter::new();
        let out = fmt.finalize_tail("um quick single clause", mock_clean);
        assert_eq!(out, "Quick single clause.");
    }

    #[test]
    fn strip_ingested_raw_prefix_preserves_tail_on_boundary_mismatch() {
        // Shrinking multi-word anchor handles an earlier word revision inside the ingested prefix.
        assert_eq!(
            strip_ingested_raw_prefix("we should ship tomorrow at noon", "let's all ship tomorrow"),
            "at noon"
        );

        // Boundary word tokenization/contraction shift must NOT silently drop the trailing tail.
        assert_eq!(
            strip_ingested_raw_prefix("meet on tues day at three pm", "meet on tuesday"),
            "tues day at three pm"
        );

        // Complete divergence between ingested prefix and full transcript returns full_raw instead of "".
        assert_eq!(
            strip_ingested_raw_prefix("completely new tail words", "prior mismatched prefix"),
            "completely new tail words"
        );

        // End-to-end finalize_tail never silently drops trailing words when clause boundary shifts.
        let mut fmt = ProgressiveClauseFormatter::new();
        let _ = fmt.push_clause(0, "let's meet on tuesday", mock_clean);
        let final_out = fmt.finalize_tail("let's meet on tues day at 3 PM", mock_clean);
        assert!(
            final_out.contains("at 3 PM"),
            "finalize_tail dropped trailing tail on boundary mismatch: `{final_out}`"
        );
    }
}
