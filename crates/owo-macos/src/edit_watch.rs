//! Wispr-style local post-paste macOS Accessibility (AX) edit watcher.
//!
//! Built as a pure, clock-injected state machine ([`PostPasteEditWatcher`]) paired with a narrow
//! [`AxEditProbeBackend`] trait seam so every transition (`Accepted` incl. chat Send, `Reverted`
//! via `Cmd+Z`, `Edited`, `MajorRewrite`, terminal/secure-field skips, and immediate anchor
//! zeroization) is deterministically testable without live Accessibility IPC.

use std::fmt;
use std::time::Duration;

use owo_core::SensitiveText;
use owo_dictation::levenshtein;
use serde::{Deserialize, Serialize};
use zeroize::ZeroizeOnDrop;

use crate::context::AxQueryError;
use crate::injection::Sleeper;
use crate::security::{
    FocusSnapshot, SecuritySignals, evaluate_security_gate, is_password_manager_bundle,
    is_terminal_bundle,
};

/// Default delay after paste before capturing the initial AX anchor (`250 ms`).
pub const DEFAULT_ANCHOR_DELAY_MS: u64 = 250;
/// Maximum prefix/suffix characters retained strictly in RAM to anchor the pasted span.
pub const MAX_ANCHOR_CONTEXT_CHARS: usize = 32;
/// Maximum edited span length extracted during bounded AX sampling (`4,096` chars).
pub const MAX_OBSERVED_EDIT_CHARS: usize = 4_096;
/// Normalized edit-distance ratio above which an edit is classified as [`EditOutcome::MajorRewrite`].
const MAJOR_REWRITE_CHAR_DISTANCE_RATIO: f32 = 0.55;
/// Redaction sentinel emitted by `Debug` on sensitive text fields.
const REDACTED: &str = "[REDACTED]";

/// Known chat / messaging bundle identifiers where clearing the entire composer to empty
/// after a clean paste indicates the user pressed Enter/Send rather than `Cmd+Z` undo.
const CHAT_COMPOSER_BUNDLE_IDS: &[&str] = &[
    "com.tinyspeck.slackmacgap",
    "com.apple.MobileSMS",
    "com.hnc.Discord",
    "ru.keepcoder.Telegram",
    "net.whatsapp.WhatsApp",
    "com.microsoft.teams2",
    "com.microsoft.teams",
    "org.whispersystems.signal-desktop",
    "com.facebook.archon",
    "us.zoom.xos",
];

/// Returns `true` when `bundle_id` is a chat/messaging app whose composer clears on Send.
#[must_use]
pub fn is_chat_composer_bundle(bundle_id: &str) -> bool {
    let trimmed = bundle_id.trim();
    CHAT_COMPOSER_BUNDLE_IDS
        .iter()
        .any(|id| id.eq_ignore_ascii_case(trimmed))
}

/// Configuration for [`PostPasteEditWatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditWatchConfig {
    /// Delay after paste before capturing the initial anchor (`250 ms` default).
    pub anchor_delay_ms: u64,
    /// Bounded follow-up sample offsets from paste time in milliseconds (`[5_000, 15_000]`).
    pub sample_delays_ms: Vec<u64>,
    /// Additional user-configured bundle identifiers excluded from post-paste watching.
    pub excluded_bundles: Vec<String>,
}

impl Default for EditWatchConfig {
    fn default() -> Self {
        Self {
            anchor_delay_ms: DEFAULT_ANCHOR_DELAY_MS,
            sample_delays_ms: vec![5_000, 15_000],
            excluded_bundles: Vec::new(),
        }
    }
}

impl EditWatchConfig {
    /// Builds an [`EditWatchConfig`] from `FeedbackSettings` delay seconds and excluded bundles.
    #[must_use]
    pub fn from_feedback_settings(
        sample_delays_secs: &[u16],
        excluded_bundles: Vec<String>,
    ) -> Self {
        let sample_delays_ms = sample_delays_secs
            .iter()
            .map(|&s| u64::from(s).saturating_mul(1_000))
            .collect();
        Self {
            anchor_delay_ms: DEFAULT_ANCHOR_DELAY_MS,
            sample_delays_ms,
            excluded_bundles,
        }
    }
}

/// Reason post-paste AX edit observation was skipped or aborted fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EditWatchSkipReason {
    /// Terminal emulators are never watched via Accessibility.
    TerminalApp,
    /// Secure event input or `AXSecureTextField` active.
    SecureField,
    /// Target app is a known password manager.
    PasswordManager,
    /// Target app matched user-configured `excluded_bundles`.
    ExcludedBundle,
    /// Pasted text was empty.
    EmptyPastedText,
    /// No follow-up sample delays configured.
    NoSampleDelays,
    /// Target app did not expose readable AX text at the +250 ms anchor probe.
    AxUnavailable,
}

/// Single Accessibility probe snapshot returned by [`AxEditProbeBackend`].
#[derive(Default)]
pub struct AxEditProbeSnapshot {
    /// Result of macOS `IsSecureEventInputEnabled()`.
    pub secure_event_input_enabled: bool,
    /// Frontmost application bundle identifier.
    pub bundle_id: String,
    /// Frontmost application process identifier.
    pub pid: i32,
    /// Optional `CFHash` of the currently focused `AXUIElement`.
    pub focused_element_hash: Option<u64>,
    /// Optional `AXSubrole` of the currently focused element.
    pub focused_subrole: Option<String>,
    /// Current text value of the focused field (redacted in `Debug`, zeroized on drop).
    pub field_value: Option<SensitiveText>,
}

impl fmt::Debug for AxEditProbeSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AxEditProbeSnapshot")
            .field(
                "secure_event_input_enabled",
                &self.secure_event_input_enabled,
            )
            .field("bundle_id", &self.bundle_id)
            .field("pid", &self.pid)
            .field("focused_element_hash", &self.focused_element_hash)
            .field("focused_subrole", &self.focused_subrole)
            .field("field_value", &self.field_value.as_ref().map(|_| REDACTED))
            .finish()
    }
}

/// Platform seam (`PROG-038`) abstracting bounded post-paste Accessibility text reads.
pub trait AxEditProbeBackend {
    /// Queries the live frontmost focus security state and focused element's text value.
    fn probe_focused_text(
        &mut self,
        expected_pid: i32,
    ) -> Result<AxEditProbeSnapshot, AxQueryError>;
}

/// Final classification emitted by [`PostPasteEditWatcher`].
pub enum EditOutcome {
    /// Watcher skipped or aborted before completion (zero edits recorded).
    Skipped(EditWatchSkipReason),
    /// Pasted text remained intact (or chat composer cleared on Send).
    Accepted {
        /// Elapsed milliseconds since paste when accepted.
        observed_after_ms: u64,
        /// `true` when inferred from a chat app composer clearing to empty (Enter/Send).
        chat_sent: bool,
    },
    /// User undid/removed the pasted text (e.g. `Cmd+Z`).
    Reverted {
        /// Elapsed milliseconds since paste when revert was observed.
        observed_after_ms: u64,
    },
    /// User made targeted corrections to the pasted span.
    Edited {
        /// Observed corrected span (redacted in `Debug`, zeroized on drop).
        edited_text: SensitiveText,
        /// Elapsed milliseconds since paste when the final edit was observed.
        observed_after_ms: u64,
    },
    /// User heavily rewrote the pasted span.
    MajorRewrite {
        /// Observed rewritten span (redacted in `Debug`, zeroized on drop).
        edited_text: SensitiveText,
        /// Elapsed milliseconds since paste when the rewrite was observed.
        observed_after_ms: u64,
    },
}

impl ZeroizeOnDrop for EditOutcome {}

impl fmt::Debug for EditOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Skipped(reason) => f.debug_tuple("Skipped").field(reason).finish(),
            Self::Accepted {
                observed_after_ms,
                chat_sent,
            } => f
                .debug_struct("Accepted")
                .field("observed_after_ms", observed_after_ms)
                .field("chat_sent", chat_sent)
                .finish(),
            Self::Reverted { observed_after_ms } => f
                .debug_struct("Reverted")
                .field("observed_after_ms", observed_after_ms)
                .finish(),
            Self::Edited {
                observed_after_ms, ..
            } => f
                .debug_struct("Edited")
                .field("edited_text", &REDACTED)
                .field("observed_after_ms", observed_after_ms)
                .finish(),
            Self::MajorRewrite {
                observed_after_ms, ..
            } => f
                .debug_struct("MajorRewrite")
                .field("edited_text", &REDACTED)
                .field("observed_after_ms", observed_after_ms)
                .finish(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WatcherPhase {
    AwaitAnchor,
    Sampling { next_sample_idx: usize },
    Finished,
}

/// Pure, clock-injected post-paste AX edit watcher state machine.
///
/// Holds transient in-memory anchor buffers (`pasted_text`, bounded `prefix`/`suffix`) strictly
/// inside [`SensitiveText`] wrappers and immediately wipes/drops all anchor buffers upon
/// completion or cancellation.
pub struct PostPasteEditWatcher {
    paste_time_ms: u64,
    target_focus: FocusSnapshot,
    config: EditWatchConfig,
    phase: WatcherPhase,
    immediate_skip: Option<EditWatchSkipReason>,
    // Sensitive transient anchor buffers — zeroized immediately on completion/cancellation.
    pasted_text: Option<SensitiveText>,
    anchor_prefix: Option<SensitiveText>,
    anchor_suffix: Option<SensitiveText>,
    anchor_element_hash: Option<u64>,
    had_pre_paste_context: bool,
    latest_edit: Option<(SensitiveText, u64, bool)>, // (span, observed_after_ms, is_major)
}

impl PostPasteEditWatcher {
    /// Starts a post-paste edit watch session after verifying terminal, secure-field,
    /// password-manager, and user exclusion gates fail-closed.
    #[must_use]
    pub fn start(
        paste_time_ms: u64,
        pasted_text: &str,
        focus: &FocusSnapshot,
        focused_subrole: Option<&str>,
        config: EditWatchConfig,
    ) -> Self {
        let skip_reason = if pasted_text.trim().is_empty() {
            Some(EditWatchSkipReason::EmptyPastedText)
        } else if config.sample_delays_ms.is_empty() {
            Some(EditWatchSkipReason::NoSampleDelays)
        } else if is_terminal_bundle(&focus.bundle_id) {
            Some(EditWatchSkipReason::TerminalApp)
        } else if focused_subrole == Some(crate::security::AX_SECURE_TEXT_FIELD_SUBROLE) {
            Some(EditWatchSkipReason::SecureField)
        } else if is_password_manager_bundle(&focus.bundle_id, &[]) {
            Some(EditWatchSkipReason::PasswordManager)
        } else if config
            .excluded_bundles
            .iter()
            .any(|b| b.trim().eq_ignore_ascii_case(focus.bundle_id.trim()))
        {
            Some(EditWatchSkipReason::ExcludedBundle)
        } else {
            None
        };

        if let Some(reason) = skip_reason {
            return Self {
                paste_time_ms,
                target_focus: focus.clone(),
                config,
                phase: WatcherPhase::Finished,
                immediate_skip: Some(reason),
                pasted_text: None,
                anchor_prefix: None,
                anchor_suffix: None,
                anchor_element_hash: None,
                had_pre_paste_context: false,
                latest_edit: None,
            };
        }

        Self {
            paste_time_ms,
            target_focus: focus.clone(),
            config,
            phase: WatcherPhase::AwaitAnchor,
            immediate_skip: None,
            pasted_text: Some(SensitiveText::new(pasted_text.to_owned())),
            anchor_prefix: None,
            anchor_suffix: None,
            anchor_element_hash: focus.focused_element_hash,
            had_pre_paste_context: false,
            latest_edit: None,
        }
    }

    /// Returns `true` once the watcher has emitted or locked in a terminal state.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self.phase, WatcherPhase::Finished)
    }

    /// Returns `true` if any in-memory anchor or text buffers are still resident in RAM.
    ///
    /// Guaranteed to return `false` immediately after completion or [`Self::cancel`].
    #[must_use]
    pub fn has_live_anchor_buffers(&self) -> bool {
        self.pasted_text.is_some()
            || self.anchor_prefix.is_some()
            || self.anchor_suffix.is_some()
            || self.latest_edit.is_some()
    }

    /// Returns the next monotonic millisecond timestamp when [`Self::step`] should poll `backend`,
    /// or `None` when finished.
    #[must_use]
    pub fn next_poll_at_ms(&self) -> Option<u64> {
        match self.phase {
            WatcherPhase::AwaitAnchor => Some(
                self.paste_time_ms
                    .saturating_add(self.config.anchor_delay_ms),
            ),
            WatcherPhase::Sampling { next_sample_idx } => self
                .config
                .sample_delays_ms
                .get(next_sample_idx)
                .map(|&delay| self.paste_time_ms.saturating_add(delay)),
            WatcherPhase::Finished => None,
        }
    }

    /// Immediately cancels observation and zeroizes all in-memory anchor buffers.
    pub fn cancel(&mut self) {
        self.phase = WatcherPhase::Finished;
        self.immediate_skip = None;
        self.zeroize_and_clear_buffers();
    }

    /// Advances the watcher at monotonic timestamp `now_ms`.
    ///
    /// Returns `Some(EditOutcome)` when a terminal outcome is reached (with all anchor buffers
    /// already zeroized), or `None` when waiting for the next scheduled sample.
    pub fn step<B: AxEditProbeBackend>(
        &mut self,
        now_ms: u64,
        backend: &mut B,
    ) -> Option<EditOutcome> {
        if let Some(reason) = self.immediate_skip.take() {
            self.zeroize_and_clear_buffers();
            return Some(EditOutcome::Skipped(reason));
        }
        let due_ms = self.next_poll_at_ms()?;
        if now_ms < due_ms {
            return None;
        }

        let elapsed_ms = now_ms.saturating_sub(self.paste_time_ms);

        let snapshot = match backend.probe_focused_text(self.target_focus.pid) {
            Ok(snap) => snap,
            Err(_) => {
                return Some(self.finish_on_probe_unavailable(elapsed_ms));
            }
        };

        // Fail-closed security re-check on EVERY probe sample.
        let sec = SecuritySignals {
            secure_event_input_enabled: snapshot.secure_event_input_enabled,
            focused_subrole: snapshot.focused_subrole.clone(),
            bundle_id: snapshot.bundle_id.clone(),
        };
        if let Err(abort) = evaluate_security_gate(&sec, &self.config.excluded_bundles) {
            let reason = match abort {
                crate::error::ContextAbort::SecureEventInput
                | crate::error::ContextAbort::SecureTextField => EditWatchSkipReason::SecureField,
                crate::error::ContextAbort::PasswordManager => EditWatchSkipReason::PasswordManager,
            };
            self.finish_with_clear();
            return Some(EditOutcome::Skipped(reason));
        }

        match self.phase {
            WatcherPhase::AwaitAnchor => self.handle_anchor_probe(snapshot, elapsed_ms),
            WatcherPhase::Sampling { next_sample_idx } => {
                self.handle_sample_probe(snapshot, elapsed_ms, next_sample_idx)
            }
            WatcherPhase::Finished => None,
        }
    }

    /// Executes the full bounded watch schedule synchronously using `sleeper` (intended for the
    /// off-critical-path background feedback thread or deterministic simulation tests).
    pub fn run_blocking<B: AxEditProbeBackend, S: Sleeper>(
        mut self,
        backend: &mut B,
        sleeper: &mut S,
    ) -> EditOutcome {
        if let Some(reason) = self.immediate_skip.take() {
            self.zeroize_and_clear_buffers();
            return EditOutcome::Skipped(reason);
        }
        let mut cursor_ms = self.paste_time_ms;
        while let Some(next_ms) = self.next_poll_at_ms() {
            let wait_ms = next_ms.saturating_sub(cursor_ms);
            if wait_ms > 0 {
                sleeper.sleep(Duration::from_millis(wait_ms));
            }
            cursor_ms = next_ms;
            if let Some(outcome) = self.step(cursor_ms, backend) {
                return outcome;
            }
        }
        self.zeroize_and_clear_buffers();
        EditOutcome::Skipped(EditWatchSkipReason::AxUnavailable)
    }

    fn handle_anchor_probe(
        &mut self,
        snapshot: AxEditProbeSnapshot,
        elapsed_ms: u64,
    ) -> Option<EditOutcome> {
        // If focus already left the target app before +250 ms, skip cleanly.
        if !self.matches_target_app(&snapshot) {
            self.finish_with_clear();
            return Some(EditOutcome::Accepted {
                observed_after_ms: elapsed_ms,
                chat_sent: false,
            });
        }

        let Some(field) = snapshot.field_value.as_ref() else {
            self.finish_with_clear();
            return Some(EditOutcome::Skipped(EditWatchSkipReason::AxUnavailable));
        };
        let Some(pasted) = self.pasted_text.as_ref() else {
            self.finish_with_clear();
            return Some(EditOutcome::Skipped(EditWatchSkipReason::EmptyPastedText));
        };

        let field_str = field.expose();
        let pasted_str = pasted.expose();

        // Locate the pasted text inside the field to record tiny prefix/suffix anchors only.
        if let Some(idx) = field_str.rfind(pasted_str) {
            let before = &field_str[..idx];
            let after = &field_str[idx + pasted_str.len()..];
            let prefix = tail_chars(before, MAX_ANCHOR_CONTEXT_CHARS);
            let suffix = head_chars(after, MAX_ANCHOR_CONTEXT_CHARS);
            self.had_pre_paste_context = !prefix.is_empty() || !suffix.is_empty();
            self.anchor_prefix = (!prefix.is_empty()).then(|| SensitiveText::new(prefix));
            self.anchor_suffix = (!suffix.is_empty()).then(|| SensitiveText::new(suffix));
            self.anchor_element_hash = snapshot.focused_element_hash.or(self.anchor_element_hash);
            self.phase = WatcherPhase::Sampling { next_sample_idx: 0 };
            None
        } else if field_str.trim().is_empty() && is_chat_composer_bundle(&snapshot.bundle_id) {
            // Ultra-fast chat Send within 250 ms of paste.
            self.finish_with_clear();
            Some(EditOutcome::Accepted {
                observed_after_ms: elapsed_ms,
                chat_sent: true,
            })
        } else {
            // Could not anchor pasted span in target AX tree (e.g. non-standard canvas editor).
            self.finish_with_clear();
            Some(EditOutcome::Skipped(EditWatchSkipReason::AxUnavailable))
        }
    }

    fn handle_sample_probe(
        &mut self,
        snapshot: AxEditProbeSnapshot,
        elapsed_ms: u64,
        sample_idx: usize,
    ) -> Option<EditOutcome> {
        let is_last_sample = sample_idx + 1 >= self.config.sample_delays_ms.len();

        // Focus shifted to a different app or different element -> user finished with this field.
        if !self.matches_target_element(&snapshot) {
            return Some(self.finalize_from_latest_or_accepted(elapsed_ms, false));
        }

        let Some(field) = snapshot.field_value.as_ref() else {
            return Some(self.finalize_from_latest_or_accepted(elapsed_ms, false));
        };
        let Some(pasted) = self.pasted_text.as_ref() else {
            self.finish_with_clear();
            return Some(EditOutcome::Skipped(EditWatchSkipReason::EmptyPastedText));
        };

        let field_str = field.expose();
        let pasted_str = pasted.expose();
        let prefix = self
            .anchor_prefix
            .as_ref()
            .map_or("", SensitiveText::expose);
        let suffix = self
            .anchor_suffix
            .as_ref()
            .map_or("", SensitiveText::expose);

        // 1. Composer completely cleared to empty.
        if field_str.trim().is_empty() {
            if is_chat_composer_bundle(&self.target_focus.bundle_id) {
                self.finish_with_clear();
                return Some(EditOutcome::Accepted {
                    observed_after_ms: elapsed_ms,
                    chat_sent: true,
                });
            }
            self.finish_with_clear();
            return Some(EditOutcome::Reverted {
                observed_after_ms: elapsed_ms,
            });
        }

        // 2. Extract the current span bounded by our prefix/suffix anchors.
        let extracted_span = extract_anchored_span(field_str, prefix, suffix, pasted_str);

        // 3. Exact revert (`Cmd+Z`): span between prefix and suffix disappeared cleanly.
        if extracted_span.trim().is_empty() {
            self.finish_with_clear();
            return Some(EditOutcome::Reverted {
                observed_after_ms: elapsed_ms,
            });
        }

        // 4. Unchanged (or only extended cleanly after the pasted span).
        if extracted_span == pasted_str
            || (suffix.is_empty()
                && extracted_span.starts_with(pasted_str)
                && is_clean_continuation(extracted_span, pasted_str))
        {
            if is_last_sample {
                return Some(self.finalize_from_latest_or_accepted(elapsed_ms, false));
            }
            self.phase = WatcherPhase::Sampling {
                next_sample_idx: sample_idx + 1,
            };
            return None;
        }

        // 5. User edited the pasted span: classify Targeted Edit vs Major Rewrite.
        let capped_span: String = extracted_span
            .chars()
            .take(MAX_OBSERVED_EDIT_CHARS)
            .collect();
        let is_major = classify_is_major_rewrite(pasted_str, &capped_span);
        self.latest_edit = Some((SensitiveText::new(capped_span), elapsed_ms, is_major));

        if is_last_sample {
            Some(self.finalize_from_latest_or_accepted(elapsed_ms, false))
        } else {
            self.phase = WatcherPhase::Sampling {
                next_sample_idx: sample_idx + 1,
            };
            None
        }
    }

    fn matches_target_app(&self, snapshot: &AxEditProbeSnapshot) -> bool {
        snapshot.pid == self.target_focus.pid
            && snapshot
                .bundle_id
                .eq_ignore_ascii_case(&self.target_focus.bundle_id)
    }

    fn matches_target_element(&self, snapshot: &AxEditProbeSnapshot) -> bool {
        if !self.matches_target_app(snapshot) {
            return false;
        }
        match (self.anchor_element_hash, snapshot.focused_element_hash) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => true,
        }
    }

    fn finish_on_probe_unavailable(&mut self, elapsed_ms: u64) -> EditOutcome {
        match self.phase {
            WatcherPhase::AwaitAnchor => {
                self.finish_with_clear();
                EditOutcome::Skipped(EditWatchSkipReason::AxUnavailable)
            }
            WatcherPhase::Sampling { .. } | WatcherPhase::Finished => {
                self.finalize_from_latest_or_accepted(elapsed_ms, false)
            }
        }
    }

    fn finalize_from_latest_or_accepted(
        &mut self,
        elapsed_ms: u64,
        chat_sent: bool,
    ) -> EditOutcome {
        let latest = self.latest_edit.take();
        self.finish_with_clear();
        match latest {
            Some((edited_text, edit_ms, true)) => EditOutcome::MajorRewrite {
                edited_text,
                observed_after_ms: edit_ms,
            },
            Some((edited_text, edit_ms, false)) => EditOutcome::Edited {
                edited_text,
                observed_after_ms: edit_ms,
            },
            None => EditOutcome::Accepted {
                observed_after_ms: elapsed_ms,
                chat_sent,
            },
        }
    }

    fn finish_with_clear(&mut self) {
        self.phase = WatcherPhase::Finished;
        self.zeroize_and_clear_buffers();
    }

    fn zeroize_and_clear_buffers(&mut self) {
        // Dropping `SensitiveText` invokes volatile `ZeroizeOnDrop` immediately.
        drop(self.pasted_text.take());
        drop(self.anchor_prefix.take());
        drop(self.anchor_suffix.take());
        drop(self.latest_edit.take());
    }
}

impl Drop for PostPasteEditWatcher {
    fn drop(&mut self) {
        self.zeroize_and_clear_buffers();
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    let skip = count.saturating_sub(max_chars);
    s.chars().skip(skip).collect()
}

fn head_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

/// Extracts the edited region corresponding to the original pasted span using the stored
/// prefix/suffix anchors.
fn extract_anchored_span<'a>(
    field: &'a str,
    prefix: &str,
    suffix: &str,
    pasted: &'a str,
) -> &'a str {
    let after_prefix = if prefix.is_empty() {
        field
    } else if let Some(p_idx) = field.find(prefix) {
        &field[p_idx + prefix.len()..]
    } else {
        field
    };

    if suffix.is_empty() {
        after_prefix
    } else if let Some(s_idx) = after_prefix.rfind(suffix) {
        &after_prefix[..s_idx]
    } else if after_prefix.contains(pasted) {
        pasted
    } else {
        after_prefix
    }
}

/// Returns `true` when `current` starts with `pasted` followed by a whitespace/newline boundary,
/// meaning the user kept the dictation intact and simply continued typing afterward.
fn is_clean_continuation(current: &str, pasted: &str) -> bool {
    let Some(rest) = current.strip_prefix(pasted) else {
        return false;
    };
    rest.is_empty()
        || rest
            .chars()
            .next()
            .is_some_and(|ch| ch.is_whitespace() || matches!(ch, '.' | ',' | '!' | '?'))
}

/// Classifies whether `edited` is a substantial rewrite of `pasted` rather than targeted fixes.
fn classify_is_major_rewrite(pasted: &str, edited: &str) -> bool {
    let p_norm = pasted.trim().to_ascii_lowercase();
    let e_norm = edited.trim().to_ascii_lowercase();
    let max_chars = p_norm.chars().count().max(e_norm.chars().count()).max(1);
    let char_dist = levenshtein(&p_norm, &e_norm);
    let char_ratio = char_dist as f32 / max_chars as f32;
    if char_ratio > MAJOR_REWRITE_CHAR_DISTANCE_RATIO {
        return true;
    }

    let p_words: Vec<&str> = p_norm.split_whitespace().collect();
    let e_words: Vec<&str> = e_norm.split_whitespace().collect();
    if p_words.is_empty() || e_words.is_empty() {
        return true;
    }
    let shared_words = p_words.iter().filter(|w| e_words.contains(w)).count();
    let overlap = shared_words as f32 / p_words.len().max(e_words.len()) as f32;
    overlap < 0.35 && char_ratio > 0.40
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    struct ScriptedAxBackend {
        responses: VecDeque<Result<AxEditProbeSnapshot, AxQueryError>>,
    }

    impl ScriptedAxBackend {
        fn new(responses: Vec<Result<AxEditProbeSnapshot, AxQueryError>>) -> Self {
            Self {
                responses: responses.into(),
            }
        }
    }

    impl AxEditProbeBackend for ScriptedAxBackend {
        fn probe_focused_text(
            &mut self,
            _expected_pid: i32,
        ) -> Result<AxEditProbeSnapshot, AxQueryError> {
            self.responses
                .pop_front()
                .unwrap_or(Err(AxQueryError::CannotComplete))
        }
    }

    struct NoopSleeper {
        slept_ms: Vec<u64>,
    }

    impl NoopSleeper {
        fn new() -> Self {
            Self {
                slept_ms: Vec::new(),
            }
        }
    }

    impl Sleeper for NoopSleeper {
        fn sleep(&mut self, duration: Duration) {
            self.slept_ms
                .push(u64::try_from(duration.as_millis()).unwrap_or(u64::MAX));
        }
    }

    fn focus(bundle_id: &str, pid: i32, elem_hash: u64) -> FocusSnapshot {
        FocusSnapshot {
            bundle_id: bundle_id.to_owned(),
            pid,
            focused_element_hash: Some(elem_hash),
            focused_window_hash: Some(100),
        }
    }

    fn snap(bundle_id: &str, pid: i32, elem_hash: u64, value: &str) -> AxEditProbeSnapshot {
        AxEditProbeSnapshot {
            secure_event_input_enabled: false,
            bundle_id: bundle_id.to_owned(),
            pid,
            focused_element_hash: Some(elem_hash),
            focused_subrole: Some("AXTextArea".to_owned()),
            field_value: Some(SensitiveText::new(value.to_owned())),
        }
    }

    #[test]
    fn skips_terminal_secure_field_password_manager_and_zeroizes_immediately() {
        let cfg = EditWatchConfig::default();

        // Terminal app
        let mut term = PostPasteEditWatcher::start(
            1_000,
            "git status",
            &focus("com.apple.Terminal", 10, 1),
            None,
            cfg.clone(),
        );
        assert!(term.is_finished());
        assert!(!term.has_live_anchor_buffers());
        let mut empty_backend = ScriptedAxBackend::new(vec![]);
        assert!(matches!(
            term.step(1_250, &mut empty_backend),
            Some(EditOutcome::Skipped(EditWatchSkipReason::TerminalApp))
        ));

        // Secure field
        let mut sec = PostPasteEditWatcher::start(
            1_000,
            "secret",
            &focus("com.apple.Notes", 20, 2),
            Some("AXSecureTextField"),
            cfg.clone(),
        );
        assert!(sec.is_finished());
        assert!(!sec.has_live_anchor_buffers());
        assert!(matches!(
            sec.step(1_250, &mut empty_backend),
            Some(EditOutcome::Skipped(EditWatchSkipReason::SecureField))
        ));

        // Password manager
        let mut pm = PostPasteEditWatcher::start(
            1_000,
            "hello",
            &focus("com.1password.1password", 30, 3),
            None,
            cfg,
        );
        assert!(pm.is_finished());
        assert!(!pm.has_live_anchor_buffers());
        assert!(matches!(
            pm.step(1_250, &mut empty_backend),
            Some(EditOutcome::Skipped(EditWatchSkipReason::PasswordManager))
        ));
    }

    #[test]
    fn classifies_accepted_unchanged_and_chat_send() {
        let cfg = EditWatchConfig::default();

        // 1. Accepted unchanged across +250 ms, +5 s, +15 s in Notes.
        let notes = focus("com.apple.Notes", 42, 777);
        let mut watcher =
            PostPasteEditWatcher::start(1_000, "Ship it today.", &notes, None, cfg.clone());
        assert!(watcher.has_live_anchor_buffers());
        assert_eq!(watcher.next_poll_at_ms(), Some(1_250));

        let mut backend = ScriptedAxBackend::new(vec![
            Ok(snap("com.apple.Notes", 42, 777, "Prefix: Ship it today.")),
            Ok(snap("com.apple.Notes", 42, 777, "Prefix: Ship it today.")),
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Prefix: Ship it today. More notes.",
            )),
        ]);

        assert!(watcher.step(1_250, &mut backend).is_none());
        assert_eq!(watcher.next_poll_at_ms(), Some(6_000));
        assert!(watcher.step(6_000, &mut backend).is_none());
        assert_eq!(watcher.next_poll_at_ms(), Some(16_000));

        let outcome = watcher.step(16_000, &mut backend);
        assert!(matches!(
            outcome,
            Some(EditOutcome::Accepted {
                observed_after_ms: 15_000,
                chat_sent: false
            })
        ));
        assert!(watcher.is_finished());
        assert!(!watcher.has_live_anchor_buffers());

        // 2. Chat Send (composer cleared to empty in Slack).
        let slack = focus("com.tinyspeck.slackmacgap", 99, 888);
        let watcher = PostPasteEditWatcher::start(2_000, "On my way!", &slack, None, cfg);
        let mut slack_backend = ScriptedAxBackend::new(vec![
            Ok(snap("com.tinyspeck.slackmacgap", 99, 888, "On my way!")),
            Ok(snap("com.tinyspeck.slackmacgap", 99, 888, "")),
        ]);
        let mut sleeper = NoopSleeper::new();
        let outcome = watcher.run_blocking(&mut slack_backend, &mut sleeper);
        assert!(matches!(
            outcome,
            EditOutcome::Accepted {
                observed_after_ms: 5_000,
                chat_sent: true
            }
        ));
        assert_eq!(sleeper.slept_ms, vec![250, 4_750]);
    }

    #[test]
    fn classifies_reverted_cmd_z_edited_and_major_rewrite_with_immediate_zeroization() {
        let cfg = EditWatchConfig::default();
        let notes = focus("com.apple.Notes", 42, 777);

        // 1. Reverted (Cmd+Z restores field back to pre-paste prefix).
        let mut rev = PostPasteEditWatcher::start(0, "wrong text", &notes, None, cfg.clone());
        let mut rev_backend = ScriptedAxBackend::new(vec![
            Ok(snap("com.apple.Notes", 42, 777, "Intro: wrong text")),
            Ok(snap("com.apple.Notes", 42, 777, "Intro: ")),
        ]);
        assert!(rev.step(250, &mut rev_backend).is_none());
        let rev_outcome = rev.step(5_000, &mut rev_backend);
        assert!(matches!(
            rev_outcome,
            Some(EditOutcome::Reverted {
                observed_after_ms: 5_000
            })
        ));
        assert!(!rev.has_live_anchor_buffers());

        // 2. Targeted Edit ("surd" -> "serde").
        let mut edited = PostPasteEditWatcher::start(
            0,
            "We added surd to the workspace.",
            &notes,
            None,
            cfg.clone(),
        );
        let mut edit_backend = ScriptedAxBackend::new(vec![
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Notes: We added surd to the workspace.",
            )),
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Notes: We added serde to the workspace.",
            )),
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Notes: We added serde to the workspace.",
            )),
        ]);
        assert!(edited.step(250, &mut edit_backend).is_none());
        assert!(edited.step(5_000, &mut edit_backend).is_none());
        let edit_outcome = edited.step(15_000, &mut edit_backend);
        assert!(matches!(
            &edit_outcome,
            Some(EditOutcome::Edited {
                edited_text,
                observed_after_ms: 15_000,
            }) if edited_text.expose() == "We added serde to the workspace."
        ));
        assert!(!edited.has_live_anchor_buffers());

        // 3. Major Rewrite (completely different sentence).
        let mut major = PostPasteEditWatcher::start(
            0,
            "Let us schedule the design review for Monday morning.",
            &notes,
            None,
            cfg.clone(),
        );
        let mut major_backend = ScriptedAxBackend::new(vec![
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Let us schedule the design review for Monday morning.",
            )),
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Cancelling the sprint completely due to outage.",
            )),
            Ok(snap(
                "com.apple.Notes",
                42,
                777,
                "Cancelling the sprint completely due to outage.",
            )),
        ]);
        assert!(major.step(250, &mut major_backend).is_none());
        assert!(major.step(5_000, &mut major_backend).is_none());
        assert!(matches!(
            major.step(15_000, &mut major_backend),
            Some(EditOutcome::MajorRewrite { .. })
        ));
        assert!(!major.has_live_anchor_buffers());

        // 4. Explicit cancel zeroizes anchor buffers immediately.
        let mut cancelled = PostPasteEditWatcher::start(0, "draft", &notes, None, cfg);
        assert!(cancelled.has_live_anchor_buffers());
        cancelled.cancel();
        assert!(cancelled.is_finished());
        assert!(!cancelled.has_live_anchor_buffers());
    }
}
