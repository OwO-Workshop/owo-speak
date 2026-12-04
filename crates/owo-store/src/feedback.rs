//! AEAD-encrypted local dogfood Feedback Vault (`FeedbackStore<K>`).
//!
//! Rooted at `~/Library/Application Support/owo-speak/feedback/` (`0700` dirs, `0600` files):
//! - `index.enc` — encrypted metadata index of stored feedback traces
//! - `dict-candidates.enc` — encrypted auto-dictionary candidate ledger
//! - `traces/<id>.owof` — encrypted per-dictation trace record (zero surrounding text, zero hydrated snippets)
//! - `audio/<id>.owoa` — optional encrypted deflate-compressed PCM16 audio (`<= 60 s` hard cap)
//! - `telemetry.enc` — encrypted local aggregate counters (Auto-Paste Success Rate, post-paste outcomes)
//! - `eval_history.enc` — encrypted local eval run history
//!
//! Uses isolated Keychain key `feedback-master-key-v1` ([`owo_core::KeychainKeyProvider::default_feedback`])
//! so [`FeedbackStore::purge`] executes Tier-2 crypto-shredding without touching normal transcripts.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use owo_core::{
    AppContext, FeedbackSettings, KeyProvider, MAX_APP_IDENTIFIER_CHARS, OwoError, ToneProfile,
    atomic_write_private, decrypt_record, encrypt_record, ensure_private_dir, read_bounded_private,
    validate_safe_subpath,
};
use owo_dictation::{
    DICT_CANDIDATE_LEDGER_VERSION, DictCandidateLedger, LearnedCorrection, PromotionOutcome,
    merge_into_dictionary,
};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{StoreError, StoreResult};
use crate::model::{validate_non_tmp_dir, validate_transcript_id};
use crate::store::default_app_support_dir;
use crate::vocab::{VocabLoadMode, load_dictionary, save_dictionary_encrypted};

/// Encrypted feedback index filename (`index.enc`).
pub const FEEDBACK_INDEX_FILENAME: &str = "index.enc";
/// Encrypted dictionary candidate ledger filename (`dict-candidates.enc`).
pub const DICT_CANDIDATES_FILENAME: &str = "dict-candidates.enc";
/// Encrypted local telemetry summary filename (`telemetry.enc`).
pub const FEEDBACK_TELEMETRY_FILENAME: &str = "telemetry.enc";
/// Encrypted local eval history filename (`eval_history.enc`).
pub const EVAL_HISTORY_FILENAME: &str = "eval_history.enc";
/// Subdirectory holding encrypted `<id>.owof` trace files.
pub const FEEDBACK_TRACES_DIR: &str = "traces";
/// Subdirectory holding optional encrypted `<id>.owoa` audio files.
pub const FEEDBACK_AUDIO_DIR: &str = "audio";
/// File extension for encrypted feedback trace payloads (`<id>.owof`).
pub const FEEDBACK_TRACE_EXTENSION: &str = "owof";
/// File extension for encrypted compressed PCM16 audio payloads (`<id>.owoa`).
pub const FEEDBACK_AUDIO_EXTENSION: &str = "owoa";

/// Schema version for feedback index, traces, telemetry, and eval history payloads.
pub const FEEDBACK_SCHEMA_VERSION: u16 = 1;
/// Hard cap on stored opt-in feedback audio duration in seconds (`60 s`).
pub const MAX_FEEDBACK_AUDIO_SECS: usize = 60;
/// Canonical sample rate for feedback PCM16 audio (`16 kHz`).
pub const FEEDBACK_AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
/// Hard cap on stored PCM16 samples at 16 kHz (`60 s * 16_000 Hz = 960_000` samples).
pub const MAX_FEEDBACK_AUDIO_SAMPLES: usize =
    MAX_FEEDBACK_AUDIO_SECS * (FEEDBACK_AUDIO_SAMPLE_RATE_HZ as usize);
/// Maximum accepted encrypted trace file size on read (1 MiB).
pub const MAX_FEEDBACK_TRACE_FILE_BYTES: u64 = 1024 * 1024;
/// Maximum accepted encrypted audio file size on read (4 MiB).
pub const MAX_FEEDBACK_AUDIO_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum accepted encrypted index/candidates/telemetry/eval file size on read (4 MiB).
pub const MAX_FEEDBACK_META_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum number of eval history snapshots retained (`200`).
pub const MAX_EVAL_HISTORY_ENTRIES: usize = 200;
/// Accessibility subrole value identifying macOS password / secure text inputs.
const AX_SECURE_TEXT_FIELD_SUBROLE: &str = "AXSecureTextField";
/// Milliseconds per day for retention pruning (`86_400_000 ms`).
const MS_PER_DAY: u64 = 86_400_000;
/// Redaction sentinel emitted by custom `Debug` implementations on sensitive fields.
const REDACTED: &str = "[REDACTED]";

const AAD_FEEDBACK_INDEX: &str = "feedback:index";
const AAD_DICT_CANDIDATES: &str = "feedback:dict-candidates";
const AAD_FEEDBACK_TELEMETRY: &str = "feedback:telemetry";
const AAD_EVAL_HISTORY: &str = "feedback:eval-history";

/// Resolves `~/Library/Application Support/owo-speak/feedback`.
pub fn default_feedback_store_dir() -> StoreResult<PathBuf> {
    Ok(default_app_support_dir()?.join("feedback"))
}

/// Typed delivery outcome for a dictation injection attempt (drives Auto-Paste Success Rate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InjectionOutcomeKind {
    /// Inserted directly via verified Direct-AX without touching the clipboard.
    InsertedDirectAx,
    /// Pasted via transient `NSPasteboard` + `Cmd+V` and restored the prior clipboard.
    PastedAndRestored,
    /// Pasted via transient `NSPasteboard` + `Cmd+V` without restoring clipboard.
    PastedWithoutRestore,
    /// Typed via surrogate-pair-safe UTF-16 `CGEvent` chunks.
    TypedUnicodeChunks,
    /// Fell back to clipboard copy because frontmost focus shifted mid-dictation (TOCTOU).
    CopiedFallbackFocusChanged,
    /// Fell back to clipboard copy because Accessibility permission was not granted.
    CopiedFallbackNoAccessibility,
    /// Fell back to clipboard copy because text injection returned an error.
    CopiedFallbackError,
    /// Fell back to clipboard copy because no focused window was available.
    CopiedFallbackNoFocus,
    /// Aborted by mandatory fail-closed security gate.
    AbortedSecurityGate,
    /// Sanitized payload was empty, so nothing was injected.
    #[default]
    NothingToInject,
}

impl InjectionOutcomeKind {
    /// Returns `true` when text was automatically delivered into the target app without manual paste.
    #[must_use]
    pub const fn is_auto_paste_success(self) -> bool {
        matches!(
            self,
            Self::InsertedDirectAx
                | Self::PastedAndRestored
                | Self::PastedWithoutRestore
                | Self::TypedUnicodeChunks
        )
    }

    /// Returns `true` when this outcome represents a real delivery attempt counted in Auto-Paste Success Rate.
    #[must_use]
    pub const fn is_delivery_attempt(self) -> bool {
        !matches!(self, Self::AbortedSecurityGate | Self::NothingToInject)
    }
}

/// Per-stage dictation pipeline latencies (`S0..S4`) in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageLatenciesMs {
    /// `S0`: Accessibility / focus context extraction latency in ms.
    pub s0_context_ms: u64,
    /// `S1`: Microphone capture + DSP duration in ms.
    pub s1_audio_ms: u64,
    /// `S2`: Local ASR finalization latency in ms.
    pub s2_asr_ms: u64,
    /// `S3`: Local dictation pipeline + Metal LLM cleanup + 7-layer guard latency in ms.
    pub s3_cleanup_ms: u64,
    /// `S4`: Cursor text injection latency in ms.
    pub s4_inject_ms: u64,
    /// End-to-end post-release latency (`S2 + S3 + S4`) in ms.
    pub total_release_to_paste_ms: u64,
}

/// Captured progressive pause-formatted clause pair inside a [`FeedbackTrace`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgressiveClauseTrace {
    /// Monotonic clause sequence number.
    pub seq: u64,
    /// Raw ASR clause text before progressive formatting.
    pub raw_clause: String,
    /// Formatted clause text emitted during pause.
    pub formatted_clause: String,
}

impl fmt::Debug for ProgressiveClauseTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProgressiveClauseTrace")
            .field("seq", &self.seq)
            .field("raw_clause", &REDACTED)
            .field("formatted_clause", &REDACTED)
            .finish()
    }
}

impl Drop for ProgressiveClauseTrace {
    fn drop(&mut self) {
        self.raw_clause.zeroize();
        self.formatted_clause.zeroize();
    }
}

impl ZeroizeOnDrop for ProgressiveClauseTrace {}

/// Classification of observed local post-paste user edit behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PostPasteOutcomeKind {
    /// Awaiting bounded post-paste observation samples.
    #[default]
    Pending,
    /// User kept pasted text unchanged (including chat Send / composer clear).
    Accepted,
    /// User reverted pasted text (e.g. `Cmd+Z`).
    Reverted,
    /// User made targeted edits to pasted text.
    Edited,
    /// User substantially rewrote pasted text.
    MajorRewrite,
    /// Watcher skipped (terminal, secure field, excluded bundle, or non-paste delivery).
    Skipped,
}

/// Post-paste AX edit observation attached asynchronously to a [`FeedbackTrace`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostPasteEditRecord {
    /// Classified post-paste user action.
    pub outcome: PostPasteOutcomeKind,
    /// Whether an `Accepted` outcome was inferred from a chat composer clear (Send).
    #[serde(default)]
    pub chat_sent: bool,
    /// Observed edited span text (present only for `Edited` / `MajorRewrite`; never surrounding text).
    #[serde(default)]
    pub edited_text: Option<String>,
    /// Elapsed milliseconds after paste when this observation finalized.
    pub observed_after_ms: u64,
}

impl fmt::Debug for PostPasteEditRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostPasteEditRecord")
            .field("outcome", &self.outcome)
            .field("chat_sent", &self.chat_sent)
            .field("edited_text", &self.edited_text.as_ref().map(|_| REDACTED))
            .field("observed_after_ms", &self.observed_after_ms)
            .finish()
    }
}

impl Drop for PostPasteEditRecord {
    fn drop(&mut self) {
        if let Some(text) = &mut self.edited_text {
            text.zeroize();
        }
    }
}

impl ZeroizeOnDrop for PostPasteEditRecord {}

/// Security context evaluated by the hard exclusion gate before writing any feedback trace.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FeedbackSecurityContext {
    /// Whether `IsSecureEventInputEnabled()` or `AppContext.is_secure_field` was true.
    pub is_secure_field: bool,
    /// Focused Accessibility element subrole (e.g. `AXSecureTextField`).
    pub focused_subrole: Option<String>,
    /// Frontmost target application bundle identifier.
    pub bundle_id: String,
    /// Whether Sentinel Snippet hydration substituted a personal snippet payload.
    pub contains_hydrated_snippet: bool,
}

/// Hard security-gate reason a dictation was refused from the feedback vault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeedbackExclusionReason {
    /// Target was a secure field (`is_secure_field` or `AXSecureTextField`).
    SecureField,
    /// Target application is a known password manager.
    PasswordManager,
    /// Target application matched user-configured `feedback.excluded_bundles`.
    ExcludedBundle,
    /// Turn hydrated a personal Sentinel Snippet payload (never recorded in feedback).
    HydratedSnippet,
}

/// Evaluates hard security-gate exclusions for feedback capture (fail-closed).
#[must_use]
pub fn should_exclude_from_feedback(
    ctx: &FeedbackSecurityContext,
    excluded_bundles: &[String],
) -> Option<FeedbackExclusionReason> {
    if ctx.is_secure_field
        || ctx
            .focused_subrole
            .as_deref()
            .is_some_and(|s| s == AX_SECURE_TEXT_FIELD_SUBROLE)
    {
        return Some(FeedbackExclusionReason::SecureField);
    }
    if ctx.contains_hydrated_snippet {
        return Some(FeedbackExclusionReason::HydratedSnippet);
    }
    let trimmed = ctx.bundle_id.trim();
    if !trimmed.is_empty() {
        let probe = AppContext {
            bundle_id: trimmed.to_owned(),
            app_name: String::new(),
            tone: ToneProfile::default(),
            selected_text: None,
            surrounding_context: None,
            is_secure_field: false,
        };
        if probe.is_password_manager() {
            return Some(FeedbackExclusionReason::PasswordManager);
        }
        if excluded_bundles
            .iter()
            .any(|b| b.trim().eq_ignore_ascii_case(trimmed))
        {
            return Some(FeedbackExclusionReason::ExcludedBundle);
        }
    }
    None
}

/// Outcome returned by [`FeedbackStore::save_trace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveTraceOutcome {
    /// Encrypted trace was persisted and indexed.
    Saved,
    /// `feedback.enabled = false`; nothing written to disk.
    Disabled,
    /// Hard security gate excluded this turn; nothing written to disk.
    Excluded(FeedbackExclusionReason),
}

/// Complete AEAD-encrypted dictation feedback trace persisted in `traces/<id>.owof`.
///
/// Intentionally omits `surrounding_context` and `selected_text` at the type level so
/// surrounding screen text is never persisted.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedbackTrace {
    /// Payload schema version (must equal [`FEEDBACK_SCHEMA_VERSION`]).
    pub payload_version: u16,
    /// Validated ASCII slug identifier bound into AEAD AAD.
    pub trace_id: String,
    /// Wall-clock creation timestamp in Unix epoch milliseconds.
    pub created_at_unix_ms: u64,
    /// Target application bundle identifier.
    pub app_bundle_id: String,
    /// Target application display name.
    pub app_name: String,
    /// Raw ASR text before cleanup.
    pub raw_asr: String,
    /// Progressive pause-formatted clauses observed during live capture.
    #[serde(default)]
    pub progressive_clauses: Vec<ProgressiveClauseTrace>,
    /// Post-sentinel text fed into cleanup (never contains hydrated snippet payloads).
    #[serde(default)]
    pub cleanup_input: Option<String>,
    /// Raw output emitted by the local cleanup LLM / deterministic cleaner before hydration.
    #[serde(default)]
    pub cleanup_output: Option<String>,
    /// Final delivered text (only persisted when `contains_hydrated_snippet == false`).
    pub final_text: String,
    /// Execution path label (e.g. `llm_accepted`, `clean_fast_path`, `guard_fallback`).
    pub execution_path: String,
    /// Names of any 7-layer guard violations recorded on this turn.
    #[serde(default)]
    pub guard_violations: Vec<String>,
    /// `S0..S4` stage latencies in milliseconds.
    #[serde(default)]
    pub latencies_ms: StageLatenciesMs,
    /// Typed delivery outcome used for Auto-Paste Success Rate tracking.
    pub injection_outcome: InjectionOutcomeKind,
    /// Optional asynchronous post-paste AX edit observation.
    #[serde(default)]
    pub post_paste: Option<PostPasteEditRecord>,
    /// Whether the user flagged this dictation (`Cmd+Shift+B` or Menu Bar).
    #[serde(default)]
    pub flagged: bool,
    /// Optional short user note attached when flagging.
    #[serde(default)]
    pub flag_note: Option<String>,
    /// Whether an encrypted `audio/<id>.owoa` recording exists for this trace.
    #[serde(default)]
    pub has_audio: bool,
    /// Optional user-assigned gold target text (via `owo-speak feedback label`).
    #[serde(default)]
    pub gold_label: Option<String>,
    /// Optional user-assigned tags (via `owo-speak feedback label`).
    #[serde(default)]
    pub label_tags: Vec<String>,
}

impl FeedbackTrace {
    /// Validates trace schema version, slug ID, and identifier bounds.
    pub fn validate(&self) -> StoreResult<()> {
        if self.payload_version != FEEDBACK_SCHEMA_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: self.payload_version,
                expected: FEEDBACK_SCHEMA_VERSION,
            }));
        }
        validate_transcript_id(&self.trace_id)?;
        if self.app_bundle_id.chars().count() > MAX_APP_IDENTIFIER_CHARS
            || self.app_name.chars().count() > MAX_APP_IDENTIFIER_CHARS
        {
            return Err(StoreError::LimitExceeded {
                field: "feedback.app_identifier",
                actual: self
                    .app_bundle_id
                    .chars()
                    .count()
                    .max(self.app_name.chars().count()),
                max: MAX_APP_IDENTIFIER_CHARS,
            });
        }
        Ok(())
    }

    /// Derives a non-text metadata summary for encrypted `index.enc`.
    #[must_use]
    pub fn summary(&self) -> FeedbackTraceSummary {
        FeedbackTraceSummary {
            trace_id: self.trace_id.clone(),
            created_at_unix_ms: self.created_at_unix_ms,
            app_bundle_id: self.app_bundle_id.clone(),
            execution_path: self.execution_path.clone(),
            injection_outcome: self.injection_outcome,
            post_paste_outcome: self
                .post_paste
                .as_ref()
                .map_or(PostPasteOutcomeKind::Pending, |p| p.outcome),
            flagged: self.flagged,
            has_audio: self.has_audio,
            has_gold_label: self.gold_label.is_some(),
            guard_violation_count: self.guard_violations.len(),
            total_release_to_paste_ms: self.latencies_ms.total_release_to_paste_ms,
        }
    }
}

impl fmt::Debug for FeedbackTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FeedbackTrace")
            .field("payload_version", &self.payload_version)
            .field("trace_id", &self.trace_id)
            .field("created_at_unix_ms", &self.created_at_unix_ms)
            .field("app_bundle_id", &self.app_bundle_id)
            .field("raw_asr", &REDACTED)
            .field("progressive_clauses_len", &self.progressive_clauses.len())
            .field(
                "cleanup_input",
                &self.cleanup_input.as_ref().map(|_| REDACTED),
            )
            .field(
                "cleanup_output",
                &self.cleanup_output.as_ref().map(|_| REDACTED),
            )
            .field("final_text", &REDACTED)
            .field("execution_path", &self.execution_path)
            .field("guard_violations", &self.guard_violations)
            .field("latencies_ms", &self.latencies_ms)
            .field("injection_outcome", &self.injection_outcome)
            .field("post_paste", &self.post_paste)
            .field("flagged", &self.flagged)
            .field("has_audio", &self.has_audio)
            .field("gold_label", &self.gold_label.as_ref().map(|_| REDACTED))
            .field("label_tags", &self.label_tags)
            .finish()
    }
}

impl Drop for FeedbackTrace {
    fn drop(&mut self) {
        self.raw_asr.zeroize();
        if let Some(s) = &mut self.cleanup_input {
            s.zeroize();
        }
        if let Some(s) = &mut self.cleanup_output {
            s.zeroize();
        }
        self.final_text.zeroize();
        if let Some(note) = &mut self.flag_note {
            note.zeroize();
        }
        if let Some(gold) = &mut self.gold_label {
            gold.zeroize();
        }
        for tag in &mut self.label_tags {
            tag.zeroize();
        }
    }
}

impl ZeroizeOnDrop for FeedbackTrace {}

/// Metadata summary row persisted inside encrypted `index.enc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedbackTraceSummary {
    /// Trace slug identifier.
    pub trace_id: String,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_unix_ms: u64,
    /// Target application bundle identifier.
    pub app_bundle_id: String,
    /// Execution path label.
    pub execution_path: String,
    /// Typed injection outcome.
    pub injection_outcome: InjectionOutcomeKind,
    /// Observed post-paste outcome.
    pub post_paste_outcome: PostPasteOutcomeKind,
    /// Whether flagged by the user.
    pub flagged: bool,
    /// Whether compressed audio `.owoa` is stored.
    pub has_audio: bool,
    /// Whether an explicit gold label has been assigned.
    #[serde(default)]
    pub has_gold_label: bool,
    /// Guard violation count.
    pub guard_violation_count: usize,
    /// End-to-end release-to-paste latency in ms.
    pub total_release_to_paste_ms: u64,
}

/// Encrypted feedback index persisted as `index.enc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedbackIndex {
    /// Schema version (must equal [`FEEDBACK_SCHEMA_VERSION`]).
    pub schema_version: u16,
    /// Trace summaries ordered newest-first (`created_at_unix_ms DESC`, tie-broken by `trace_id DESC`).
    #[serde(default)]
    pub entries: Vec<FeedbackTraceSummary>,
}

impl Default for FeedbackIndex {
    fn default() -> Self {
        Self {
            schema_version: FEEDBACK_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
}

impl FeedbackIndex {
    fn sort_newest_first(&mut self) {
        self.entries.sort_by(|a, b| {
            b.created_at_unix_ms
                .cmp(&a.created_at_unix_ms)
                .then_with(|| b.trace_id.cmp(&a.trace_id))
        });
    }

    fn upsert(&mut self, summary: FeedbackTraceSummary) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.trace_id == summary.trace_id)
        {
            *existing = summary;
        } else {
            self.entries.push(summary);
        }
        self.sort_newest_first();
    }
}

/// Encrypted local aggregate counters persisted as `telemetry.enc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FeedbackTelemetry {
    /// Schema version (must equal [`FEEDBACK_SCHEMA_VERSION`]).
    pub schema_version: u16,
    /// Total traces recorded since vault creation / last purge.
    pub total_traces_recorded: u64,
    /// Total real delivery attempts counted toward Auto-Paste Success Rate.
    pub delivery_attempts: u64,
    /// Total auto-paste successes (`InsertedDirectAx`, `PastedAndRestored`, `PastedWithoutRestore`, `TypedUnicodeChunks`).
    pub auto_paste_successes: u64,
    /// Total guard fallback turns.
    pub guard_fallbacks: u64,
    /// Total user-flagged dictations.
    pub flagged_count: u64,
    /// Total post-paste `Accepted` outcomes.
    pub post_paste_accepted: u64,
    /// Total post-paste `Reverted` (`Cmd+Z`) outcomes.
    pub post_paste_reverted: u64,
    /// Total post-paste `Edited` outcomes.
    pub post_paste_edited: u64,
    /// Total post-paste `MajorRewrite` outcomes.
    pub post_paste_major_rewrites: u64,
}

impl Default for FeedbackTelemetry {
    fn default() -> Self {
        Self {
            schema_version: FEEDBACK_SCHEMA_VERSION,
            total_traces_recorded: 0,
            delivery_attempts: 0,
            auto_paste_successes: 0,
            guard_fallbacks: 0,
            flagged_count: 0,
            post_paste_accepted: 0,
            post_paste_reverted: 0,
            post_paste_edited: 0,
            post_paste_major_rewrites: 0,
        }
    }
}

impl FeedbackTelemetry {
    /// Computes the local Auto-Paste Success Rate in `0.0..=1.0` (`None` when zero attempts).
    #[must_use]
    pub fn auto_paste_success_rate(&self) -> Option<f64> {
        if self.delivery_attempts == 0 {
            None
        } else {
            Some(self.auto_paste_successes as f64 / self.delivery_attempts as f64)
        }
    }
}

/// Single local evaluation run snapshot stored in `eval_history.enc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalHistoryEntry {
    /// Wall-clock timestamp of the eval run in Unix epoch milliseconds.
    pub run_at_unix_ms: u64,
    /// Suite identifier (e.g. `"all"`, `"dogfood"`).
    pub suite: String,
    /// Backend label (e.g. `"deterministic"`, `"qwen3-0.6b-q4-k-m"`).
    pub backend: String,
    /// Number of evaluated cases.
    pub total_cases: usize,
    /// Overall pass flag.
    pub passed: bool,
    /// Optional word error rate or accuracy metric.
    #[serde(default)]
    pub word_error_rate: Option<f64>,
    /// Optional ASR-only Word Error Rate (populated for `dogfood-audio` runs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_wer: Option<f64>,
    /// Optional composite Formatting Match Score (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formatting_match_score: Option<f64>,
}

/// Bounded encrypted eval history persisted as `eval_history.enc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalHistoryStore {
    /// Schema version (must equal [`FEEDBACK_SCHEMA_VERSION`]).
    pub schema_version: u16,
    /// Ordered eval run entries (newest last, capped at [`MAX_EVAL_HISTORY_ENTRIES`]).
    #[serde(default)]
    pub entries: Vec<EvalHistoryEntry>,
}

impl Default for EvalHistoryStore {
    fn default() -> Self {
        Self {
            schema_version: FEEDBACK_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
}

/// Deterministic pruning statistics returned by [`FeedbackStore::prune`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PruneReport {
    /// Number of trace files removed by retention age, max trace count, or disk quota.
    pub traces_removed: usize,
    /// Number of audio files removed by retention, trace eviction, or disk quota.
    pub audio_removed: usize,
    /// Remaining estimated disk usage in bytes under the feedback root.
    pub remaining_bytes: u64,
}

/// Binary header version for deflate-compressed PCM16 `.owoa` payloads.
const OWOA_HEADER_MAGIC: [u8; 4] = *b"OWOA";
const OWOA_HEADER_LEN: usize = 12; // 4 magic + 4 sample_rate_hz (LE) + 4 sample_count (LE)

/// AEAD-encrypted local dogfood Feedback Vault backed by an isolated [`KeyProvider`].
pub struct FeedbackStore<K: KeyProvider> {
    root_dir: PathBuf,
    traces_dir: PathBuf,
    audio_dir: PathBuf,
    key_provider: K,
    io_lock: Mutex<()>,
}

impl<K: KeyProvider> FeedbackStore<K> {
    /// Opens or creates the encrypted feedback vault at `root_dir` (`0700`, non-symlink, non-`/tmp`).
    pub fn open(root_dir: impl AsRef<Path>, key_provider: K) -> StoreResult<Self> {
        let root_ref = root_dir.as_ref();
        validate_non_tmp_dir(root_ref)?;
        let canonical_root = ensure_private_dir(root_ref)?;
        validate_non_tmp_dir(&canonical_root)?;
        let traces_dir = ensure_private_dir(&canonical_root.join(FEEDBACK_TRACES_DIR))?;
        let audio_dir = ensure_private_dir(&canonical_root.join(FEEDBACK_AUDIO_DIR))?;
        Ok(Self {
            root_dir: canonical_root,
            traces_dir,
            audio_dir,
            key_provider,
            io_lock: Mutex::new(()),
        })
    }

    /// Returns the canonical root directory of the feedback vault.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns a reference to the isolated [`KeyProvider`].
    #[must_use]
    pub fn key_provider(&self) -> &K {
        &self.key_provider
    }

    /// Validates security gates, encrypts and persists `traces/<id>.owof`, updates `index.enc` and
    /// `telemetry.enc`, and runs deterministic age/count/disk-quota pruning.
    pub fn save_trace(
        &self,
        trace: &FeedbackTrace,
        security: &FeedbackSecurityContext,
        settings: &FeedbackSettings,
        now_unix_ms: u64,
    ) -> StoreResult<SaveTraceOutcome> {
        if !settings.enabled {
            return Ok(SaveTraceOutcome::Disabled);
        }
        if let Some(reason) = should_exclude_from_feedback(security, &settings.excluded_bundles) {
            return Ok(SaveTraceOutcome::Excluded(reason));
        }
        trace.validate()?;

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::save_trace",
        })?;
        self.ensure_dirs_locked()?;

        let key = self.key_provider.get_or_create_key()?;
        let aad = trace_aad(&trace.trace_id);
        let filename = trace_filename(&trace.trace_id)?;
        let plaintext =
            Zeroizing::new(
                serde_json::to_vec(trace).map_err(|err| StoreError::Serialization {
                    context: "feedback trace",
                    message: err.to_string(),
                })?,
            );
        let envelope = encrypt_record(&key, &aad, &plaintext)?;
        if (envelope.len() as u64) > MAX_FEEDBACK_TRACE_FILE_BYTES {
            return Err(StoreError::LimitExceeded {
                field: "feedback_trace_envelope",
                actual: envelope.len(),
                max: usize::try_from(MAX_FEEDBACK_TRACE_FILE_BYTES).unwrap_or(usize::MAX),
            });
        }

        atomic_write_private(&self.traces_dir, &filename, &envelope)?;

        let mut index = self.load_index_locked()?;
        index.upsert(trace.summary());

        let mut telemetry = self.load_telemetry_locked()?;
        telemetry.total_traces_recorded = telemetry.total_traces_recorded.saturating_add(1);
        if trace.injection_outcome.is_delivery_attempt() {
            telemetry.delivery_attempts = telemetry.delivery_attempts.saturating_add(1);
            if trace.injection_outcome.is_auto_paste_success() {
                telemetry.auto_paste_successes = telemetry.auto_paste_successes.saturating_add(1);
            }
        }
        if trace.execution_path == "guard_fallback" {
            telemetry.guard_fallbacks = telemetry.guard_fallbacks.saturating_add(1);
        }
        if trace.flagged {
            telemetry.flagged_count = telemetry.flagged_count.saturating_add(1);
        }
        self.write_telemetry_locked(&key, &telemetry)?;

        let max_disk_bytes = u64::from(settings.max_disk_mb).saturating_mul(1024 * 1024);
        let _ = self.prune_with_index_locked(
            &mut index,
            settings.retention_days,
            settings.max_traces,
            max_disk_bytes,
            now_unix_ms,
        )?;
        self.write_index_locked(&key, &index)?;

        Ok(SaveTraceOutcome::Saved)
    }

    /// Loads and authenticates `traces/<id>.owof`, returning `Ok(None)` when absent.
    pub fn load_trace(&self, id: &str) -> StoreResult<Option<FeedbackTrace>> {
        validate_transcript_id(id)?;
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::load_trace",
        })?;
        self.load_trace_locked(id)
    }

    /// Lists decrypted feedback trace summaries newest-first from `index.enc`.
    pub fn list_traces(&self) -> StoreResult<Vec<FeedbackTraceSummary>> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::list_traces",
        })?;
        Ok(self.load_index_locked()?.entries)
    }

    /// Marks trace `id` as flagged (with an optional short note) and updates `index.enc` and `telemetry.enc`.
    pub fn flag_trace(&self, id: &str, note: Option<String>) -> StoreResult<bool> {
        validate_transcript_id(id)?;
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::flag_trace",
        })?;
        let Some(mut trace) = self.load_trace_locked(id)? else {
            return Ok(false);
        };
        let was_flagged = trace.flagged;
        trace.flagged = true;
        if note.is_some() {
            trace.flag_note = note;
        }
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        self.write_trace_locked(&key, &trace)?;

        let mut index = self.load_index_locked()?;
        index.upsert(trace.summary());
        self.write_index_locked(&key, &index)?;

        if !was_flagged {
            let mut telemetry = self.load_telemetry_locked()?;
            telemetry.flagged_count = telemetry.flagged_count.saturating_add(1);
            self.write_telemetry_locked(&key, &telemetry)?;
        }
        Ok(true)
    }

    /// Flags the most recently recorded trace in `index.enc`, returning its `trace_id` if present.
    pub fn flag_latest_trace(&self, note: Option<String>) -> StoreResult<Option<String>> {
        let latest_id = {
            let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
                context: "FeedbackStore::flag_latest_trace",
            })?;
            self.load_index_locked()?
                .entries
                .first()
                .map(|s| s.trace_id.clone())
        };
        let Some(id) = latest_id else {
            return Ok(None);
        };
        if self.flag_trace(&id, note)? {
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }

    /// Assigns an explicit gold label, optional tags, and/or note to trace `id` and updates `index.enc`.
    pub fn label_trace(
        &self,
        id: &str,
        gold_label: Option<String>,
        tags: Vec<String>,
        note: Option<String>,
    ) -> StoreResult<bool> {
        validate_transcript_id(id)?;
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::label_trace",
        })?;
        let Some(mut trace) = self.load_trace_locked(id)? else {
            return Ok(false);
        };
        if let Some(gold) = gold_label {
            trace.gold_label = Some(gold);
        }
        if !tags.is_empty() {
            for tag in tags {
                let clean = tag.trim();
                if !clean.is_empty()
                    && !trace
                        .label_tags
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case(clean))
                {
                    trace.label_tags.push(clean.to_owned());
                }
            }
        }
        if note.is_some() {
            trace.flag_note = note;
        }
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        self.write_trace_locked(&key, &trace)?;

        let mut index = self.load_index_locked()?;
        index.upsert(trace.summary());
        self.write_index_locked(&key, &index)?;
        Ok(true)
    }

    /// Returns total on-disk bytes currently occupied by encrypted files in the feedback vault.
    pub fn vault_disk_bytes(&self) -> StoreResult<u64> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::vault_disk_bytes",
        })?;
        self.total_disk_bytes_locked()
    }

    /// Attaches an asynchronous post-paste AX edit observation to trace `id` and updates counters.
    pub fn attach_post_paste_edit(
        &self,
        id: &str,
        record: PostPasteEditRecord,
    ) -> StoreResult<bool> {
        validate_transcript_id(id)?;
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::attach_post_paste_edit",
        })?;
        let Some(mut trace) = self.load_trace_locked(id)? else {
            return Ok(false);
        };
        let outcome = record.outcome;
        trace.post_paste = Some(record);

        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        self.write_trace_locked(&key, &trace)?;

        let mut index = self.load_index_locked()?;
        index.upsert(trace.summary());
        self.write_index_locked(&key, &index)?;

        let mut telemetry = self.load_telemetry_locked()?;
        match outcome {
            PostPasteOutcomeKind::Accepted => {
                telemetry.post_paste_accepted = telemetry.post_paste_accepted.saturating_add(1);
            }
            PostPasteOutcomeKind::Reverted => {
                telemetry.post_paste_reverted = telemetry.post_paste_reverted.saturating_add(1);
            }
            PostPasteOutcomeKind::Edited => {
                telemetry.post_paste_edited = telemetry.post_paste_edited.saturating_add(1);
            }
            PostPasteOutcomeKind::MajorRewrite => {
                telemetry.post_paste_major_rewrites =
                    telemetry.post_paste_major_rewrites.saturating_add(1);
            }
            PostPasteOutcomeKind::Pending | PostPasteOutcomeKind::Skipped => {}
        }
        self.write_telemetry_locked(&key, &telemetry)?;
        Ok(true)
    }

    /// Compresses (deflate) and AEAD-encrypts opt-in PCM16 audio into `audio/<id>.owoa`,
    /// enforcing `settings.enabled && settings.capture_audio` and the hard `<= 60 s` sample cap.
    ///
    /// Returns `Ok(true)` when audio was written, `Ok(false)` when disabled by settings or empty.
    pub fn save_audio_pcm16(
        &self,
        id: &str,
        pcm16: &[i16],
        sample_rate_hz: u32,
        settings: &FeedbackSettings,
        now_unix_ms: u64,
    ) -> StoreResult<bool> {
        validate_transcript_id(id)?;
        if !settings.enabled || !settings.capture_audio || pcm16.is_empty() {
            return Ok(false);
        }
        if !(8_000..=48_000).contains(&sample_rate_hz) {
            return Err(StoreError::Core(OwoError::InvalidDomainValue {
                field: "sample_rate_hz",
                reason: format!("sample rate {sample_rate_hz} Hz outside 8000..=48000"),
            }));
        }
        let max_samples_for_rate =
            (sample_rate_hz as usize).saturating_mul(MAX_FEEDBACK_AUDIO_SECS);
        let capped = &pcm16[..pcm16.len().min(max_samples_for_rate)];
        let sample_count = u32::try_from(capped.len()).map_err(|_| {
            StoreError::Core(OwoError::ArithmeticOverflow {
                context: "feedback audio sample count",
            })
        })?;

        let mut raw_pcm = Zeroizing::new(Vec::with_capacity(capped.len().saturating_mul(2)));
        for &sample in capped {
            raw_pcm.extend_from_slice(&sample.to_le_bytes());
        }

        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::fast());
        encoder
            .write_all(&raw_pcm)
            .map_err(|source| StoreError::Io {
                context: "deflate feedback audio PCM16",
                source,
            })?;
        let compressed = Zeroizing::new(encoder.finish().map_err(|source| StoreError::Io {
            context: "finish deflate feedback audio PCM16",
            source,
        })?);

        let mut payload = Zeroizing::new(Vec::with_capacity(OWOA_HEADER_LEN + compressed.len()));
        payload.extend_from_slice(&OWOA_HEADER_MAGIC);
        payload.extend_from_slice(&sample_rate_hz.to_le_bytes());
        payload.extend_from_slice(&sample_count.to_le_bytes());
        payload.extend_from_slice(&compressed);

        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::save_audio_pcm16",
        })?;
        self.ensure_dirs_locked()?;

        let key = self.key_provider.get_or_create_key()?;
        let envelope = encrypt_record(&key, &audio_aad(id), &payload)?;
        if (envelope.len() as u64) > MAX_FEEDBACK_AUDIO_FILE_BYTES {
            return Err(StoreError::LimitExceeded {
                field: "feedback_audio_envelope",
                actual: envelope.len(),
                max: usize::try_from(MAX_FEEDBACK_AUDIO_FILE_BYTES).unwrap_or(usize::MAX),
            });
        }
        let filename = audio_filename(id)?;
        atomic_write_private(&self.audio_dir, &filename, &envelope)?;

        if let Some(mut trace) = self.load_trace_locked(id)? {
            trace.has_audio = true;
            self.write_trace_locked(&key, &trace)?;
            let mut index = self.load_index_locked()?;
            index.upsert(trace.summary());
            let max_disk_bytes = u64::from(settings.max_disk_mb).saturating_mul(1024 * 1024);
            let _ = self.prune_with_index_locked(
                &mut index,
                settings.retention_days,
                settings.max_traces,
                max_disk_bytes,
                now_unix_ms,
            )?;
            self.write_index_locked(&key, &index)?;
        }

        Ok(true)
    }

    /// Decrypts and inflates `audio/<id>.owoa`, returning `(sample_rate_hz, pcm16)` if present.
    pub fn load_audio_pcm16(&self, id: &str) -> StoreResult<Option<(u32, Zeroizing<Vec<i16>>)>> {
        validate_transcript_id(id)?;
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::load_audio_pcm16",
        })?;

        let filename = audio_filename(id)?;
        let envelope = match read_bounded_private(
            &self.audio_dir,
            Path::new(&filename),
            MAX_FEEDBACK_AUDIO_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(err) => return Err(StoreError::Core(err)),
        };

        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, &audio_aad(id), &envelope)?;
        let bytes = plaintext.expose();
        if bytes.len() < OWOA_HEADER_LEN || bytes[..4] != OWOA_HEADER_MAGIC {
            return Err(StoreError::Deserialization {
                context: "feedback audio header",
                message: "invalid OWOA magic or truncated header".to_owned(),
            });
        }
        let sample_rate_hz = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let declared_samples =
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let max_samples_for_rate =
            (sample_rate_hz as usize).saturating_mul(MAX_FEEDBACK_AUDIO_SECS);
        if !(8_000..=48_000).contains(&sample_rate_hz) || declared_samples > max_samples_for_rate {
            return Err(StoreError::LimitExceeded {
                field: "feedback_audio_samples",
                actual: declared_samples,
                max: max_samples_for_rate,
            });
        }

        let max_decompressed_bytes = (max_samples_for_rate as u64).saturating_mul(2);
        let decoder = DeflateDecoder::new(&bytes[OWOA_HEADER_LEN..]);
        let mut raw_pcm = Zeroizing::new(Vec::new());
        decoder
            .take(max_decompressed_bytes.saturating_add(1))
            .read_to_end(&mut raw_pcm)
            .map_err(|source| StoreError::Io {
                context: "inflate feedback audio PCM16",
                source,
            })?;
        if (raw_pcm.len() as u64) > max_decompressed_bytes || raw_pcm.len() != declared_samples * 2
        {
            return Err(StoreError::Deserialization {
                context: "feedback audio PCM16",
                message: "inflated byte length mismatch or exceeded 60s cap".to_owned(),
            });
        }

        let mut samples = Zeroizing::new(Vec::with_capacity(declared_samples));
        let (pairs, _) = raw_pcm.as_chunks::<2>();
        for &[lo, hi] in pairs {
            samples.push(i16::from_le_bytes([lo, hi]));
        }
        Ok(Some((sample_rate_hz, samples)))
    }

    /// Loads encrypted `dict-candidates.enc`, returning an empty ledger when absent.
    pub fn load_dict_candidates(&self) -> StoreResult<DictCandidateLedger> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::load_dict_candidates",
        })?;
        self.load_dict_candidates_locked()
    }

    /// Encrypts and atomically saves `dict-candidates.enc`.
    pub fn save_dict_candidates(&self, ledger: &DictCandidateLedger) -> StoreResult<()> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::save_dict_candidates",
        })?;
        self.ensure_dirs_locked()?;
        let key = self.key_provider.get_or_create_key()?;
        self.write_dict_candidates_locked(&key, ledger)
    }

    /// Records learned post-paste corrections into `dict-candidates.enc` and, when
    /// `settings.dict_learning == Auto` and `dict_promote_threshold` is met, promotes new terms
    /// into encrypted `dictionary.owoc` using `vocab_key_provider`.
    pub fn record_learned_corrections<VK: KeyProvider>(
        &self,
        corrections: &[LearnedCorrection],
        settings: &FeedbackSettings,
        vocab_dir: &Path,
        vocab_key_provider: &VK,
        now_unix_ms: u64,
    ) -> StoreResult<PromotionOutcome> {
        if !settings.enabled || corrections.is_empty() {
            return Ok(PromotionOutcome::default());
        }
        let outcome = {
            let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
                context: "FeedbackStore::record_learned_corrections",
            })?;
            self.ensure_dirs_locked()?;
            let key = self.key_provider.get_or_create_key()?;
            let mut ledger = self.load_dict_candidates_locked()?;
            let outcome = ledger.record_corrections(
                corrections,
                settings.dict_learning,
                settings.dict_promote_threshold,
                now_unix_ms,
            );
            self.write_dict_candidates_locked(&key, &ledger)?;
            outcome
        };

        if !outcome.promoted.is_empty() {
            let mut existing = load_dictionary(
                vocab_dir,
                Some(vocab_key_provider),
                VocabLoadMode::EncryptedPreferred,
            )?;
            let changed = merge_into_dictionary(&mut existing, &outcome.promoted);
            if changed > 0 {
                let _ = save_dictionary_encrypted(vocab_dir, vocab_key_provider, &existing)?;
            }
        }

        Ok(outcome)
    }

    /// Loads encrypted `telemetry.enc`, returning zeroed counters when absent.
    pub fn load_telemetry(&self) -> StoreResult<FeedbackTelemetry> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::load_telemetry",
        })?;
        self.load_telemetry_locked()
    }

    /// Loads encrypted `eval_history.enc`, returning an empty store when absent.
    pub fn load_eval_history(&self) -> StoreResult<EvalHistoryStore> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::load_eval_history",
        })?;
        self.load_eval_history_locked()
    }

    /// Appends an eval run snapshot into encrypted `eval_history.enc`, retaining the newest
    /// [`MAX_EVAL_HISTORY_ENTRIES`] runs.
    pub fn append_eval_history(&self, entry: EvalHistoryEntry) -> StoreResult<()> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::append_eval_history",
        })?;
        self.ensure_dirs_locked()?;
        let key = self.key_provider.get_or_create_key()?;
        let mut history = self.load_eval_history_locked()?;
        history.entries.push(entry);
        if history.entries.len() > MAX_EVAL_HISTORY_ENTRIES {
            let excess = history.entries.len() - MAX_EVAL_HISTORY_ENTRIES;
            history.entries.drain(0..excess);
        }
        let plaintext = Zeroizing::new(serde_json::to_vec(&history).map_err(|err| {
            StoreError::Serialization {
                context: EVAL_HISTORY_FILENAME,
                message: err.to_string(),
            }
        })?);
        let envelope = encrypt_record(&key, AAD_EVAL_HISTORY, &plaintext)?;
        atomic_write_private(&self.root_dir, EVAL_HISTORY_FILENAME, &envelope)?;
        Ok(())
    }

    /// Runs deterministic pruning enforcing `settings.retention_days`, `settings.max_traces`, and
    /// `settings.max_disk_mb`.
    pub fn prune(&self, settings: &FeedbackSettings, now_unix_ms: u64) -> StoreResult<PruneReport> {
        let max_disk_bytes = u64::from(settings.max_disk_mb).saturating_mul(1024 * 1024);
        self.prune_with_byte_quota(
            settings.retention_days,
            settings.max_traces,
            max_disk_bytes,
            now_unix_ms,
        )
    }

    /// Runs deterministic pruning with an explicit byte quota (useful for deterministic unit tests).
    pub fn prune_with_byte_quota(
        &self,
        retention_days: u16,
        max_traces: usize,
        max_disk_bytes: u64,
        now_unix_ms: u64,
    ) -> StoreResult<PruneReport> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::prune_with_byte_quota",
        })?;
        let mut index = self.load_index_locked()?;
        let report = self.prune_with_index_locked(
            &mut index,
            retention_days,
            max_traces,
            max_disk_bytes,
            now_unix_ms,
        )?;
        if let Some(key) = self.key_provider.load_key()? {
            self.write_index_locked(&key, &index)?;
        }
        Ok(report)
    }

    /// Executes isolated Tier-2 crypto-shredding of the feedback vault:
    /// 1. Deletes the isolated feedback master key (`feedback-master-key-v1`) immediately, rendering
    ///    all encrypted traces/audio permanently unreadable without touching normal transcripts.
    /// 2. Unlinks all encrypted files under `traces/`, `audio/`, and root metadata files.
    pub fn purge(&self) -> StoreResult<()> {
        let _guard = self.io_lock.lock().map_err(|_| StoreError::LockPoisoned {
            context: "FeedbackStore::purge",
        })?;
        // 1. Crypto-shred isolated feedback key first (fail-closed even if unlink is interrupted).
        self.key_provider.delete_key()?;

        // 2. Remove all encrypted files in traces/, audio/, and metadata root.
        remove_regular_files_in_dir(&self.traces_dir)?;
        remove_regular_files_in_dir(&self.audio_dir)?;
        for meta_file in [
            FEEDBACK_INDEX_FILENAME,
            DICT_CANDIDATES_FILENAME,
            FEEDBACK_TELEMETRY_FILENAME,
            EVAL_HISTORY_FILENAME,
        ] {
            remove_optional_file(&self.root_dir, meta_file)?;
        }
        Ok(())
    }

    fn ensure_dirs_locked(&self) -> StoreResult<()> {
        ensure_private_dir(&self.root_dir)?;
        ensure_private_dir(&self.traces_dir)?;
        ensure_private_dir(&self.audio_dir)?;
        Ok(())
    }

    fn write_trace_locked(
        &self,
        key: &owo_core::MasterKey,
        trace: &FeedbackTrace,
    ) -> StoreResult<()> {
        trace.validate()?;
        let filename = trace_filename(&trace.trace_id)?;
        let plaintext =
            Zeroizing::new(
                serde_json::to_vec(trace).map_err(|err| StoreError::Serialization {
                    context: "feedback trace",
                    message: err.to_string(),
                })?,
            );
        let envelope = encrypt_record(key, &trace_aad(&trace.trace_id), &plaintext)?;
        atomic_write_private(&self.traces_dir, &filename, &envelope)?;
        Ok(())
    }

    fn load_trace_locked(&self, id: &str) -> StoreResult<Option<FeedbackTrace>> {
        let filename = trace_filename(id)?;
        let envelope = match read_bounded_private(
            &self.traces_dir,
            Path::new(&filename),
            MAX_FEEDBACK_TRACE_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(None);
            }
            Err(err) => return Err(StoreError::Core(err)),
        };
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, &trace_aad(id), &envelope)?;
        let trace: FeedbackTrace = serde_json::from_slice(plaintext.expose()).map_err(|err| {
            StoreError::Deserialization {
                context: "feedback trace",
                message: err.to_string(),
            }
        })?;
        trace.validate()?;
        if trace.trace_id != id {
            return Err(StoreError::RecordIdMismatch {
                expected: id.to_owned(),
                actual: trace.trace_id.clone(),
            });
        }
        Ok(Some(trace))
    }

    fn load_index_locked(&self) -> StoreResult<FeedbackIndex> {
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(FEEDBACK_INDEX_FILENAME),
            MAX_FEEDBACK_META_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(FeedbackIndex::default());
            }
            Err(err) => return Err(StoreError::Core(err)),
        };
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, AAD_FEEDBACK_INDEX, &envelope)?;
        let mut index: FeedbackIndex =
            serde_json::from_slice(plaintext.expose()).map_err(|err| {
                StoreError::Deserialization {
                    context: FEEDBACK_INDEX_FILENAME,
                    message: err.to_string(),
                }
            })?;
        if index.schema_version != FEEDBACK_SCHEMA_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: index.schema_version,
                expected: FEEDBACK_SCHEMA_VERSION,
            }));
        }
        index.sort_newest_first();
        Ok(index)
    }

    fn write_index_locked(
        &self,
        key: &owo_core::MasterKey,
        index: &FeedbackIndex,
    ) -> StoreResult<()> {
        let plaintext =
            Zeroizing::new(
                serde_json::to_vec(index).map_err(|err| StoreError::Serialization {
                    context: FEEDBACK_INDEX_FILENAME,
                    message: err.to_string(),
                })?,
            );
        let envelope = encrypt_record(key, AAD_FEEDBACK_INDEX, &plaintext)?;
        atomic_write_private(&self.root_dir, FEEDBACK_INDEX_FILENAME, &envelope)?;
        Ok(())
    }

    fn load_dict_candidates_locked(&self) -> StoreResult<DictCandidateLedger> {
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(DICT_CANDIDATES_FILENAME),
            MAX_FEEDBACK_META_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(DictCandidateLedger::default());
            }
            Err(err) => return Err(StoreError::Core(err)),
        };
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, AAD_DICT_CANDIDATES, &envelope)?;
        let ledger: DictCandidateLedger =
            serde_json::from_slice(plaintext.expose()).map_err(|err| {
                StoreError::Deserialization {
                    context: DICT_CANDIDATES_FILENAME,
                    message: err.to_string(),
                }
            })?;
        if ledger.schema_version != DICT_CANDIDATE_LEDGER_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: ledger.schema_version,
                expected: DICT_CANDIDATE_LEDGER_VERSION,
            }));
        }
        Ok(ledger)
    }

    fn write_dict_candidates_locked(
        &self,
        key: &owo_core::MasterKey,
        ledger: &DictCandidateLedger,
    ) -> StoreResult<()> {
        let plaintext = Zeroizing::new(serde_json::to_vec(ledger).map_err(|err| {
            StoreError::Serialization {
                context: DICT_CANDIDATES_FILENAME,
                message: err.to_string(),
            }
        })?);
        let envelope = encrypt_record(key, AAD_DICT_CANDIDATES, &plaintext)?;
        atomic_write_private(&self.root_dir, DICT_CANDIDATES_FILENAME, &envelope)?;
        Ok(())
    }

    fn load_telemetry_locked(&self) -> StoreResult<FeedbackTelemetry> {
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(FEEDBACK_TELEMETRY_FILENAME),
            MAX_FEEDBACK_META_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(FeedbackTelemetry::default());
            }
            Err(err) => return Err(StoreError::Core(err)),
        };
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, AAD_FEEDBACK_TELEMETRY, &envelope)?;
        let telemetry: FeedbackTelemetry =
            serde_json::from_slice(plaintext.expose()).map_err(|err| {
                StoreError::Deserialization {
                    context: FEEDBACK_TELEMETRY_FILENAME,
                    message: err.to_string(),
                }
            })?;
        if telemetry.schema_version != FEEDBACK_SCHEMA_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: telemetry.schema_version,
                expected: FEEDBACK_SCHEMA_VERSION,
            }));
        }
        Ok(telemetry)
    }

    fn write_telemetry_locked(
        &self,
        key: &owo_core::MasterKey,
        telemetry: &FeedbackTelemetry,
    ) -> StoreResult<()> {
        let plaintext = Zeroizing::new(serde_json::to_vec(telemetry).map_err(|err| {
            StoreError::Serialization {
                context: FEEDBACK_TELEMETRY_FILENAME,
                message: err.to_string(),
            }
        })?);
        let envelope = encrypt_record(key, AAD_FEEDBACK_TELEMETRY, &plaintext)?;
        atomic_write_private(&self.root_dir, FEEDBACK_TELEMETRY_FILENAME, &envelope)?;
        Ok(())
    }

    fn load_eval_history_locked(&self) -> StoreResult<EvalHistoryStore> {
        let envelope = match read_bounded_private(
            &self.root_dir,
            Path::new(EVAL_HISTORY_FILENAME),
            MAX_FEEDBACK_META_FILE_BYTES,
        ) {
            Ok(bytes) => bytes,
            Err(OwoError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Ok(EvalHistoryStore::default());
            }
            Err(err) => return Err(StoreError::Core(err)),
        };
        let key = self
            .key_provider
            .load_key()?
            .ok_or(StoreError::MissingMasterKey)?;
        let plaintext = decrypt_record(&key, AAD_EVAL_HISTORY, &envelope)?;
        let history: EvalHistoryStore =
            serde_json::from_slice(plaintext.expose()).map_err(|err| {
                StoreError::Deserialization {
                    context: EVAL_HISTORY_FILENAME,
                    message: err.to_string(),
                }
            })?;
        if history.schema_version != FEEDBACK_SCHEMA_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: history.schema_version,
                expected: FEEDBACK_SCHEMA_VERSION,
            }));
        }
        Ok(history)
    }

    fn prune_with_index_locked(
        &self,
        index: &mut FeedbackIndex,
        retention_days: u16,
        max_traces: usize,
        max_disk_bytes: u64,
        now_unix_ms: u64,
    ) -> StoreResult<PruneReport> {
        index.sort_newest_first();
        let mut report = PruneReport::default();

        // 1. Age-based retention cutoff.
        let cutoff_ms =
            now_unix_ms.saturating_sub(u64::from(retention_days).saturating_mul(MS_PER_DAY));
        let mut to_evict: Vec<String> = Vec::new();
        for entry in &index.entries {
            if entry.created_at_unix_ms < cutoff_ms {
                to_evict.push(entry.trace_id.clone());
            }
        }
        for id in &to_evict {
            if remove_optional_file(&self.traces_dir, &trace_filename(id)?)? {
                report.traces_removed += 1;
            }
            if remove_optional_file(&self.audio_dir, &audio_filename(id)?)? {
                report.audio_removed += 1;
            }
        }
        let evicted_set: HashSet<&str> = to_evict.iter().map(String::as_str).collect();
        index
            .entries
            .retain(|e| !evicted_set.contains(e.trace_id.as_str()));

        // 2. Count-based cap (evict oldest entries from tail since index is sorted newest-first).
        while index.entries.len() > max_traces {
            if let Some(oldest) = index.entries.pop() {
                if remove_optional_file(&self.traces_dir, &trace_filename(&oldest.trace_id)?)? {
                    report.traces_removed += 1;
                }
                if remove_optional_file(&self.audio_dir, &audio_filename(&oldest.trace_id)?)? {
                    report.audio_removed += 1;
                }
            }
        }

        // 3. Disk-quota cap: drop oldest audio files first, then oldest traces deterministically.
        let mut disk_bytes = self.total_disk_bytes_locked()?;
        if disk_bytes > max_disk_bytes {
            // Pass A: evict oldest audio files while preserving text traces.
            for entry in index.entries.iter_mut().rev() {
                if disk_bytes <= max_disk_bytes {
                    break;
                }
                if entry.has_audio {
                    let fname = audio_filename(&entry.trace_id)?;
                    if remove_optional_file(&self.audio_dir, &fname)? {
                        report.audio_removed += 1;
                        entry.has_audio = false;
                        disk_bytes = self.total_disk_bytes_locked()?;
                    }
                }
            }
            // Pass B: if still over quota, evict oldest traces until under quota.
            while disk_bytes > max_disk_bytes && !index.entries.is_empty() {
                if let Some(oldest) = index.entries.pop() {
                    if remove_optional_file(&self.traces_dir, &trace_filename(&oldest.trace_id)?)? {
                        report.traces_removed += 1;
                    }
                    if remove_optional_file(&self.audio_dir, &audio_filename(&oldest.trace_id)?)? {
                        report.audio_removed += 1;
                    }
                    disk_bytes = self.total_disk_bytes_locked()?;
                }
            }
        }

        report.remaining_bytes = disk_bytes;
        Ok(report)
    }

    fn total_disk_bytes_locked(&self) -> StoreResult<u64> {
        let mut total = 0_u64;
        for dir in [&self.root_dir, &self.traces_dir, &self.audio_dir] {
            let entries = match fs::read_dir(dir) {
                Ok(it) => it,
                Err(err) if err.kind() == ErrorKind::NotFound => continue,
                Err(source) => {
                    return Err(StoreError::Io {
                        context: "measure feedback vault disk usage",
                        source,
                    });
                }
            };
            for item in entries {
                let entry = item.map_err(|source| StoreError::Io {
                    context: "read feedback vault directory entry",
                    source,
                })?;
                let meta = fs::symlink_metadata(entry.path()).map_err(|source| StoreError::Io {
                    context: "stat feedback vault entry",
                    source,
                })?;
                if meta.is_file() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
        Ok(total)
    }
}

fn trace_aad(id: &str) -> String {
    format!("feedback:trace:{id}")
}

fn audio_aad(id: &str) -> String {
    format!("feedback:audio:{id}")
}

fn trace_filename(id: &str) -> StoreResult<String> {
    validate_transcript_id(id)?;
    Ok(format!("{id}.{FEEDBACK_TRACE_EXTENSION}"))
}

fn audio_filename(id: &str) -> StoreResult<String> {
    validate_transcript_id(id)?;
    Ok(format!("{id}.{FEEDBACK_AUDIO_EXTENSION}"))
}

fn remove_optional_file(dir: &Path, filename: &str) -> StoreResult<bool> {
    let target = validate_safe_subpath(dir, Path::new(filename))?;
    match fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StoreError::Core(OwoError::SymlinkRejected { path: target }));
            }
            if !meta.is_file() {
                return Ok(false);
            }
            fs::remove_file(&target).map_err(|source| StoreError::Io {
                context: "remove feedback vault file",
                source,
            })?;
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(source) => Err(StoreError::Io {
            context: "inspect feedback vault file before removal",
            source,
        }),
    }
}

fn remove_regular_files_in_dir(dir: &Path) -> StoreResult<()> {
    let entries = match fs::read_dir(dir) {
        Ok(it) => it,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(source) => {
            return Err(StoreError::Io {
                context: "list feedback directory for purge",
                source,
            });
        }
    };
    for item in entries {
        let entry = item.map_err(|source| StoreError::Io {
            context: "iterate feedback directory for purge",
            source,
        })?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|source| StoreError::Io {
            context: "stat feedback file for purge",
            source,
        })?;
        if meta.file_type().is_symlink() {
            return Err(StoreError::Core(OwoError::SymlinkRejected { path }));
        }
        if meta.is_file() {
            fs::remove_file(&path).map_err(|source| StoreError::Io {
                context: "unlink feedback file during purge",
                source,
            })?;
        }
    }
    Ok(())
}
