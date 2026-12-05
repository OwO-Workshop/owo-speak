//! Pure data models, validation rules, pagination logic, and Markdown rendering for `owo-store`.

use std::collections::HashSet;
use std::fmt;
use std::path::Path;

use owo_core::{
    AppContext, MAX_APP_IDENTIFIER_CHARS, MAX_RECORD_ID_CHARS, OwoError, SessionMode, SpeakerLabel,
    ToneProfile, TranscriptRecord,
};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::error::{StoreError, StoreResult};

/// File extension for AEAD-encrypted transcript records (`<id>.owot`).
pub const TRANSCRIPT_FILE_EXTENSION: &str = "owot";
/// Encrypted store metadata index filename (`index.enc`).
pub const INDEX_FILENAME: &str = "index.enc";
/// Canonical AEAD AAD record identifier for `index.enc`.
pub const INDEX_AAD_ID: &str = "index";
/// Current schema version for encrypted `index.enc` payloads.
pub const INDEX_SCHEMA_VERSION: u16 = 1;
/// Current schema version for encrypted `<id>.owot` transcript payloads.
pub const TRANSCRIPT_PAYLOAD_VERSION: u16 = 1;
/// Maximum encrypted transcript file size accepted on read (16 MiB).
pub const MAX_TRANSCRIPT_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum encrypted index file size accepted on read (4 MiB).
pub const MAX_INDEX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum UTF-8 byte length for a transcript's clean rendered text (8 MiB).
pub const MAX_CLEAN_TEXT_BYTES: usize = 8 * 1024 * 1024;
/// Maximum character count for an optional transcript title (256 chars).
pub const MAX_TITLE_CHARS: usize = 256;
/// Maximum segment count permitted in a single transcript record (50,000 segments).
pub const MAX_SEGMENTS_PER_TRANSCRIPT: usize = 50_000;
/// Maximum number of transcript summaries tracked in `index.enc` (50,000 entries).
pub const MAX_INDEX_ENTRIES: usize = 50_000;
/// Default page size returned by `list_transcripts` when omitted by a caller.
pub const DEFAULT_PAGE_LIMIT: usize = 50;
/// Hard ceiling on page size returned by `list_transcripts` (100 entries per response).
pub const MAX_PAGE_LIMIT: usize = 100;

/// Redaction sentinel emitted by custom `Debug` implementations on sensitive fields.
const REDACTED: &str = "[REDACTED]";

/// Minimal frontmost application metadata persisted alongside a transcript (no scraped window text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptAppContext {
    /// macOS bundle identifier of the target app (e.g. `com.apple.Terminal`).
    pub bundle_id: String,
    /// Human-readable display name of the target app.
    pub app_name: String,
    /// Cleanup tone profile used during the session.
    pub tone: ToneProfile,
}

impl TranscriptAppContext {
    /// Validates identifier length and rejects control characters.
    ///
    /// Both fields must be non-blank and at most [`MAX_APP_IDENTIFIER_CHARS`]; `bundle_id` must
    /// also have no edge whitespace. Fails with the first violation.
    pub fn validate(&self) -> StoreResult<()> {
        validate_single_line(
            "app_context.bundle_id",
            &self.bundle_id,
            MAX_APP_IDENTIFIER_CHARS,
            true,
        )?;
        validate_single_line(
            "app_context.app_name",
            &self.app_name,
            MAX_APP_IDENTIFIER_CHARS,
            false,
        )?;
        Ok(())
    }
}

impl From<&AppContext> for TranscriptAppContext {
    fn from(ctx: &AppContext) -> Self {
        Self {
            bundle_id: ctx.bundle_id.clone(),
            app_name: ctx.app_name.clone(),
            tone: ctx.tone,
        }
    }
}

/// Complete decrypted transcript record persisted inside `<id>.owot`.
///
/// Redacts `title` and `clean_text` in `Debug` output and zeroizes both fields on drop
/// alongside `TranscriptRecord`'s segment text zeroization.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredTranscript {
    /// Schema version of this JSON payload (must equal [`TRANSCRIPT_PAYLOAD_VERSION`]).
    pub payload_version: u16,
    /// Core `owo-core` transcript record holding canonical ID, mode, timestamps, and segments.
    pub record: TranscriptRecord,
    /// Last-modified wall-clock timestamp in Unix epoch milliseconds (`>= record.created_at_unix_ms`).
    pub updated_at_unix_ms: u64,
    /// Optional user-facing title for the dictation or meeting.
    pub title: Option<String>,
    /// Optional non-sensitive frontmost application metadata active during capture.
    pub app_context: Option<TranscriptAppContext>,
    /// Clean rendered transcript text.
    pub clean_text: String,
}

impl StoredTranscript {
    /// Constructs and validates a new [`StoredTranscript`] at [`TRANSCRIPT_PAYLOAD_VERSION`].
    ///
    /// Fails as [`Self::validate`] does.
    pub fn new(
        record: TranscriptRecord,
        updated_at_unix_ms: u64,
        title: Option<String>,
        app_context: Option<TranscriptAppContext>,
        clean_text: impl Into<String>,
    ) -> StoreResult<Self> {
        let transcript = Self {
            payload_version: TRANSCRIPT_PAYLOAD_VERSION,
            record,
            updated_at_unix_ms,
            title,
            app_context,
            clean_text: clean_text.into(),
        };
        transcript.validate()?;
        Ok(transcript)
    }

    /// Validates payload version, record ID, monotonic segment timestamps, and field bounds.
    ///
    /// Also requires `updated_at_unix_ms >= created_at_unix_ms`, at most
    /// [`MAX_SEGMENTS_PER_TRANSCRIPT`] segments, and a `clean_text` within
    /// [`MAX_CLEAN_TEXT_BYTES`] whose only control chars are `\n`, `\r`, `\t`. Fails with the
    /// first violation.
    pub fn validate(&self) -> StoreResult<()> {
        if self.payload_version != TRANSCRIPT_PAYLOAD_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: self.payload_version,
                expected: TRANSCRIPT_PAYLOAD_VERSION,
            }));
        }
        validate_transcript_id(&self.record.record_id)?;
        self.record.validate()?;
        if self.record.segments.len() > MAX_SEGMENTS_PER_TRANSCRIPT {
            return Err(StoreError::LimitExceeded {
                field: "segments",
                actual: self.record.segments.len(),
                max: MAX_SEGMENTS_PER_TRANSCRIPT,
            });
        }
        for pair in self.record.segments.windows(2) {
            let prev = &pair[0];
            let cur = &pair[1];
            if cur.start_ms < prev.start_ms {
                return Err(StoreError::Core(OwoError::InvalidDomainValue {
                    field: "segments.start_ms",
                    reason: format!(
                        "segment start_ms ({}) must be monotonic (>= previous {})",
                        cur.start_ms, prev.start_ms
                    ),
                }));
            }
            if cur.host_time_ns < prev.host_time_ns {
                return Err(StoreError::Core(OwoError::InvalidDomainValue {
                    field: "segments.host_time_ns",
                    reason: format!(
                        "segment host_time_ns ({}) must be monotonic (>= previous {})",
                        cur.host_time_ns, prev.host_time_ns
                    ),
                }));
            }
        }
        if self.updated_at_unix_ms < self.record.created_at_unix_ms {
            return Err(StoreError::Core(OwoError::InvalidDomainValue {
                field: "updated_at_unix_ms",
                reason: format!(
                    "updated_at_unix_ms ({}) must be >= created_at_unix_ms ({})",
                    self.updated_at_unix_ms, self.record.created_at_unix_ms
                ),
            }));
        }
        if let Some(title) = &self.title {
            validate_single_line("title", title, MAX_TITLE_CHARS, false)?;
        }
        if let Some(ctx) = &self.app_context {
            ctx.validate()?;
        }
        if self.clean_text.len() > MAX_CLEAN_TEXT_BYTES {
            return Err(StoreError::LimitExceeded {
                field: "clean_text",
                actual: self.clean_text.len(),
                max: MAX_CLEAN_TEXT_BYTES,
            });
        }
        if self
            .clean_text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err(StoreError::Core(OwoError::InvalidDomainValue {
                field: "clean_text",
                reason: "clean_text must not contain NUL or non-whitespace control characters"
                    .to_owned(),
            }));
        }
        Ok(())
    }

    /// Derives a [`TranscriptSummary`] for storage inside encrypted `index.enc`.
    ///
    /// `duration_ms` is the largest segment `end_ms`, or `0` with no segments.
    pub fn summary(&self) -> TranscriptSummary {
        let duration_ms = self
            .record
            .segments
            .iter()
            .map(|seg| seg.end_ms)
            .max()
            .unwrap_or(0);
        TranscriptSummary {
            id: self.record.record_id.clone(),
            mode: self.record.mode,
            created_at_unix_ms: self.record.created_at_unix_ms,
            updated_at_unix_ms: self.updated_at_unix_ms,
            title: self.title.clone(),
            app_bundle_id: self.app_context.as_ref().map(|c| c.bundle_id.clone()),
            app_name: self.app_context.as_ref().map(|c| c.app_name.clone()),
            segment_count: self.record.segments.len(),
            duration_ms,
        }
    }
}

impl fmt::Debug for StoredTranscript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredTranscript")
            .field("payload_version", &self.payload_version)
            .field("record", &self.record)
            .field("updated_at_unix_ms", &self.updated_at_unix_ms)
            .field("title", &self.title.as_ref().map(|_| REDACTED))
            .field("app_context", &self.app_context)
            .field("clean_text", &REDACTED)
            .finish()
    }
}

impl Drop for StoredTranscript {
    fn drop(&mut self) {
        if let Some(title) = &mut self.title {
            title.zeroize();
        }
        self.clean_text.zeroize();
    }
}

impl ZeroizeOnDrop for StoredTranscript {}

/// Metadata summary for a single transcript, persisted exclusively inside encrypted `index.enc`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptSummary {
    /// Canonical transcript identifier.
    pub id: String,
    /// Session mode (`dictation` or `meeting`).
    pub mode: SessionMode,
    /// Creation timestamp in Unix epoch milliseconds.
    pub created_at_unix_ms: u64,
    /// Last-updated timestamp in Unix epoch milliseconds.
    pub updated_at_unix_ms: u64,
    /// Optional user-facing title (redacted in `Debug`, zeroized on drop).
    pub title: Option<String>,
    /// Optional frontmost app bundle identifier.
    pub app_bundle_id: Option<String>,
    /// Optional frontmost app display name.
    pub app_name: Option<String>,
    /// Number of utterance segments in the transcript.
    pub segment_count: usize,
    /// Maximum segment end offset in milliseconds (`0` when no segments).
    pub duration_ms: u64,
}

impl TranscriptSummary {
    /// Validates summary identifier, timestamps, and optional metadata bounds.
    ///
    /// Fails with the first violation: a bad id, `updated < created`, or a title or app field
    /// that is blank, too long, or has control characters.
    pub fn validate(&self) -> StoreResult<()> {
        validate_transcript_id(&self.id)?;
        if self.updated_at_unix_ms < self.created_at_unix_ms {
            return Err(StoreError::Core(OwoError::InvalidDomainValue {
                field: "updated_at_unix_ms",
                reason: "updated_at_unix_ms must be >= created_at_unix_ms".to_owned(),
            }));
        }
        if let Some(title) = &self.title {
            validate_single_line("title", title, MAX_TITLE_CHARS, false)?;
        }
        if let Some(bundle_id) = &self.app_bundle_id {
            validate_single_line("app_bundle_id", bundle_id, MAX_APP_IDENTIFIER_CHARS, true)?;
        }
        if let Some(app_name) = &self.app_name {
            validate_single_line("app_name", app_name, MAX_APP_IDENTIFIER_CHARS, false)?;
        }
        Ok(())
    }
}

impl fmt::Debug for TranscriptSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscriptSummary")
            .field("id", &self.id)
            .field("mode", &self.mode)
            .field("created_at_unix_ms", &self.created_at_unix_ms)
            .field("updated_at_unix_ms", &self.updated_at_unix_ms)
            .field("title", &self.title.as_ref().map(|_| REDACTED))
            .field("app_bundle_id", &self.app_bundle_id)
            .field("app_name", &self.app_name)
            .field("segment_count", &self.segment_count)
            .field("duration_ms", &self.duration_ms)
            .finish()
    }
}

impl Drop for TranscriptSummary {
    fn drop(&mut self) {
        if let Some(title) = &mut self.title {
            title.zeroize();
        }
    }
}

impl ZeroizeOnDrop for TranscriptSummary {}

/// Encrypted metadata index persisted atomically as `index.enc`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreIndex {
    /// Schema version (must equal [`INDEX_SCHEMA_VERSION`]).
    pub schema_version: u16,
    /// Ordered metadata summaries (newest `updated_at_unix_ms` first, tie-broken by `id`).
    pub entries: Vec<TranscriptSummary>,
}

impl Default for StoreIndex {
    fn default() -> Self {
        Self {
            schema_version: INDEX_SCHEMA_VERSION,
            entries: Vec::new(),
        }
    }
}

impl StoreIndex {
    /// Validates index schema version, entry count ceiling, and every entry.
    ///
    /// Also fails on a duplicate transcript id.
    pub fn validate(&self) -> StoreResult<()> {
        if self.schema_version != INDEX_SCHEMA_VERSION {
            return Err(StoreError::Core(OwoError::UnsupportedFormatVersion {
                found: self.schema_version,
                expected: INDEX_SCHEMA_VERSION,
            }));
        }
        if self.entries.len() > MAX_INDEX_ENTRIES {
            return Err(StoreError::LimitExceeded {
                field: "index.entries",
                actual: self.entries.len(),
                max: MAX_INDEX_ENTRIES,
            });
        }
        let mut seen_ids = HashSet::with_capacity(self.entries.len());
        for entry in &self.entries {
            entry.validate()?;
            if !seen_ids.insert(entry.id.as_str()) {
                return Err(StoreError::Core(OwoError::InvalidDomainValue {
                    field: "index.entries",
                    reason: format!("duplicate transcript id `{}` in store index", entry.id),
                }));
            }
        }
        Ok(())
    }

    /// Inserts or replaces a transcript summary and maintains deterministic descending sort order.
    ///
    /// Fails, leaving the index unchanged, when `summary` is invalid or a new id would pass
    /// [`MAX_INDEX_ENTRIES`].
    pub fn upsert(&mut self, summary: TranscriptSummary) -> StoreResult<()> {
        summary.validate()?;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.id == summary.id) {
            *existing = summary;
        } else {
            if self.entries.len() >= MAX_INDEX_ENTRIES {
                return Err(StoreError::LimitExceeded {
                    field: "index.entries",
                    // saturating_add - only the count in the error; it cannot overflow here.
                    actual: self.entries.len().saturating_add(1),
                    max: MAX_INDEX_ENTRIES,
                });
            }
            self.entries.push(summary);
        }
        self.entries.sort_by(|a, b| {
            b.updated_at_unix_ms
                .cmp(&a.updated_at_unix_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(())
    }

    /// Removes the summary matching `id`, returning `true` when an entry was removed.
    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        self.entries.len() != before
    }

    /// Slices a bounded page of summaries after validating pagination bounds.
    ///
    /// An `offset` past the end gives an empty page. Fails with
    /// [`StoreError::InvalidPagination`] when `limit` is outside `1..=MAX_PAGE_LIMIT`.
    pub fn page(&self, offset: usize, limit: usize) -> StoreResult<TranscriptPage> {
        if limit == 0 || limit > MAX_PAGE_LIMIT {
            return Err(StoreError::InvalidPagination {
                reason: format!("limit {limit} must be in 1..={MAX_PAGE_LIMIT}"),
            });
        }
        let total = self.entries.len();
        let transcripts = if offset >= total {
            Vec::new()
        } else {
            self.entries
                .iter()
                .skip(offset)
                .take(limit)
                .cloned()
                .collect()
        };
        Ok(TranscriptPage {
            total,
            offset,
            limit,
            transcripts,
        })
    }
}

/// Paginated slice of decrypted transcript summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranscriptPage {
    /// Total number of transcripts currently tracked in the index.
    pub total: usize,
    /// Zero-based offset applied to the sorted index.
    pub offset: usize,
    /// Effective page size requested (`1..=MAX_PAGE_LIMIT`).
    pub limit: usize,
    /// Summaries in this page.
    pub transcripts: Vec<TranscriptSummary>,
}

/// Validates a transcript ID as a strict filename- and AAD-safe ASCII slug.
///
/// Rejects empty or oversized IDs, leading `.`, `..`, `/`, `\`, control chars, non-ASCII bytes,
/// and reserved index names (`index`, `index.enc`, case-insensitively) so no transcript ID can
/// collide with `index.enc` or its `"index"` AEAD AAD.
pub fn validate_transcript_id(id: &str) -> StoreResult<()> {
    if id.is_empty() || id.len() > MAX_RECORD_ID_CHARS {
        return Err(StoreError::InvalidTranscriptId {
            reason: format!("length must be in 1..={MAX_RECORD_ID_CHARS}"),
        });
    }
    if id.starts_with('.') || id.contains("..") {
        return Err(StoreError::InvalidTranscriptId {
            reason: "identifier must not start with `.` or contain `..`".to_owned(),
        });
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(StoreError::InvalidTranscriptId {
            reason: "identifier must contain only ASCII alphanumeric, `-`, `_`, or `.` characters"
                .to_owned(),
        });
    }
    if id.eq_ignore_ascii_case(INDEX_AAD_ID) || id.eq_ignore_ascii_case(INDEX_FILENAME) {
        return Err(StoreError::InvalidTranscriptId {
            reason: format!("identifier `{id}` is reserved for store index metadata"),
        });
    }
    Ok(())
}

/// Returns the canonical encrypted filename `<id>.owot` after validating `id`.
///
/// Fails as [`validate_transcript_id`] does.
pub fn transcript_filename(id: &str) -> StoreResult<String> {
    validate_transcript_id(id)?;
    Ok(format!("{id}.{TRANSCRIPT_FILE_EXTENSION}"))
}

/// Rejects paths pointing at or inside `/tmp` or `/private/tmp` (`.owo-spec/policies/security.md` §6).
///
/// A lexical check: a relative path is joined to the cwd, but symlinks are not resolved, so
/// callers canonicalize first where that matters. Fails with [`OwoError::UnsafePath`].
pub fn validate_non_tmp_dir(path: &Path) -> StoreResult<()> {
    if path.starts_with(Path::new("/tmp")) || path.starts_with(Path::new("/private/tmp")) {
        return Err(StoreError::Core(OwoError::UnsafePath {
            reason: "private store paths must not live under /tmp or /private/tmp".to_owned(),
        }));
    }
    if path.is_relative()
        && let Ok(cwd) = std::env::current_dir()
    {
        let resolved = cwd.join(path);
        if resolved.starts_with(Path::new("/tmp"))
            || resolved.starts_with(Path::new("/private/tmp"))
        {
            return Err(StoreError::Core(OwoError::UnsafePath {
                reason: "private store paths must not resolve under /tmp or /private/tmp"
                    .to_owned(),
            }));
        }
    }
    Ok(())
}

/// Formats a millisecond offset as `MM:SS.s` (tenths of a second, zero-padded minutes/seconds).
///
/// Truncates to the tenth; minutes do not wrap into hours, so `MM` can grow past two digits.
pub fn format_timestamp_ms(ms: u64) -> String {
    let total_tenths = ms / 100;
    let tenths = total_tenths % 10;
    let total_secs = total_tenths / 10;
    let secs = total_secs % 60;
    let mins = total_secs / 60;
    format!("{mins:02}:{secs:02}.{tenths}")
}

/// Renders a clean timestamped Markdown view of `transcript` into a zeroizing string buffer.
///
/// Output lines follow `[MM:SS.s] Me: ...` / `[MM:SS.s] Others: ...` / `[MM:SS.s] Speaker N: ...`
/// in monotonic segment order, under a heading (title, else id) and ID/mode/created/app lines.
/// A transcript with no segments renders `clean_text` as its body instead.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
pub fn render_transcript_markdown(transcript: &StoredTranscript) -> Zeroizing<String> {
    use std::fmt::Write as _;

    let mut out = Zeroizing::new(String::new());
    let heading = transcript
        .title
        .as_deref()
        .unwrap_or(&transcript.record.record_id);
    let mode_label = match transcript.record.mode {
        SessionMode::Dictation => "Dictation",
        SessionMode::Meeting => "Meeting",
    };

    let _ = writeln!(out, "# {heading}");
    let _ = writeln!(out);
    let _ = writeln!(out, "- ID: `{}`", transcript.record.record_id);
    let _ = writeln!(out, "- Mode: {mode_label}");
    let _ = writeln!(
        out,
        "- Created (Unix ms): {}",
        transcript.record.created_at_unix_ms
    );
    if let Some(ctx) = &transcript.app_context {
        let _ = writeln!(out, "- App: {} (`{}`)", ctx.app_name, ctx.bundle_id);
    }
    let _ = writeln!(out);

    if transcript.record.segments.is_empty() {
        if !transcript.clean_text.is_empty() {
            let _ = writeln!(out, "{}", transcript.clean_text);
        }
        return out;
    }

    for segment in &transcript.record.segments {
        let ts = format_timestamp_ms(segment.start_ms);
        match segment.speaker {
            SpeakerLabel::Me => {
                let _ = writeln!(out, "[{ts}] Me: {}", segment.text);
            }
            SpeakerLabel::Others => {
                let _ = writeln!(out, "[{ts}] Others: {}", segment.text);
            }
            SpeakerLabel::Speaker(num) => {
                let _ = writeln!(out, "[{ts}] Speaker {num}: {}", segment.text);
            }
        }
    }

    out
}

/// Validates a non-empty, bounded single-line string with no control characters.
///
/// `field` names the value in errors; `max_chars` counts chars, not bytes; with
/// `reject_edge_whitespace` leading or trailing whitespace also fails. Fails with the first
/// violation.
fn validate_single_line(
    field: &'static str,
    value: &str,
    max_chars: usize,
    reject_edge_whitespace: bool,
) -> StoreResult<()> {
    if value.trim().is_empty() {
        return Err(StoreError::Core(OwoError::InvalidDomainValue {
            field,
            reason: "value must not be empty or whitespace-only".to_owned(),
        }));
    }
    if reject_edge_whitespace && value.trim() != value {
        return Err(StoreError::Core(OwoError::InvalidDomainValue {
            field,
            reason: "identifier must not have leading or trailing whitespace".to_owned(),
        }));
    }
    if value.chars().count() > max_chars {
        return Err(StoreError::LimitExceeded {
            field,
            actual: value.chars().count(),
            max: max_chars,
        });
    }
    if value.chars().any(char::is_control) {
        return Err(StoreError::Core(OwoError::InvalidDomainValue {
            field,
            reason: "value must not contain control characters".to_owned(),
        }));
    }
    Ok(())
}
