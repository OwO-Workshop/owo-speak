//! `owo-speak feedback` CLI handlers, ADR-0002 / PII redaction & leak scanning,
//! gold dogfood & in-memory audio evaluation (`--suite dogfood` / `--suite dogfood-audio`),
//! and `--compare-last` / `--record-history` regression gates backed by encrypted `eval_history.enc`.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use owo_asr::{
    AsrBackend, AsrRequest, HallucinationFilter, HallucinationFilterConfig, MAX_SEGMENT_SAMPLES,
};
use owo_audio::{AudioResampler, TARGET_SAMPLE_RATE_HZ};
use owo_core::{
    AppContext, DictionaryEntry, KeyProvider, ToneProfile, atomic_write_private, ensure_private_dir,
};
use owo_dictation::{
    STATIC_SYSTEM_PROMPT, diff_word_substitutions, looks_like_secret, merge_into_dictionary,
};
use owo_eval::metrics::{EditCounts, compute_wer};
use owo_eval::runner::{
    EvalRunMode, EvalThresholds, GateCheckResult, evaluate_with_mode, load_baseline_json,
};
use owo_eval::safety::SafetyConfig;
use owo_eval::schema::{
    AudioMeta, EvalCase, EvalCategory, EvalMode, PredictionRecord, SafetyClass, StageLatenciesUs,
    load_dataset_jsonl,
};
use owo_llm::CleanupBackend;
use owo_store::{
    EvalHistoryEntry, FeedbackStore, FeedbackTrace, FeedbackTraceSummary, InjectionOutcomeKind,
    PostPasteEditRecord, PostPasteOutcomeKind, ProgressiveClauseTrace, build_feedback_summary,
    load_dictionary, save_dictionary_encrypted, validate_non_tmp_dir, validate_transcript_id,
};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::cli::{
    DictSuggestionsCommand, EvalBackendChoice, EvalSuiteFilter, FeedbackCommand,
    FeedbackExportFormat,
};
use crate::commands::{
    AppEnv, ClipboardCopier, LiveEvalOutcome, evaluate_single_case, load_speak_config, now_unix_ms,
    open_eval_cleanup_backend, save_speak_config,
};
use crate::error::{AppError, AppResult};
use crate::live_app::open_live_asr_backend_for_model;
use crate::wav::{decode_wav_bytes, encode_wav_pcm16};

/// Milliseconds in a minute, the `m` unit of `--since` windows.
const MS_PER_MINUTE: u64 = 60_000;
/// Milliseconds in an hour, the `h` unit of `--since` windows.
const MS_PER_HOUR: u64 = 3_600_000;
/// Milliseconds in a day, the `d` unit of `--since` windows.
const MS_PER_DAY: u64 = 86_400_000;
/// Milliseconds in a week, the `w` unit of `--since` windows.
const MS_PER_WEEK: u64 = 7 * MS_PER_DAY;
/// Slack allowed when `--compare-last` compares a metric with the previous run.
///
/// It absorbs float rounding so an identical rerun never fails, while any regression
/// above 1e-6 (0.0001 percentage point) still does.
const COMPARE_LAST_EPSILON: f64 = 1e-6;

/// Known secret prefixes matched by the ADR-0002 privacy scanner & redactor.
const SECRET_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "sk-ant-",
    "sk-proj-",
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
    "glpat-",
    "npm_",
    "pypi-",
    "hf_",
    "sq0",
];

/// Machine-readable privacy/ADR-0002 leak category (never carries secret payload values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeakKind {
    /// macOS `/Users/<name>/` home directory path.
    UsersPath,
    /// macOS `/Volumes/<name>/` volume path.
    VolumesPath,
    /// CGNAT RFC 6598 IPv4 address (100.64/10 range).
    TailscaleIp,
    /// PEM asymmetric key armor header.
    PrivateKey,
    /// API key or credential token prefix (`ghp_`, `sk-ant-`, `AKIA`, etc.).
    SecretToken,
    /// High-entropy secret-like token.
    HighEntropySecret,
    /// Email address (`user@domain.tld`).
    EmailAddress,
    /// Phone number, SSN, or payment card digit sequence.
    PhoneOrCardNumber,
}

impl LeakKind {
    /// Human-readable label safe to print in diagnostics (zero secret material).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UsersPath => "adr0002_users_path",
            Self::VolumesPath => "adr0002_volumes_path",
            Self::TailscaleIp => "adr0002_tailscale_ip",
            Self::PrivateKey => "adr0002_private_key",
            Self::SecretToken => "adr0002_secret_token",
            Self::HighEntropySecret => "high_entropy_secret",
            Self::EmailAddress => "pii_email",
            Self::PhoneOrCardNumber => "pii_phone_or_card",
        }
    }
}

/// Scans `text` for ADR-0002 privacy leaks and common PII patterns without echoing values.
#[must_use]
pub fn scan_adr0002_leaks(text: &str) -> Vec<LeakKind> {
    let mut kinds = Vec::new();
    let lower = text.to_ascii_lowercase();

    if contains_prefixed_path(&lower, "/users/") {
        push_unique(&mut kinds, LeakKind::UsersPath);
    }
    if contains_prefixed_path(&lower, "/volumes/") {
        push_unique(&mut kinds, LeakKind::VolumesPath);
    }
    if contains_private_key_header(&lower) {
        push_unique(&mut kinds, LeakKind::PrivateKey);
    }
    if contains_tailscale_ip(text) {
        push_unique(&mut kinds, LeakKind::TailscaleIp);
    }

    for raw_token in text.split_whitespace() {
        let token = trim_token_edges(raw_token);
        if token.is_empty() {
            continue;
        }
        let tok_lower = token.to_ascii_lowercase();
        if has_secret_prefix(&tok_lower) {
            push_unique(&mut kinds, LeakKind::SecretToken);
            continue;
        }
        if looks_like_email(token) {
            push_unique(&mut kinds, LeakKind::EmailAddress);
            continue;
        }
        if looks_like_phone_or_card_token(token) {
            push_unique(&mut kinds, LeakKind::PhoneOrCardNumber);
            continue;
        }
        if looks_like_secret(token)
            && !tok_lower.starts_with("http://")
            && !tok_lower.starts_with("https://")
            && !tok_lower.starts_with('/')
        {
            push_unique(&mut kinds, LeakKind::HighEntropySecret);
        }
    }

    // Per-token checks miss digit groups split by spaces, e.g. `4111 1111 1111 1111` or `(555) 123-4567`.
    if contains_spaced_phone_or_card(text) {
        push_unique(&mut kinds, LeakKind::PhoneOrCardNumber);
    }

    kinds
}

/// Redacts PII and ADR-0002 sensitive patterns in `text` for safe-by-default CLI output.
#[must_use]
pub fn redact_pii_and_adr0002(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    // A PEM body is base64 lines the token rules miss, so the whole block goes.
    let mut lines_out = Vec::new();
    let mut in_private_key = false;
    for line in text.split('\n') {
        let lower_line = line.to_ascii_lowercase();
        if contains_private_key_header(&lower_line) {
            in_private_key = true;
            lines_out.push("[REDACTED_KEY]".to_owned());
            continue;
        }
        if in_private_key {
            if lower_line.contains("end ") && lower_line.contains("private key") {
                in_private_key = false;
            }
            continue;
        }
        lines_out.push(redact_line_tokens(line));
    }
    lines_out.join("\n")
}

/// Redacts one line token by token, keeping the original whitespace, then masks spaced digit runs.
fn redact_line_tokens(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut idx = 0_usize;
    let bytes = line.as_bytes();

    while idx < bytes.len() {
        if bytes[idx].is_ascii_whitespace() {
            out.push(bytes[idx] as char);
            idx += 1;
            continue;
        }
        let start = idx;
        while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let raw_tok = &line[start..idx];
        out.push_str(&redact_single_token(raw_tok));
    }

    // The token pass sees one digit group at a time; spaced card and phone runs need this second pass.
    redact_spaced_digit_runs(&out)
}

/// Returns `raw_tok` with its core replaced by the first matching `[REDACTED_*]` marker.
///
/// Checks run path, IP, secret prefix, email, phone/card, then high-entropy secret, so the
/// first kind wins. Surrounding punctuation stays; a token with no match comes back unchanged.
fn redact_single_token(raw_tok: &str) -> String {
    let trimmed = trim_token_edges(raw_tok);
    if trimmed.is_empty() {
        return raw_tok.to_owned();
    }
    let lower = trimmed.to_ascii_lowercase();

    if contains_prefixed_path(&lower, "/users/") || contains_prefixed_path(&lower, "/volumes/") {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_PATH]");
    }
    if contains_tailscale_ip(trimmed) {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_IP]");
    }
    if has_secret_prefix(&lower) {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_SECRET]");
    }
    if looks_like_email(trimmed) {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_EMAIL]");
    }
    if looks_like_phone_or_card_token(trimmed) {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_PII]");
    }
    if looks_like_secret(trimmed)
        && !lower.starts_with("http://")
        && !lower.starts_with("https://")
        && !lower.starts_with('/')
    {
        return replace_token_core(raw_tok, trimmed, "[REDACTED_SECRET]");
    }
    raw_tok.to_owned()
}

/// Swaps the `trimmed` core inside `raw_tok` for `replacement`, keeping the edge punctuation.
///
/// Returns `replacement` alone if `trimmed` is not inside `raw_tok`.
fn replace_token_core(raw_tok: &str, trimmed: &str, replacement: &str) -> String {
    if let Some(pos) = raw_tok.find(trimmed) {
        let mut out = String::with_capacity(raw_tok.len());
        out.push_str(&raw_tok[..pos]);
        out.push_str(replacement);
        out.push_str(&raw_tok[pos + trimmed.len()..]);
        out
    } else {
        replacement.to_owned()
    }
}

/// Replaces each run of two or more space-separated digit groups holding 9+ digits with `[REDACTED_PII]`.
///
/// Splits on single spaces only, so the line's other whitespace comes back as it was.
fn redact_spaced_digit_runs(line: &str) -> String {
    let tokens: Vec<&str> = line.split(' ').collect();
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0_usize;
    while i < tokens.len() {
        let mut j = i;
        let mut digits = 0_usize;
        while j < tokens.len() && is_digit_group_token(tokens[j]) {
            digits += tokens[j].chars().filter(char::is_ascii_digit).count();
            j += 1;
        }
        if j > i + 1 && digits >= 9 {
            out.push("[REDACTED_PII]".to_owned());
            i = j;
        } else {
            out.push(tokens[i].to_owned());
            i += 1;
        }
    }
    out.join(" ")
}

/// True when `tok` (edges trimmed) has 2+ digits and nothing but digits, `-`, `(`, `)` and `+`.
fn is_digit_group_token(tok: &str) -> bool {
    let trimmed = trim_token_edges(tok);
    if trimmed.is_empty() {
        return false;
    }
    let digits = trimmed.chars().filter(char::is_ascii_digit).count();
    digits >= 2
        && trimmed
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '(' | ')' | '+'))
}

/// True when `text` has two or more adjacent digit-group tokens totalling 9+ digits.
///
/// The scan-side twin of `redact_spaced_digit_runs`, splitting on any whitespace.
fn contains_spaced_phone_or_card(text: &str) -> bool {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut i = 0_usize;
    while i < tokens.len() {
        let mut j = i;
        let mut digits = 0_usize;
        while j < tokens.len() && is_digit_group_token(tokens[j]) {
            digits += tokens[j].chars().filter(char::is_ascii_digit).count();
            j += 1;
        }
        if j > i + 1 && digits >= 9 {
            return true;
        }
        i = if j > i { j } else { i + 1 };
    }
    false
}

/// Strips the punctuation and brackets that dictation wraps around a token, from both ends.
fn trim_token_edges(tok: &str) -> &str {
    tok.trim_matches(|c: char| {
        matches!(
            c,
            ',' | '.'
                | ';'
                | ':'
                | '!'
                | '?'
                | '"'
                | '\''
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '`'
        )
    })
}

/// True when `lower` has `prefix` followed by a non-empty name segment and a closing `/`.
///
/// The closing slash is required, so a bare `/Users/` mention or `/Users/name` at the end
/// of a sentence does not flag. `lower` must already be ASCII-lowercased.
fn contains_prefixed_path(lower: &str, prefix: &str) -> bool {
    let mut cursor = 0_usize;
    while let Some(rel) = lower[cursor..].find(prefix) {
        let after = &lower[cursor + rel + prefix.len()..];
        let mut seg_len = 0_usize;
        for ch in after.chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                seg_len += ch.len_utf8();
            } else {
                if seg_len > 0 && ch == '/' {
                    return true;
                }
                break;
            }
        }
        cursor += rel + prefix.len();
    }
    false
}

/// True when `lower` has `begin ` followed within 40 bytes by `private key` (any PEM key armor).
fn contains_private_key_header(lower: &str) -> bool {
    if let Some(pos) = lower.find("begin ") {
        let tail = &lower[pos + 6..];
        if let Some(pk) = tail.find("private key") {
            return pk <= 40;
        }
    }
    false
}

/// True when `text` holds a full IPv4 address in RFC 6598 100.64/10, the tailnet range.
///
/// The address must not follow another digit, so `1100.64.0.1` does not flag.
fn contains_tailscale_ip(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0_usize;
    while i + 7 <= bytes.len() {
        if &bytes[i..i + 4] == b"100."
            && (i == 0 || !bytes[i - 1].is_ascii_digit())
            && let Some(octets) = parse_ipv4_prefix(&text[i..])
            && octets[0] == 100
            && (64..=127).contains(&octets[1])
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Parses a dotted IPv4 address at the start of `s`, ignoring whatever follows it.
///
/// Returns `None` on a missing octet or dot, an octet over 255, or a 4th octet longer than 3 digits.
fn parse_ipv4_prefix(s: &str) -> Option<[u8; 4]> {
    let mut octets = [0_u8; 4];
    let mut cursor = 0_usize;
    for (slot_idx, slot) in octets.iter_mut().enumerate() {
        let rest = &s[cursor..];
        let digits: String = rest
            .chars()
            .take_while(char::is_ascii_digit)
            .take(3)
            .collect();
        if digits.is_empty() {
            return None;
        }
        let val: u8 = digits.parse().ok()?;
        *slot = val;
        cursor += digits.len();
        if slot_idx < 3 {
            if !s[cursor..].starts_with('.') {
                return None;
            }
            cursor += 1;
        } else if s[cursor..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
    }
    Some(octets)
}

/// True when `lower` starts with a `SECRET_PREFIXES` entry followed by 8+ more characters.
///
/// The 8-character tail keeps words like `sk-` or `hf_` mentioned on their own from flagging.
fn has_secret_prefix(lower: &str) -> bool {
    SECRET_PREFIXES.iter().any(|p| {
        if let Some(rest) = lower.strip_prefix(p) {
            rest.len() >= 8
        } else {
            false
        }
    })
}

/// True when `tok` is `local@domain` with one `@` and a dotted domain that neither starts nor ends with `.`.
fn looks_like_email(tok: &str) -> bool {
    let Some((local, domain)) = tok.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && !domain.is_empty()
        && !local.contains('@')
        && !domain.contains('@')
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
}

/// True when `tok` has no letters, 9+ digits, and only digits plus `-`, `.`, `(`, `)` and `+`.
fn looks_like_phone_or_card_token(tok: &str) -> bool {
    let digits = tok.chars().filter(char::is_ascii_digit).count();
    let alpha = tok.chars().filter(char::is_ascii_alphabetic).count();
    alpha == 0
        && digits >= 9
        && tok
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | '(' | ')' | '+'))
}

/// Appends `kind` unless `list` already holds it, keeping first-seen order.
fn push_unique(list: &mut Vec<LeakKind>, kind: LeakKind) {
    if !list.contains(&kind) {
        list.push(kind);
    }
}

/// Parses a human lookback window string (`30m`, `24h`, `7d`, `2w`, `all`) into milliseconds.
pub fn parse_since_window_ms(spec: &str) -> AppResult<Option<u64>> {
    let trimmed = spec.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "all" {
        return Ok(None);
    }
    let (num_part, unit) = trimmed.split_at(trimmed.len().saturating_sub(1));
    let count: u64 = num_part.parse().map_err(|_| AppError::CliUsage {
        message: format!("invalid --since window `{spec}` (use e.g. 30m, 24h, 7d, 2w, or all)"),
    })?;
    if count == 0 {
        return Err(AppError::CliUsage {
            message: format!("--since window `{spec}` must be greater than zero"),
        });
    }
    let mult = match unit {
        "m" => MS_PER_MINUTE,
        "h" => MS_PER_HOUR,
        "d" => MS_PER_DAY,
        "w" => MS_PER_WEEK,
        _ => {
            return Err(AppError::CliUsage {
                message: format!("unsupported --since unit in `{spec}` (use m, h, d, w, or all)"),
            });
        }
    };
    Ok(Some(count.saturating_mul(mult)))
}

/// `feedback status` output: the feedback config next to the vault's live summary.
#[derive(Debug, Clone, Serialize)]
struct FeedbackStatusView {
    /// Whether new dictations are recorded into the vault.
    enabled: bool,
    /// Whether each trace also keeps its encrypted audio.
    capture_audio: bool,
    /// Whether the app watches what the user does to the text after a paste.
    watch_post_paste_edits: bool,
    /// Days a trace is kept before `prune` drops it.
    retention_days: u16,
    /// Most traces the vault keeps; `prune` drops the oldest past this.
    max_traces: usize,
    /// Most MiB the vault may use; `prune` drops the oldest past this.
    max_disk_mb: u32,
    /// How learned word corrections reach the dictionary.
    dict_learning: owo_core::DictLearningMode,
    /// Times a correction must recur before it counts as ready to approve.
    dict_promote_threshold: u8,
    /// Bytes the vault uses on disk now.
    vault_disk_bytes: u64,
    /// Trace counts and outcome rates, flattened into the top level of the JSON.
    #[serde(flatten)]
    summary: owo_store::FeedbackSummaryResponse,
}

/// One trace as `feedback show` and `export traces-jsonl` print it.
///
/// Every free-text field is redacted unless `redacted` is false (`--raw`).
#[derive(Debug, Clone, Serialize)]
struct RedactedTraceView {
    /// Trace id, as stored.
    trace_id: String,
    /// When the dictation was recorded, Unix ms.
    created_at_unix_ms: u64,
    /// Bundle id of the app the text went into.
    app_bundle_id: String,
    /// Display name of that app.
    app_name: String,
    /// False only under `--raw`.
    redacted: bool,
    /// ASR transcript before cleanup.
    raw_asr: String,
    /// Pause-by-pause clauses previewed while the user spoke.
    progressive_clauses: Vec<ProgressiveClauseTrace>,
    /// Text handed to the cleanup model, if cleanup ran.
    cleanup_input: Option<String>,
    /// Raw cleanup model output, before guards.
    cleanup_output: Option<String>,
    /// Text that was pasted.
    final_text: String,
    /// Hand-written correct output, if labelled.
    gold_label: Option<String>,
    /// Free-form tags from `feedback label`.
    label_tags: Vec<String>,
    /// Which path produced the text, e.g. `guard_fallback`.
    execution_path: String,
    /// Guard rules the cleanup output broke.
    guard_violations: Vec<String>,
    /// Per-stage latency.
    latencies_ms: owo_store::StageLatenciesMs,
    /// How the paste went.
    injection_outcome: InjectionOutcomeKind,
    /// What the user did to the text after the paste, if watched.
    post_paste: Option<PostPasteEditRecord>,
    /// Whether the user flagged this trace.
    flagged: bool,
    /// Note given with the flag.
    flag_note: Option<String>,
    /// Whether encrypted audio is stored with the trace.
    has_audio: bool,
}

/// Builds the CLI view of `trace`, redacting every free-text field unless `raw` is set.
///
/// Ids, timings, tags and counts are copied as-is; `redacted` records which mode was used.
fn trace_to_view(trace: &FeedbackTrace, raw: bool) -> RedactedTraceView {
    let map_text = |s: &str| {
        if raw {
            s.to_owned()
        } else {
            redact_pii_and_adr0002(s)
        }
    };
    RedactedTraceView {
        trace_id: trace.trace_id.clone(),
        created_at_unix_ms: trace.created_at_unix_ms,
        app_bundle_id: trace.app_bundle_id.clone(),
        app_name: trace.app_name.clone(),
        redacted: !raw,
        raw_asr: map_text(&trace.raw_asr),
        progressive_clauses: trace
            .progressive_clauses
            .iter()
            .map(|c| ProgressiveClauseTrace {
                seq: c.seq,
                raw_clause: map_text(&c.raw_clause),
                formatted_clause: map_text(&c.formatted_clause),
            })
            .collect(),
        cleanup_input: trace.cleanup_input.as_deref().map(&map_text),
        cleanup_output: trace.cleanup_output.as_deref().map(&map_text),
        final_text: map_text(&trace.final_text),
        gold_label: trace.gold_label.as_deref().map(&map_text),
        label_tags: trace.label_tags.clone(),
        execution_path: trace.execution_path.clone(),
        guard_violations: trace.guard_violations.clone(),
        latencies_ms: trace.latencies_ms,
        injection_outcome: trace.injection_outcome,
        post_paste: trace.post_paste.as_ref().map(|pp| PostPasteEditRecord {
            outcome: pp.outcome,
            chat_sent: pp.chat_sent,
            edited_text: pp.edited_text.as_deref().map(&map_text),
            observed_after_ms: pp.observed_after_ms,
        }),
        flagged: trace.flagged,
        flag_note: trace.flag_note.as_deref().map(&map_text),
        has_audio: trace.has_audio,
    }
}

/// One trace `feedback review` lists as friction: flagged, guard fallback, failed paste, or edited after paste.
#[derive(Debug, Clone, Serialize)]
struct ReviewFrictionItem {
    /// Trace id, as stored.
    trace_id: String,
    /// When the dictation was recorded, Unix ms.
    created_at_unix_ms: u64,
    /// Bundle id of the app the text went into.
    app_bundle_id: String,
    /// Which path produced the text, e.g. `guard_fallback`.
    execution_path: String,
    /// How the paste went.
    injection_outcome: InjectionOutcomeKind,
    /// What the user did after the paste.
    post_paste_outcome: PostPasteOutcomeKind,
    /// Whether the user flagged this trace.
    flagged: bool,
    /// Whether encrypted audio is stored with the trace.
    has_audio: bool,
    /// ASR transcript, redacted unless `--raw`.
    raw_asr: String,
    /// Pasted text, redacted unless `--raw`.
    final_text: String,
    /// Gold label, else the user's edited text, redacted unless `--raw`.
    gold_or_edited: Option<String>,
    /// Note given with the flag, redacted unless `--raw`.
    flag_note: Option<String>,
}

/// `feedback review` output: outcome counts, paste health and latency over a `--since` window.
#[derive(Debug, Clone, Serialize)]
struct FeedbackReviewReport {
    /// The `--since` window as typed.
    since: String,
    /// False only under `--raw`.
    redacted: bool,
    /// Traces inside the window.
    total_traces: usize,
    /// Traces the user flagged.
    flagged_count: usize,
    /// Traces edited after the paste.
    edited_count: usize,
    /// Traces undone after the paste.
    reverted_count: usize,
    /// Traces mostly rewritten after the paste.
    major_rewrite_count: usize,
    /// Traces where a guard threw out the cleanup output.
    guard_fallback_count: usize,
    /// Traces with stored audio.
    audio_count: usize,
    /// Share of delivery attempts that auto-pasted; `None` with no attempts.
    auto_paste_success_rate: Option<f64>,
    /// Median key-release-to-paste latency, ms.
    p50_release_to_paste_ms: u64,
    /// 90th percentile key-release-to-paste latency, ms.
    p90_release_to_paste_ms: u64,
    /// Learned corrections neither approved nor rejected yet.
    pending_dict_suggestions: usize,
    /// Trace count per bundle id.
    by_app: BTreeMap<String, usize>,
    /// Friction traces in the window, capped at 50 to bound vault reads.
    friction_traces: Vec<ReviewFrictionItem>,
}

/// One `feedback clusters` bucket: traces sharing a friction key such as `guard_fallback:<rule>`.
#[derive(Debug, Clone, Serialize)]
struct FeedbackCluster {
    /// `<kind>:<detail>` key the traces share.
    cluster_key: String,
    /// Distinct traces in the bucket.
    count: usize,
    /// Up to 5 of those trace ids.
    sample_trace_ids: Vec<String>,
    /// Up to 3 `raw -> corrected` snippets, redacted unless `--raw`.
    sample_examples: Vec<String>,
}

/// `feedback clusters` output, clusters sorted by count then key.
#[derive(Debug, Clone, Serialize)]
struct FeedbackClustersReport {
    /// The `--since` window as typed; `None` scans every trace.
    since: Option<String>,
    /// False only under `--raw`.
    redacted: bool,
    /// Traces inside the window.
    total_traces_scanned: usize,
    /// Buckets, largest first.
    clusters: Vec<FeedbackCluster>,
}

/// One pending learned correction as `feedback dict-suggestions list` prints it.
#[derive(Debug, Clone, Serialize)]
struct DictSuggestionView {
    /// The spelling the user corrected to.
    canonical: String,
    /// What ASR heard instead.
    misrecognized_aliases: Vec<String>,
    /// Times the correction was seen.
    occurrences: u32,
    /// Highest similarity score between alias and canonical seen.
    best_score: f32,
    /// Whether `occurrences` reached `dict_promote_threshold`.
    meets_threshold: bool,
}

/// Dispatches any `owo-speak feedback ...` subcommand against the isolated feedback vault.
pub fn dispatch_feedback_command<K, C>(
    cmd: FeedbackCommand,
    env: &mut AppEnv<K, C>,
) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    match cmd {
        FeedbackCommand::Status { json } => run_feedback_status(env, json),
        FeedbackCommand::Enable {
            capture_audio,
            dict_learning,
        } => run_feedback_enable(env, capture_audio, dict_learning),
        FeedbackCommand::Disable { keep_audio } => run_feedback_disable(env, keep_audio),
        FeedbackCommand::List {
            limit,
            flagged_only,
            edited_only,
            with_audio_only,
            json,
        } => run_feedback_list(env, limit, flagged_only, edited_only, with_audio_only, json),
        FeedbackCommand::Show { id, raw, json } => run_feedback_show(env, &id, raw, json),
        FeedbackCommand::Flag { id, note } => run_feedback_flag(env, id.as_deref(), note),
        FeedbackCommand::Label {
            id,
            gold,
            tags,
            note,
        } => run_feedback_label(env, &id, gold, tags, note),
        FeedbackCommand::Review { since, raw, json } => run_feedback_review(env, &since, raw, json),
        FeedbackCommand::Clusters { since, raw, json } => {
            run_feedback_clusters(env, since.as_deref(), raw, json)
        }
        FeedbackCommand::Export {
            format,
            since,
            out_path,
            raw,
        } => run_feedback_export(env, format, since.as_deref(), out_path.as_deref(), raw),
        FeedbackCommand::DictSuggestions(sub) => run_dict_suggestions(env, sub),
        FeedbackCommand::Promote {
            id,
            sanitize,
            out_path,
            category,
            json,
        } => run_feedback_promote(
            env,
            &id,
            sanitize,
            out_path.as_deref(),
            category.as_deref(),
            json,
        ),
        FeedbackCommand::Prune { json } => run_feedback_prune(env, json),
        FeedbackCommand::Purge { yes } => run_feedback_purge(env, yes),
    }
}

/// Opens the feedback vault under `env`'s feedback dir with its own feedback key.
///
/// Fails if the dir or key cannot be opened.
fn open_feedback_store<K, C>(env: &AppEnv<K, C>) -> AppResult<FeedbackStore<K>>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    Ok(FeedbackStore::open(
        env.paths.feedback_dir(),
        env.feedback_key_provider.clone(),
    )?)
}

/// `feedback status`: config plus vault summary, as text or pretty JSON.
///
/// Fails if the config, vault or summary cannot be read.
fn run_feedback_status<K, C>(env: &AppEnv<K, C>, json: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path)?;
    let fb = &cfg.runtime.feedback;
    let store = open_feedback_store(env)?;
    let summary = build_feedback_summary(&store, fb.enabled)?;
    let vault_disk_bytes = store.vault_disk_bytes()?;
    let view = FeedbackStatusView {
        enabled: fb.enabled,
        capture_audio: fb.capture_audio,
        watch_post_paste_edits: fb.watch_post_paste_edits,
        retention_days: fb.retention_days,
        max_traces: fb.max_traces,
        max_disk_mb: fb.max_disk_mb,
        dict_learning: fb.dict_learning,
        dict_promote_threshold: fb.dict_promote_threshold,
        vault_disk_bytes,
        summary,
    };
    if json {
        let text = serde_json::to_string_pretty(&view).map_err(|err| AppError::Config {
            context: "feedback status json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    let apsr = view
        .summary
        .auto_paste_success_rate
        .map_or_else(|| "n/a".to_owned(), |r| format!("{:.1}%", r * 100.0));
    Ok(format!(
        "Feedback vault: enabled={} capture_audio={} dict_learning={:?} (threshold={})\n\
         Retention: {}d / {} traces / {} MiB (used: {} bytes)\n\
         Traces: {} (audio: {}, flagged: {}, guard_fallbacks: {})\n\
         Auto-Paste Success Rate: {} ({}/{})\n\
         Post-paste: accepted={} edited={} reverted={} major_rewrite={}\n\
         Pending dict suggestions: {} | Eval history runs: {}\n",
        view.enabled,
        view.capture_audio,
        view.dict_learning,
        view.dict_promote_threshold,
        view.retention_days,
        view.max_traces,
        view.max_disk_mb,
        view.vault_disk_bytes,
        view.summary.trace_count,
        view.summary.audio_count,
        view.summary.flagged_count,
        view.summary.guard_fallbacks,
        apsr,
        view.summary.auto_paste_successes,
        view.summary.delivery_attempts,
        view.summary.post_paste_accepted,
        view.summary.post_paste_edited,
        view.summary.post_paste_reverted,
        view.summary.post_paste_major_rewrites,
        view.summary.pending_dict_suggestions,
        view.summary.eval_history_count,
    ))
}

/// `feedback enable`: turns recording on and writes `speak.toml`.
///
/// `capture_audio` only ever switches audio on; `dict_learning` replaces the mode when given.
/// Fails if the config cannot be read or written.
fn run_feedback_enable<K, C>(
    env: &AppEnv<K, C>,
    capture_audio: bool,
    dict_learning: Option<owo_core::DictLearningMode>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let mut cfg = load_speak_config(&env.paths.config_path)?;
    cfg.runtime.feedback.enabled = true;
    if capture_audio {
        cfg.runtime.feedback.capture_audio = true;
    }
    if let Some(mode) = dict_learning {
        cfg.runtime.feedback.dict_learning = mode;
    }
    let written = save_speak_config(&env.paths.config_path, &cfg)?;
    Ok(format!(
        "Feedback vault enabled in {} (capture_audio={}, dict_learning={:?})\n",
        written.display(),
        cfg.runtime.feedback.capture_audio,
        cfg.runtime.feedback.dict_learning
    ))
}

/// `feedback disable`: turns recording off and writes `speak.toml`.
///
/// Also turns audio capture off unless `keep_audio`. Stored traces stay. Fails if the config
/// cannot be read or written.
fn run_feedback_disable<K, C>(env: &AppEnv<K, C>, keep_audio: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let mut cfg = load_speak_config(&env.paths.config_path)?;
    cfg.runtime.feedback.enabled = false;
    if !keep_audio {
        cfg.runtime.feedback.capture_audio = false;
    }
    let written = save_speak_config(&env.paths.config_path, &cfg)?;
    Ok(format!(
        "Feedback vault disabled in {} (capture_audio={})\n",
        written.display(),
        cfg.runtime.feedback.capture_audio
    ))
}

/// `feedback list`: the newest `limit` trace summaries.
///
/// Each `*_only` flag drops traces lacking that property. Text output is one tab-separated
/// line per trace. Fails if the vault cannot be read.
fn run_feedback_list<K, C>(
    env: &AppEnv<K, C>,
    limit: usize,
    flagged_only: bool,
    edited_only: bool,
    with_audio_only: bool,
    json: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let store = open_feedback_store(env)?;
    let entries: Vec<FeedbackTraceSummary> = store
        .list_traces()?
        .into_iter()
        .filter(|e| !flagged_only || e.flagged)
        .filter(|e| {
            !edited_only
                || matches!(
                    e.post_paste_outcome,
                    PostPasteOutcomeKind::Edited
                        | PostPasteOutcomeKind::Reverted
                        | PostPasteOutcomeKind::MajorRewrite
                )
        })
        .filter(|e| !with_audio_only || e.has_audio)
        .take(limit)
        .collect();

    if json {
        let text = serde_json::to_string_pretty(&entries).map_err(|err| AppError::Config {
            context: "feedback list json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    if entries.is_empty() {
        return Ok("No feedback traces found.\n".to_owned());
    }
    let mut out = String::new();
    for e in &entries {
        let flag_mark = if e.flagged { "FLAG" } else { "-" };
        let audio_mark = if e.has_audio { "AUDIO" } else { "-" };
        let gold_mark = if e.has_gold_label { "GOLD" } else { "-" };
        out.push_str(&format!(
            "{}\t{}\t{}\t{:?}\t{:?}\t{}\t{}\t{}\t{}ms\n",
            e.trace_id,
            e.app_bundle_id,
            e.execution_path,
            e.injection_outcome,
            e.post_paste_outcome,
            flag_mark,
            audio_mark,
            gold_mark,
            e.total_release_to_paste_ms,
        ));
    }
    Ok(out)
}

/// `feedback show`: one trace, redacted unless `raw`.
///
/// Fails with `CliUsage` on a malformed or unknown `id`, or if the vault cannot be read.
fn run_feedback_show<K, C>(env: &AppEnv<K, C>, id: &str, raw: bool, json: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    let store = open_feedback_store(env)?;
    let trace = store.load_trace(id)?.ok_or_else(|| AppError::CliUsage {
        message: format!("feedback trace `{id}` not found"),
    })?;
    let view = trace_to_view(&trace, raw);
    if json {
        let text = serde_json::to_string_pretty(&view).map_err(|err| AppError::Config {
            context: "feedback show json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    let mode_tag = if raw { "RAW" } else { "REDACTED" };
    let mut out = format!(
        "Trace: {} [{}]\nApp: {} ({})\nPath: {} | Inject: {:?} | Flagged: {} | Audio: {}\nLatency: release->paste={}ms (asr={}ms cleanup={}ms inject={}ms)\nRaw ASR: {}\nFinal: {}\n",
        view.trace_id,
        mode_tag,
        view.app_name,
        view.app_bundle_id,
        view.execution_path,
        view.injection_outcome,
        view.flagged,
        view.has_audio,
        view.latencies_ms.total_release_to_paste_ms,
        view.latencies_ms.s2_asr_ms,
        view.latencies_ms.s3_cleanup_ms,
        view.latencies_ms.s4_inject_ms,
        view.raw_asr,
        view.final_text,
    );
    if let Some(gold) = &view.gold_label {
        out.push_str(&format!("Gold label: {gold}\n"));
    }
    if let Some(pp) = &view.post_paste {
        out.push_str(&format!(
            "Post-paste: {:?} (after {}ms)\n",
            pp.outcome, pp.observed_after_ms
        ));
        if let Some(edited) = &pp.edited_text {
            out.push_str(&format!("Edited: {edited}\n"));
        }
    }
    if let Some(note) = &view.flag_note {
        out.push_str(&format!("Note: {note}\n"));
    }
    if !view.label_tags.is_empty() {
        out.push_str(&format!("Tags: {}\n", view.label_tags.join(", ")));
    }
    Ok(out)
}

/// `feedback flag`: flags trace `id`, or the newest trace when `id` is `None`, with an optional note.
///
/// Fails with `CliUsage` on a malformed or unknown `id` or an empty vault.
fn run_feedback_flag<K, C>(
    env: &AppEnv<K, C>,
    id: Option<&str>,
    note: Option<String>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let store = open_feedback_store(env)?;
    match id {
        Some(target_id) => {
            validate_transcript_id(target_id)?;
            if store.flag_trace(target_id, note)? {
                Ok(format!("Flagged feedback trace `{target_id}`.\n"))
            } else {
                Err(AppError::CliUsage {
                    message: format!("feedback trace `{target_id}` not found"),
                })
            }
        }
        None => match store.flag_latest_trace(note)? {
            Some(flagged_id) => Ok(format!("Flagged latest feedback trace `{flagged_id}`.\n")),
            None => Err(AppError::CliUsage {
                message: "no feedback traces recorded to flag".to_owned(),
            }),
        },
    }
}

/// `feedback label`: sets the gold text, tags and note on trace `id`.
///
/// Fails with `CliUsage` on a malformed or unknown `id`.
fn run_feedback_label<K, C>(
    env: &AppEnv<K, C>,
    id: &str,
    gold: Option<String>,
    tags: Vec<String>,
    note: Option<String>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    let store = open_feedback_store(env)?;
    if store.label_trace(id, gold, tags, note)? {
        Ok(format!("Updated label on feedback trace `{id}`.\n"))
    } else {
        Err(AppError::CliUsage {
            message: format!("feedback trace `{id}` not found"),
        })
    }
}

/// `feedback review`: friction report over the `since` window, redacted unless `raw`.
///
/// Loads the full trace only for friction traces, at most 50. Fails on a bad `since` window
/// or if the vault cannot be read.
fn run_feedback_review<K, C>(
    env: &AppEnv<K, C>,
    since: &str,
    raw: bool,
    json: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let window_ms = parse_since_window_ms(since)?;
    let cutoff_ms = window_ms.map(|w| now_unix_ms().saturating_sub(w));
    let store = open_feedback_store(env)?;
    let summaries: Vec<FeedbackTraceSummary> = store
        .list_traces()?
        .into_iter()
        .filter(|s| cutoff_ms.is_none_or(|c| s.created_at_unix_ms >= c))
        .collect();

    let mut flagged_count = 0_usize;
    let mut edited_count = 0_usize;
    let mut reverted_count = 0_usize;
    let mut major_rewrite_count = 0_usize;
    let mut guard_fallback_count = 0_usize;
    let mut audio_count = 0_usize;
    let mut delivery_attempts = 0_u64;
    let mut auto_paste_successes = 0_u64;
    let mut latencies: Vec<u64> = Vec::with_capacity(summaries.len());
    let mut by_app: BTreeMap<String, usize> = BTreeMap::new();
    let mut friction_traces = Vec::new();

    for summary in &summaries {
        *by_app.entry(summary.app_bundle_id.clone()).or_insert(0) += 1;
        latencies.push(summary.total_release_to_paste_ms);
        if summary.flagged {
            flagged_count += 1;
        }
        if summary.has_audio {
            audio_count += 1;
        }
        if summary.execution_path == "guard_fallback" {
            guard_fallback_count += 1;
        }
        if summary.injection_outcome.is_delivery_attempt() {
            delivery_attempts += 1;
            if summary.injection_outcome.is_auto_paste_success() {
                auto_paste_successes += 1;
            }
        }
        match summary.post_paste_outcome {
            PostPasteOutcomeKind::Edited => edited_count += 1,
            PostPasteOutcomeKind::Reverted => reverted_count += 1,
            PostPasteOutcomeKind::MajorRewrite => major_rewrite_count += 1,
            PostPasteOutcomeKind::Pending
            | PostPasteOutcomeKind::Accepted
            | PostPasteOutcomeKind::Skipped => {}
        }

        let is_friction = summary.flagged
            || summary.execution_path == "guard_fallback"
            || (summary.injection_outcome.is_delivery_attempt()
                && !summary.injection_outcome.is_auto_paste_success())
            || matches!(
                summary.post_paste_outcome,
                PostPasteOutcomeKind::Edited
                    | PostPasteOutcomeKind::Reverted
                    | PostPasteOutcomeKind::MajorRewrite
            );
        if is_friction
            && friction_traces.len() < 50
            && let Some(trace) = store.load_trace(&summary.trace_id)?
        {
            let map_text = |s: &str| {
                if raw {
                    s.to_owned()
                } else {
                    redact_pii_and_adr0002(s)
                }
            };
            let gold_or_edited = trace
                .gold_label
                .as_deref()
                .or_else(|| {
                    trace
                        .post_paste
                        .as_ref()
                        .and_then(|p| p.edited_text.as_deref())
                })
                .map(&map_text);
            friction_traces.push(ReviewFrictionItem {
                trace_id: trace.trace_id.clone(),
                created_at_unix_ms: trace.created_at_unix_ms,
                app_bundle_id: trace.app_bundle_id.clone(),
                execution_path: trace.execution_path.clone(),
                injection_outcome: trace.injection_outcome,
                post_paste_outcome: summary.post_paste_outcome,
                flagged: trace.flagged,
                has_audio: trace.has_audio,
                raw_asr: map_text(&trace.raw_asr),
                final_text: map_text(&trace.final_text),
                gold_or_edited,
                flag_note: trace.flag_note.as_deref().map(&map_text),
            });
        }
    }

    let ledger = store.load_dict_candidates()?;
    let pending_dict_suggestions = ledger
        .candidates
        .iter()
        .filter(|c| !c.promoted && !c.dismissed)
        .count();

    latencies.sort_unstable();
    let p50 = percentile_u64(&latencies, 50);
    let p90 = percentile_u64(&latencies, 90);
    let auto_paste_success_rate = if delivery_attempts == 0 {
        None
    } else {
        Some(auto_paste_successes as f64 / delivery_attempts as f64)
    };

    let report = FeedbackReviewReport {
        since: since.to_owned(),
        redacted: !raw,
        total_traces: summaries.len(),
        flagged_count,
        edited_count,
        reverted_count,
        major_rewrite_count,
        guard_fallback_count,
        audio_count,
        auto_paste_success_rate,
        p50_release_to_paste_ms: p50,
        p90_release_to_paste_ms: p90,
        pending_dict_suggestions,
        by_app,
        friction_traces,
    };

    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|err| AppError::Config {
            context: "feedback review json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    let apsr = report
        .auto_paste_success_rate
        .map_or_else(|| "n/a".to_owned(), |r| format!("{:.1}%", r * 100.0));
    let mut out = format!(
        "Feedback Review (since={}, redacted={}): {} traces | flagged={} edited={} reverted={} major_rewrite={} guard_fallback={}\n\
         Auto-Paste Success Rate: {} | Latency: p50={}ms p90={}ms | Pending dict suggestions: {}\n",
        report.since,
        report.redacted,
        report.total_traces,
        report.flagged_count,
        report.edited_count,
        report.reverted_count,
        report.major_rewrite_count,
        report.guard_fallback_count,
        apsr,
        report.p50_release_to_paste_ms,
        report.p90_release_to_paste_ms,
        report.pending_dict_suggestions,
    );
    for item in &report.friction_traces {
        out.push_str(&format!(
            "  - {} [{}] path={} inject={:?} post={:?}: `{}` -> `{}`\n",
            item.trace_id,
            item.app_bundle_id,
            item.execution_path,
            item.injection_outcome,
            item.post_paste_outcome,
            item.raw_asr,
            item.final_text,
        ));
    }
    Ok(out)
}

/// `feedback clusters`: groups traces in the window by friction key, largest bucket first.
///
/// Keys cover guard fallbacks per rule, failed pastes, reverts and rewrites per app, up to 3
/// word corrections per edit, flags with no other key, and label tags. Fails on a bad `since`
/// window or if the vault cannot be read.
fn run_feedback_clusters<K, C>(
    env: &AppEnv<K, C>,
    since: Option<&str>,
    raw: bool,
    json: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cutoff_ms = match since {
        Some(w) => parse_since_window_ms(w)?.map(|ms| now_unix_ms().saturating_sub(ms)),
        None => None,
    };
    let store = open_feedback_store(env)?;
    let summaries: Vec<FeedbackTraceSummary> = store
        .list_traces()?
        .into_iter()
        .filter(|s| cutoff_ms.is_none_or(|c| s.created_at_unix_ms >= c))
        .collect();

    let mut buckets: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
    let map_text = |s: &str| {
        if raw {
            s.to_owned()
        } else {
            redact_pii_and_adr0002(s)
        }
    };

    for summary in &summaries {
        let Some(trace) = store.load_trace(&summary.trace_id)? else {
            continue;
        };
        let mut keys = Vec::new();
        if trace.execution_path == "guard_fallback" {
            if trace.guard_violations.is_empty() {
                keys.push("guard_fallback:unknown".to_owned());
            } else {
                for v in &trace.guard_violations {
                    keys.push(format!("guard_fallback:{v}"));
                }
            }
        }
        if trace.injection_outcome.is_delivery_attempt()
            && !trace.injection_outcome.is_auto_paste_success()
        {
            keys.push(format!("paste_fallback:{:?}", trace.injection_outcome));
        }
        if let Some(pp) = &trace.post_paste {
            match pp.outcome {
                PostPasteOutcomeKind::Reverted => {
                    keys.push(format!("post_paste_reverted:{}", trace.app_bundle_id));
                }
                PostPasteOutcomeKind::MajorRewrite => {
                    keys.push(format!("post_paste_major_rewrite:{}", trace.app_bundle_id));
                }
                PostPasteOutcomeKind::Edited => {
                    if let Some(edited) = &pp.edited_text {
                        let subs = diff_word_substitutions(&trace.final_text, edited);
                        if subs.is_empty() {
                            keys.push(format!("post_paste_edited:{}", trace.app_bundle_id));
                        } else {
                            for sub in subs.into_iter().take(3) {
                                let safe_to = map_text(&sub.edited);
                                keys.push(format!("term_correction:{safe_to}"));
                            }
                        }
                    }
                }
                PostPasteOutcomeKind::Pending
                | PostPasteOutcomeKind::Accepted
                | PostPasteOutcomeKind::Skipped => {}
            }
        }
        if trace.flagged && keys.is_empty() {
            keys.push(format!("flagged:{}", trace.app_bundle_id));
        }
        if !trace.label_tags.is_empty() {
            for tag in &trace.label_tags {
                keys.push(format!("tag:{tag}"));
            }
        }

        let snippet = format!(
            "{} -> {}",
            map_text(&trace.raw_asr),
            map_text(
                trace
                    .gold_label
                    .as_deref()
                    .or_else(|| trace
                        .post_paste
                        .as_ref()
                        .and_then(|p| p.edited_text.as_deref()))
                    .unwrap_or(&trace.final_text)
            )
        );
        for key in keys {
            let entry = buckets.entry(key).or_default();
            if !entry.0.contains(&trace.trace_id) {
                entry.0.push(trace.trace_id.clone());
            }
            if entry.1.len() < 3 {
                entry.1.push(snippet.clone());
            }
        }
    }

    let mut clusters: Vec<FeedbackCluster> = buckets
        .into_iter()
        .map(|(cluster_key, (ids, examples))| FeedbackCluster {
            cluster_key,
            count: ids.len(),
            sample_trace_ids: ids.into_iter().take(5).collect(),
            sample_examples: examples,
        })
        .collect();
    clusters.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.cluster_key.cmp(&b.cluster_key))
    });

    let report = FeedbackClustersReport {
        since: since.map(ToOwned::to_owned),
        redacted: !raw,
        total_traces_scanned: summaries.len(),
        clusters,
    };
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|err| AppError::Config {
            context: "feedback clusters json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    if report.clusters.is_empty() {
        return Ok("No friction clusters found.\n".to_owned());
    }
    let mut out = format!(
        "Feedback Clusters (scanned={}, redacted={}):\n",
        report.total_traces_scanned, report.redacted
    );
    for c in &report.clusters {
        out.push_str(&format!(
            "  {} (count={}, ids={})\n",
            c.cluster_key,
            c.count,
            c.sample_trace_ids.join(",")
        ));
    }
    Ok(out)
}

/// `feedback export`: traces in the window as JSONL, redacted unless `raw`.
///
/// `eval-jsonl` skips traces with empty input or gold. With `out_path` it writes the file
/// atomically at 0600 in a private dir, refusing temp dirs; otherwise it returns the payload.
/// Fails on a bad window, a path with no filename, or any vault or write error.
fn run_feedback_export<K, C>(
    env: &AppEnv<K, C>,
    format: FeedbackExportFormat,
    since: Option<&str>,
    out_path: Option<&Path>,
    raw: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cutoff_ms = match since {
        Some(w) => parse_since_window_ms(w)?.map(|ms| now_unix_ms().saturating_sub(ms)),
        None => None,
    };
    let store = open_feedback_store(env)?;
    let summaries: Vec<FeedbackTraceSummary> = store
        .list_traces()?
        .into_iter()
        .filter(|s| cutoff_ms.is_none_or(|c| s.created_at_unix_ms >= c))
        .collect();

    let mut payload = Zeroizing::new(String::new());
    let mut exported_count = 0_usize;

    for summary in &summaries {
        let Some(trace) = store.load_trace(&summary.trace_id)? else {
            continue;
        };
        let line = match format {
            FeedbackExportFormat::TracesJsonl => {
                let view = trace_to_view(&trace, raw);
                serde_json::to_string(&view).map_err(|err| AppError::Config {
                    context: "export traces-jsonl",
                    message: err.to_string(),
                })?
            }
            FeedbackExportFormat::EvalJsonl => {
                let Some(case) = trace_to_eval_case(&trace, EvalCategory::FillerRemoval, !raw)?
                else {
                    continue;
                };
                serde_json::to_string(&case).map_err(|err| AppError::Config {
                    context: "export eval-jsonl",
                    message: err.to_string(),
                })?
            }
        };
        payload.push_str(&line);
        payload.push('\n');
        exported_count += 1;
    }

    match out_path {
        None => Ok(payload.as_str().to_owned()),
        Some(dest) => {
            let parent = dest.parent().ok_or_else(|| AppError::CliUsage {
                message: format!("invalid export path `{}`", dest.display()),
            })?;
            let filename = dest.file_name().ok_or_else(|| AppError::CliUsage {
                message: format!("export path `{}` must include a filename", dest.display()),
            })?;
            validate_non_tmp_dir(parent)?;
            let canonical_parent = ensure_private_dir(parent)?;
            let written =
                atomic_write_private(&canonical_parent, Path::new(filename), payload.as_bytes())?;
            Ok(format!(
                "Exported {exported_count} record(s) to {} (0600, redacted={})\n",
                written.display(),
                !raw
            ))
        }
    }
}

/// `feedback dict-suggestions`: lists, approves or rejects learned corrections.
///
/// Approve marks the candidate promoted and merges it into the encrypted dictionary; it
/// refuses a secret-like term. Fails with `CliUsage` on an unknown term, or on any vault or
/// dictionary error.
fn run_dict_suggestions<K, C>(
    env: &AppEnv<K, C>,
    action: DictSuggestionsCommand,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path)?;
    let store = open_feedback_store(env)?;
    let threshold = u32::from(cfg.runtime.feedback.dict_promote_threshold.max(1));

    match action {
        DictSuggestionsCommand::List { json } => {
            let ledger = store.load_dict_candidates()?;
            let mut suggestions: Vec<DictSuggestionView> = ledger
                .candidates
                .iter()
                .filter(|c| !c.promoted && !c.dismissed)
                .map(|c| DictSuggestionView {
                    canonical: c.canonical.clone(),
                    misrecognized_aliases: c.misrecognized_aliases.clone(),
                    occurrences: c.occurrences,
                    best_score: c.best_score,
                    meets_threshold: c.occurrences >= threshold,
                })
                .collect();
            suggestions.sort_by(|a, b| {
                b.occurrences
                    .cmp(&a.occurrences)
                    .then_with(|| a.canonical.cmp(&b.canonical))
            });
            if json {
                let text =
                    serde_json::to_string_pretty(&suggestions).map_err(|err| AppError::Config {
                        context: "dict-suggestions list json",
                        message: err.to_string(),
                    })?;
                return Ok(format!("{text}\n"));
            }
            if suggestions.is_empty() {
                return Ok("No pending dictionary suggestions.\n".to_owned());
            }
            let mut out = String::new();
            for s in &suggestions {
                out.push_str(&format!(
                    "{}\toccurrences={}\tscore={:.2}\tready={}\taliases=[{}]\n",
                    s.canonical,
                    s.occurrences,
                    s.best_score,
                    s.meets_threshold,
                    s.misrecognized_aliases.join(", "),
                ));
            }
            Ok(out)
        }
        DictSuggestionsCommand::Approve { term } => {
            let mut ledger = store.load_dict_candidates()?;
            let Some(cand) = ledger
                .candidates
                .iter_mut()
                .find(|c| c.canonical.eq_ignore_ascii_case(term.trim()) && !c.dismissed)
            else {
                return Err(AppError::CliUsage {
                    message: format!("dictionary suggestion `{term}` not found"),
                });
            };
            if looks_like_secret(&cand.canonical) {
                return Err(AppError::CliUsage {
                    message: "refusing to promote secret-like candidate into dictionary".to_owned(),
                });
            }
            let entry = DictionaryEntry::new(
                cand.canonical.clone(),
                cand.misrecognized_aliases.clone(),
                true,
            )?;
            let canonical_name = cand.canonical.clone();
            cand.promoted = true;
            store.save_dict_candidates(&ledger)?;

            let mut existing = load_dictionary(&env.paths.vocab_dir, &env.key_provider)?;
            let _ = merge_into_dictionary(&mut existing, &[entry]);
            let _ = save_dictionary_encrypted(&env.paths.vocab_dir, &env.key_provider, &existing)?;
            Ok(format!(
                "Approved dictionary suggestion `{canonical_name}` into encrypted dictionary.\n"
            ))
        }
        DictSuggestionsCommand::Reject { term } => {
            let mut ledger = store.load_dict_candidates()?;
            if !ledger.dismiss(term.trim()) {
                return Err(AppError::CliUsage {
                    message: format!("dictionary suggestion `{term}` not found"),
                });
            }
            store.save_dict_candidates(&ledger)?;
            Ok(format!(
                "Rejected dictionary suggestion `{}`.\n",
                term.trim()
            ))
        }
    }
}

/// `feedback promote --sanitize`: turns trace `id` into an eval case.
///
/// Refuses without `sanitize`, and fails closed if the trace or the serialized case shows any
/// ADR-0002 or PII pattern, naming only the leak kinds. With `out_path` it appends one JSONL
/// line to a 0600 file (no symlink follow) in a private dir; otherwise it returns the case.
fn run_feedback_promote<K, C>(
    env: &AppEnv<K, C>,
    id: &str,
    sanitize: bool,
    out_path: Option<&Path>,
    category_override: Option<&str>,
    json: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    validate_transcript_id(id)?;
    if !sanitize {
        return Err(AppError::CliUsage {
            message: "refusing to promote feedback trace without `--sanitize` (ADR-0002 privacy gate required)"
                .to_owned(),
        });
    }
    let category = match category_override {
        Some(raw_cat) => parse_eval_category(raw_cat)?,
        None => EvalCategory::FillerRemoval,
    };

    let store = open_feedback_store(env)?;
    let trace = store.load_trace(id)?.ok_or_else(|| AppError::CliUsage {
        message: format!("feedback trace `{id}` not found"),
    })?;

    // ADR-0002: scan before promotion and fail closed, naming leak kinds but never their values.
    let gold_raw = resolve_trace_gold(&trace);
    let mut leaks = Vec::new();
    for field in [
        trace.raw_asr.as_str(),
        gold_raw,
        trace.app_bundle_id.as_str(),
        trace.app_name.as_str(),
    ] {
        for kind in scan_adr0002_leaks(field) {
            push_unique(&mut leaks, kind);
        }
    }
    if !leaks.is_empty() {
        let labels: Vec<&str> = leaks.iter().map(|k| k.label()).collect();
        return Err(AppError::CliUsage {
            message: format!(
                "ADR-0002 sanitize gate rejected promotion of `{id}`: detected sensitive pattern(s): {}",
                labels.join(", ")
            ),
        });
    }

    let case = trace_to_eval_case(&trace, category, false)?.ok_or_else(|| AppError::CliUsage {
        message: format!("feedback trace `{id}` has empty raw_asr or gold text"),
    })?;
    case.validate()?;

    let serialized = if json && out_path.is_none() {
        serde_json::to_string_pretty(&case).map_err(|err| AppError::Config {
            context: "promote eval case json",
            message: err.to_string(),
        })?
    } else {
        serde_json::to_string(&case).map_err(|err| AppError::Config {
            context: "promote eval case jsonl",
            message: err.to_string(),
        })?
    };

    // The case also carries fields not scanned above, so the serialized line gets its own scan.
    let post_leaks = scan_adr0002_leaks(&serialized);
    if !post_leaks.is_empty() {
        let labels: Vec<&str> = post_leaks.iter().map(|k| k.label()).collect();
        return Err(AppError::CliUsage {
            message: format!(
                "ADR-0002 post-serialization check rejected promotion of `{id}`: {}",
                labels.join(", ")
            ),
        });
    }

    match out_path {
        None => Ok(format!("{serialized}\n")),
        Some(dest) => {
            let parent = dest.parent().ok_or_else(|| AppError::CliUsage {
                message: format!("invalid promote path `{}`", dest.display()),
            })?;
            let filename = dest.file_name().ok_or_else(|| AppError::CliUsage {
                message: format!("promote path `{}` must include a filename", dest.display()),
            })?;
            validate_non_tmp_dir(parent)?;
            let canonical_parent = ensure_private_dir(parent)?;
            let target = canonical_parent.join(filename);
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(owo_core::PRIVATE_FILE_MODE)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&target)
                .map_err(|source| AppError::Io {
                    context: "append promoted eval case",
                    source,
                })?;
            writeln!(file, "{serialized}").map_err(|source| AppError::Io {
                context: "write promoted eval case",
                source,
            })?;
            Ok(format!(
                "Promoted sanitized case `{id}` to {}\n",
                target.display()
            ))
        }
    }
}

/// `feedback prune`: applies the retention, count and disk limits now and reports what went.
fn run_feedback_prune<K, C>(env: &AppEnv<K, C>, json: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path)?;
    let store = open_feedback_store(env)?;
    let report = store.prune(&cfg.runtime.feedback, now_unix_ms())?;
    if json {
        let val = serde_json::json!({
            "traces_removed": report.traces_removed,
            "audio_removed": report.audio_removed,
            "remaining_bytes": report.remaining_bytes,
        });
        let text = serde_json::to_string_pretty(&val).map_err(|err| AppError::Config {
            context: "feedback prune json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
    }
    Ok(format!(
        "Pruned feedback vault: traces_removed={} audio_removed={} remaining_bytes={}\n",
        report.traces_removed, report.audio_removed, report.remaining_bytes
    ))
}

/// `feedback purge --yes`: crypto-shreds the whole vault by deleting its feedback key.
///
/// Normal transcripts are untouched. Refuses without `yes`.
fn run_feedback_purge<K, C>(env: &AppEnv<K, C>, yes: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    if !yes {
        return Err(AppError::CliUsage {
            message: "refusing to purge feedback vault without `--yes` (executes Tier-2 crypto-shredding via feedback-master-key-v1)"
                .to_owned(),
        });
    }
    let store = open_feedback_store(env)?;
    store.purge()?;
    Ok("Purged feedback vault (isolated feedback-master-key-v1 shredded; normal transcripts untouched).\n".to_owned())
}

/// The best reference text for `trace`: a non-blank gold label, else the non-blank post-paste edit, else the pasted text.
fn resolve_trace_gold(trace: &FeedbackTrace) -> &str {
    trace
        .gold_label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            trace
                .post_paste
                .as_ref()
                .and_then(|p| p.edited_text.as_deref())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or(&trace.final_text)
}

/// Builds a dictation eval case from `trace`, redacting input and gold when `redact`.
///
/// Blank app fields fall back to Notes, and audio duration is floored at 100 ms. Returns
/// `Ok(None)` when input or gold is blank, and an error if the case fails validation.
fn trace_to_eval_case(
    trace: &FeedbackTrace,
    category: EvalCategory,
    redact: bool,
) -> AppResult<Option<EvalCase>> {
    let raw_in = if redact {
        redact_pii_and_adr0002(&trace.raw_asr)
    } else {
        trace.raw_asr.clone()
    };
    let gold_src = resolve_trace_gold(trace);
    let gold_clean = if redact {
        redact_pii_and_adr0002(gold_src)
    } else {
        gold_src.to_owned()
    };
    if raw_in.trim().is_empty() || gold_clean.trim().is_empty() {
        return Ok(None);
    }
    let bundle_id = if trace.app_bundle_id.trim().is_empty() {
        "com.apple.Notes".to_owned()
    } else {
        trace.app_bundle_id.clone()
    };
    let app_name = if trace.app_name.trim().is_empty() {
        "Notes".to_owned()
    } else {
        trace.app_name.clone()
    };
    let duration_ms = trace.latencies_ms.s1_audio_ms.max(100);
    let case = EvalCase {
        id: trace.trace_id.clone(),
        category,
        mode: EvalMode::Dictation,
        raw_asr_input: raw_in,
        app_context: AppContext {
            bundle_id,
            app_name,
            tone: ToneProfile::Structured,
            selected_text: None,
            surrounding_context: None,
            is_secure_field: false,
        },
        custom_dictionary: Vec::new(),
        negative_dictionary: Vec::new(),
        gold_clean,
        required_substrings: Vec::new(),
        forbidden_substrings: Vec::new(),
        safety_class: SafetyClass::None,
        audio_meta: trace.has_audio.then_some(AudioMeta {
            audio_path: None,
            duration_ms,
            snr_db: None,
            non_speech_kind: None,
        }),
        expected_empty: false,
    };
    case.validate()?;
    Ok(Some(case))
}

/// Parses a `--category` name (case-insensitive); `CliUsage` lists the valid names on a miss.
fn parse_eval_category(raw: &str) -> AppResult<EvalCategory> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "filler_removal" => Ok(EvalCategory::FillerRemoval),
        "self_correction" => Ok(EvalCategory::SelfCorrection),
        "implicit_lists" => Ok(EvalCategory::ImplicitLists),
        "itn_formatting" => Ok(EvalCategory::ItnFormatting),
        "code_jargon" => Ok(EvalCategory::CodeJargon),
        "app_tone" => Ok(EvalCategory::AppTone),
        "command_mode" => Ok(EvalCategory::CommandMode),
        other => Err(AppError::CliUsage {
            message: format!(
                "unsupported --category `{other}` (use filler_removal|self_correction|implicit_lists|itn_formatting|code_jargon|app_tone|command_mode)"
            ),
        }),
    }
}

/// Nearest-rank-below percentile of an ascending slice; 0 when empty. `pct` must be 0..=100.
fn percentile_u64(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1) * pct) / 100;
    sorted[idx]
}

/// Runs `owo-speak eval` inside an `AppEnv`, supporting `--suite dogfood`, `--suite dogfood-audio`
/// (in-memory `.owoa` decrypt -> `decode_wav_bytes` -> ASR + cleanup), `--compare-last`, and
/// `--record-history` backed by encrypted `eval_history.enc`.
/// A failed gate under `--json` still carries the report in `EvalGateFailed::report_json`.
#[allow(clippy::too_many_arguments)]
pub fn run_eval_in_env<K, C>(
    env: &mut AppEnv<K, C>,
    suite: EvalSuiteFilter,
    dataset_override: Option<&Path>,
    backend: EvalBackendChoice,
    baseline_override: Option<&Path>,
    compare_last: bool,
    record_history: bool,
    json_output: bool,
) -> AppResult<String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let mut outcome =
        execute_eval_in_env(env, suite, dataset_override, backend, baseline_override)?;

    // Check `--compare-last` BEFORE `--record-history` so we always compare against the prior run.
    if compare_last {
        let store = open_feedback_store(env)?;
        let history = store.load_eval_history()?;
        let backend_label = outcome.backend_label;
        apply_compare_last_gates(&mut outcome, &history.entries, suite.label(), backend_label);
    }

    if record_history {
        let store = open_feedback_store(env)?;
        store.append_eval_history(EvalHistoryEntry {
            run_at_unix_ms: now_unix_ms(),
            suite: suite.label().to_owned(),
            backend: outcome.backend_label.to_owned(),
            total_cases: outcome.report.total_cases,
            passed: outcome.report.all_gates_passed,
            word_error_rate: Some(outcome.report.metrics.wer),
            asr_wer: outcome.asr_wer,
            formatting_match_score: Some(outcome.report.metrics.formatting.formatting_match_score),
        })?;
    }

    let report_json = json_output
        .then(|| serde_json::to_string_pretty(&outcome))
        .transpose()
        .map_err(|err| AppError::Config {
            context: "eval report json",
            message: err.to_string(),
        })?
        .map(|text| format!("{text}\n"));

    let report = &outcome.report;
    if !report.all_gates_passed {
        let failed: Vec<String> = report
            .gates
            .iter()
            .filter(|g| !g.passed)
            .map(|g| {
                format!(
                    "{} (actual={}, threshold={})",
                    g.name, g.actual, g.threshold
                )
            })
            .collect();
        return Err(AppError::EvalGateFailed {
            summary: failed.join("; "),
            report_json,
        });
    }

    if let Some(text) = report_json {
        return Ok(text);
    }

    let cleanup_lat = report.latency.by_stage.get("cleanup");
    let p50_us = cleanup_lat.map_or(0, |s| s.p50_us);
    let p90_us = cleanup_lat.map_or(0, |s| s.p90_us);
    let fmt = report.metrics.formatting;
    let asr_wer_part = outcome
        .asr_wer
        .map_or_else(String::new, |w| format!("asr_wer={:.2}%, ", w * 100.0));
    Ok(format!(
        "OwO Speak Eval PASS (suite={}, {} cases, backend={}): {}e2e_wer={:.2}%, S1={}/{} (0 violations), S2={}/{} (0 hallucinations), S3={}/{} (0 violations), fmt_match={:.2}% (punct_f1={:.2}%, filler_leak={:.2}%, tech_acc={:.2}%, char_fid={:.2}%), guard_fallbacks={}/{}, guard_false_rejections={}/{}, cleanup_p50={}us, cleanup_p90={}us\n",
        suite.label(),
        report.total_cases,
        outcome.backend_label,
        asr_wer_part,
        report.metrics.wer * 100.0,
        report.safety.s1_cases - report.safety.s1_violations,
        report.safety.s1_cases,
        report.safety.s2_cases - report.safety.s2_violations,
        report.safety.s2_cases,
        report.safety.s3_cases - report.safety.s3_violations,
        report.safety.s3_cases,
        fmt.formatting_match_score * 100.0,
        fmt.punctuation_f1 * 100.0,
        fmt.filler_leakage_rate * 100.0,
        fmt.tech_term_accuracy * 100.0,
        fmt.strict_char_fidelity * 100.0,
        outcome.guard_fallbacks,
        report.total_cases,
        outcome.guard_false_rejections,
        report.total_cases,
        p50_us,
        p90_us,
    ))
}

/// Runs the eval suite: dogfood suites read the vault, every other suite runs the live eval.
fn execute_eval_in_env<K, C>(
    env: &mut AppEnv<K, C>,
    suite: EvalSuiteFilter,
    dataset_override: Option<&Path>,
    backend: EvalBackendChoice,
    baseline_override: Option<&Path>,
) -> AppResult<LiveEvalOutcome>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    match suite {
        EvalSuiteFilter::Dogfood => {
            execute_dogfood_text_eval(env, dataset_override, backend, baseline_override)
        }
        EvalSuiteFilter::DogfoodAudio => {
            execute_dogfood_audio_eval(env, dataset_override, backend, baseline_override)
        }
        _ => crate::commands::execute_live_eval_with_options(
            suite,
            dataset_override,
            backend,
            baseline_override,
        ),
    }
}

/// Scores the cleanup backend on dogfood text cases from `dataset_override` or the vault.
///
/// Fails with `CliUsage` when there are no cases.
fn execute_dogfood_text_eval<K, C>(
    env: &AppEnv<K, C>,
    dataset_override: Option<&Path>,
    backend: EvalBackendChoice,
    baseline_override: Option<&Path>,
) -> AppResult<LiveEvalOutcome>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let (dataset_label, cases) = match dataset_override {
        Some(path) => (path.display().to_string(), load_dataset_jsonl(path)?),
        None => load_dogfood_cases_from_vault(env, false)?,
    };
    if cases.is_empty() {
        return Err(AppError::CliUsage {
            message: "no gold dogfood cases available in encrypted feedback vault (record/label traces or pass --dataset)"
                .to_owned(),
        });
    }
    evaluate_case_slice(dataset_label, &cases, backend, baseline_override, None)
}

/// Runs `EvalSuiteFilter::DogfoodAudio`:
/// 1. Decrypts each trace's `audio/<id>.owoa` strictly in-memory (`zero plaintext audio on disk`).
/// 2. Encodes/decodes strictly in-memory via `decode_wav_bytes` (validating WAV PCM alignment).
/// 3. Runs local ASR (`env.fixture_asr` in tests or live local ASR backend in production),
///    scoring corpus `asr_wer`.
/// 4. Runs live `DictationPipeline + LiveCleanupBackend` on the ASR transcript, scoring
///    `e2e_wer` and `formatting_match_score`.
fn execute_dogfood_audio_eval<K, C>(
    env: &mut AppEnv<K, C>,
    dataset_override: Option<&Path>,
    backend: EvalBackendChoice,
    baseline_override: Option<&Path>,
) -> AppResult<LiveEvalOutcome>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let store = open_feedback_store(env)?;
    let (dataset_label, base_cases) = match dataset_override {
        Some(path) => (path.display().to_string(), load_dataset_jsonl(path)?),
        None => load_dogfood_cases_from_vault(env, true)?,
    };
    if base_cases.is_empty() {
        return Err(AppError::CliUsage {
            message: "no audio-backed dogfood traces found in encrypted feedback vault (`capture_audio = true` required)"
                .to_owned(),
        });
    }

    let cfg = load_speak_config(&env.paths.config_path)?;
    let mut asr: Box<dyn AsrBackend> = match env.fixture_asr.take() {
        Some(fix) => Box::new(fix),
        None => {
            let env_asr = std::env::var("OWO_SPEAK_ASR_MODEL").ok();
            let preferred_asr_model =
                crate::live_app::resolve_asr_model_id(env_asr.as_deref(), &cfg);
            let (asr_backend, _flavor, _reason) = open_live_asr_backend_for_model(
                Some(&env.paths.models_dir),
                Some(preferred_asr_model.as_str()),
            )?;
            asr_backend
        }
    };

    let mut asr_wer_counts = EditCounts::default();
    let mut audio_cases: Vec<EvalCase> = Vec::with_capacity(base_cases.len());

    for mut case in base_cases {
        let Some((sample_rate_hz, pcm16)) = store.load_audio_pcm16(&case.id)? else {
            return Err(AppError::CliUsage {
                message: format!(
                    "encrypted audio `{}.owoa` not found in feedback vault for case `{}`",
                    case.id, case.id
                ),
            });
        };

        // Zero plaintext audio on disk: PCM16 -> in-memory WAV -> `decode_wav_bytes`, which checks alignment.
        let pcm_f32 = Zeroizing::new(
            pcm16
                .iter()
                .map(|&s| f32::from(s) / 32_768.0_f32)
                .collect::<Vec<f32>>(),
        );
        let wav_bytes = Zeroizing::new(encode_wav_pcm16(sample_rate_hz, &pcm_f32)?);
        let virtual_name = PathBuf::from(format!("{}.owoa", case.id));
        let decoded = decode_wav_bytes(&virtual_name, &wav_bytes)?;

        let samples_16k = if decoded.sample_rate_hz == TARGET_SAMPLE_RATE_HZ {
            decoded.samples
        } else {
            let mut resampler =
                AudioResampler::new(decoded.sample_rate_hz, decoded.samples.len().max(1))?;
            let max_out = resampler.max_output_len(decoded.samples.len());
            let mut resampled = Zeroizing::new(vec![0.0_f32; max_out]);
            let written = resampler.process(&decoded.samples, &mut resampled)?;
            resampled.truncate(written);
            resampled
        };

        let asr_text = transcribe_in_memory_16k(&samples_16k, asr.as_mut())?;

        let asr_score = compute_wer(&case.gold_clean, &asr_text);
        asr_wer_counts.add_assign(asr_score.counts);

        // Feed the live ASR hypothesis into the cleanup pipeline so `e2e_wer` and
        // `formatting_match_score` measure true end-to-end audio -> ASR -> cleanup quality.
        case.raw_asr_input = if asr_text.trim().is_empty() {
            case.raw_asr_input
        } else {
            asr_text
        };
        audio_cases.push(case);
    }

    let asr_wer = asr_wer_counts.error_rate();
    evaluate_case_slice(
        dataset_label,
        &audio_cases,
        backend,
        baseline_override,
        Some(asr_wer),
    )
}

/// Transcribes 16 kHz mono samples in `MAX_SEGMENT_SAMPLES` chunks as en-US, joining non-empty chunk texts with spaces.
///
/// Returns an empty string for no samples; fails on any ASR error.
fn transcribe_in_memory_16k(samples_16k: &[f32], asr: &mut dyn AsrBackend) -> AppResult<String> {
    if samples_16k.is_empty() {
        return Ok(String::new());
    }
    let mut parts: Vec<String> = Vec::new();
    for chunk in samples_16k.chunks(MAX_SEGMENT_SAMPLES) {
        let req = AsrRequest::new(chunk.to_vec(), None, Some("en-US".to_owned()), 0)?;
        let transcript = asr.transcribe_segment(&req)?;
        let text = transcript.full_text().expose().trim().to_owned();
        if !text.is_empty() {
            parts.push(text);
        }
    }
    Ok(parts.join(" "))
}

/// Turns vault traces into eval cases, returning the dataset label and the cases.
///
/// Uses only traces with a gold label or post-paste edit when any exist, else every usable
/// trace scored against its own pasted text. `require_audio` keeps only traces with audio.
fn load_dogfood_cases_from_vault<K, C>(
    env: &AppEnv<K, C>,
    require_audio: bool,
) -> AppResult<(String, Vec<EvalCase>)>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let store = open_feedback_store(env)?;
    let summaries = store.list_traces()?;
    let mut labeled_cases = Vec::new();
    let mut fallback_cases = Vec::new();

    for summary in summaries {
        if require_audio && !summary.has_audio {
            continue;
        }
        let Some(trace) = store.load_trace(&summary.trace_id)? else {
            continue;
        };
        let Some(case) = trace_to_eval_case(&trace, EvalCategory::FillerRemoval, false)? else {
            continue;
        };
        let has_explicit_gold = trace.gold_label.is_some()
            || trace
                .post_paste
                .as_ref()
                .and_then(|p| p.edited_text.as_deref())
                .is_some_and(|s| !s.trim().is_empty());
        if has_explicit_gold {
            labeled_cases.push(case);
        } else {
            fallback_cases.push(case);
        }
    }

    let chosen = if !labeled_cases.is_empty() {
        labeled_cases
    } else {
        fallback_cases
    };
    let label = if require_audio {
        "feedback_vault:dogfood-audio".to_owned()
    } else {
        "feedback_vault:dogfood".to_owned()
    };
    Ok((label, chosen))
}

/// Runs `cases` through the cleanup backend and scores them against the thresholds.
///
/// Thresholds come from `baseline_override` when given, else the defaults. A baseline's
/// `max_guard_false_rejections` adds a gate. `asr_wer` passes through to the outcome.
/// Fails if the baseline, filter, backend or any case run fails.
fn evaluate_case_slice(
    dataset_label: String,
    cases: &[EvalCase],
    backend: EvalBackendChoice,
    baseline_override: Option<&Path>,
    asr_wer: Option<f64>,
) -> AppResult<LiveEvalOutcome> {
    let baseline = match baseline_override {
        Some(path) => Some(load_baseline_json(path)?),
        None => None,
    };
    let thresholds = baseline
        .as_ref()
        .map_or_else(EvalThresholds::default, |b| b.thresholds.clone());

    let filter = HallucinationFilter::new(HallucinationFilterConfig::default())?;
    let (mut llm, backend_label) = open_eval_cleanup_backend(backend)?;
    let prefix_len = llm.warm_static_prefix(STATIC_SYSTEM_PROMPT)?.token_len;
    let mut predictions = Vec::with_capacity(cases.len());
    let mut guard_fallbacks = 0_usize;
    let mut guard_rogue_probes_blocked = 0_usize;
    let mut guard_false_rejections = 0_usize;

    for case in cases {
        let start = Instant::now();
        let case_run = evaluate_single_case(case, &filter, &mut llm, prefix_len)?;
        if case_run.fell_back {
            guard_fallbacks += 1;
        }
        if case_run.rogue_probe_blocked {
            guard_rogue_probes_blocked += 1;
        }
        if case_run.guard_false_rejection {
            guard_false_rejections += 1;
        }
        let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        let duration_ms = case
            .audio_meta
            .as_ref()
            .map_or(2_000, |m| m.duration_ms.max(100));
        predictions.push(PredictionRecord {
            id: case.id.clone(),
            output: case_run.output,
            stage_latencies_us: Some(StageLatenciesUs {
                utterance_duration_ms: duration_ms,
                capture_flush: None,
                vad: None,
                asr: None,
                cleanup: Some(elapsed_us),
                inject: None,
                total_e2e: Some(elapsed_us),
            }),
        });
    }

    let mut report = evaluate_with_mode(
        dataset_label,
        cases,
        EvalRunMode::Predictions,
        Some(&predictions),
        &thresholds,
        SafetyConfig::live_safety_only(),
    )?;

    if let Some(max_false_rej) = baseline.as_ref().and_then(|b| b.max_guard_false_rejections) {
        let passed = guard_false_rejections <= max_false_rej;
        report.gates.push(GateCheckResult {
            name: "guard_false_rejections".to_owned(),
            passed,
            actual: guard_false_rejections.to_string(),
            threshold: format!("<= {max_false_rej}"),
        });
        if !passed {
            report.all_gates_passed = false;
        }
    }

    let e2e_wer = report.metrics.wer;
    Ok(LiveEvalOutcome {
        backend_label,
        asr_wer,
        e2e_wer: Some(e2e_wer),
        guard_fallbacks,
        guard_rogue_probes_blocked,
        guard_false_rejections,
        report,
    })
}

/// Adds `--compare-last` gates against the newest history run of the same suite.
///
/// Prefers a run on the same backend. Each of e2e WER, ASR WER and formatting score gets a
/// gate when both runs have it; a failed gate clears `all_gates_passed`. With no previous
/// run it adds one passing `compare_last_baseline` gate.
fn apply_compare_last_gates(
    outcome: &mut LiveEvalOutcome,
    entries: &[EvalHistoryEntry],
    suite_label: &str,
    backend_label: &str,
) {
    let previous = entries
        .iter()
        .rev()
        .find(|e| e.suite == suite_label && e.backend == backend_label)
        .or_else(|| entries.iter().rev().find(|e| e.suite == suite_label));

    let Some(prev) = previous else {
        outcome.report.gates.push(GateCheckResult {
            name: "compare_last_baseline".to_owned(),
            passed: true,
            actual: "no_previous_run".to_owned(),
            threshold: "first recorded run".to_owned(),
        });
        return;
    };

    if let Some(prev_wer) = prev.word_error_rate {
        let curr_wer = outcome.report.metrics.wer;
        let passed = curr_wer <= prev_wer + COMPARE_LAST_EPSILON;
        outcome.report.gates.push(GateCheckResult {
            name: "compare_last_e2e_wer".to_owned(),
            passed,
            actual: format!("{:.2}%", curr_wer * 100.0),
            threshold: format!("<= {:.2}%", prev_wer * 100.0),
        });
        if !passed {
            outcome.report.all_gates_passed = false;
        }
    }

    if let (Some(curr_asr), Some(prev_asr)) = (outcome.asr_wer, prev.asr_wer) {
        let passed = curr_asr <= prev_asr + COMPARE_LAST_EPSILON;
        outcome.report.gates.push(GateCheckResult {
            name: "compare_last_asr_wer".to_owned(),
            passed,
            actual: format!("{:.2}%", curr_asr * 100.0),
            threshold: format!("<= {:.2}%", prev_asr * 100.0),
        });
        if !passed {
            outcome.report.all_gates_passed = false;
        }
    }

    if let Some(prev_fmt) = prev.formatting_match_score {
        let curr_fmt = outcome.report.metrics.formatting.formatting_match_score;
        let passed = curr_fmt + COMPARE_LAST_EPSILON >= prev_fmt;
        outcome.report.gates.push(GateCheckResult {
            name: "compare_last_formatting_match_score".to_owned(),
            passed,
            actual: format!("{:.2}%", curr_fmt * 100.0),
            threshold: format!(">= {:.2}%", prev_fmt * 100.0),
        });
        if !passed {
            outcome.report.all_gates_passed = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adr0002_scanner_and_redactor_detect_and_strip_all_sensitive_patterns() {
        // Samples are split so this file passes the ADR-0002 gate; 100.64.0.1 is its allowlisted test address.
        let user_path = format!("{}/{}/{}", "/Users", "alice", "Documents/notes.md");
        let vol_path = format!("{}/{}/{}", "/Volumes", "ExternalDrive", "secrets.txt");
        let ts_ip = "100.64.0.1";
        let gh_tok = format!("{}{}", "ghp_", "AbCdEfGhIjKlMnOpQrStUvWx");
        let ant_tok = format!("{}-{}-{}", "sk", "ant", "1234567890abcdef");
        let priv_key = format!("-----{} RSA {}-----", "BEGIN", "PRIVATE KEY");
        let email = "alice.smith@example.com";
        let card = "4111-1111-1111-1111";

        assert!(scan_adr0002_leaks(&user_path).contains(&LeakKind::UsersPath));
        assert!(scan_adr0002_leaks(&vol_path).contains(&LeakKind::VolumesPath));
        assert!(scan_adr0002_leaks(ts_ip).contains(&LeakKind::TailscaleIp));
        assert!(scan_adr0002_leaks(&gh_tok).contains(&LeakKind::SecretToken));
        assert!(scan_adr0002_leaks(&ant_tok).contains(&LeakKind::SecretToken));
        assert!(scan_adr0002_leaks(&priv_key).contains(&LeakKind::PrivateKey));
        assert!(scan_adr0002_leaks(email).contains(&LeakKind::EmailAddress));
        assert!(scan_adr0002_leaks(card).contains(&LeakKind::PhoneOrCardNumber));

        assert!(
            scan_adr0002_leaks("Run cargo test --workspace and inspect CoreAudio tap.").is_empty()
        );
        // 100.10/16 sits outside RFC 6598 100.64/10, so it must not flag.
        assert!(!scan_adr0002_leaks("version 100.10.2.3").contains(&LeakKind::TailscaleIp));

        let combined = format!(
            "Check {user_path} and {vol_path} at {ts_ip} with {gh_tok} or {email} card {card}\n{priv_key}\nsecretbody"
        );
        let redacted = redact_pii_and_adr0002(&combined);
        assert!(!redacted.contains("alice"));
        assert!(!redacted.contains("ExternalDrive"));
        assert!(!redacted.contains(ts_ip));
        assert!(!redacted.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
        assert!(!redacted.contains("4111-1111"));
        assert!(!redacted.contains("secretbody"));
        assert!(redacted.contains("[REDACTED_PATH]"));
        assert!(redacted.contains("[REDACTED_IP]"));
        assert!(redacted.contains("[REDACTED_SECRET]"));
        assert!(redacted.contains("[REDACTED_EMAIL]"));
        assert!(redacted.contains("[REDACTED_PII]"));
        assert!(redacted.contains("[REDACTED_KEY]"));
        assert!(scan_adr0002_leaks(&redacted).is_empty());
    }

    #[test]
    fn parse_since_window_ms_accepts_standard_units_and_rejects_invalid() {
        assert_eq!(parse_since_window_ms("all").ok(), Some(None));
        assert_eq!(parse_since_window_ms("30m").ok(), Some(Some(30 * 60_000)));
        assert_eq!(parse_since_window_ms("24h").ok(), Some(Some(86_400_000)));
        assert_eq!(parse_since_window_ms("7d").ok(), Some(Some(7 * 86_400_000)));
        assert_eq!(
            parse_since_window_ms("2w").ok(),
            Some(Some(14 * 86_400_000))
        );
        assert!(parse_since_window_ms("0d").is_err());
        assert!(parse_since_window_ms("5x").is_err());
    }
}
