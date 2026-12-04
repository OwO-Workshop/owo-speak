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
    PostPasteEditRecord, PostPasteOutcomeKind, ProgressiveClauseTrace, VocabLoadMode,
    build_feedback_summary, load_dictionary, save_dictionary_encrypted, validate_non_tmp_dir,
    validate_transcript_id,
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

const MS_PER_MINUTE: u64 = 60_000;
const MS_PER_HOUR: u64 = 3_600_000;
const MS_PER_DAY: u64 = 86_400_000;
const MS_PER_WEEK: u64 = 7 * MS_PER_DAY;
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

    // Also catch multi-word phone/card/SSN runs (e.g. `4111 1111 1111 1111` or `(555) 123-4567`).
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
    // Redact PEM private key blocks line-by-line first.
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

    // Collapse multi-token phone/card runs (e.g. `4111 1111 1111 1111`) if any remain.
    redact_spaced_digit_runs(&out)
}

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

fn contains_private_key_header(lower: &str) -> bool {
    if let Some(pos) = lower.find("begin ") {
        let tail = &lower[pos + 6..];
        if let Some(pk) = tail.find("private key") {
            return pk <= 40;
        }
    }
    false
}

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

fn has_secret_prefix(lower: &str) -> bool {
    SECRET_PREFIXES.iter().any(|p| {
        if let Some(rest) = lower.strip_prefix(p) {
            rest.len() >= 8
        } else {
            false
        }
    })
}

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

fn looks_like_phone_or_card_token(tok: &str) -> bool {
    let digits = tok.chars().filter(char::is_ascii_digit).count();
    let alpha = tok.chars().filter(char::is_ascii_alphabetic).count();
    alpha == 0
        && digits >= 9
        && tok
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | '(' | ')' | '+'))
}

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

#[derive(Debug, Clone, Serialize)]
struct FeedbackStatusView {
    enabled: bool,
    capture_audio: bool,
    watch_post_paste_edits: bool,
    retention_days: u16,
    max_traces: usize,
    max_disk_mb: u32,
    dict_learning: owo_core::DictLearningMode,
    dict_promote_threshold: u8,
    vault_disk_bytes: u64,
    #[serde(flatten)]
    summary: owo_store::FeedbackSummaryResponse,
}

#[derive(Debug, Clone, Serialize)]
struct RedactedTraceView {
    trace_id: String,
    created_at_unix_ms: u64,
    app_bundle_id: String,
    app_name: String,
    redacted: bool,
    raw_asr: String,
    progressive_clauses: Vec<ProgressiveClauseTrace>,
    cleanup_input: Option<String>,
    cleanup_output: Option<String>,
    final_text: String,
    gold_label: Option<String>,
    label_tags: Vec<String>,
    execution_path: String,
    guard_violations: Vec<String>,
    latencies_ms: owo_store::StageLatenciesMs,
    injection_outcome: InjectionOutcomeKind,
    post_paste: Option<PostPasteEditRecord>,
    flagged: bool,
    flag_note: Option<String>,
    has_audio: bool,
}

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

#[derive(Debug, Clone, Serialize)]
struct ReviewFrictionItem {
    trace_id: String,
    created_at_unix_ms: u64,
    app_bundle_id: String,
    execution_path: String,
    injection_outcome: InjectionOutcomeKind,
    post_paste_outcome: PostPasteOutcomeKind,
    flagged: bool,
    has_audio: bool,
    raw_asr: String,
    final_text: String,
    gold_or_edited: Option<String>,
    flag_note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct FeedbackReviewReport {
    since: String,
    redacted: bool,
    total_traces: usize,
    flagged_count: usize,
    edited_count: usize,
    reverted_count: usize,
    major_rewrite_count: usize,
    guard_fallback_count: usize,
    audio_count: usize,
    auto_paste_success_rate: Option<f64>,
    p50_release_to_paste_ms: u64,
    p90_release_to_paste_ms: u64,
    pending_dict_suggestions: usize,
    by_app: BTreeMap<String, usize>,
    friction_traces: Vec<ReviewFrictionItem>,
}

#[derive(Debug, Clone, Serialize)]
struct FeedbackCluster {
    cluster_key: String,
    count: usize,
    sample_trace_ids: Vec<String>,
    sample_examples: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct FeedbackClustersReport {
    since: Option<String>,
    redacted: bool,
    total_traces_scanned: usize,
    clusters: Vec<FeedbackCluster>,
}

#[derive(Debug, Clone, Serialize)]
struct DictSuggestionView {
    canonical: String,
    misrecognized_aliases: Vec<String>,
    occurrences: u32,
    best_score: f32,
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

fn run_feedback_status<K, C>(env: &AppEnv<K, C>, json: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path)?;
    let fb = &cfg.feedback;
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
    cfg.feedback.enabled = true;
    if capture_audio {
        cfg.feedback.capture_audio = true;
    }
    if let Some(mode) = dict_learning {
        cfg.feedback.dict_learning = mode;
    }
    let written = save_speak_config(&env.paths.config_path, &cfg)?;
    Ok(format!(
        "Feedback vault enabled in {} (capture_audio={}, dict_learning={:?})\n",
        written.display(),
        cfg.feedback.capture_audio,
        cfg.feedback.dict_learning
    ))
}

fn run_feedback_disable<K, C>(env: &AppEnv<K, C>, keep_audio: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let mut cfg = load_speak_config(&env.paths.config_path)?;
    cfg.feedback.enabled = false;
    if !keep_audio {
        cfg.feedback.capture_audio = false;
    }
    let written = save_speak_config(&env.paths.config_path, &cfg)?;
    Ok(format!(
        "Feedback vault disabled in {} (capture_audio={})\n",
        written.display(),
        cfg.feedback.capture_audio
    ))
}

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
    let threshold = u32::from(cfg.feedback.dict_promote_threshold.max(1));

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

            let mut existing = load_dictionary(
                &env.paths.vocab_dir,
                Some(&env.key_provider),
                VocabLoadMode::EncryptedPreferred,
            )?;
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

    // Mandatory ADR-0002 & PII leak scan BEFORE promotion (fail closed, zero secret echo).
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

    // Defense-in-depth: verify serialized output itself passes ADR-0002 scan.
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

fn run_feedback_prune<K, C>(env: &AppEnv<K, C>, json: bool) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path)?;
    let store = open_feedback_store(env)?;
    let report = store.prune(&cfg.feedback, now_unix_ms())?;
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
        });
    }

    if json_output {
        let text = serde_json::to_string_pretty(&outcome).map_err(|err| AppError::Config {
            context: "eval report json",
            message: err.to_string(),
        })?;
        return Ok(format!("{text}\n"));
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
            let (asr_backend, _flavor, _reason) = open_live_asr_backend_for_model(
                Some(&env.paths.models_dir),
                Some(&cfg.models.asr_model_id),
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

        // Convert decrypted PCM16 -> transient in-memory RIFF/WAVE -> `decode_wav_bytes`
        // (100% in-memory, zero plaintext audio ever written to disk).
        let pcm_f32 = Zeroizing::new(
            pcm16
                .iter()
                .map(|&s| f32::from(s) / 32_768.0_f32)
                .collect::<Vec<f32>>(),
        );
        let wav_bytes = Zeroizing::new(encode_wav_pcm16(sample_rate_hz, &pcm_f32)?);
        let virtual_name = PathBuf::from(format!("{}.owoa", case.id));
        let decoded = decode_wav_bytes(&virtual_name, &wav_bytes)?;

        // Resample to canonical 16 kHz mono when needed.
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
        // Construct sensitive samples dynamically so source file stays 100% ADR-0002 clean.
        let user_path = format!("{}/{}/{}", "/Users", "alice", "Documents/notes.md");
        let vol_path = format!("{}/{}/{}", "/Volumes", "ExternalDrive", "secrets.txt");
        let ts_ip = format!("{}.{}.{}.{}", 100, 77, 135, 18);
        let gh_tok = format!("{}{}", "ghp_", "AbCdEfGhIjKlMnOpQrStUvWx");
        let ant_tok = format!("{}-{}-{}", "sk", "ant", "1234567890abcdef");
        let priv_key = format!("-----{} RSA {}-----", "BEGIN", "PRIVATE KEY");
        let email = "alice.smith@example.com";
        let card = "4111-1111-1111-1111";

        assert!(scan_adr0002_leaks(&user_path).contains(&LeakKind::UsersPath));
        assert!(scan_adr0002_leaks(&vol_path).contains(&LeakKind::VolumesPath));
        assert!(scan_adr0002_leaks(&ts_ip).contains(&LeakKind::TailscaleIp));
        assert!(scan_adr0002_leaks(&gh_tok).contains(&LeakKind::SecretToken));
        assert!(scan_adr0002_leaks(&ant_tok).contains(&LeakKind::SecretToken));
        assert!(scan_adr0002_leaks(&priv_key).contains(&LeakKind::PrivateKey));
        assert!(scan_adr0002_leaks(email).contains(&LeakKind::EmailAddress));
        assert!(scan_adr0002_leaks(card).contains(&LeakKind::PhoneOrCardNumber));

        // Clean dictation text passes with zero findings.
        assert!(
            scan_adr0002_leaks("Run cargo test --workspace and inspect CoreAudio tap.").is_empty()
        );
        // Non-CGNAT 100.x IP (outside RFC 6598 100.64/10 range) is not misflagged.
        assert!(!scan_adr0002_leaks("version 100.10.2.3").contains(&LeakKind::TailscaleIp));

        let combined = format!(
            "Check {user_path} and {vol_path} at {ts_ip} with {gh_tok} or {email} card {card}\n{priv_key}\nsecretbody"
        );
        let redacted = redact_pii_and_adr0002(&combined);
        assert!(!redacted.contains("alice"));
        assert!(!redacted.contains("ExternalDrive"));
        assert!(!redacted.contains("100.77"));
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
