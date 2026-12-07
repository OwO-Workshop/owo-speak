//! Frontmost application classification, compact `STYLE:` headers, and deterministic post-rules.

use owo_core::{AppContext, StylePreset, StyleSettings, ToneProfile};
use serde::{Deserialize, Serialize};

/// Known terminal emulator bundle identifiers (unconditional newline stripping).
const TERMINAL_BUNDLE_IDS: &[&str] = &[
    "com.mitchellh.ghostty",
    "com.googlecode.iterm2",
    "com.apple.Terminal",
    "net.kovidgoyal.kitty",
    "dev.warp.Warp-Stable",
    "org.alacritty",
    "com.github.wez.wezterm",
    "dev.constdecimalserrno.owo-mux",
];

/// Known chat application bundle identifiers.
const CHAT_BUNDLE_IDS: &[&str] = &[
    "com.tinyspeck.slackmacgap",
    "com.apple.MobileSMS",
    "com.hnc.Discord",
    "ru.keepcoder.Telegram",
    "net.whatsapp.WhatsApp",
    "com.microsoft.teams2",
    "com.facebook.archon",
    "org.whispersystems.signal-desktop",
];

/// Known email client bundle identifiers.
const EMAIL_BUNDLE_IDS: &[&str] = &[
    "com.apple.mail",
    "com.microsoft.Outlook",
    "com.readdle.smartemail-Mac",
    "com.superhuman.electron",
    "com.mimestream.Mimestream",
    "com.postbox-inc.postbox",
    "org.mozilla.thunderbird",
];

/// Known IDE and code editor bundle identifiers.
const IDE_BUNDLE_IDS: &[&str] = &[
    "com.microsoft.VSCode",
    "com.todesktop.230313mzl4w4u92",
    "dev.zed.Zed",
    "com.apple.dt.Xcode",
    "com.exafunction.windsurf",
    "com.jetbrains.intellij",
    "com.jetbrains.rustrover",
    "com.jetbrains.pycharm",
    "com.jetbrains.WebStorm",
    "com.jetbrains.goland",
    "com.sublimetext.4",
    "com.panic.Nova",
    "dev.antigravity.ide",
];

/// Known notes and documentation application bundle identifiers.
const NOTES_BUNDLE_IDS: &[&str] = &["md.obsidian", "notion.id", "com.apple.Notes", "com.linear"];

/// Known desktop AI prompt application bundle identifiers.
const AI_PROMPT_BUNDLE_IDS: &[&str] = &["com.anthropic.claudefordesktop", "com.openai.chat"];

/// Known coding-agent child process names detected inside terminal emulators and OwO Mux.
pub const CODING_AGENT_PROCESS_NAMES: &[&str] = &[
    "claude",
    "codex",
    "opencode",
    "aider",
    "gemini",
    "goose",
    "amp",
    "antigravity-cli",
];

/// Common CLI command binaries whose leading character is lowercased in `Terminal` profile.
const CLI_COMMANDS: &[&str] = &[
    "git",
    "rg",
    "cargo",
    "kubectl",
    "ls",
    "cd",
    "cat",
    "grep",
    "curl",
    "ssh",
    "docker",
    "npm",
    "npx",
    "pnpm",
    "yarn",
    "python",
    "python3",
    "pip",
    "brew",
    "make",
    "cmake",
    "sudo",
    "chmod",
    "chown",
    "mkdir",
    "rm",
    "mv",
    "cp",
    "find",
    "fd",
    "bat",
    "jq",
    "sed",
    "awk",
    "tar",
    "rsync",
    "gh",
    "az",
    "aws",
    "gcloud",
    "terraform",
    "rustup",
    "rustc",
    "swift",
    "xcodebuild",
];

/// Greeting lead-ins normalized with `\n\n` in `EmailBody` post-rules.
const EMAIL_GREETINGS: &[&str] = &["hi", "hello", "dear", "hey"];

/// Email sign-off phrases split onto a dedicated closing paragraph in `EmailBody` post-rules.
const EMAIL_SIGNOFFS: &[&str] = &[
    "best regards,",
    "kind regards,",
    "warm regards,",
    "thanks,",
    "thank you,",
    "regards,",
    "sincerely,",
    "cheers,",
    "best,",
];

/// Fine-grained formatting profile inferred from the active frontmost macOS application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AppProfile {
    /// Conversational messaging apps (Slack, Messages, Discord, Telegram).
    Chat,
    /// Email compose body (Mail, Outlook, Spark, Superhuman, Gmail).
    EmailBody,
    /// Email subject field.
    EmailSubject,
    /// Code editors, IDEs, and code review web UIs.
    IdeCode,
    /// Terminal emulators and shells (unconditional newline stripping).
    Terminal,
    /// Coding-agent prompts hosted inside terminal emulators or OwO Mux (`claude`, `codex`, etc.).
    AgentPrompt,
    /// Structured notes and documentation apps.
    NotesDocs,
    /// AI prompt boxes (`claude.ai`, `chatgpt.com`).
    AiPrompt,
    /// Search fields and browser address bars.
    Search,
    /// Default balanced prose profile.
    #[default]
    Default,
}

impl AppProfile {
    /// Returns the compact 10-20 token `STYLE:` user-turn header, or `None` when bypassing LLM.
    pub fn style_header(self) -> Option<&'static str> {
        match self {
            Self::Chat => {
                Some("STYLE: casual chat, concise, contractions ok, minimal punctuation.")
            }
            Self::EmailBody => {
                Some("STYLE: clear professional email, paragraph breaks, greeting if spoken.")
            }
            Self::EmailSubject => Some("STYLE: concise title-case email subject line."),
            Self::IdeCode => Some(
                "STYLE: developer prose/code, preserve exact identifiers and technical casing.",
            ),
            Self::Terminal => Some("STYLE: raw CLI shell text, no prose polish or capitalization."),
            Self::AgentPrompt => Some(
                "STYLE: clear coding-agent prompt, clean punctuation, bullets/numbered steps, preserve identifiers, @file, /slash, #issue.",
            ),
            Self::NotesDocs => Some("STYLE: structured markdown notes, use bullets for lists."),
            Self::AiPrompt => {
                Some("STYLE: clear structured prompt, preserve technical terms and numbered steps.")
            }
            Self::Search => None,
            Self::Default => Some("STYLE: clean natural prose, preserve exact meaning and tone."),
        }
    }

    /// Returns `true` when this profile bypasses the prose cleanup LLM by default.
    pub fn bypasses_llm_by_default(self) -> bool {
        matches!(self, Self::Search | Self::Terminal)
    }

    /// Returns `true` when untrusted context from this profile warrants `^` datamarking.
    pub fn is_high_risk_untrusted_surface(self) -> bool {
        matches!(
            self,
            Self::EmailBody | Self::EmailSubject | Self::Chat | Self::AiPrompt | Self::Search
        )
    }
}

/// Owned, serializable form of [`ProfileSignals`] suitable for XPC transport.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProfileSignalsOwned {
    /// Active browser hostname extracted from `AXWebArea` (hostname only, never path/query).
    pub browser_host: Option<String>,
    /// Focused Accessibility subrole (e.g. `AXSearchField`).
    pub ax_subrole: Option<String>,
    /// Focused Accessibility placeholder or description (e.g. `Subject`).
    pub ax_placeholder: Option<String>,
    /// Detected coding-agent child process inside a terminal or OwO Mux (e.g. `claude`, `codex`).
    pub coding_agent_process: Option<String>,
    /// Active repository git branch name (or detached short SHA) for `{{branch}}` snippets.
    pub repo_branch: Option<String>,
    /// Active repository name for `{{repo}}` snippets.
    pub repo_name: Option<String>,
    /// Active source file path/name for `{{active_file}}` snippets.
    pub active_file: Option<String>,
}

impl ProfileSignalsOwned {
    /// Borrows owned Accessibility signals as [`ProfileSignals`].
    #[must_use]
    pub fn as_borrowed(&self) -> ProfileSignals<'_> {
        ProfileSignals {
            browser_host: self.browser_host.as_deref(),
            ax_subrole: self.ax_subrole.as_deref(),
            ax_placeholder: self.ax_placeholder.as_deref(),
            coding_agent_process: self.coding_agent_process.as_deref(),
            repo_branch: self.repo_branch.as_deref(),
            repo_name: self.repo_name.as_deref(),
            active_file: self.active_file.as_deref(),
        }
    }
}

/// Auxiliary macOS Accessibility, process, and repo metadata refining [`AppContext`] classification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProfileSignals<'a> {
    /// Active browser hostname extracted from `AXWebArea` (e.g. `mail.google.com`).
    pub browser_host: Option<&'a str>,
    /// Focused Accessibility subrole (e.g. `AXSearchField`).
    pub ax_subrole: Option<&'a str>,
    /// Focused Accessibility placeholder or description (e.g. `Subject`).
    pub ax_placeholder: Option<&'a str>,
    /// Detected coding-agent child process inside a terminal or OwO Mux (e.g. `claude`, `codex`).
    pub coding_agent_process: Option<&'a str>,
    /// Active repository git branch name (or detached short SHA) for `{{branch}}` snippets.
    pub repo_branch: Option<&'a str>,
    /// Active repository name for `{{repo}}` snippets.
    pub repo_name: Option<&'a str>,
    /// Active source file path/name for `{{active_file}}` snippets.
    pub active_file: Option<&'a str>,
}

/// Returns `true` when `process_name` (or its executable basename) matches a known coding agent.
#[must_use]
pub fn is_known_coding_agent_process(process_name: &str) -> bool {
    let trimmed = process_name.trim();
    if trimmed.is_empty() {
        return false;
    }
    let basename = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .trim_start_matches('-');
    CODING_AGENT_PROCESS_NAMES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(basename))
}

/// Classifies `(bundle_id, browser_host, ax_subrole, ax_placeholder)` into an [`AppProfile`].
pub fn classify_profile(
    bundle_id: &str,
    browser_host: Option<&str>,
    ax_subrole: Option<&str>,
    ax_placeholder: Option<&str>,
) -> AppProfile {
    classify_profile_with_agent(bundle_id, browser_host, ax_subrole, ax_placeholder, None)
}

/// Classifies `(bundle_id, browser_host, ax_subrole, ax_placeholder, coding_agent_process)`
/// into an [`AppProfile`], routing terminal-hosted coding agents to [`AppProfile::AgentPrompt`].
pub fn classify_profile_with_agent(
    bundle_id: &str,
    browser_host: Option<&str>,
    ax_subrole: Option<&str>,
    ax_placeholder: Option<&str>,
    coding_agent_process: Option<&str>,
) -> AppProfile {
    // 1. Search fields and browser address bars override everything else.
    if ax_subrole.is_some_and(|s| s.eq_ignore_ascii_case("AXSearchField")) {
        return AppProfile::Search;
    }
    if let Some(placeholder) = ax_placeholder {
        let lower = placeholder.to_ascii_lowercase();
        if lower.contains("search or enter website")
            || lower.contains("address and search")
            || lower == "search"
            || lower == "address"
            || lower == "url"
        {
            return AppProfile::Search;
        }
    }

    let is_subject_placeholder =
        ax_placeholder.is_some_and(|p| p.to_ascii_lowercase().contains("subject"));

    // 2. Browser hostname routing (no AppleScript prompts needed).
    if let Some(host) = browser_host {
        let normalized_host = normalize_host(host);
        if matches_host(
            normalized_host,
            &[
                "mail.google.com",
                "outlook.live.com",
                "mail.yahoo.com",
                "mail.proton.me",
            ],
        ) {
            return if is_subject_placeholder {
                AppProfile::EmailSubject
            } else {
                AppProfile::EmailBody
            };
        }
        if matches_host(
            normalized_host,
            &[
                "app.slack.com",
                "discord.com",
                "teams.microsoft.com",
                "web.whatsapp.com",
            ],
        ) {
            return AppProfile::Chat;
        }
        if matches_host(normalized_host, &["github.com", "gitlab.com"]) {
            return AppProfile::IdeCode;
        }
        if matches_host(
            normalized_host,
            &["docs.google.com", "notion.so", "linear.app"],
        ) {
            return AppProfile::NotesDocs;
        }
        if matches_host(
            normalized_host,
            &[
                "claude.ai",
                "chatgpt.com",
                "gemini.google.com",
                "perplexity.ai",
            ],
        ) {
            return AppProfile::AiPrompt;
        }
    }

    // 3. Frontmost bundle identifier routing.
    if matches_bundle(bundle_id, TERMINAL_BUNDLE_IDS) {
        return if coding_agent_process.is_some_and(is_known_coding_agent_process) {
            AppProfile::AgentPrompt
        } else {
            AppProfile::Terminal
        };
    }
    if matches_bundle(bundle_id, AI_PROMPT_BUNDLE_IDS) {
        return AppProfile::AiPrompt;
    }
    if matches_bundle(bundle_id, EMAIL_BUNDLE_IDS) {
        return if is_subject_placeholder {
            AppProfile::EmailSubject
        } else {
            AppProfile::EmailBody
        };
    }
    if matches_bundle(bundle_id, CHAT_BUNDLE_IDS) {
        return AppProfile::Chat;
    }
    if matches_bundle(bundle_id, IDE_BUNDLE_IDS) {
        return AppProfile::IdeCode;
    }
    if matches_bundle(bundle_id, NOTES_BUNDLE_IDS) {
        return AppProfile::NotesDocs;
    }

    AppProfile::Default
}

/// Classifies an [`AppContext`] plus optional [`ProfileSignals`] into an [`AppProfile`].
pub fn classify_from_context(ctx: &AppContext, signals: &ProfileSignals<'_>) -> AppProfile {
    let profile = classify_profile_with_agent(
        &ctx.bundle_id,
        signals.browser_host,
        signals.ax_subrole,
        signals.ax_placeholder,
        signals.coding_agent_process,
    );
    if profile != AppProfile::Default {
        return profile;
    }
    match ctx.tone {
        ToneProfile::Casual => AppProfile::Chat,
        ToneProfile::Technical => AppProfile::IdeCode,
        ToneProfile::Structured => AppProfile::NotesDocs,
        ToneProfile::Professional => AppProfile::Default,
    }
}

/// Work chat bundle identifiers routed to [`StyleSettings::work_chat`].
const WORK_CHAT_BUNDLE_IDS: &[&str] = &["com.tinyspeck.slackmacgap", "com.microsoft.teams2"];

/// Work chat web hostnames routed to [`StyleSettings::work_chat`].
const WORK_CHAT_HOSTS: &[&str] = &["app.slack.com", "teams.microsoft.com"];

/// Resolves the effective [`StylePreset`] for `(bundle_id, profile, browser_host)` from
/// user-configured [`StyleSettings`]:
/// 1. Explicit `per_app_overrides` match (case-insensitive bundle ID);
/// 2. Email profiles -> `style.email`;
/// 3. Work chat bundles/hosts -> `style.work_chat`, other chat -> `style.personal_chat`;
/// 4. Everything else -> `style.default_preset`.
#[must_use]
pub fn resolve_style_preset(
    style: &StyleSettings,
    bundle_id: &str,
    profile: AppProfile,
    browser_host: Option<&str>,
) -> StylePreset {
    let trimmed = bundle_id.trim();
    if let Some((_, &preset)) = style
        .per_app_overrides
        .iter()
        .find(|(id, _)| id.trim().eq_ignore_ascii_case(trimmed))
    {
        return preset;
    }
    match profile {
        AppProfile::EmailBody | AppProfile::EmailSubject => style.email,
        AppProfile::Chat => {
            let is_work = matches_bundle(trimmed, WORK_CHAT_BUNDLE_IDS)
                || browser_host.is_some_and(|h| matches_host(normalize_host(h), WORK_CHAT_HOSTS));
            if is_work {
                style.work_chat
            } else {
                style.personal_chat
            }
        }
        AppProfile::Terminal
        | AppProfile::AgentPrompt
        | AppProfile::Search
        | AppProfile::IdeCode
        | AppProfile::NotesDocs
        | AppProfile::AiPrompt
        | AppProfile::Default => style.default_preset,
    }
}

/// Applies a user-selected [`StylePreset`] on top of [`apply_post_rules`].
#[must_use]
pub fn apply_style_preset(preset: StylePreset, profile: AppProfile, text: &str) -> String {
    let base = apply_post_rules(profile, text);
    if matches!(
        profile,
        AppProfile::Terminal
            | AppProfile::AgentPrompt
            | AppProfile::Search
            | AppProfile::IdeCode
            | AppProfile::EmailSubject
    ) || base.is_empty()
    {
        return base;
    }
    match preset {
        StylePreset::Casual => base,
        StylePreset::Formal => {
            let mut out = capitalize_first_alpha(&base);
            if !ends_with_terminal_punctuation(&out) {
                out.push('.');
            }
            out
        }
        StylePreset::VeryCasual => {
            let no_period = strip_single_sentence_trailing_period(&base);
            lowercase_single_sentence_start(&no_period)
        }
        StylePreset::Excited => base,
    }
}

/// Stitches cleaned text cleanly into surrounding text at the active caret:
/// - Prepends a single space when `cursor_before` ends with a non-whitespace word/punctuation char
///   (unless `text` starts with attaching punctuation).
/// - Lowercases a leading sentence capital when inserting mid-sentence after a word or comma
///   (preserving `I`, acronyms, `camelCase`, `snake_case`, and sentinels).
/// - Appends a trailing space when `cursor_after` begins with an alphanumeric character.
#[must_use]
pub fn stitch_at_caret(
    text: &str,
    cursor_before: Option<&str>,
    cursor_after: Option<&str>,
) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut body = text.to_owned();

    if let Some(before) = cursor_before
        && !before.is_empty()
    {
        let before_trimmed = before.trim_end_matches([' ', '\t']);
        let mid_sentence = before_trimmed.chars().last().is_some_and(|ch| {
            ch.is_alphanumeric() || matches!(ch, ',' | ';' | ':' | '-' | '—' | '(' | '[')
        });
        if mid_sentence {
            body = lowercase_mid_sentence_lead(&body);
        }

        let needs_leading_space = before.chars().last().is_some_and(|ch| {
            !ch.is_whitespace() && !matches!(ch, '(' | '[' | '{' | '"' | '\'' | '/' | '`')
        });
        let starts_attaching = body
            .chars()
            .next()
            .is_some_and(|ch| matches!(ch, '.' | ',' | '?' | '!' | ';' | ':' | ')' | ']' | '}'));
        if needs_leading_space && !starts_attaching {
            body.insert(0, ' ');
        }
    }

    if let Some(after) = cursor_after
        && after.chars().next().is_some_and(|ch| ch.is_alphanumeric())
        && !body
            .chars()
            .last()
            .is_some_and(|ch| ch.is_whitespace() || matches!(ch, '(' | '[' | '{' | '/' | '`'))
    {
        body.push(' ');
    }

    body
}

/// Applies deterministic `<1 ms` app-profile post-rules to `text`.
pub fn apply_post_rules(profile: AppProfile, text: &str) -> String {
    match profile {
        AppProfile::Chat => apply_chat_rules(text),
        AppProfile::EmailBody => apply_email_body_rules(text),
        AppProfile::EmailSubject => apply_email_subject_rules(text),
        AppProfile::IdeCode | AppProfile::AgentPrompt => apply_ide_code_rules(text),
        AppProfile::Terminal => apply_terminal_rules(text),
        AppProfile::NotesDocs => apply_notes_docs_rules(text),
        AppProfile::Search => apply_search_rules(text),
        AppProfile::AiPrompt | AppProfile::Default => text.trim().to_owned(),
    }
}

fn matches_bundle(bundle_id: &str, list: &[&str]) -> bool {
    list.iter()
        .any(|id| id.eq_ignore_ascii_case(bundle_id.trim()))
}

fn normalize_host(host: &str) -> &str {
    host.trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split('/')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
}

fn matches_host(host: &str, targets: &[&str]) -> bool {
    targets.iter().any(|target| {
        host.eq_ignore_ascii_case(target)
            || host
                .to_ascii_lowercase()
                .ends_with(&format!(".{}", target.to_ascii_lowercase()))
    })
}

/// Strips a single trailing `.` (not `...`) when the text is a single sentence.
fn strip_single_sentence_trailing_period(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.ends_with('.') && !trimmed.ends_with("..") {
        let without_dot = &trimmed[..trimmed.len() - 1];
        let has_internal_sentence_end = without_dot.contains(". ")
            || without_dot.contains("? ")
            || without_dot.contains("! ")
            || without_dot.contains('\n');
        if !has_internal_sentence_end {
            return without_dot.to_owned();
        }
    }
    trimmed.to_owned()
}

fn apply_chat_rules(text: &str) -> String {
    strip_single_sentence_trailing_period(text)
}

fn apply_email_body_rules(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let with_greeting = normalize_email_greeting(trimmed);
    let with_signoff = normalize_email_signoff(&with_greeting);
    let mut out = capitalize_first_alpha(&with_signoff);
    if !ends_with_terminal_punctuation(&out) && !has_email_signoff_tail(&out) {
        out.push('.');
    }
    out
}

/// Breaks inline email sign-offs (`"... tomorrow. Best, Alex"` -> `"... tomorrow.\n\nBest,\nAlex"`).
fn normalize_email_signoff(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    for signoff in EMAIL_SIGNOFFS {
        let needle = format!(". {signoff}");
        if let Some(idx) = lower.rfind(&needle) {
            let body = text[..=idx].trim_end();
            let tail = text[idx + 2..].trim();
            if let Some(comma_pos) = tail.find(',') {
                let closing = capitalize_first_alpha(tail[..=comma_pos].trim());
                let name = tail[comma_pos + 1..].trim();
                return if name.is_empty() {
                    format!("{body}\n\n{closing}")
                } else {
                    format!("{body}\n\n{closing}\n{name}")
                };
            }
        }
    }
    text.to_owned()
}

fn has_email_signoff_tail(text: &str) -> bool {
    let Some(last_line) = text.lines().last().map(str::trim) else {
        return false;
    };
    let lower = last_line.to_ascii_lowercase();
    EMAIL_SIGNOFFS.iter().any(|s| lower == *s)
        || text
            .lines()
            .rev()
            .nth(1)
            .map(|l| l.trim().to_ascii_lowercase())
            .is_some_and(|prev| EMAIL_SIGNOFFS.iter().any(|s| prev == *s))
}

/// Normalizes `"Hi Name, body"` into `"Hi Name,\n\nBody"` when greeting + comma is on one line.
fn normalize_email_greeting(text: &str) -> String {
    if text.contains("\n\n") {
        return text.to_owned();
    }
    let Some(comma_idx) = text.find(',') else {
        return text.to_owned();
    };
    let prefix = text[..comma_idx].trim();
    let words: Vec<&str> = prefix.split_whitespace().collect();
    if words.is_empty() || words.len() > 3 {
        return text.to_owned();
    }
    if !EMAIL_GREETINGS
        .iter()
        .any(|g| words[0].eq_ignore_ascii_case(g))
    {
        return text.to_owned();
    }
    let rest = text[comma_idx + 1..].trim();
    if rest.is_empty() {
        return format!("{},", capitalize_first_alpha(prefix));
    }
    format!(
        "{},\n\n{}",
        capitalize_first_alpha(prefix),
        capitalize_first_alpha(rest)
    )
}

fn apply_email_subject_rules(text: &str) -> String {
    let collapsed = collapse_all_whitespace(text);
    strip_trailing_period(&collapsed)
}

fn apply_ide_code_rules(text: &str) -> String {
    let mut normalized = normalize_code_punctuation(text.trim());
    // Collapse any accidental trailing whitespace while preserving intentional newlines.
    while normalized.ends_with(' ') || normalized.ends_with('\t') {
        normalized.pop();
    }
    normalized
}

fn apply_terminal_rules(text: &str) -> String {
    // Unconditionally strip ALL `\n` and `\r` first to prevent accidental shell execution.
    let single_line = strip_newlines_and_collapse_spaces(text);
    let normalized = normalize_code_punctuation(&single_line);
    let without_period = strip_trailing_period(&normalized);
    lowercase_leading_cli_command(&without_period)
}

fn apply_search_rules(text: &str) -> String {
    let collapsed = collapse_all_whitespace(text);
    strip_trailing_period(&collapsed)
}

fn apply_notes_docs_rules(text: &str) -> String {
    let mut lines = Vec::new();
    for raw_line in text.trim().lines() {
        let trimmed = raw_line.trim_end();
        let leading_spaces = trimmed.len() - trimmed.trim_start_matches(' ').len();
        let content = trimmed.trim_start_matches(' ');
        if let Some(after_bullet) = content
            .strip_prefix('-')
            .or_else(|| content.strip_prefix('*'))
            .or_else(|| content.strip_prefix('•'))
            && (after_bullet.starts_with(' ') || after_bullet.starts_with('\t'))
        {
            let cleaned_item = collapse_horizontal_spaces(after_bullet.trim());
            lines.push(format!("{}- {cleaned_item}", " ".repeat(leading_spaces)));
            continue;
        }
        // Normalize spaced numbered markers (`1 ) item` -> `1. item`).
        let normalized_content = normalize_spaced_numbered_item(content);
        lines.push(format!(
            "{}{}",
            " ".repeat(leading_spaces),
            collapse_horizontal_spaces(&normalized_content)
        ));
    }
    lines.join("\n")
}

/// Replaces smart quotes with straight ASCII quotes and repairs `--flag` em-dash corruption.
fn normalize_code_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        match chars[i] {
            '\u{201C}' | '\u{201D}' => out.push('"'),
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{2014}' | '\u{2013}' => {
                // Convert em-dash/en-dash adjacent to flag tokens (e.g. `—all-targets`) back to `--`.
                let next_is_flag_char = chars
                    .get(i + 1)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '-');
                let prev_is_space_or_delim = i == 0
                    || chars[i - 1].is_whitespace()
                    || matches!(chars[i - 1], '`' | '(' | '[' | '"' | '\'');
                if next_is_flag_char && prev_is_space_or_delim {
                    out.push_str("--");
                } else {
                    out.push(chars[i]);
                }
            }
            other => out.push(other),
        }
        i += 1;
    }
    out
}

/// Replaces `\n` and `\r` with spaces and collapses consecutive spaces so terminals never receive newlines.
fn strip_newlines_and_collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if matches!(ch, '\n' | '\r' | '\t' | ' ') {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn collapse_all_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn collapse_horizontal_spaces(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut prev_space = false;
    for ch in line.chars() {
        if matches!(ch, ' ' | '\t') {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

fn strip_trailing_period(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.ends_with('.') && !trimmed.ends_with("..") {
        trimmed[..trimmed.len() - 1].to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Returns `true` when `token` matches a known CLI command binary (case-insensitive).
#[must_use]
pub(crate) fn is_cli_command(token: &str) -> bool {
    let lower = token.trim().to_ascii_lowercase();
    CLI_COMMANDS.contains(&lower.as_str())
}

fn lowercase_leading_cli_command(text: &str) -> String {
    let mut parts = text.splitn(2, ' ');
    let Some(first) = parts.next() else {
        return String::new();
    };
    let lower_first = first.to_ascii_lowercase();
    if CLI_COMMANDS.contains(&lower_first.as_str()) {
        if let Some(rest) = parts.next() {
            format!("{lower_first} {rest}")
        } else {
            lower_first
        }
    } else {
        text.to_owned()
    }
}

fn capitalize_first_alpha(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut capitalized = false;
    for ch in text.chars() {
        if !capitalized && ch.is_alphabetic() {
            for up in ch.to_uppercase() {
                out.push(up);
            }
            capitalized = true;
        } else {
            out.push(ch);
        }
    }
    out
}

fn ends_with_terminal_punctuation(text: &str) -> bool {
    text.trim_end()
        .chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '?' | '!' | ':' | ';'))
}

fn normalize_spaced_numbered_item(content: &str) -> String {
    let digits_len = content.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 || digits_len > 2 {
        return content.to_owned();
    }
    let rest = content[digits_len..].trim_start();
    if let Some(after) = rest.strip_prefix(')')
        && (after.starts_with(' ') || after.starts_with('\t'))
    {
        return format!("{}. {}", &content[..digits_len], after.trim());
    }
    content.to_owned()
}

fn should_preserve_leading_case(first_word: &str) -> bool {
    let clean = first_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '\'');
    clean.is_empty()
        || first_word.starts_with('«')
        || clean == "I"
        || clean.starts_with("I'")
        || clean.contains('_')
        || clean.chars().skip(1).any(char::is_uppercase)
}

fn lowercase_single_sentence_start(text: &str) -> String {
    if text.contains('\n') || text.contains(". ") || text.contains("? ") || text.contains("! ") {
        return text.to_owned();
    }
    lowercase_mid_sentence_lead(text)
}

fn lowercase_mid_sentence_lead(text: &str) -> String {
    let first_word = text.split_whitespace().next().unwrap_or("");
    if should_preserve_leading_case(first_word) {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut lowered = false;
    for ch in text.chars() {
        if !lowered && ch.is_alphabetic() {
            for lo in ch.to_lowercase() {
                out.push(lo);
            }
            lowered = true;
        } else {
            out.push(ch);
        }
    }
    out
}
