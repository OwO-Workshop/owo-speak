//! Zero-network offline single-file local WebView renderer (`owo-speak ui-export`) built directly
//! from `.owo-spec/tokens/tokens.css`, `.owo-spec/themes/themes.css`, `.owo-spec/ui-kit/owo-ui.css`,
//! and `.owo-spec/ui-kit/owo-ui.js` (embedded at compile time via `include_str!`).
//!
//! Designed for both `OwO Mux` terminal-space `WKWebView` (`owo-ui://speak`) and standalone
//! `owo ui speak` local browser consumption with strict SHA-256 CSP, zero external URLs/CDNs,
//! and zero plaintext snippet payloads or decrypted transcript bodies in static exports.

use std::fmt::Write as _;

use owo_core::{DictionaryEntry, KeyProvider, SnippetEntry, SpeakConfig};
use owo_macos::{
    FnConflictStatus, SHARED_THEME_PRESETS, SystemSettingsPane, ThemePaths, UnifiedTheme,
    check_fn_conflict, load_unified_theme,
};
use owo_store::{
    FeedbackStore, FeedbackTelemetry, TranscriptStore, TranscriptSummary, load_dictionary,
    load_snippets,
};
use sha2::{Digest, Sha256};

use crate::commands::{
    AppEnv, ClipboardCopier, DoctorBackendStatus, DoctorReport, build_doctor_report,
    load_speak_config,
};
use crate::error::AppResult;
use crate::ui_host::resolve_trigger_with_override;

/// Embedded `.owo-spec/tokens/tokens.css` design tokens.
pub const EMBEDDED_TOKENS_CSS: &str = include_str!("../../../.owo-spec/tokens/tokens.css");
/// Embedded `.owo-spec/themes/themes.css` 9-preset shared OwO Line themes.
pub const EMBEDDED_THEMES_CSS: &str = include_str!("../../../.owo-spec/themes/themes.css");
/// Embedded `.owo-spec/ui-kit/owo-ui.css` machined-metal local WebView kit.
pub const EMBEDDED_OWO_UI_CSS: &str = include_str!("../../../.owo-spec/ui-kit/owo-ui.css");
/// Embedded `.owo-spec/ui-kit/owo-ui.js` strict-CSP runtime (`window.OwOUI`).
pub const EMBEDDED_OWO_UI_JS: &str = include_str!("../../../.owo-spec/ui-kit/owo-ui.js");
/// Embedded `.owo-spec/assets/product-icons/svg/owo-speak.svg` canonical product icon.
pub const EMBEDDED_OWO_SPEAK_SVG: &[u8] =
    include_bytes!("../../../.owo-spec/assets/product-icons/svg/owo-speak.svg");

/// Collected local-only snapshot rendered into the offline `owo ui speak` WebView bundle.
#[derive(Debug, Clone)]
pub struct SpeakWebViewSnapshot {
    /// Active OwO Line theme preset ID (`owo_brass`, `midnight`, `nord`, etc.).
    pub theme_preset: String,
    /// Color scheme (`"dark"` or `"light"`).
    pub color_scheme: &'static str,
    /// Non-secret validated `speak.toml` settings.
    pub config: SpeakConfig,
    /// Local Apple Silicon doctor & backend visibility report.
    pub doctor: DoctorReport,
    /// Personal dictionary entries (canonical terms + phonetic aliases).
    pub dictionary: Vec<DictionaryEntry>,
    /// Sentinel Snippet triggers (payloads are redacted in static HTML exports).
    pub snippet_triggers: Vec<String>,
    /// Local aggregate feedback vault telemetry (zero raw trace text).
    pub feedback_telemetry: FeedbackTelemetry,
    /// Number of stored encrypted feedback traces.
    pub feedback_trace_count: usize,
    /// Encrypted transcript metadata summaries from `index.enc` (zero decrypted bodies).
    pub transcripts: Vec<TranscriptSummary>,
    /// Total encrypted transcripts stored in `index.enc`.
    pub transcript_total: usize,
    /// Whether `control.sock` is currently present on disk.
    pub control_socket_present: bool,
    /// Live onboarding notice from `OwO Speak.app` (e.g. `Fn` waiting on Accessibility).
    pub notice: Option<String>,
    /// Read-only `AppleFnUsageType` status for the configured trigger (`None` unless it is `Fn`).
    pub fn_conflict: FnConflictStatus,
}

impl SpeakWebViewSnapshot {
    /// Collects a read-only local snapshot from `env`, optionally overriding the active theme preset.
    /// `live` is a known backend status (from `owo-ui`) passed to the doctor report.
    pub fn collect<K, C>(
        env: &AppEnv<K, C>,
        theme_override: Option<&str>,
        theme_paths: Option<&ThemePaths>,
        live: Option<&DoctorBackendStatus>,
    ) -> AppResult<Self>
    where
        K: KeyProvider + Clone,
        C: ClipboardCopier,
    {
        let config = load_speak_config(&env.paths.config_path)?;
        let doctor = build_doctor_report(env, None, live)?;
        let dictionary = load_dictionary(&env.paths.vocab_dir, &env.key_provider)?;
        let snippets: Vec<SnippetEntry> = load_snippets(&env.paths.vocab_dir, &env.key_provider)?;
        let snippet_triggers = snippets.iter().map(|s| s.trigger.clone()).collect();

        let (transcript_total, transcripts) = if env.paths.store_dir.exists() {
            let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())?;
            let page = store.list(0, 50)?;
            (page.total, page.transcripts)
        } else {
            (0, Vec::new())
        };

        let feedback_dir = env.paths.feedback_dir();
        let (feedback_trace_count, feedback_telemetry) = if feedback_dir.exists() {
            let fb = FeedbackStore::open(&feedback_dir, env.feedback_key_provider.clone())?;
            (fb.list_traces()?.len(), fb.load_telemetry()?)
        } else {
            (0, FeedbackTelemetry::default())
        };

        let resolved_theme = match theme_override {
            Some(requested) => {
                UnifiedTheme::builtin_preset(requested).unwrap_or_else(UnifiedTheme::owo_brass)
            }
            None => theme_paths
                .map(load_unified_theme)
                .or_else(|| ThemePaths::default_paths().map(|p| load_unified_theme(&p)))
                .unwrap_or_default(),
        };
        let theme_preset = canonical_webview_preset(&resolved_theme.preset_id).to_owned();
        let color_scheme = if matches!(theme_preset.as_str(), "slate_light" | "monochrome_light") {
            "light"
        } else {
            "dark"
        };

        let fn_conflict = check_fn_conflict(resolve_trigger_with_override(
            std::env::var("OWO_SPEAK_TRIGGER").ok().as_deref(),
            &config,
        ));

        Ok(Self {
            theme_preset,
            color_scheme,
            config,
            doctor,
            dictionary,
            snippet_triggers,
            feedback_telemetry,
            feedback_trace_count,
            transcripts,
            transcript_total,
            control_socket_present: env.paths.control_socket_path.exists(),
            notice: None,
            fn_conflict,
        })
    }
}

/// Renders a zero-network, offline single-file HTML bundle styled with `.owo-spec/ui-kit/` and
/// `.owo-spec/themes/themes.css` for `OwO Mux` `WKWebView` (`owo-ui://speak`) and `owo ui speak`.
#[must_use]
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
pub fn render_speak_webview_html(snapshot: &SpeakWebViewSnapshot) -> String {
    let style_block = build_inline_css();
    let script_block = build_inline_js();
    let style_sha = sha256_base64(style_block.as_bytes());
    let script_sha = sha256_base64(script_block.as_bytes());
    let icon_uri = embedded_speak_svg_data_uri();

    let csp = format!(
        "default-src 'self'; script-src 'self' 'sha256-{script_sha}'; style-src 'self' 'sha256-{style_sha}'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    );

    let mut html = String::with_capacity(style_block.len() + script_block.len() + 16_384);
    let _ = writeln!(html, "<!DOCTYPE html>");
    let _ = writeln!(
        html,
        "<html lang=\"en\" data-owo-theme=\"{}\">",
        escape_html(&snapshot.theme_preset)
    );
    let _ = writeln!(html, "<head>");
    let _ = writeln!(html, "  <meta charset=\"utf-8\">");
    let _ = writeln!(
        html,
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
    );
    let _ = writeln!(
        html,
        "  <meta name=\"color-scheme\" content=\"{}\">",
        snapshot.color_scheme
    );
    let _ = writeln!(
        html,
        "  <meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">"
    );
    let _ = writeln!(html, "  <title>OwO Speak — Local Control Surface</title>");
    let _ = writeln!(
        html,
        "  <link rel=\"icon\" type=\"image/svg+xml\" href=\"{icon_uri}\">"
    );
    let _ = writeln!(html, "  <style>{style_block}</style>");
    let _ = writeln!(html, "</head>");
    let _ = writeln!(html, "<body>");
    let _ = writeln!(html, "<div class=\"owo-shell\">");

    render_topbar(&mut html, snapshot, &icon_uri);
    render_sidebar(&mut html, snapshot);

    let _ = writeln!(html, "  <main class=\"owo-main\" id=\"owo-speak-main\">");
    render_status_panel(&mut html, snapshot);
    render_settings_panel(&mut html, snapshot);
    render_vocab_panel(&mut html, snapshot);
    render_feedback_panel(&mut html, snapshot);
    render_transcripts_panel(&mut html, snapshot);
    let _ = writeln!(
        html,
        "    <div id=\"owo-approval-slot\" aria-live=\"polite\"></div>"
    );
    let _ = writeln!(html, "  </main>");
    let _ = writeln!(html, "</div>");
    let _ = writeln!(html, "<script>{script_block}</script>");
    let _ = writeln!(html, "</body>");
    let _ = writeln!(html, "</html>");
    html
}

/// Writes the header: status badges, theme selector, and canonical top-right `.owo-product-badge`.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_topbar(html: &mut String, snapshot: &SpeakWebViewSnapshot, icon_uri: &str) {
    let (health_badge, badge_state) = if snapshot.doctor.healthy {
        (
            "<span class=\"owo-badge owo-badge-ok\">Healthy</span>",
            "happy",
        )
    } else {
        (
            "<span class=\"owo-badge owo-badge-alert\">Attention</span>",
            "alert",
        )
    };

    let _ = writeln!(html, "  <header class=\"owo-topbar\">");
    let _ = writeln!(html, "    <div class=\"owo-topbar-title\">");
    let _ = writeln!(html, "      <h1>OwO Speak</h1>");
    let _ = writeln!(
        html,
        "      <span class=\"owo-badge\">Zero-Network Core</span>"
    );
    let _ = writeln!(html, "      {health_badge}");
    let _ = writeln!(html, "    </div>");
    let _ = writeln!(html, "    <div class=\"owo-topbar-actions\">");
    let _ = writeln!(
        html,
        "      <label class=\"owo-label\" for=\"owo-theme-select\">Theme</label>"
    );
    let _ = writeln!(
        html,
        "      <select id=\"owo-theme-select\" class=\"owo-select owo-select--inline\" aria-label=\"OwO Line Theme Preset\">"
    );
    for preset in SHARED_THEME_PRESETS {
        let selected = if *preset == snapshot.theme_preset {
            " selected"
        } else {
            ""
        };
        let _ = writeln!(
            html,
            "        <option value=\"{preset}\"{selected}>{}</option>",
            theme_display_label(preset)
        );
    }
    let _ = writeln!(html, "      </select>");
    let _ = writeln!(
        html,
        "      <div class=\"owo-product-badge\" data-owo-state=\"{badge_state}\">"
    );
    let _ = writeln!(
        html,
        "        <img class=\"owo-product-badge-icon\" src=\"{icon_uri}\" alt=\"\" decoding=\"async\" width=\"24\" height=\"24\">"
    );
    let _ = writeln!(
        html,
        "        <span class=\"owo-product-badge-title\">OwO Speak</span>"
    );
    let _ = writeln!(
        html,
        "        <span class=\"owo-product-badge-dot\" aria-hidden=\"true\"></span>"
    );
    let _ = writeln!(html, "      </div>");
    let _ = writeln!(html, "    </div>");
    let _ = writeln!(html, "  </header>");
}

/// Writes the five-panel navigation with a count badge on the vocabulary entry.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_sidebar(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let _ = writeln!(
        html,
        "  <nav class=\"owo-sidebar\" aria-label=\"OwO Speak sections\">"
    );
    let _ = writeln!(html, "    <div class=\"owo-nav-heading\">OwO Speak</div>");
    let nav_items: [(&str, &str, String); 5] = [
        ("status", "Status & Backends", String::new()),
        ("settings", "Settings & Theme", String::new()),
        (
            "vocab",
            "Dictionary & Snippets",
            format!(
                "{}",
                snapshot.dictionary.len() + snapshot.snippet_triggers.len()
            ),
        ),
        (
            "feedback",
            "Feedback Stats",
            format!("{}", snapshot.feedback_trace_count),
        ),
        (
            "transcripts",
            "Transcripts",
            format!("{}", snapshot.transcript_total),
        ),
    ];
    for (idx, (id, label, badge)) in nav_items.iter().enumerate() {
        let active_cls = if idx == 0 {
            "owo-nav-item is-active"
        } else {
            "owo-nav-item"
        };
        let aria_cur = if idx == 0 {
            " aria-current=\"page\""
        } else {
            ""
        };
        let badge_html = if badge.is_empty() {
            String::new()
        } else {
            format!("<span class=\"owo-mono owo-muted\">{badge}</span>")
        };
        let _ = writeln!(
            html,
            "    <button type=\"button\" class=\"{active_cls}\" data-owo-nav=\"{id}\"{aria_cur}><span>{label}</span>{badge_html}</button>"
        );
    }
    let _ = writeln!(html, "  </nav>");
}

/// Writes the status panel: backends, LoRA adapter and control-socket state.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_status_panel(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let asr = escape_html(&snapshot.doctor.backends.asr);
    let cleanup = escape_html(&snapshot.doctor.backends.cleanup);
    let lora = snapshot
        .doctor
        .backends
        .lora_adapter
        .as_deref()
        .map(escape_html)
        .unwrap_or_else(|| "none".to_owned());
    let sock_label = if snapshot.config.meetings.control_socket_enabled {
        if snapshot.control_socket_present {
            "Enabled (bound 0600)"
        } else {
            "Enabled (idle)"
        }
    } else {
        "Disabled (opted out in speak.toml)"
    };

    let _ = writeln!(
        html,
        "    <section class=\"owo-stack\" data-owo-panel=\"status\" id=\"panel-status\">"
    );
    if let Some(notice) = &snapshot.notice {
        let _ = writeln!(
            html,
            "      <article class=\"owo-card\" data-owo-notice><div class=\"owo-card-body\"><strong>Notice:</strong> {}</div></article>",
            escape_html(notice)
        );
    }
    if let Some(warning) = snapshot.fn_conflict.warning() {
        let _ = writeln!(
            html,
            "      <article class=\"owo-card\" data-owo-fn-conflict><div class=\"owo-card-body\"><strong><a href=\"{}\">{}</a></strong>. Set \u{201c}Press \u{1f310} key to\u{201d} to Do Nothing.</div></article>",
            SystemSettingsPane::Keyboard.url_str(),
            escape_html(&warning)
        );
    }
    let _ = writeln!(html, "      <div class=\"owo-grid\">");
    render_metric_card(
        html,
        "ASR Fabric (ANE)",
        &asr,
        "Local CoreML / Apple Speech",
    );
    render_metric_card(
        html,
        "Cleanup Fabric (Metal)",
        &cleanup,
        &format!("LoRA: {lora}"),
    );
    render_metric_card(
        html,
        "Control Socket",
        sock_label,
        "0600 getpeereid() AF_UNIX",
    );
    render_metric_card(
        html,
        "Transcript Vault",
        &format!("{} encrypted", snapshot.transcript_total),
        "AES-256-GCM + Keychain",
    );
    let _ = writeln!(html, "      </div>");

    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Local Security &amp; Runtime Checks</h2><span class=\"owo-mono owo-muted\">v{}</span></div>",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    let _ = writeln!(html, "          <table class=\"owo-table\">");
    let _ = writeln!(
        html,
        "            <thead><tr><th>Check</th><th>Status</th><th>Detail</th></tr></thead><tbody>"
    );
    for check in &snapshot.doctor.checks {
        let _ = writeln!(
            html,
            "              <tr><td class=\"owo-mono\">{}</td><td><code>{}</code></td><td>{}</td></tr>",
            escape_html(&check.name),
            escape_html(&check.status),
            escape_html(&check.detail),
        );
    }
    let _ = writeln!(html, "            </tbody></table>");
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");
    let _ = writeln!(html, "    </section>");
}

/// Writes the settings panel: active theme (with its selector) and the `speak.toml` values.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_settings_panel(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let cfg = &snapshot.config;
    let _ = writeln!(
        html,
        "    <section class=\"owo-stack\" data-owo-panel=\"settings\" id=\"panel-settings\" hidden>"
    );
    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Settings &amp; Unified OwO Theme</h2><span class=\"owo-mono owo-muted\">~/.config/owo/speak.toml</span></div>"
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    let _ = writeln!(html, "          <table class=\"owo-table\"><tbody>");
    render_kv_row(html, "Active OwO Theme", &snapshot.theme_preset);
    render_kv_row(
        html,
        "Dictation Trigger",
        &cfg.runtime.hotkeys.dictation_shortcut,
    );
    render_kv_row(
        html,
        "Command Trigger",
        &cfg.runtime.hotkeys.command_shortcut,
    );
    render_kv_row(
        html,
        "Meeting Trigger",
        &cfg.runtime.hotkeys.meeting_shortcut,
    );
    render_kv_row(
        html,
        "Cleanup Level",
        &format!("{:?}", cfg.runtime.dictation.cleanup_level),
    );
    render_kv_row(
        html,
        "Cleanup Provider",
        &format!("{:?}", cfg.runtime.dictation.cleanup_provider),
    );
    render_kv_row(
        html,
        "Resting Pill (0 Hz idle)",
        if cfg.pill.enabled {
            "enabled"
        } else {
            "disabled"
        },
    );
    render_kv_row(
        html,
        "Default Style Preset",
        &format!("{:?}", cfg.runtime.style.default_preset),
    );
    render_kv_row(
        html,
        "Control Socket (OwO Mux)",
        if cfg.meetings.control_socket_enabled {
            "enabled"
        } else {
            "disabled"
        },
    );
    let _ = writeln!(html, "          </tbody></table>");
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");
    let _ = writeln!(html, "    </section>");
}

/// Writes the dictionary and snippets cards; snippet payloads are never rendered.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_vocab_panel(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let _ = writeln!(
        html,
        "    <section class=\"owo-stack\" data-owo-panel=\"vocab\" id=\"panel-vocab\" hidden>"
    );

    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Personal Dictionary (Phonetic RAG)</h2><span class=\"owo-mono owo-muted\">{} terms</span></div>",
        snapshot.dictionary.len()
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    if snapshot.dictionary.is_empty() {
        let _ = writeln!(
            html,
            "          <p class=\"owo-muted\">No personal dictionary entries shown (none configured, or hidden from the settings page; run <code>owo speak dictionary_list</code>).</p>"
        );
    } else {
        let _ = writeln!(
            html,
            "          <table class=\"owo-table\"><thead><tr><th>Canonical</th><th>Phonetic Aliases</th><th>Case Sensitive</th></tr></thead><tbody>"
        );
        for entry in &snapshot.dictionary {
            let aliases = if entry.phonetic_aliases.is_empty() {
                "-".to_owned()
            } else {
                entry.phonetic_aliases.join(", ")
            };
            let _ = writeln!(
                html,
                "            <tr><td class=\"owo-mono\">{}</td><td>{}</td><td>{}</td></tr>",
                escape_html(&entry.canonical),
                escape_html(&aliases),
                if entry.case_sensitive { "yes" } else { "no" },
            );
        }
        let _ = writeln!(html, "          </tbody></table>");
    }
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");

    // Triggers only: payloads are redacted in the static HTML export.
    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Sentinel Snippets</h2><span class=\"owo-mono owo-muted\">{} triggers</span></div>",
        snapshot.snippet_triggers.len()
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    if snapshot.snippet_triggers.is_empty() {
        let _ = writeln!(
            html,
            "          <p class=\"owo-muted\">No Sentinel Snippets shown (none configured, or hidden from the settings page; run <code>owo speak snippets_list</code>).</p>"
        );
    } else {
        let _ = writeln!(
            html,
            "          <table class=\"owo-table\"><thead><tr><th>Spoken Trigger</th><th>Payload</th></tr></thead><tbody>"
        );
        for trigger in &snapshot.snippet_triggers {
            let _ = writeln!(
                html,
                "            <tr><td class=\"owo-mono\">{}</td><td class=\"owo-muted\">[redacted in static HTML — inspect via owo-ui://speak]</td></tr>",
                escape_html(trigger)
            );
        }
        let _ = writeln!(html, "          </tbody></table>");
    }
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");
    let _ = writeln!(html, "    </section>");
}

/// Writes the feedback panel: vault state and telemetry counts, never raw text.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_feedback_panel(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let tel = &snapshot.feedback_telemetry;
    let apsr = tel
        .auto_paste_success_rate()
        .map_or_else(|| "n/a".to_owned(), |r| format!("{:.1}%", r * 100.0));

    let _ = writeln!(
        html,
        "    <section class=\"owo-stack\" data-owo-panel=\"feedback\" id=\"panel-feedback\" hidden>"
    );
    let _ = writeln!(html, "      <div class=\"owo-grid\">");
    render_metric_card(
        html,
        "Feedback Vault",
        if snapshot.config.runtime.feedback.enabled {
            "Enabled (Opt-In)"
        } else {
            "Disabled (Fail-Closed)"
        },
        "Isolated Keychain Key",
    );
    render_metric_card(
        html,
        "Auto-Paste Success Rate",
        &apsr,
        &format!(
            "{} / {} attempts",
            tel.auto_paste_successes, tel.delivery_attempts
        ),
    );
    render_metric_card(
        html,
        "Stored Traces",
        &snapshot.feedback_trace_count.to_string(),
        &format!("Flagged: {}", tel.flagged_count),
    );
    render_metric_card(
        html,
        "Post-Paste Outcomes",
        &format!("{} accepted", tel.post_paste_accepted),
        &format!(
            "Edited: {} · Reverted: {} · Guard fallbacks: {}",
            tel.post_paste_edited, tel.post_paste_reverted, tel.guard_fallbacks
        ),
    );
    let _ = writeln!(html, "      </div>");
    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Feedback Vault Actions</h2><span class=\"owo-mono owo-muted\">prompt-user trust boundary</span></div>"
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    let _ = writeln!(
        html,
        "          <p>Purging the isolated Feedback Vault executes Tier-2 crypto-shredding on <code>feedback-master-key-v1</code> without touching normal encrypted transcripts.</p>"
    );
    let _ = writeln!(
        html,
        "          <div class=\"owo-row\"><button type=\"button\" class=\"owo-btn\" id=\"owo-btn-purge-feedback\">Review Tier-2 Feedback Purge</button></div>"
    );
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");
    let _ = writeln!(html, "    </section>");
}

/// Writes the transcripts panel: the indexed count only, never a transcript body.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_transcripts_panel(html: &mut String, snapshot: &SpeakWebViewSnapshot) {
    let _ = writeln!(
        html,
        "    <section class=\"owo-stack\" data-owo-panel=\"transcripts\" id=\"panel-transcripts\" hidden>"
    );
    let _ = writeln!(html, "      <article class=\"owo-card\">");
    let _ = writeln!(
        html,
        "        <div class=\"owo-card-header\"><h2>Encrypted Transcripts Browser</h2><span class=\"owo-mono owo-muted\">{} indexed (metadata only)</span></div>",
        snapshot.transcript_total
    );
    let _ = writeln!(html, "        <div class=\"owo-card-body\">");
    let _ = writeln!(
        html,
        "          <p class=\"owo-muted\">Plaintext transcript bodies are never embedded in static HTML. Unlock a bounded (&lt;= 16 KiB) view via Micro-Approval Card over <code>owo-ui://speak</code> or <code>control.sock</code>.</p>"
    );
    if snapshot.transcripts.is_empty() {
        let _ = writeln!(
            html,
            "          <p class=\"owo-muted\">No encrypted transcripts listed (none stored, or hidden from the settings page; run <code>owo speak transcripts_list</code>).</p>"
        );
    } else {
        let _ = writeln!(
            html,
            "          <table class=\"owo-table\"><thead><tr><th>ID</th><th>Mode</th><th>Segments</th><th>Title</th><th>Action</th></tr></thead><tbody>"
        );
        for item in &snapshot.transcripts {
            let id_esc = escape_html(&item.id);
            let title_esc = escape_html(item.title.as_deref().unwrap_or("(untitled)"));
            let _ = writeln!(
                html,
                "            <tr><td class=\"owo-mono\">{id_esc}</td><td>{:?}</td><td class=\"owo-mono\">{}</td><td>{title_esc}</td><td><button type=\"button\" class=\"owo-btn\" data-owo-unlock-transcript=\"{id_esc}\">Request View</button></td></tr>",
                item.mode, item.segment_count
            );
        }
        let _ = writeln!(html, "          </tbody></table>");
    }
    let _ = writeln!(html, "        </div>");
    let _ = writeln!(html, "      </article>");
    let _ = writeln!(html, "    </section>");
}

/// Writes one metric card; `label`, `value` and `sub` are HTML-escaped.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_metric_card(html: &mut String, label: &str, value: &str, sub: &str) {
    let _ = writeln!(html, "        <article class=\"owo-card\">");
    let _ = writeln!(html, "          <div class=\"owo-card-body\">");
    let _ = writeln!(
        html,
        "            <div class=\"owo-label\">{}</div>",
        escape_html(label)
    );
    let _ = writeln!(
        html,
        "            <div class=\"owo-display owo-mono\">{}</div>",
        escape_html(value)
    );
    let _ = writeln!(
        html,
        "            <div class=\"owo-muted\">{}</div>",
        escape_html(sub)
    );
    let _ = writeln!(html, "          </div>");
    let _ = writeln!(html, "        </article>");
}

/// Writes one two-cell table row; `key` and `value` are HTML-escaped.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
fn render_kv_row(html: &mut String, key: &str, value: &str) {
    let _ = writeln!(
        html,
        "            <tr><td>{}</td><td class=\"owo-mono\">{}</td></tr>",
        escape_html(key),
        escape_html(value)
    );
}

/// Concatenates the embedded token, theme and UI-kit CSS with the panel styles.
fn build_inline_css() -> String {
    let mut css = String::with_capacity(
        EMBEDDED_TOKENS_CSS.len() + EMBEDDED_THEMES_CSS.len() + EMBEDDED_OWO_UI_CSS.len() + 512,
    );
    css.push_str(EMBEDDED_TOKENS_CSS);
    css.push('\n');
    css.push_str(EMBEDDED_THEMES_CSS);
    css.push('\n');
    css.push_str(EMBEDDED_OWO_UI_CSS);
    css.push_str(
        "\n.owo-table { width: 100%; border-collapse: collapse; font-size: 13px; }\n\
         .owo-table th, .owo-table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--owo-border-subtle, #262930); }\n\
         .owo-table th { color: var(--owo-text-muted, #8c8f96); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }\n\
         .owo-badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: var(--owo-bg-surface, #121417); border: 1px solid var(--owo-border-subtle, #262930); color: var(--owo-text-secondary, #b8b6b0); }\n\
         .owo-badge-ok { color: var(--owo-text-primary, #eceae4); background: rgb(var(--owo-status-running-rgb, 86 211 100) / 0.14); border-color: rgb(var(--owo-status-running-rgb, 86 211 100) / 0.45); }\n\
         .owo-badge-alert { color: var(--owo-text-primary, #eceae4); background: rgb(var(--owo-status-error-rgb, 255 106 92) / 0.14); border-color: rgb(var(--owo-status-error-rgb, 255 106 92) / 0.45); }\n\
         @media (max-width: 700px) { .owo-shell { grid-template-rows: auto auto minmax(0, 1fr); } .owo-topbar { height: auto; flex-wrap: wrap; padding: 8px 12px; gap: 8px; } .owo-topbar-actions { flex-wrap: wrap; flex-shrink: 1; min-width: 0; max-width: 100%; justify-content: flex-end; margin-left: auto; } }\n",
    );
    css
}

/// Concatenates the embedded UI-kit JS with the theme-switch and panel-navigation boot script.
fn build_inline_js() -> String {
    let mut js = String::with_capacity(EMBEDDED_OWO_UI_JS.len() + 2048);
    js.push_str(EMBEDDED_OWO_UI_JS);
    js.push_str(
        r#"
(function bootOwOSpeakView() {
  'use strict';
  const select = document.getElementById('owo-theme-select');
  if (select && window.OwOUI) {
    select.addEventListener('change', function () {
      const id = window.OwOUI.applyTheme(select.value);
      window.OwOUI.toast('Theme switched to ' + id, 'info', 2200);
    });
  }
  const navButtons = Array.prototype.slice.call(document.querySelectorAll('[data-owo-nav]'));
  const panels = Array.prototype.slice.call(document.querySelectorAll('[data-owo-panel]'));
  navButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      const target = btn.getAttribute('data-owo-nav');
      navButtons.forEach(function (b) {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        if (active) {
          b.setAttribute('aria-current', 'page');
        } else {
          b.removeAttribute('aria-current');
        }
      });
      panels.forEach(function (p) {
        p.hidden = p.getAttribute('data-owo-panel') !== target;
      });
    });
  });
  const slot = document.getElementById('owo-approval-slot');
  const purgeBtn = document.getElementById('owo-btn-purge-feedback');
  if (purgeBtn && slot && window.OwOUI) {
    purgeBtn.addEventListener('click', function () {
      window.OwOUI.confirmApproval({
        title: 'Tier-2 Feedback Vault Crypto-Shred',
        badge: 'prompt-user',
        summary: 'Delete feedback-master-key-v1 and wipe encrypted feedback traces. Normal transcripts remain untouched.',
        scope: 'vault:feedback:purge',
        diffLines: ['- Delete Keychain key feedback-master-key-v1', '- Remove traces/*.owof and audio/*.owoa'],
        danger: true,
        container: slot
      }).then(function (approved) {
        if (!approved) {
          window.OwOUI.toast('Feedback purge cancelled (fail-closed).', 'info', 2200);
          return;
        }
        if (window.OwOUI.transport() === 'offline') {
          window.OwOUI.toast('Offline snapshot: connect via owo-ui://speak or owo mcp --service speak to execute.', 'info', 3200);
          return;
        }
        window.OwOUI.call('/api/feedback/purge', { approved: true }).then(function () {
          window.OwOUI.toast('Feedback vault crypto-shredded.', 'success', 2600);
        }).catch(function (err) {
          window.OwOUI.toast(String(err), 'error', 3600);
        });
      });
    });
  }
  Array.prototype.slice.call(document.querySelectorAll('[data-owo-unlock-transcript]')).forEach(function (btn) {
    btn.addEventListener('click', function () {
      if (!slot || !window.OwOUI) return;
      const id = btn.getAttribute('data-owo-unlock-transcript') || '';
      window.OwOUI.confirmApproval({
        title: 'Unlock Encrypted Transcript Window',
        badge: 'prompt-user',
        summary: 'Decrypt a bounded (<= 16 KiB) view of transcript ' + id + ' in RAM.',
        scope: 'vault:transcripts:read',
        diffLines: ['+ Read transcript ' + id + ' (max 16 KiB, zero raw audio)'],
        danger: false,
        container: slot
      }).then(function (approved) {
        if (!approved) {
          window.OwOUI.toast('Transcript unlock denied.', 'info', 2200);
          return;
        }
        if (window.OwOUI.transport() === 'offline') {
          window.OwOUI.toast('Offline snapshot: open via owo-ui://speak or owo speak transcripts_get.', 'info', 3200);
          return;
        }
        window.OwOUI.call('/api/transcripts/get', { id: id }).then(function () {
          window.OwOUI.toast('Transcript window loaded.', 'success', 2200);
        }).catch(function (err) {
          window.OwOUI.toast(String(err), 'error', 3600);
        });
      });
    });
  });
})();
"#,
    );
    js
}

/// Normalises `raw` (trimmed, lower-cased, `-` as `_`) to a shared theme preset id, falling back
/// to `owo_brass` for an unknown one.
fn canonical_webview_preset(raw: &str) -> &'static str {
    let key = raw.trim().to_ascii_lowercase().replace('-', "_");
    for preset in SHARED_THEME_PRESETS {
        if *preset == key {
            return preset;
        }
    }
    "owo_brass"
}

/// Human label for a theme preset id; unknown ids read as `OwO Brass`.
fn theme_display_label(preset: &str) -> &'static str {
    match preset {
        "owo_brass" => "OwO Brass",
        "midnight" => "Midnight",
        "nord" => "Nord",
        "gruvbox" => "Gruvbox",
        "catppuccin" => "Catppuccin",
        "tokyo_night" => "Tokyo Night",
        "monochrome_dark" => "Monochrome Dark",
        "slate_light" => "Slate Light",
        "monochrome_light" => "Monochrome Light",
        _ => "OwO Brass",
    }
}

/// Escapes `&`, `<`, `>` and both quote characters so `raw` is safe in HTML text and attributes.
fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// Base64 `data:image/svg+xml` URI for the embedded canonical `owo-speak.svg` icon.
fn embedded_speak_svg_data_uri() -> String {
    format!(
        "data:image/svg+xml;base64,{}",
        base64_encode(EMBEDDED_OWO_SPEAK_SVG)
    )
}

/// Standard base64 of the SHA-256 digest of `bytes`, the form a CSP hash source takes.
fn sha256_base64(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    base64_encode(&digest)
}

/// Standard padded base64 (RFC 4648 alphabet) of `input`.
fn base64_encode(input: &[u8]) -> String {
    /// RFC 4648 standard alphabet, indexed by each 6-bit group.
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::{DoctorBackendStatus, DoctorCheck};
    use owo_core::SessionMode;

    /// A dark Nord snapshot with one of each row, where the dictionary entry, snippet trigger,
    /// and transcript title carry `<...>` markup to check escaping.
    fn sample_snapshot() -> SpeakWebViewSnapshot {
        SpeakWebViewSnapshot {
            theme_preset: "nord".to_owned(),
            color_scheme: "dark",
            config: SpeakConfig::default(),
            doctor: DoctorReport {
                healthy: true,
                backends: DoctorBackendStatus {
                    asr: "coreml-parakeet-ane".to_owned(),
                    asr_fallback_reason: None,
                    cleanup: "qwen3-metal".to_owned(),
                    cleanup_fallback_reason: None,
                    lora_adapter: None,
                },
                checks: vec![DoctorCheck {
                    name: "platform_arch".to_owned(),
                    status: "ok".to_owned(),
                    detail: "aarch64-apple-darwin".to_owned(),
                }],
            },
            dictionary: vec![DictionaryEntry {
                canonical: "CoreML".to_owned(),
                phonetic_aliases: vec!["core ml".to_owned()],
                case_sensitive: true,
            }],
            snippet_triggers: vec!["my <secret> trigger".to_owned()],
            feedback_telemetry: FeedbackTelemetry {
                delivery_attempts: 10,
                auto_paste_successes: 9,
                ..FeedbackTelemetry::default()
            },
            feedback_trace_count: 3,
            transcripts: vec![TranscriptSummary {
                id: "meeting-42".to_owned(),
                mode: SessionMode::Meeting,
                created_at_unix_ms: 1_000,
                updated_at_unix_ms: 2_000,
                segment_count: 12,
                title: Some("Q4 <Architecture> Review".to_owned()),
                app_bundle_id: Some("com.apple.Notes".to_owned()),
                app_name: Some("Notes".to_owned()),
                duration_ms: 42_000,
            }],
            transcript_total: 1,
            control_socket_present: false,
            notice: None,
            fn_conflict: FnConflictStatus::None,
        }
    }

    #[test]
    fn fn_conflict_card_renders_only_on_conflict_with_keyboard_settings_link() {
        let clean = render_speak_webview_html(&sample_snapshot());
        assert!(!clean.contains("data-owo-fn-conflict"));

        let mut snapshot = sample_snapshot();
        snapshot.fn_conflict = FnConflictStatus::ShowEmojiAndSymbols;
        let html = render_speak_webview_html(&snapshot);
        assert!(html.contains("data-owo-fn-conflict"));
        assert!(html.contains("Globe/Fn key set to Show Emoji &amp; Symbols"));
        assert_eq!(html.matches("Open Keyboard Settings").count(), 1);
        assert!(html.contains(&format!(
            "href=\"{}\"",
            SystemSettingsPane::Keyboard.url_str()
        )));
    }

    #[test]
    fn notice_renders_only_when_supplied_and_never_emits_private_scheme() {
        let read_only = render_speak_webview_html(&sample_snapshot());
        assert!(!read_only.contains("owo-speak://"));
        assert!(!read_only.contains("data-owo-notice"));

        let mut snapshot = sample_snapshot();
        snapshot.notice = Some("Fn needs <Accessibility>".to_owned());
        let html = render_speak_webview_html(&snapshot);
        assert!(!html.contains("owo-speak://"));
        assert!(html.contains("Fn needs &lt;Accessibility&gt;"));
        assert!(html.contains("data-owo-notice"));
    }

    #[test]
    fn webview_bundle_embeds_ui_kit_all_9_themes_strict_csp_and_escapes_html() {
        let html = render_speak_webview_html(&sample_snapshot());

        assert!(html.contains("Content-Security-Policy"));
        assert!(html.contains("default-src 'self'"));
        assert!(html.contains("object-src 'none'"));
        assert!(html.contains("frame-ancestors 'none'"));
        assert!(!html.contains("unsafe-inline"));
        assert!(!html.contains("unsafe-eval"));

        assert!(!html.contains("href=\"http"));
        assert!(!html.contains("src=\"http"));
        assert!(!html.contains("url(http"));

        assert!(html.contains("data-owo-theme=\"nord\""));
        assert!(html.contains("OwOUI"));
        assert!(html.contains("--owo-bg-window"));
        for preset in SHARED_THEME_PRESETS {
            assert!(
                html.contains(&format!("value=\"{preset}\"")),
                "missing theme option `{preset}`"
            );
        }

        for panel in ["status", "settings", "vocab", "feedback", "transcripts"] {
            assert!(
                html.contains(&format!("data-owo-panel=\"{panel}\"")),
                "missing panel `{panel}`"
            );
        }

        assert!(html.contains("my &lt;secret&gt; trigger"));
        assert!(html.contains("Q4 &lt;Architecture&gt; Review"));
        assert!(!html.contains("<secret>"));
        assert!(!html.contains("<Architecture>"));
    }

    #[test]
    fn webview_renders_canonical_top_right_product_badge_and_owo_speak_svg()
    -> Result<(), Box<dyn std::error::Error>> {
        let html = render_speak_webview_html(&sample_snapshot());

        assert!(
            html.contains("rel=\"icon\" type=\"image/svg+xml\" href=\"data:image/svg+xml;base64,"),
            "offline webview must embed canonical owo-speak.svg favicon"
        );
        assert!(
            !html.contains("owo-control.svg"),
            "offline webview must not reference owo-control.svg"
        );
        assert!(
            html.contains("--owo-accent-text"),
            "offline webview must embed Wave 0 UI-KIT-01 tokens/themes"
        );

        let actions_pos = html
            .find("class=\"owo-topbar-actions\"")
            .ok_or("missing .owo-topbar-actions")?;
        let badge_pos = html
            .find("class=\"owo-product-badge\"")
            .ok_or("missing canonical .owo-product-badge")?;
        let header_end = html.find("</header>").ok_or("missing closing </header>")?;
        assert!(
            actions_pos < badge_pos && badge_pos < header_end,
            ".owo-product-badge must be rendered inside .owo-topbar-actions in the header"
        );
        let badge_slice = &html[badge_pos..header_end];
        assert!(
            badge_slice.contains("class=\"owo-product-badge-icon\""),
            ".owo-product-badge must include .owo-product-badge-icon"
        );
        assert!(
            badge_slice.contains("data:image/svg+xml;base64,"),
            ".owo-product-badge icon must embed owo-speak.svg"
        );
        assert!(
            badge_slice.contains("<span class=\"owo-product-badge-title\">OwO Speak</span>"),
            ".owo-product-badge must display OwO Speak title"
        );

        let tokens_pos = html
            .find("--owo-anodized")
            .ok_or("missing embedded tokens.css")?;
        let themes_pos = html
            .find("[data-owo-theme=")
            .ok_or("missing embedded themes.css")?;
        let uikit_pos = html
            .find(".owo-product-badge")
            .ok_or("missing embedded owo-ui.css")?;
        assert!(
            tokens_pos < themes_pos && themes_pos < uikit_pos,
            "CSS cascade order must be tokens.css -> themes.css -> owo-ui.css"
        );
        Ok(())
    }

    #[test]
    fn bundle_ui_index_and_assets_have_zero_missing_refs_and_match_spec()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()?;
        let bundle_ui = root.join("bundle/ui");
        let spec_dir = root.join(".owo-spec");
        let index_html = std::fs::read_to_string(bundle_ui.join("index.html"))?;

        assert!(
            !index_html.contains("owo-control.svg"),
            "bundle/ui/index.html must not reference owo-control.svg"
        );
        assert!(
            !index_html.contains("OwO Control"),
            "bundle/ui/index.html must identify as OwO Speak, not OwO Control"
        );
        assert!(
            index_html.contains("<title>OwO Speak</title>"),
            "bundle/ui/index.html must set <title>OwO Speak</title>"
        );
        assert!(
            index_html.contains("href=\"./icons/owo-speak.svg\""),
            "bundle/ui/index.html must use relative ./icons/owo-speak.svg favicon"
        );
        assert!(
            index_html.contains("class=\"owo-product-badge\""),
            "bundle/ui/index.html must include canonical .owo-product-badge"
        );

        for forbidden in ["href=\"/", "src=\"/", "content=\"dark\""] {
            assert!(
                !index_html.contains(forbidden),
                "bundle/ui/index.html must not contain `{forbidden}`"
            );
        }

        let mut linked_count = 0usize;
        for attr in ["href=\"./", "src=\"./"] {
            let mut rest = index_html.as_str();
            while let Some(idx) = rest.find(attr) {
                let after = &rest[idx + attr.len()..];
                let end = after
                    .find('"')
                    .ok_or("unterminated relative asset attribute")?;
                let rel_path = &after[..end];
                let full_path = bundle_ui.join(rel_path);
                assert!(
                    full_path.is_file(),
                    "bundle/ui/index.html references missing asset: ./{rel_path}"
                );
                linked_count += 1;
                rest = &after[end + 1..];
            }
        }
        assert!(
            linked_count >= 7,
            "expected at least 7 relative asset links in bundle/ui/index.html, found {linked_count}"
        );

        let parity_pairs = [
            (
                "icons/owo-speak.svg",
                "assets/product-icons/svg/owo-speak.svg",
            ),
            ("tokens/tokens.css", "tokens/tokens.css"),
            ("themes/themes.css", "themes/themes.css"),
            ("ui-kit/owo-ui.css", "ui-kit/owo-ui.css"),
            ("ui-kit/owo-ui.js", "ui-kit/owo-ui.js"),
            (
                "ui-kit/fonts/sub-SpaceGrotesk-700.woff2",
                "ui-kit/fonts/sub-SpaceGrotesk-700.woff2",
            ),
            (
                "ui-kit/fonts/sub-JetBrainsMono-400.woff2",
                "ui-kit/fonts/sub-JetBrainsMono-400.woff2",
            ),
            (
                "ui-kit/fonts/OFL-SpaceGrotesk.txt",
                "ui-kit/fonts/OFL-SpaceGrotesk.txt",
            ),
            (
                "ui-kit/fonts/OFL-JetBrainsMono.txt",
                "ui-kit/fonts/OFL-JetBrainsMono.txt",
            ),
        ];
        for (bundle_rel, spec_rel) in parity_pairs {
            let bundle_bytes = std::fs::read(bundle_ui.join(bundle_rel))?;
            let spec_bytes = std::fs::read(spec_dir.join(spec_rel))?;
            assert_eq!(
                bundle_bytes, spec_bytes,
                "bundle/ui/{bundle_rel} must match .owo-spec/{spec_rel} byte-for-byte"
            );
        }
        Ok(())
    }
}
