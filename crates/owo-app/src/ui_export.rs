//! Packages the canonical `bundle/ui/` static assets with a redacted JSON state snapshot for
//! `owo-speak ui-export`.

use owo_core::{KeyProvider, SnippetEntry};
use owo_macos::{ThemePaths, UnifiedTheme, load_unified_theme};
use owo_store::{
    FeedbackStore, FeedbackTelemetry, TranscriptStore, load_dictionary, load_snippets,
};
use sha2::{Digest, Sha256};

use crate::commands::{AppEnv, ClipboardCopier, build_doctor_report, load_speak_config};
use crate::error::AppResult;

const BUNDLE_INDEX_HTML: &str = include_str!("../../../bundle/ui/index.html");
const BUNDLE_APP_CSS: &str = include_str!("../../../bundle/ui/app.css");
const BUNDLE_APP_JS: &str = include_str!("../../../bundle/ui/app.js");
const TOKENS_CSS: &str = include_str!("../../../.owo-spec/tokens/tokens.css");
const THEMES_CSS: &str = include_str!("../../../.owo-spec/themes/themes.css");
const OWO_UI_CSS: &str = include_str!("../../../.owo-spec/ui-kit/owo-ui.css");
const OWO_UI_JS: &str = include_str!("../../../.owo-spec/ui-kit/owo-ui.js");

/// Renders a zero-network, strict-CSP HTML export backed by `bundle/ui/` static assets and a
/// redacted JSON state snapshot (snippet payloads and decrypted transcript bodies are omitted).
pub fn render_ui_export_html<K, C>(
    env: &AppEnv<K, C>,
    theme_override: Option<&str>,
) -> AppResult<String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let config = load_speak_config(&env.paths.config_path)?;
    let doctor = build_doctor_report(env, None, None)?;
    let dictionary = load_dictionary(&env.paths.vocab_dir, &env.key_provider)?;
    let snippets: Vec<SnippetEntry> = load_snippets(&env.paths.vocab_dir, &env.key_provider)?;
    let snippet_triggers: Vec<String> = snippets.iter().map(|s| s.trigger.clone()).collect();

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
        Some(req) => UnifiedTheme::builtin_preset(req).unwrap_or_else(UnifiedTheme::owo_brass),
        None => ThemePaths::default_paths()
            .map(|p| load_unified_theme(&p))
            .unwrap_or_default(),
    };
    let theme_preset = canonical_preset(&resolved_theme.preset_id);

    let snapshot_json = serde_json::json!({
        "theme_preset": theme_preset,
        "config": config,
        "doctor": doctor,
        "dictionary": dictionary,
        "snippet_triggers": snippet_triggers,
        "feedback_trace_count": feedback_trace_count,
        "feedback_telemetry": feedback_telemetry,
        "transcript_total": transcript_total,
        "transcripts": transcripts,
        "control_socket_present": env.paths.control_socket_path.exists(),
    });
    let safe_json = snapshot_json.to_string().replace("</", "<\\/");

    let combined_css = format!("{TOKENS_CSS}\n{THEMES_CSS}\n{OWO_UI_CSS}\n{BUNDLE_APP_CSS}");
    let combined_js = format!("{OWO_UI_JS}\n{BUNDLE_APP_JS}");
    let css_hash = sha256_b64(&combined_css);
    let js_hash = sha256_b64(&combined_js);
    let csp = format!(
        "default-src 'none'; img-src data:; style-src 'sha256-{css_hash}'; script-src 'sha256-{js_hash}'"
    );

    let head_injection = format!(
        "<meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\">\n  \
         <style>{combined_css}</style>\n  \
         <script id=\"owo-speak-state\" type=\"application/json\">{safe_json}</script>\n  \
         <script>{combined_js}</script>"
    );

    let mut html = BUNDLE_INDEX_HTML
        .replace(
            "data-owo-theme=\"owo_brass\"",
            &format!("data-owo-theme=\"{theme_preset}\""),
        )
        .replace(
            "  <link rel=\"stylesheet\" href=\"./tokens/tokens.css\">\n  \
             <link rel=\"stylesheet\" href=\"./themes/themes.css\">\n  \
             <link rel=\"stylesheet\" href=\"./ui-kit/owo-ui.css\">\n  \
             <link rel=\"stylesheet\" href=\"./app.css\">\n  \
             <script src=\"./ui-kit/owo-ui.js\" defer></script>\n  \
             <script src=\"./app.js\" defer></script>",
            &head_injection,
        );
    if !html.contains("Content-Security-Policy") {
        html = html.replace("</head>", &format!("  {head_injection}\n</head>"));
    }
    Ok(html)
}

fn canonical_preset(preset: &str) -> &'static str {
    match preset.trim().to_ascii_lowercase().as_str() {
        "midnight" => "midnight",
        "nord" => "nord",
        "gruvbox" => "gruvbox",
        "catppuccin" => "catppuccin",
        "tokyo_night" => "tokyo_night",
        "monochrome_dark" => "monochrome_dark",
        "slate_light" => "slate_light",
        "monochrome_light" => "monochrome_light",
        _ => "owo_brass",
    }
}

fn sha256_b64(content: &str) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let digest = Sha256::digest(content.as_bytes());
    let mut out = String::with_capacity(44);
    for chunk in digest.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}
