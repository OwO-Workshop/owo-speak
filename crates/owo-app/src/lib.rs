//! OwO Speak application layer (`owo-speak` CLI + `owo-ui` thin zero-network macOS host).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Shadows std `eprintln!` for this crate and, via `use owo_app::eprintln;`, both binaries:
/// std's panics when stderr is a pipe with no reader (RULE-025); this one drops the line.
#[macro_export]
macro_rules! eprintln {
    ($($arg:tt)*) => {
        $crate::write_stderr(::std::format_args!($($arg)*))
    };
}

/// Single source of truth for Speak's `AbilityManifest`, Draft 2020-12 schemas, Pillar 5
/// approval verification, and unified `command.invoke` / MCP dispatch.
pub mod abilities;
/// Zero-dependency strict CLI argument parser.
pub mod cli;
/// End-to-end CLI command orchestrators with injectable test seams.
pub mod commands;
/// Typed errors for `owo-app`.
pub mod error;
/// `owo-speak feedback` CLI, ADR-0002 privacy scanner/redactor, and gold dogfood evals.
pub mod feedback_cli;
/// Live persistent AppKit `NSApplication` desktop runloop and coordinator for `OwO Speak.app`.
pub mod live_app;
/// Zero-network local MCP server (`owo-speak mcp`, JSON-RPC 2.0 over stdio).
pub mod mcp;
/// Outbound `owo-ctl/v1` client connecting the isolated `owo-speak` helper to `owod.sock`.
pub mod owod_client;
/// Headless settings launcher (`owo ui speak --detach` + missing-`owo` notification).
pub mod settings_launcher;
/// Pure live transcript feed state (copy-last, delivery and status lines) for `OwO Speak.app`.
pub mod transcript_feed;
/// Thin non-sandboxed, zero-network macOS GUI host (`owo-ui`).
pub mod ui_host;
/// Zero-network offline single-file HTML WebView exporter (`owo-speak ui-export`).
pub mod ui_webview;
/// Bounded RIFF/WAVE reader & writer for headless audio dictation and meeting fixtures.
pub mod wav;

pub use abilities::{
    DiskApprovalToken, DispatchContext, SPEAK_COMMAND_NAMES, SPEAK_MCP_PREFIX, SPEAK_SERVICE_ID,
    build_speak_ability_manifest, canonical_arguments_sha256_hex, canonical_command_name,
    default_approvals_dir, dispatch_live_only_command, dispatch_speak_command, find_command_spec,
    map_has_secret, mcp_wire_name, value_has_secret, verify_and_consume_disk_approval,
    write_disk_approval_token,
};
pub use cli::{
    CLI_HELP, CliCommand, DictSuggestionsCommand, EvalBackendChoice, EvalSuiteFilter, ExportFormat,
    FeedbackCommand, FeedbackExportFormat, parse_args,
};
pub use commands::{
    AppEnv, AppPaths, ClipboardCopier, DoctorBackendStatus, DoctorCheck, DoctorReport,
    LiveEvalOutcome, MacOsClipboardCopier, add_dictionary_entry, build_doctor_report,
    dispatch_command, execute_live_eval, execute_live_eval_detailed,
    execute_live_eval_with_options, load_speak_config, remove_dictionary_entry, run_eval,
    save_speak_config, start_opt_in_control_socket, start_opt_in_control_socket_with_feedback,
};
pub use error::{AppError, AppResult};
pub use feedback_cli::{
    LeakKind, dispatch_feedback_command, parse_since_window_ms, redact_pii_and_adr0002,
    run_eval_in_env, scan_adr0002_leaks,
};
pub use live_app::{
    DesktopCommand, FocusMismatchRecovery, LastInjection, LiveAsrFlavor, LiveAsrProbe,
    LiveDesktopCoordinator, POST_RELEASE_SILENCE_STOP_MS, POST_RELEASE_TAIL_GRACE_MS,
    RuntimeBackendStatus, SharedAsrBackend, VocabMtimeStamp, WHOLE_UTTERANCE_WORD_LIMIT,
    WorkerEvent, approved_model_root_for, build_hotword_hints, build_hotword_hints_with_repo,
    build_progressive_config, capture_post_release_tail, clamp_preroll_ms, classify_focus_mismatch,
    discover_coreml_parakeet_config, discover_models_dir, drain_dsp_frames_into_asr,
    inject_preroll_snapshot_into_asr, open_live_asr_backend_for_model, probe_live_asr_backend,
    resolve_no_selection_command_target, run_live_desktop_app, should_register_flag_hotkey,
    should_use_progressive_tail_finalize,
};
pub use mcp::{
    MAX_LEASE_TTL_SECS, MAX_MCP_FRAME_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES, MCP_PROTOCOL_VERSION,
    MCP_TOOL_NAMES, MIN_APPROVAL_TOKEN_BYTES, MIN_LEASE_TTL_SECS, MIN_TRANSCRIPT_WINDOW_BYTES,
    McpServer, McpServerConfig, PolicyTier, SpeakMcpPolicy, load_speak_mcp_policy,
    mcp_tool_catalog,
};
pub use transcript_feed::{
    MAX_FEED_ENTRIES, TranscriptEntry, TranscriptFeedModel, ready_delivery_line,
    trigger_display_label,
};
pub use ui_host::{
    UiHostConfig, UiHostController, UiSmokeReport, parse_trigger_key, resolve_trigger_from_env,
    resolve_trigger_with_override,
};
pub use ui_webview::{
    EMBEDDED_OWO_UI_CSS, EMBEDDED_OWO_UI_JS, EMBEDDED_THEMES_CSS, EMBEDDED_TOKENS_CSS,
    SpeakWebViewSnapshot, render_speak_webview_html,
};
pub use wav::{DecodedWav, MAX_WAV_BYTES, decode_wav_bytes, encode_wav_pcm16, read_wav_mono_f32};

/// Writes `line` plus a newline to stderr. A failed write is dropped, since stderr is where it
/// would be reported. Public only for [`eprintln!`]; it bypasses libtest's output capture.
#[doc(hidden)]
pub fn write_stderr(line: std::fmt::Arguments<'_>) {
    use std::io::Write;
    std::io::stderr().write_fmt(format_args!("{line}\n")).ok();
}

/// Writes and flushes `text` to stdout, then returns `status`.
///
/// A closed reader (`EPIPE`, e.g. `| head`) also returns `status`, silently, where `print!` would
/// panic. Any other write error goes to stderr and returns `ExitCode::FAILURE`.
pub fn write_stdout(text: &str, status: std::process::ExitCode) -> std::process::ExitCode {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => status,
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => status,
        Err(err) => {
            eprintln!("error: writing stdout failed: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}
