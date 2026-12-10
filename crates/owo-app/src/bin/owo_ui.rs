//! `OwO Speak.app/Contents/MacOS/owo-ui` entry point (thin non-sandboxed, zero-network headless host).
//!
//! Disables core dumps immediately at startup (`setrlimit(RLIMIT_CORE, 0)`), initializes the
//! OwO Pill HUD, Hotkey state machine, and 256 KiB `mmap` `xpc_shmem` PCM ring, and communicates
//! exclusively with `dev.constdecimalserrno.owo-speak.core.xpc` over `libxpc`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::process::ExitCode;

use owo_app::commands::AppPaths;
use owo_app::live_app::{bench_dictation_wav, load_speak_config_or_default, run_live_desktop_app};
use owo_app::logging::{init_speak_logging, log_error, log_warn};
use owo_app::ui_host::{UiHostConfig, UiHostController};
use owo_app::{eprintln, write_stdout};
use owo_core::{SpeakConfig, disable_core_dumps};

/// Builds the host config from `speak.toml`, using defaults (logged) when the paths or file
/// cannot be read.
fn load_host_config() -> UiHostConfig {
    let speak_cfg = match AppPaths::from_default_env() {
        Ok(paths) => load_speak_config_or_default(&paths.config_path),
        Err(err) => {
            log_warn(
                "speak::ui",
                "config.paths_unavailable",
                format!("config paths unavailable, using defaults: {err}"),
            );
            SpeakConfig::default()
        }
    };
    UiHostConfig::from_speak_config(&speak_cfg)
}

/// Disables core dumps (a failure is logged, not fatal), loads the host config, then runs one
/// mode: `--smoke-check` prints a one-line JSON init report; `--bench-dictation <wav> [runs]`
/// (runs default 10, clamped to `1..=100`) prints a latency report; otherwise the live desktop
/// app runs until it exits. Exits `1` on any failure, after logging it.
fn main() -> ExitCode {
    init_speak_logging();

    if let Err(err) = disable_core_dumps() {
        log_warn(
            "speak::ui",
            "startup.core_dumps_disable_failed",
            format!("disabling core dumps failed: {err}"),
        );
    }

    let host_config = load_host_config();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--smoke-check") {
        let controller = match UiHostController::initialize(host_config) {
            Ok(c) => c,
            Err(err) => {
                log_error(
                    "speak::ui",
                    "ui.smoke_init_failed",
                    format!("owo-ui initialization failed: {err}"),
                );
                eprintln!("owo-ui initialization failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let report = controller.smoke_report();
        let line = format!(
            "{{\"binary\":\"owo-ui\",\"core_dumps_disabled\":{},\"shmem_ring_bytes\":{},\"hud_state\":\"{}\"}}\n",
            report.core_dumps_disabled, report.shmem_ring_bytes, report.hud_initial_state
        );
        controller.stop_audio_session();
        return write_stdout(&line, ExitCode::SUCCESS);
    }

    if let Some(idx) = args.iter().position(|arg| arg == "--bench-dictation") {
        let Some(wav) = args.get(idx + 1) else {
            eprintln!("usage: owo-ui --bench-dictation <16k-mono.wav> [runs]");
            return ExitCode::FAILURE;
        };
        let runs = match args.get(idx + 2).map(|r| r.parse::<usize>()) {
            None => 10,
            Some(Ok(runs)) => runs.clamp(1, 100),
            Some(Err(err)) => {
                log_warn(
                    "speak::ui",
                    "bench.invalid_runs",
                    format!("invalid runs value: {err}"),
                );
                eprintln!("owo-ui --bench-dictation: invalid runs value: {err}");
                return ExitCode::FAILURE;
            }
        };
        return match bench_dictation_wav(std::path::Path::new(wav), runs) {
            Ok(report) => write_stdout(&format!("{report}\n"), ExitCode::SUCCESS),
            Err(err) => {
                log_error(
                    "speak::ui",
                    "bench.dictation_failed",
                    format!("bench-dictation failed: {err}"),
                );
                eprintln!("owo-ui --bench-dictation failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if let Err(err) = run_live_desktop_app(host_config) {
        log_error(
            "speak::ui",
            "ui.runloop_failed",
            format!("live runloop exited with error: {err}"),
        );
        eprintln!("owo-ui live runloop exited with error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
