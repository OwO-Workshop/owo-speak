//! `OwO Speak.app/Contents/MacOS/owo-ui` entry point (thin non-sandboxed, zero-network host).
//!
//! Disables core dumps immediately at startup (`setrlimit(RLIMIT_CORE, 0)`), initializes the
//! Menu Bar, OwO Pill HUD, Hotkey state machine, and 256 KiB `mmap` `xpc_shmem` PCM ring,
//! and communicates exclusively with `dev.constdecimalserrno.owo-speak.core.xpc` over `libxpc`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::process::ExitCode;

use owo_app::commands::{AppPaths, load_speak_config};
use owo_app::live_app::{bench_dictation_wav, run_live_desktop_app};
use owo_app::ui_host::{UiHostConfig, UiHostController};
use owo_core::disable_core_dumps;

/// Builds the host config from `speak.toml`, using defaults when the paths or file cannot be read.
fn load_host_config() -> UiHostConfig {
    let speak_cfg = AppPaths::from_default_env()
        .ok()
        .and_then(|paths| {
            load_speak_config(&paths.config_path)
                .inspect_err(|err| {
                    eprintln!("owo-ui: speak.toml unreadable, using defaults: {err}")
                })
                .ok()
        })
        .unwrap_or_default();
    UiHostConfig::from_speak_config(&speak_cfg)
}

fn main() -> ExitCode {
    if let Err(err) = disable_core_dumps() {
        eprintln!("owo-ui: disabling core dumps failed: {err}");
    }

    let host_config = load_host_config();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--smoke-check") {
        let controller = match UiHostController::initialize(host_config) {
            Ok(c) => c,
            Err(err) => {
                eprintln!("owo-ui initialization failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let report = controller.smoke_report();
        println!(
            "{{\"binary\":\"owo-ui\",\"core_dumps_disabled\":{},\"shmem_ring_bytes\":{},\"status_title\":\"{}\",\"menu_items\":{},\"hud_state\":\"{}\"}}",
            report.core_dumps_disabled,
            report.shmem_ring_bytes,
            report.status_title,
            report.menu_item_count,
            report.hud_initial_state
        );
        controller.stop_audio_session();
        return ExitCode::SUCCESS;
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
                eprintln!("owo-ui --bench-dictation: invalid runs value: {err}");
                return ExitCode::FAILURE;
            }
        };
        return match bench_dictation_wav(std::path::Path::new(wav), runs) {
            Ok(report) => {
                println!("{report}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("owo-ui --bench-dictation failed: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if let Err(err) = run_live_desktop_app(host_config) {
        eprintln!("owo-ui live runloop exited with error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
