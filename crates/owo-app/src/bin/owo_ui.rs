//! `OwO Speak.app/Contents/MacOS/owo-ui` entry point (thin non-sandboxed, zero-network host).
//!
//! Disables core dumps immediately at startup (`setrlimit(RLIMIT_CORE, 0)`), initializes the
//! Menu Bar, OwO Pill HUD, Hotkey state machine, and 256 KiB `mmap` `xpc_shmem` PCM ring,
//! and communicates exclusively with `dev.constdecimalserrno.owo-speak.core.xpc` over `libxpc`.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::process::ExitCode;

use owo_app::ui_host::{UiHostConfig, UiHostController};
use owo_core::disable_core_dumps;

fn main() -> ExitCode {
    let _ = disable_core_dumps();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let controller = match UiHostController::initialize(UiHostConfig::default()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("owo-ui initialization failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    if args.iter().any(|arg| arg == "--smoke-check") {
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

    // Attempt XPC handshake when launched inside `OwO Speak.app`; exit cleanly if headless.
    if let Err(err) = controller.connect_and_ping_xpc() {
        eprintln!("owo-ui: XPC core service handshake note: {err}");
    }
    controller.stop_audio_session();
    ExitCode::SUCCESS
}
