//! `owo-speak` CLI entry point (zero-network local dictation, meeting transcription,
//! encrypted transcripts, snippets, safety evals, and doctor diagnostics).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::process::ExitCode;

use owo_app::logging::{init_speak_logging, log_error, log_warn};
use owo_app::{AppEnv, AppError, dispatch_command, eprintln, parse_args, write_stdout};
use owo_core::disable_core_dumps;

/// Parses argv, runs the command and prints its output to stdout.
///
/// Exits `2` on bad arguments and `1` on any other error, which goes to stderr. A failed eval
/// gate under `--json` still prints its report to stdout first. A closed stdout (`EPIPE`) keeps
/// the command's own exit status; any other stdout write error exits `1`.
fn main() -> ExitCode {
    init_speak_logging();

    if let Err(err) = disable_core_dumps() {
        log_warn(
            "speak::cli",
            "startup.core_dumps_disable_failed",
            format!("failed to disable core dumps: {err}"),
        );
    }

    let cmd = match parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(err) => {
            log_warn("speak::cli", "cli.parse_args_failed", format!("{err}"));
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    let mut env = match AppEnv::production() {
        Ok(e) => e,
        Err(err) => {
            log_error("speak::cli", "cli.env_init_failed", format!("{err}"));
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    match dispatch_command(cmd, &mut env) {
        Ok(output) => write_stdout(&output, ExitCode::SUCCESS),
        Err(err) => {
            log_error("speak::cli", "cli.command_failed", format!("{err}"));
            let status = if let AppError::EvalGateFailed {
                report_json: Some(json),
                ..
            } = &err
            {
                write_stdout(json, ExitCode::FAILURE)
            } else {
                ExitCode::FAILURE
            };
            eprintln!("error: {err}");
            status
        }
    }
}
