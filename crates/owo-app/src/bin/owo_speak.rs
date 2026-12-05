//! `owo-speak` CLI entry point (zero-network local dictation, meeting transcription,
//! encrypted transcripts, snippets, safety evals, and doctor diagnostics).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::io::{ErrorKind, Write};
use std::process::ExitCode;

use owo_app::{AppEnv, AppError, dispatch_command, parse_args};
use owo_core::disable_core_dumps;

/// Parses argv, runs the command and prints its output to stdout.
///
/// Exits `2` on bad arguments and `1` on any other error, which goes to stderr. A failed eval
/// gate under `--json` still prints its report to stdout first. A closed stdout (`EPIPE`) keeps
/// the command's own exit status; any other stdout write error exits `1`.
fn main() -> ExitCode {
    if let Err(err) = disable_core_dumps() {
        eprintln!("warning: failed to disable core dumps: {err}");
    }

    let cmd = match parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    let mut env = match AppEnv::production() {
        Ok(e) => e,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    match dispatch_command(cmd, &mut env) {
        Ok(output) => write_stdout(&output, ExitCode::SUCCESS),
        Err(err) => {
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

/// Writes and flushes `text` to stdout, then returns `status`.
///
/// A closed reader (`EPIPE`, e.g. `| head`) also returns `status`, silently, where `print!` would
/// panic. Any other write error goes to stderr and returns `ExitCode::FAILURE`.
fn write_stdout(text: &str, status: ExitCode) -> ExitCode {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => status,
        Err(err) if err.kind() == ErrorKind::BrokenPipe => status,
        Err(err) => {
            eprintln!("error: writing stdout failed: {err}");
            ExitCode::FAILURE
        }
    }
}
