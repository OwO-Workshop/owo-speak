//! `owo-speak` CLI entry point (zero-network local dictation, meeting transcription,
//! encrypted transcripts, snippets, safety evals, and doctor diagnostics).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

use std::process::ExitCode;

use owo_app::{AppEnv, AppError, dispatch_command, parse_args};
use owo_core::disable_core_dumps;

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
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            if let AppError::EvalGateFailed {
                report_json: Some(json),
                ..
            } = &err
            {
                print!("{json}");
            }
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
