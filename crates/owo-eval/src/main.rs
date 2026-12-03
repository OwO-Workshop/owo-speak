//! CLI binary for `owo-eval` offline dataset validation and quality/safety gating.

use std::process::ExitCode;

use owo_eval::cli::{execute_command, parse_args};

/// Exit code returned when any zero-tolerance safety gate or metric threshold fails.
const EXIT_GATE_FAILURE: u8 = 1;
/// Exit code returned on CLI usage, validation, or I/O error.
const EXIT_RUNTIME_ERROR: u8 = 2;

fn main() -> ExitCode {
    match parse_args(std::env::args()).and_then(execute_command) {
        Ok((output, true)) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Ok((output, false)) => {
            println!("{output}");
            ExitCode::from(EXIT_GATE_FAILURE)
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(EXIT_RUNTIME_ERROR)
        }
    }
}
