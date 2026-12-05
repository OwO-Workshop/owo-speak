//! Binary entry point for `owo-fetch`, the isolated, ephemeral, zero-TCC model fetcher.

use std::io::{self, Write};
use std::process::ExitCode;

use owo_fetch::cli::{execute_command, parse_args};
use owo_fetch::error::FetchResult;
use owo_fetch::manifest::ModelManifest;
use owo_fetch::paths::PathEnv;
use owo_fetch::transport::RustlsTls13Transport;

/// Parses argv, runs the command with the embedded manifest and a TLS 1.3 transport, prints
/// warnings to stderr and the result to stdout.
///
/// Disables core dumps first. Fails on a bad argument, manifest, transport, command, or stdout
/// write.
fn run() -> FetchResult<()> {
    owo_core::disable_core_dumps()?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = parse_args(&args)?;
    let manifest = ModelManifest::embedded()?;
    let env = PathEnv::from_process();
    let transport = RustlsTls13Transport::new()?;

    let output = execute_command(command, &manifest, &env, &transport)?;
    for warning in &output.warnings {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the install already succeeded; a lost warning must not turn it into a failure"
        )]
        let _ = writeln!(io::stderr(), "{warning}");
    }
    io::stdout()
        .write_all(output.stdout.as_bytes())
        .map_err(|source| owo_fetch::FetchError::Io {
            context: "write CLI output to stdout",
            source,
        })?;
    Ok(())
}

/// Exits `0` on success; otherwise prints `error: <err>` to stderr and exits `1`.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "stderr is the last channel left; the exit code still reports failure"
            )]
            let _ = writeln!(io::stderr(), "error: {err}");
            ExitCode::FAILURE
        }
    }
}
