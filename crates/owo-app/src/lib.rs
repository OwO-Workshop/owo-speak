//! OwO Speak application layer (`owo-speak` CLI + `owo-ui` thin zero-network macOS host).

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Zero-dependency strict CLI argument parser.
pub mod cli;
/// End-to-end CLI command orchestrators with injectable test seams.
pub mod commands;
/// Typed errors for `owo-app`.
pub mod error;
/// Thin non-sandboxed, zero-network macOS GUI host (`owo-ui`).
pub mod ui_host;
/// Bounded RIFF/WAVE reader & writer for headless audio dictation and meeting fixtures.
pub mod wav;

pub use cli::{CLI_HELP, CliCommand, EvalSuiteFilter, ExportFormat, parse_args};
pub use commands::{
    AppEnv, AppPaths, ClipboardCopier, DoctorCheck, DoctorReport, MacOsClipboardCopier,
    build_doctor_report, dispatch_command, execute_live_eval, load_speak_config, run_eval,
    start_opt_in_control_socket,
};
pub use error::{AppError, AppResult};
pub use ui_host::{UiHostConfig, UiHostController, UiSmokeReport};
pub use wav::{DecodedWav, MAX_WAV_BYTES, decode_wav_bytes, encode_wav_pcm16, read_wav_mono_f32};
