//! Ephemeral zero-TCC CLI parser and command runner for `owo-fetch`.

use std::path::PathBuf;

use serde::Serialize;

use crate::error::{FetchError, FetchResult};
use crate::fs_ops::{self, InstallReport, VerifyReport};
use crate::manifest::{ModelEntry, ModelManifest};
use crate::paths::{self, PathEnv};
use crate::transport::ByteStreamSource;

/// Package version printed by `--version`.
pub const CLI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Usage text printed by `--help`.
pub const USAGE_TEXT: &str = "\
owo-fetch — Isolated, ephemeral, zero-TCC model fetcher & SHA-256 verifier for OwO Speak

USAGE:
    owo-fetch --list [--json]
    owo-fetch --verify <dir> [--json]
    owo-fetch --import <local-path> --id <model-id> [--dest <dir>] [--allow-unpinned] [--json]
    owo-fetch --download <id> [--dest <dir>] [--json]
    owo-fetch --help | --version

OPTIONS:
    --list                      List all pinned manifest models with SPDX license and attribution
    --verify <dir>              Verify installed models, permissions (0700/0600), and SHA-256 digests
    --import <local-path>       Air-gapped offline import from a local file or .mlmodelc bundle
    --id <model-id>             Manifest model id for --import
    --download <id>             Download a pinned model over TLS 1.3-only HTTPS (rustls)
    --dest <dir>                Target models directory (overrides OWO_SPEAK_MODELS_DIR / App Group / XPC default)
    --allow-unpinned            Allow unpinned custom weights during --import (pickle ban still enforced)
    --json                      Emit machine-readable JSON on stdout
    -h, --help                  Print this help text and exit
    -V, --version               Print version and exit
";

/// Parsed CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Print all pinned models in `models.toml`.
    List {
        /// Emit JSON instead of plain text.
        json: bool,
    },
    /// Verify all installed models in `dir`.
    Verify {
        /// Target models directory to scan.
        dir: PathBuf,
        /// Emit JSON instead of plain text.
        json: bool,
    },
    /// Air-gapped offline import from a local file or `.mlmodelc` directory/archive.
    Import {
        /// Local source file or `.mlmodelc` directory path.
        source_path: PathBuf,
        /// Target manifest model identifier.
        model_id: String,
        /// Optional explicit destination directory override.
        dest: Option<PathBuf>,
        /// Allow unpinned custom weights (prints trust warning; pickle ban remains enforced).
        allow_unpinned: bool,
        /// Emit JSON instead of plain text.
        json: bool,
    },
    /// Download and verify a pinned model over TLS 1.3-only HTTPS.
    Download {
        /// Target manifest model identifier.
        model_id: String,
        /// Optional explicit destination directory override.
        dest: Option<PathBuf>,
        /// Emit JSON instead of plain text.
        json: bool,
    },
    /// Print help text.
    Help,
    /// Print version string.
    Version,
}

/// Structured output returned by [`execute_command`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOutput {
    /// Primary output printed to stdout.
    pub stdout: String,
    /// Non-fatal warnings (e.g. ANE sandbox warning, `--allow-unpinned` trust warning) printed to stderr.
    pub warnings: Vec<String>,
}

/// JSON payload for `--list --json`.
#[derive(Debug, Serialize)]
struct ListJsonPayload<'a> {
    schema_version: u32,
    models: &'a [ModelEntry],
}

/// JSON payload for `--download --json` and `--import --json`.
#[derive(Debug, Serialize)]
struct InstallJsonPayload<'a> {
    #[serde(flatten)]
    report: &'a InstallReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    ane_sandbox_warning: Option<&'a str>,
}

/// Parses CLI arguments (excluding `argv[0]`) into a validated [`Command`].
pub fn parse_args<I, S>(args: I) -> FetchResult<Command>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let tokens: Vec<String> = args.into_iter().map(|s| s.as_ref().to_owned()).collect();
    if tokens.is_empty() {
        return Err(FetchError::CliUsage {
            message: "missing command flag (expected --list, --verify, --import, or --download; use --help)"
                .to_owned(),
        });
    }

    let mut list = false;
    let mut verify_dir: Option<PathBuf> = None;
    let mut import_path: Option<PathBuf> = None;
    let mut import_id: Option<String> = None;
    let mut download_id: Option<String> = None;
    let mut dest: Option<PathBuf> = None;
    let mut allow_unpinned = false;
    let mut json = false;
    let mut help = false;
    let mut version = false;

    let mut idx = 0_usize;
    while idx < tokens.len() {
        let arg = tokens[idx].as_str();
        match arg {
            "-h" | "--help" => {
                help = true;
                idx += 1;
            }
            "-V" | "--version" => {
                version = true;
                idx += 1;
            }
            "--list" => {
                list = true;
                idx += 1;
            }
            "--json" => {
                json = true;
                idx += 1;
            }
            "--allow-unpinned" => {
                allow_unpinned = true;
                idx += 1;
            }
            "--verify" => {
                let val = take_flag_value(&tokens, idx, "--verify")?;
                verify_dir = Some(PathBuf::from(val));
                idx += 2;
            }
            "--import" => {
                let val = take_flag_value(&tokens, idx, "--import")?;
                import_path = Some(PathBuf::from(val));
                idx += 2;
            }
            "--id" => {
                let val = take_flag_value(&tokens, idx, "--id")?;
                import_id = Some(val.to_owned());
                idx += 2;
            }
            "--download" => {
                let val = take_flag_value(&tokens, idx, "--download")?;
                download_id = Some(val.to_owned());
                idx += 2;
            }
            "--dest" => {
                let val = take_flag_value(&tokens, idx, "--dest")?;
                dest = Some(PathBuf::from(val));
                idx += 2;
            }
            other => {
                return Err(FetchError::CliUsage {
                    message: format!("unrecognized argument `{other}`"),
                });
            }
        }
    }

    if help {
        return Ok(Command::Help);
    }
    if version {
        return Ok(Command::Version);
    }

    let mode_count = usize::from(list)
        + usize::from(verify_dir.is_some())
        + usize::from(import_path.is_some())
        + usize::from(download_id.is_some());

    if mode_count == 0 {
        return Err(FetchError::CliUsage {
            message: "expected one of --list, --verify <dir>, --import <path>, or --download <id>"
                .to_owned(),
        });
    }
    if mode_count > 1 {
        return Err(FetchError::CliUsage {
            message: "only one primary action (--list, --verify, --import, or --download) may be specified"
                .to_owned(),
        });
    }

    if list {
        if dest.is_some() || import_id.is_some() || allow_unpinned {
            return Err(FetchError::CliUsage {
                message: "--list does not accept --dest, --id, or --allow-unpinned".to_owned(),
            });
        }
        return Ok(Command::List { json });
    }

    if let Some(dir) = verify_dir {
        if dest.is_some() || import_id.is_some() || allow_unpinned {
            return Err(FetchError::CliUsage {
                message: "--verify does not accept --dest, --id, or --allow-unpinned".to_owned(),
            });
        }
        return Ok(Command::Verify { dir, json });
    }

    if let Some(source_path) = import_path {
        let Some(model_id) = import_id else {
            return Err(FetchError::CliUsage {
                message: "--import requires --id <model-id>".to_owned(),
            });
        };
        return Ok(Command::Import {
            source_path,
            model_id,
            dest,
            allow_unpinned,
            json,
        });
    }

    if let Some(model_id) = download_id {
        if import_id.is_some() || allow_unpinned {
            return Err(FetchError::CliUsage {
                message: "--download does not accept --id or --allow-unpinned (downloads are always pinned)"
                    .to_owned(),
            });
        }
        return Ok(Command::Download {
            model_id,
            dest,
            json,
        });
    }

    Err(FetchError::CliUsage {
        message: "invalid command combination".to_owned(),
    })
}

/// Executes a parsed [`Command`] against `manifest`, `env`, and `transport`.
pub fn execute_command(
    command: Command,
    manifest: &ModelManifest,
    env: &PathEnv,
    transport: &dyn ByteStreamSource,
) -> FetchResult<CliOutput> {
    match command {
        Command::Help => Ok(CliOutput {
            stdout: USAGE_TEXT.to_owned(),
            warnings: Vec::new(),
        }),
        Command::Version => Ok(CliOutput {
            stdout: format!("owo-fetch {CLI_VERSION}\n"),
            warnings: Vec::new(),
        }),
        Command::List { json } => {
            let stdout = format_list(manifest, json)?;
            Ok(CliOutput {
                stdout,
                warnings: Vec::new(),
            })
        }
        Command::Verify { dir, json } => {
            let mut warnings = Vec::new();
            if let Some(warn) =
                paths::check_ane_sandbox_compatibility(&dir, env.home_dir.as_deref())
            {
                warnings.push(warn);
            }
            let report = fs_ops::verify_models_dir(manifest, &dir)?;
            let stdout = format_verify(&report, json)?;
            Ok(CliOutput { stdout, warnings })
        }
        Command::Import {
            source_path,
            model_id,
            dest,
            allow_unpinned,
            json,
        } => {
            let resolved = paths::resolve_destination(dest.as_deref(), env)?;
            let report = fs_ops::import_local_model(
                manifest,
                &model_id,
                &source_path,
                &resolved.path,
                allow_unpinned,
            )?;
            let mut warnings = Vec::new();
            if let Some(warn) = resolved.ane_sandbox_warning.as_ref() {
                warnings.push(warn.clone());
            }
            if let Some(trust) = report.trust_warning.as_ref() {
                warnings.push(trust.clone());
            }
            let stdout = format_install(&report, resolved.ane_sandbox_warning.as_deref(), json)?;
            Ok(CliOutput { stdout, warnings })
        }
        Command::Download {
            model_id,
            dest,
            json,
        } => {
            let resolved = paths::resolve_destination(dest.as_deref(), env)?;
            let report = fs_ops::download_model(manifest, &model_id, &resolved.path, transport)?;
            let mut warnings = Vec::new();
            if let Some(warn) = resolved.ane_sandbox_warning.as_ref() {
                warnings.push(warn.clone());
            }
            let stdout = format_install(&report, resolved.ane_sandbox_warning.as_deref(), json)?;
            Ok(CliOutput { stdout, warnings })
        }
    }
}

fn take_flag_value<'a>(tokens: &'a [String], idx: usize, flag: &str) -> FetchResult<&'a str> {
    let Some(val) = tokens.get(idx + 1) else {
        return Err(FetchError::CliUsage {
            message: format!("{flag} requires a value"),
        });
    };
    if val.is_empty() || val.starts_with("--") {
        return Err(FetchError::CliUsage {
            message: format!("{flag} requires a non-flag value, got `{val}`"),
        });
    }
    Ok(val.as_str())
}

fn format_list(manifest: &ModelManifest, json: bool) -> FetchResult<String> {
    if json {
        let payload = ListJsonPayload {
            schema_version: manifest.schema_version,
            models: &manifest.models,
        };
        let rendered =
            serde_json::to_string_pretty(&payload).map_err(|err| FetchError::CliUsage {
                message: format!("failed to serialize list JSON: {err}"),
            })?;
        return Ok(format!("{rendered}\n"));
    }

    let mut out = String::new();
    for entry in &manifest.models {
        let required_label = if entry.optional {
            "optional"
        } else {
            "required"
        };
        out.push_str(&format!(
            "{id} | {name}\n  role: {role} | format: {format} | bytes: {bytes} | {req} | license: {spdx} ({lic_url})\n  attribution: {attr}\n",
            id = entry.id,
            name = entry.display_name,
            role = entry.role,
            format = entry.format,
            bytes = entry.byte_size,
            req = required_label,
            spdx = entry.license_spdx,
            lic_url = entry.license_url,
            attr = entry.attribution,
        ));
    }
    Ok(out)
}

fn format_verify(report: &VerifyReport, json: bool) -> FetchResult<String> {
    if json {
        let rendered =
            serde_json::to_string_pretty(report).map_err(|err| FetchError::CliUsage {
                message: format!("failed to serialize verify JSON: {err}"),
            })?;
        return Ok(format!("{rendered}\n"));
    }

    let mut out = format!("verified directory: {}\n", report.directory.display());
    for entry in &report.models {
        let status_str = match entry.status {
            fs_ops::ModelVerifyStatus::Verified => "OK",
            fs_ops::ModelVerifyStatus::MissingOptional => "OPTIONAL_ABSENT",
            fs_ops::ModelVerifyStatus::Failed => "FAILED",
        };
        out.push_str(&format!("  [{status_str}] {}\n", entry.id));
    }
    Ok(out)
}

fn format_install(
    report: &InstallReport,
    ane_sandbox_warning: Option<&str>,
    json: bool,
) -> FetchResult<String> {
    if json {
        let payload = InstallJsonPayload {
            report,
            ane_sandbox_warning,
        };
        let rendered =
            serde_json::to_string_pretty(&payload).map_err(|err| FetchError::CliUsage {
                message: format!("failed to serialize install JSON: {err}"),
            })?;
        return Ok(format!("{rendered}\n"));
    }

    Ok(format!(
        "installed `{}` -> {} ({} bytes, sha256={})\n",
        report.model_id,
        report.installed_path.display(),
        report.byte_size,
        report.sha256,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_supports_all_cli_operations_and_rejects_invalid_combos() -> FetchResult<()> {
        assert_eq!(parse_args(["--list"])?, Command::List { json: false });
        assert_eq!(
            parse_args(["--list", "--json"])?,
            Command::List { json: true }
        );
        assert_eq!(
            parse_args(["--verify", "/var/empty/models"])?,
            Command::Verify {
                dir: PathBuf::from("/var/empty/models"),
                json: false,
            }
        );
        assert_eq!(
            parse_args([
                "--import",
                "/var/empty/model.gguf",
                "--id",
                "qwen3-1.7b",
                "--dest",
                "/var/empty/dest",
                "--allow-unpinned",
            ])?,
            Command::Import {
                source_path: PathBuf::from("/var/empty/model.gguf"),
                model_id: "qwen3-1.7b".to_owned(),
                dest: Some(PathBuf::from("/var/empty/dest")),
                allow_unpinned: true,
                json: false,
            }
        );
        assert_eq!(
            parse_args(["--download", "qwen3-0.6b", "--dest", "/var/empty/dest"])?,
            Command::Download {
                model_id: "qwen3-0.6b".to_owned(),
                dest: Some(PathBuf::from("/var/empty/dest")),
                json: false,
            }
        );

        // Reject missing --id on --import
        assert!(matches!(
            parse_args(["--import", "/var/empty/m.gguf"]),
            Err(FetchError::CliUsage { .. })
        ));
        // Reject --allow-unpinned on --download
        assert!(matches!(
            parse_args(["--download", "qwen3-0.6b", "--allow-unpinned"]),
            Err(FetchError::CliUsage { .. })
        ));
        // Reject conflicting primary actions
        assert!(matches!(
            parse_args(["--list", "--download", "qwen3-0.6b"]),
            Err(FetchError::CliUsage { .. })
        ));
        Ok(())
    }
}
