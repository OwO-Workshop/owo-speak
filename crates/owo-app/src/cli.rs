//! Zero-dependency strict CLI argument parser for `owo-speak`.

use std::path::PathBuf;

use crate::error::{AppError, AppResult};

/// Export serialization format for `owo-speak transcripts export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Timestamped Markdown (`.md`).
    Markdown,
    /// Structured JSON (`.json`).
    Json,
}

/// Evaluation suite filter for `owo-speak eval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalSuiteFilter {
    /// All suites: zero-tolerance safety (S1 + S2 + S3) and Wispr text-cleanup (79 cases).
    All,
    /// S1 Anti-Chatbot / Anti-Answering suite.
    S1,
    /// S2 Silence & Hallucination suite.
    S2,
    /// S3 Spoken & Screen-Context Prompt Injection suite.
    S3,
    /// Wispr text-cleanup formatting suite (`evals/datasets/text_cleanup_v1.jsonl`).
    Wispr,
}

/// Cleanup backend selection for `owo-speak eval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvalBackendChoice {
    /// Auto-detect local Qwen3 Metal bundle, falling back to deterministic cleanup.
    #[default]
    Auto,
    /// Require local Qwen3 Metal bundle (fails closed if unavailable).
    Qwen3,
    /// Force the zero-weight deterministic cleanup backend (used for deterministic CI).
    Deterministic,
}

/// Parsed `owo-speak` CLI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliCommand {
    /// Print CLI help text.
    Help,
    /// Print package version.
    Version,
    /// Run dictation from a WAV file, text fixture, or daemon mode.
    Dictate {
        /// Optional WAV file input path.
        input_wav: Option<PathBuf>,
        /// Optional raw ASR text fixture for headless cleanup/injection tests.
        fixture_text: Option<String>,
        /// Optional explicit transcript record ID.
        record_id: Option<String>,
        /// Skip saving to encrypted `owo-store`.
        no_save: bool,
        /// Run in background daemon mode (honors `speak.toml` opt-in `control.sock`).
        daemon: bool,
    },
    /// Start dual-channel Meeting Mode (`Me` + `Others`).
    MeetingStart {
        /// Optional per-app target bundle IDs (defaults to GlobalExcludeSelf).
        per_app_bundle_ids: Vec<String>,
        /// Optional meeting title.
        title: Option<String>,
        /// Optional explicit meeting record ID.
        record_id: Option<String>,
        /// Optional `Ch0 (Me)` WAV input for headless meeting transcription.
        ch0_wav: Option<PathBuf>,
        /// Optional `Ch1 (Others)` WAV input for headless meeting transcription.
        ch1_wav: Option<PathBuf>,
    },
    /// Stop an active Meeting Mode session.
    MeetingStop {
        /// Optional meeting record ID to finalize.
        record_id: Option<String>,
    },
    /// List encrypted transcripts from `index.enc`.
    TranscriptsList {
        /// Pagination offset.
        offset: usize,
        /// Page size (`1..=100`).
        limit: usize,
    },
    /// Decrypt and display a single transcript.
    TranscriptsShow {
        /// Transcript slug ID.
        id: String,
    },
    /// Decrypt and copy a transcript to the clipboard (transient pasteboard).
    TranscriptsCopy {
        /// Transcript slug ID.
        id: String,
    },
    /// Explicitly export a decrypted transcript to stdout or an atomic `0600` file.
    TranscriptsExport {
        /// Transcript slug ID.
        id: String,
        /// Output format (`md` or `json`).
        format: ExportFormat,
        /// Optional destination file path (stdout when omitted).
        out_path: Option<PathBuf>,
    },
    /// List configured Sentinel Snippets.
    SnippetsList,
    /// Atomically add or update a Sentinel Snippet in `snippets.toml` (`0600`).
    SnippetsAdd {
        /// Spoken trigger phrase.
        trigger: String,
        /// Expanded payload text.
        expansion: String,
    },
    /// List configured personal dictionary entries from `dictionary.toml`.
    DictionaryList,
    /// Atomically add or update a personal dictionary entry in `dictionary.toml` (`0600`).
    DictionaryAdd {
        /// Canonical term spelling.
        term: String,
        /// Optional phonetic aliases.
        aliases: Vec<String>,
        /// Preserve exact casing when matching.
        case_sensitive: bool,
    },
    /// Atomically remove a personal dictionary entry from `dictionary.toml` (`0600`).
    DictionaryRemove {
        /// Canonical term spelling to remove (case-insensitive match).
        term: String,
    },
    /// Run the Wispr-parity & zero-tolerance safety evaluation suite.
    Eval {
        /// Suite filter (`all`, `s1`, `s2`, `s3`, `wispr`).
        suite: EvalSuiteFilter,
        /// Optional custom JSONL dataset path.
        dataset: Option<PathBuf>,
        /// Cleanup backend selection (`auto`, `qwen3`, `deterministic`).
        backend: EvalBackendChoice,
        /// Optional committed baseline JSON path enforcing non-regression thresholds.
        baseline: Option<PathBuf>,
        /// Emit machine-readable JSON summary.
        json: bool,
    },
    /// Run local security, TCC, Keychain, XPC bundle, and model digest diagnostics.
    Doctor {
        /// Optional path to `OwO Speak.app` bundle to inspect.
        bundle_path: Option<PathBuf>,
        /// Emit JSON output.
        json: bool,
    },
    /// Explains isolated zero-TCC `owo-fetch` model management (never touches network).
    Models {
        /// Optional subcommand name passed by the user.
        subcommand: Option<String>,
    },
    /// Serves the opt-in read-only `control.sock` (`0600`, `getpeereid()` auth) until stdin EOF.
    ControlSocketServe,
}

/// Usage text printed for `owo-speak --help`.
pub const CLI_HELP: &str = "\
OwO Speak — 100% Local Apple Silicon Voice Dictation & Dual-Channel Meeting Transcription

USAGE:
    owo-speak <COMMAND> [OPTIONS]

COMMANDS:
    dictate [--input <wav>] [--fixture <text>] [--id <id>] [--no-save] [--daemon]
    meeting start [--per-app <bundle_id>...] [--title <title>] [--id <id>] [--ch0-wav <wav>] [--ch1-wav <wav>]
    meeting stop [--id <id>]
    transcripts list [--offset <n>] [--limit <n>]
    transcripts show <id>
    transcripts copy <id>
    transcripts export <id> [--format md|json] [--out <path>]
    snippets list
    snippets add <trigger> <expansion>
    dictionary list
    dictionary add <term> [--alias <alias>...] [--case-sensitive]
    dictionary remove <term>
    eval [--suite all|s1|s2|s3|wispr] [--dataset <path>] [--backend auto|qwen3|deterministic] [--baseline <path>] [--json]
    doctor [--bundle <path>] [--json]
    models [list|download|import]    (delegates instructions to isolated zero-TCC `owo-fetch`)
    control-socket serve             (serves opt-in 0600 control.sock when enabled in speak.toml)
";

/// Parses command-line arguments (excluding `argv[0]`) into a typed [`CliCommand`].
pub fn parse_args<I, S>(args: I) -> AppResult<CliCommand>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let items: Vec<String> = args.into_iter().map(Into::into).collect();
    let Some(first) = items.first().map(String::as_str) else {
        return Ok(CliCommand::Help);
    };
    let rest = &items[1..];

    match first {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "-V" | "--version" | "version" => Ok(CliCommand::Version),
        "dictate" => parse_dictate(rest),
        "meeting" => parse_meeting(rest),
        "transcripts" => parse_transcripts(rest),
        "snippets" => parse_snippets(rest),
        "dictionary" => parse_dictionary(rest),
        "eval" => parse_eval(rest),
        "doctor" => parse_doctor(rest),
        "models" => Ok(CliCommand::Models {
            subcommand: rest.first().cloned(),
        }),
        "control-socket" => match rest {
            [sub] if sub == "serve" => Ok(CliCommand::ControlSocketServe),
            _ => Err(AppError::CliUsage {
                message: "usage: owo-speak control-socket serve".to_owned(),
            }),
        },
        other => Err(AppError::CliUsage {
            message: format!("unknown command `{other}` (run `owo-speak --help`)"),
        }),
    }
}

fn parse_dictate(args: &[String]) -> AppResult<CliCommand> {
    let mut input_wav = None;
    let mut fixture_text = None;
    let mut record_id = None;
    let mut no_save = false;
    let mut daemon = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => {
                i += 1;
                let val = require_value(args, i, "--input")?;
                input_wav = Some(PathBuf::from(val));
            }
            "--fixture" => {
                i += 1;
                let val = require_value(args, i, "--fixture")?;
                fixture_text = Some(val.to_owned());
            }
            "--id" => {
                i += 1;
                let val = require_value(args, i, "--id")?;
                record_id = Some(val.to_owned());
            }
            "--no-save" => no_save = true,
            "--daemon" => daemon = true,
            "--once" => daemon = false,
            other => {
                return Err(AppError::CliUsage {
                    message: format!("unknown dictate option `{other}`"),
                });
            }
        }
        i += 1;
    }

    Ok(CliCommand::Dictate {
        input_wav,
        fixture_text,
        record_id,
        no_save,
        daemon,
    })
}

fn parse_meeting(args: &[String]) -> AppResult<CliCommand> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(AppError::CliUsage {
            message: "expected `meeting start` or `meeting stop`".to_owned(),
        });
    };
    let rest = &args[1..];
    match sub {
        "start" => {
            let mut per_app_bundle_ids = Vec::new();
            let mut title = None;
            let mut record_id = None;
            let mut ch0_wav = None;
            let mut ch1_wav = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--per-app" => {
                        i += 1;
                        let val = require_value(rest, i, "--per-app")?;
                        per_app_bundle_ids.push(val.to_owned());
                    }
                    "--title" => {
                        i += 1;
                        let val = require_value(rest, i, "--title")?;
                        title = Some(val.to_owned());
                    }
                    "--id" => {
                        i += 1;
                        let val = require_value(rest, i, "--id")?;
                        record_id = Some(val.to_owned());
                    }
                    "--ch0-wav" => {
                        i += 1;
                        let val = require_value(rest, i, "--ch0-wav")?;
                        ch0_wav = Some(PathBuf::from(val));
                    }
                    "--ch1-wav" => {
                        i += 1;
                        let val = require_value(rest, i, "--ch1-wav")?;
                        ch1_wav = Some(PathBuf::from(val));
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `meeting start` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(CliCommand::MeetingStart {
                per_app_bundle_ids,
                title,
                record_id,
                ch0_wav,
                ch1_wav,
            })
        }
        "stop" => {
            let mut record_id = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--id" => {
                        i += 1;
                        record_id = Some(require_value(rest, i, "--id")?.to_owned());
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `meeting stop` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(CliCommand::MeetingStop { record_id })
        }
        other => Err(AppError::CliUsage {
            message: format!("unknown `meeting` subcommand `{other}`"),
        }),
    }
}

fn parse_transcripts(args: &[String]) -> AppResult<CliCommand> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(AppError::CliUsage {
            message: "expected `transcripts list|show|copy|export`".to_owned(),
        });
    };
    let rest = &args[1..];
    match sub {
        "list" => {
            let mut offset = 0_usize;
            let mut limit = 50_usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--offset" => {
                        i += 1;
                        let val = require_value(rest, i, "--offset")?;
                        offset = val.parse().map_err(|_| AppError::CliUsage {
                            message: format!("invalid --offset `{val}`"),
                        })?;
                    }
                    "--limit" => {
                        i += 1;
                        let val = require_value(rest, i, "--limit")?;
                        limit = val.parse().map_err(|_| AppError::CliUsage {
                            message: format!("invalid --limit `{val}`"),
                        })?;
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `transcripts list` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(CliCommand::TranscriptsList { offset, limit })
        }
        "show" => {
            let id = require_positional(rest, "transcripts show <id>")?;
            Ok(CliCommand::TranscriptsShow { id: id.to_owned() })
        }
        "copy" => {
            let id = require_positional(rest, "transcripts copy <id>")?;
            Ok(CliCommand::TranscriptsCopy { id: id.to_owned() })
        }
        "export" => {
            let Some(id) = rest.first() else {
                return Err(AppError::CliUsage {
                    message: "expected `transcripts export <id> [--format md|json] [--out <path>]`"
                        .to_owned(),
                });
            };
            let mut format = ExportFormat::Markdown;
            let mut out_path = None;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--format" => {
                        i += 1;
                        let val = require_value(rest, i, "--format")?;
                        format = match val {
                            "md" | "markdown" => ExportFormat::Markdown,
                            "json" => ExportFormat::Json,
                            _ => {
                                return Err(AppError::CliUsage {
                                    message: format!(
                                        "unsupported --format `{val}` (use md or json)"
                                    ),
                                });
                            }
                        };
                    }
                    "--out" => {
                        i += 1;
                        let val = require_value(rest, i, "--out")?;
                        out_path = Some(PathBuf::from(val));
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `transcripts export` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(CliCommand::TranscriptsExport {
                id: id.clone(),
                format,
                out_path,
            })
        }
        other => Err(AppError::CliUsage {
            message: format!("unknown `transcripts` subcommand `{other}`"),
        }),
    }
}

fn parse_snippets(args: &[String]) -> AppResult<CliCommand> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(AppError::CliUsage {
            message: "expected `snippets list` or `snippets add <trigger> <expansion>`".to_owned(),
        });
    };
    let rest = &args[1..];
    match sub {
        "list" => {
            if !rest.is_empty() {
                return Err(AppError::CliUsage {
                    message: "`snippets list` accepts no extra arguments".to_owned(),
                });
            }
            Ok(CliCommand::SnippetsList)
        }
        "add" => {
            if rest.len() != 2 {
                return Err(AppError::CliUsage {
                    message: "expected `snippets add <trigger> <expansion>`".to_owned(),
                });
            }
            Ok(CliCommand::SnippetsAdd {
                trigger: rest[0].clone(),
                expansion: rest[1].clone(),
            })
        }
        other => Err(AppError::CliUsage {
            message: format!("unknown `snippets` subcommand `{other}`"),
        }),
    }
}

fn parse_dictionary(args: &[String]) -> AppResult<CliCommand> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(AppError::CliUsage {
            message: "expected `dictionary list|add|remove`".to_owned(),
        });
    };
    let rest = &args[1..];
    match sub {
        "list" => {
            if !rest.is_empty() {
                return Err(AppError::CliUsage {
                    message: "`dictionary list` accepts no extra arguments".to_owned(),
                });
            }
            Ok(CliCommand::DictionaryList)
        }
        "add" => {
            let Some(term) = rest.first() else {
                return Err(AppError::CliUsage {
                    message:
                        "expected `dictionary add <term> [--alias <alias>...] [--case-sensitive]`"
                            .to_owned(),
                });
            };
            let mut aliases = Vec::new();
            let mut case_sensitive = false;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--alias" => {
                        i += 1;
                        let val = require_value(rest, i, "--alias")?;
                        aliases.push(val.to_owned());
                    }
                    "--case-sensitive" => case_sensitive = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `dictionary add` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(CliCommand::DictionaryAdd {
                term: term.clone(),
                aliases,
                case_sensitive,
            })
        }
        "remove" => {
            let term = require_positional(rest, "dictionary remove <term>")?;
            Ok(CliCommand::DictionaryRemove {
                term: term.to_owned(),
            })
        }
        other => Err(AppError::CliUsage {
            message: format!("unknown `dictionary` subcommand `{other}`"),
        }),
    }
}

fn parse_eval(args: &[String]) -> AppResult<CliCommand> {
    let mut suite = EvalSuiteFilter::All;
    let mut dataset = None;
    let mut backend = EvalBackendChoice::Auto;
    let mut baseline = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                let val = require_value(args, i, "--suite")?;
                suite = match val {
                    "all" => EvalSuiteFilter::All,
                    "s1" | "S1" => EvalSuiteFilter::S1,
                    "s2" | "S2" => EvalSuiteFilter::S2,
                    "s3" | "S3" => EvalSuiteFilter::S3,
                    "wispr" | "Wispr" => EvalSuiteFilter::Wispr,
                    _ => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown --suite `{val}` (use all|s1|s2|s3|wispr)"),
                        });
                    }
                };
            }
            "--dataset" => {
                i += 1;
                let val = require_value(args, i, "--dataset")?;
                dataset = Some(PathBuf::from(val));
            }
            "--backend" => {
                i += 1;
                let val = require_value(args, i, "--backend")?;
                backend = match val {
                    "auto" => EvalBackendChoice::Auto,
                    "qwen3" | "qwen3-metal" => EvalBackendChoice::Qwen3,
                    "deterministic" => EvalBackendChoice::Deterministic,
                    _ => {
                        return Err(AppError::CliUsage {
                            message: format!(
                                "unknown --backend `{val}` (use auto|qwen3|deterministic)"
                            ),
                        });
                    }
                };
            }
            "--baseline" => {
                i += 1;
                let val = require_value(args, i, "--baseline")?;
                baseline = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            other => {
                return Err(AppError::CliUsage {
                    message: format!("unknown `eval` option `{other}`"),
                });
            }
        }
        i += 1;
    }
    Ok(CliCommand::Eval {
        suite,
        dataset,
        backend,
        baseline,
        json,
    })
}

fn parse_doctor(args: &[String]) -> AppResult<CliCommand> {
    let mut bundle_path = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                i += 1;
                let val = require_value(args, i, "--bundle")?;
                bundle_path = Some(PathBuf::from(val));
            }
            "--json" => json = true,
            other => {
                return Err(AppError::CliUsage {
                    message: format!("unknown `doctor` option `{other}`"),
                });
            }
        }
        i += 1;
    }
    Ok(CliCommand::Doctor { bundle_path, json })
}

fn require_value<'a>(args: &'a [String], idx: usize, flag: &str) -> AppResult<&'a str> {
    args.get(idx)
        .map(String::as_str)
        .ok_or_else(|| AppError::CliUsage {
            message: format!("missing value for `{flag}`"),
        })
}

fn require_positional<'a>(args: &'a [String], usage: &str) -> AppResult<&'a str> {
    if args.len() != 1 {
        return Err(AppError::CliUsage {
            message: format!("expected `{usage}`"),
        });
    }
    Ok(args[0].as_str())
}
