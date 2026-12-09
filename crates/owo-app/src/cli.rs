//! Zero-dependency strict CLI argument parser for `owo-speak`.

use std::path::PathBuf;

use owo_core::{DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT, DEFAULT_KEYCHAIN_ACCOUNT, DictLearningMode};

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
    /// Gold local dogfood text-cleanup evaluation suite (from encrypted feedback vault or `--dataset`).
    Dogfood,
    /// Gold local dogfood audio E2E evaluation suite (in-memory `.owoa` decrypt -> `decode_wav_bytes` -> ASR + cleanup).
    DogfoodAudio,
}

impl EvalSuiteFilter {
    /// Canonical stable label used in encrypted `eval_history.enc` records.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::S1 => "s1",
            Self::S2 => "s2",
            Self::S3 => "s3",
            Self::Wispr => "wispr",
            Self::Dogfood => "dogfood",
            Self::DogfoodAudio => "dogfood-audio",
        }
    }
}

/// Export format for `owo-speak feedback export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedbackExportFormat {
    /// `owo-eval` compatible `EvalCase` JSONL records (`eval-jsonl`).
    EvalJsonl,
    /// Feedback trace JSONL records (`traces-jsonl`).
    TracesJsonl,
}

/// Subcommands under `owo-speak feedback dict-suggestions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DictSuggestionsCommand {
    /// List pending learned dictionary suggestions from encrypted `dict-candidates.enc`.
    List {
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Approve a candidate term and merge it into encrypted `dictionary.owoe`.
    Approve {
        /// Canonical term to approve.
        term: String,
    },
    /// Reject/dismiss a candidate term so it is never re-suggested.
    Reject {
        /// Canonical term to dismiss.
        term: String,
    },
}

/// Subcommands under `owo-speak feedback`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedbackCommand {
    /// Show feedback vault config, disk usage, and aggregate metrics (zero raw text).
    Status {
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Enable the opt-in encrypted local feedback vault in `speak.toml`.
    Enable {
        /// Also enable opt-in `<= 60 s` encrypted audio capture (`.owoa`).
        capture_audio: bool,
        /// Optional dictionary learning mode (`off`, `suggest`, `auto`).
        dict_learning: Option<DictLearningMode>,
    },
    /// Disable the opt-in encrypted local feedback vault in `speak.toml`.
    Disable {
        /// Keep `capture_audio` flag unchanged instead of resetting it to `false`.
        keep_audio: bool,
    },
    /// List stored feedback trace metadata summaries from encrypted `index.enc`.
    List {
        /// Maximum number of entries to display (default `50`).
        limit: usize,
        /// Filter to flagged traces only.
        flagged_only: bool,
        /// Filter to post-paste edited/reverted/major-rewrite traces only.
        edited_only: bool,
        /// Filter to traces that have encrypted `.owoa` audio.
        with_audio_only: bool,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Show a single decrypted trace (PII/ADR-0002 redacted by default unless `--raw`).
    Show {
        /// Trace slug ID.
        id: String,
        /// Opt in to display raw unredacted text.
        raw: bool,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Flag a specific trace ID (or the latest recorded trace) for review.
    Flag {
        /// Optional trace slug ID (defaults to latest trace).
        id: Option<String>,
        /// Optional short note explaining the issue.
        note: Option<String>,
    },
    /// Assign a gold target label, tags, and/or note to a feedback trace.
    Label {
        /// Trace slug ID.
        id: String,
        /// Expected gold cleaned text.
        gold: Option<String>,
        /// Optional categorization tags.
        tags: Vec<String>,
        /// Optional short note.
        note: Option<String>,
    },
    /// Summarize feedback metrics and friction traces over a time window (redacted by default).
    Review {
        /// Lookback window (e.g. `24h`, `7d`, `14d`, `all`; defaults to `7d`).
        since: String,
        /// Opt in to include raw unredacted text.
        raw: bool,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Cluster recurring friction traces by failure mode and edit pattern (redacted by default).
    Clusters {
        /// Optional lookback window (e.g. `24h`, `7d`, `all`).
        since: Option<String>,
        /// Opt in to include raw unredacted text.
        raw: bool,
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Export feedback traces as `eval-jsonl` or `traces-jsonl` (redacted by default unless `--raw`).
    Export {
        /// Export format (`eval-jsonl` or `traces-jsonl`).
        format: FeedbackExportFormat,
        /// Optional lookback window.
        since: Option<String>,
        /// Optional output file path (atomic `0600`; stdout when omitted).
        out_path: Option<PathBuf>,
        /// Opt in to export raw unredacted text.
        raw: bool,
    },
    /// Manage local post-paste dictionary learning suggestions.
    DictSuggestions(DictSuggestionsCommand),
    /// Promote a feedback trace into a sanitized `EvalCase` JSONL record after ADR-0002 scanning.
    Promote {
        /// Trace slug ID to promote.
        id: String,
        /// Mandatory ADR-0002 privacy/leak scanner flag.
        sanitize: bool,
        /// Optional JSONL dataset destination path (appends/writes atomically; stdout when omitted).
        out_path: Option<PathBuf>,
        /// Optional `EvalCategory` override (defaults to `filler_removal`).
        category: Option<String>,
        /// Emit pretty JSON output.
        json: bool,
    },
    /// Run deterministic age/count/disk-quota pruning on the feedback vault.
    Prune {
        /// Emit machine-readable JSON.
        json: bool,
    },
    /// Execute isolated Tier-2 crypto-shredding (`feedback-master-key-v1`) and unlink all feedback files.
    Purge {
        /// Explicit confirmation flag required to destroy feedback vault data.
        yes: bool,
    },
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

/// Canonical vault Keychain key target for hidden internal `internal-keychain-purge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeychainPurgeTarget {
    /// Primary transcript and vocabulary vault master key (`transcript-master-key-v1`).
    Transcript,
    /// Isolated opt-in feedback vault master key (`feedback-master-key-v1`).
    Feedback,
}

impl KeychainPurgeTarget {
    /// Returns the canonical macOS Keychain account identifier for this target.
    #[must_use]
    pub const fn account_name(self) -> &'static str {
        match self {
            Self::Transcript => DEFAULT_KEYCHAIN_ACCOUNT,
            Self::Feedback => DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT,
        }
    }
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
        /// Run in background daemon mode (honors `speak.toml` `[meetings] control_socket_enabled`, default-ON per ADR-0003).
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
    /// Atomically add or update a Sentinel Snippet in encrypted `snippets.owoe` (`0600`).
    SnippetsAdd {
        /// Spoken trigger phrase.
        trigger: String,
        /// Expanded payload text.
        expansion: String,
    },
    /// List configured personal dictionary entries from encrypted `dictionary.owoe`.
    DictionaryList,
    /// Atomically add or update a personal dictionary entry in encrypted `dictionary.owoe` (`0600`).
    DictionaryAdd {
        /// Canonical term spelling.
        term: String,
        /// Optional phonetic aliases.
        aliases: Vec<String>,
        /// Preserve exact casing when matching.
        case_sensitive: bool,
    },
    /// Atomically remove a personal dictionary entry from encrypted `dictionary.owoe` (`0600`).
    DictionaryRemove {
        /// Canonical term spelling to remove (case-insensitive match).
        term: String,
    },
    /// Run the Wispr-parity, gold dogfood, & zero-tolerance safety evaluation suite.
    Eval {
        /// Suite filter (`all`, `s1`, `s2`, `s3`, `wispr`, `dogfood`, `dogfood-audio`).
        suite: EvalSuiteFilter,
        /// Optional custom JSONL dataset path.
        dataset: Option<PathBuf>,
        /// Cleanup backend selection (`auto`, `qwen3`, `deterministic`).
        backend: EvalBackendChoice,
        /// Optional committed baseline JSON path enforcing non-regression thresholds.
        baseline: Option<PathBuf>,
        /// Compare current metrics against the previous matching run in encrypted `eval_history.enc`.
        compare_last: bool,
        /// Record this evaluation snapshot into encrypted `eval_history.enc`.
        record_history: bool,
        /// Emit machine-readable JSON summary.
        json: bool,
    },
    /// Manage the opt-in encrypted local dogfood feedback vault (`owo-speak feedback ...`).
    Feedback(FeedbackCommand),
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
    /// Serves the default-ON (opt-out) `control.sock` local query & Service RPC socket (`0600`, `getpeereid()` auth) until stdin EOF.
    ControlSocketServe,
    /// Renders a zero-network, single-file offline HTML WebView bundle for `owo ui speak` / `OwO Mux`.
    UiExport {
        /// Optional destination HTML file path (atomic `0600`, non-`/tmp`; stdout when omitted).
        out_path: Option<PathBuf>,
        /// Optional OwO Line theme preset override (`owo_brass`, `midnight`, `nord`, etc.).
        theme: Option<String>,
    },
    /// Hidden internal `SecItemDelete` key-purge command used by `uninstall.sh --purge-data`.
    InternalKeychainPurge {
        /// Canonical OwO Speak vault key account to purge from Data Protection + Login Keychain.
        target: KeychainPurgeTarget,
        /// Explicit confirmation flag required to invoke `SecItemDelete`.
        yes: bool,
    },
}

/// Usage text printed for `owo-speak --help` (internal app-bundle helper / dev CLI).
pub const CLI_HELP: &str = "\
OwO Speak — Internal App-Bundle Helper & Dev CLI (`OwO Speak.app/Contents/MacOS/owo-speak`)

USER-FACING ONE-CLI SURFACES (installed via `owo`):
    owo speak <action> [args...]     (run Speak commands over owod.sock / control.sock)
    owo mcp --service speak          (zero-network MCP server exposing owo_speak_* tools)
    owo ui speak                     (open OwO Speak settings UI)

INTERNAL / DEV HELPER USAGE:
    owo-speak <COMMAND> [OPTIONS]

COMMANDS:
    control-socket serve             (internal helper spawned by OwO Speak.app for control.sock & owod.sock)
    eval [--suite all|s1|s2|s3|wispr|dogfood|dogfood-audio] [--dataset <path>] [--backend auto|qwen3|deterministic] [--baseline <path>] [--compare-last] [--record-history] [--json]
    doctor [--bundle <path>] [--json]
    ui-export [--out <path>] [--theme <preset>]
                                     (zero-network offline local WebView HTML bundle)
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
    feedback status|enable|disable|list|show|flag|label|review|clusters|export|dict-suggestions|promote|prune|purge
    models [list|download|import]    (delegates instructions to isolated zero-TCC `owo-fetch`)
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
        "feedback" => parse_feedback(rest).map(CliCommand::Feedback),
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
        "ui-export" => parse_ui_export(rest),
        "internal-keychain-purge" => parse_internal_keychain_purge(rest),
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
    let mut compare_last = false;
    let mut record_history = false;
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
                    "dogfood" | "Dogfood" => EvalSuiteFilter::Dogfood,
                    "dogfood-audio" | "dogfood_audio" | "DogfoodAudio" => {
                        EvalSuiteFilter::DogfoodAudio
                    }
                    _ => {
                        return Err(AppError::CliUsage {
                            message: format!(
                                "unknown --suite `{val}` (use all|s1|s2|s3|wispr|dogfood|dogfood-audio)"
                            ),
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
            "--compare-last" => compare_last = true,
            "--record-history" => record_history = true,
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
        compare_last,
        record_history,
        json,
    })
}

fn parse_feedback(args: &[String]) -> AppResult<FeedbackCommand> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(AppError::CliUsage {
            message: "expected `feedback status|enable|disable|list|show|flag|label|review|clusters|export|dict-suggestions|promote|prune|purge`"
                .to_owned(),
        });
    };
    let rest = &args[1..];
    match sub {
        "status" => {
            let mut json = false;
            for arg in rest {
                match arg.as_str() {
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback status` option `{other}`"),
                        });
                    }
                }
            }
            Ok(FeedbackCommand::Status { json })
        }
        "enable" => {
            let mut capture_audio = false;
            let mut dict_learning = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--capture-audio" => capture_audio = true,
                    "--dict-learning" => {
                        i += 1;
                        let val = require_value(rest, i, "--dict-learning")?;
                        dict_learning = Some(match val {
                            "off" => DictLearningMode::Off,
                            "suggest" => DictLearningMode::Suggest,
                            "auto" => DictLearningMode::Auto,
                            _ => {
                                return Err(AppError::CliUsage {
                                    message: format!(
                                        "unknown --dict-learning `{val}` (use off|suggest|auto)"
                                    ),
                                });
                            }
                        });
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback enable` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Enable {
                capture_audio,
                dict_learning,
            })
        }
        "disable" => {
            let mut keep_audio = false;
            for arg in rest {
                match arg.as_str() {
                    "--keep-audio" => keep_audio = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback disable` option `{other}`"),
                        });
                    }
                }
            }
            Ok(FeedbackCommand::Disable { keep_audio })
        }
        "list" => {
            let mut limit = 50_usize;
            let mut flagged_only = false;
            let mut edited_only = false;
            let mut with_audio_only = false;
            let mut json = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--limit" => {
                        i += 1;
                        let val = require_value(rest, i, "--limit")?;
                        limit = val.parse().map_err(|_| AppError::CliUsage {
                            message: format!("invalid --limit `{val}`"),
                        })?;
                    }
                    "--flagged" => flagged_only = true,
                    "--edited" => edited_only = true,
                    "--with-audio" => with_audio_only = true,
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback list` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::List {
                limit,
                flagged_only,
                edited_only,
                with_audio_only,
                json,
            })
        }
        "show" => {
            let Some(id) = rest.first().filter(|s| !s.starts_with('-')) else {
                return Err(AppError::CliUsage {
                    message: "expected `feedback show <id> [--raw] [--json]`".to_owned(),
                });
            };
            let mut raw = false;
            let mut json = false;
            for arg in &rest[1..] {
                match arg.as_str() {
                    "--raw" => raw = true,
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback show` option `{other}`"),
                        });
                    }
                }
            }
            Ok(FeedbackCommand::Show {
                id: id.clone(),
                raw,
                json,
            })
        }
        "flag" => {
            let mut id = None;
            let mut note = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--note" => {
                        i += 1;
                        note = Some(require_value(rest, i, "--note")?.to_owned());
                    }
                    other if !other.starts_with('-') && id.is_none() => {
                        id = Some(other.to_owned());
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback flag` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Flag { id, note })
        }
        "label" => {
            let Some(id) = rest.first().filter(|s| !s.starts_with('-')) else {
                return Err(AppError::CliUsage {
                    message: "expected `feedback label <id> --gold <text> [--tag <tag>...] [--note <text>]`"
                        .to_owned(),
                });
            };
            let mut gold = None;
            let mut tags = Vec::new();
            let mut note = None;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--gold" => {
                        i += 1;
                        gold = Some(require_value(rest, i, "--gold")?.to_owned());
                    }
                    "--tag" => {
                        i += 1;
                        tags.push(require_value(rest, i, "--tag")?.to_owned());
                    }
                    "--note" => {
                        i += 1;
                        note = Some(require_value(rest, i, "--note")?.to_owned());
                    }
                    other if !other.starts_with('-') && gold.is_none() => {
                        gold = Some(other.to_owned());
                    }
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback label` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            if gold.is_none() && tags.is_empty() && note.is_none() {
                return Err(AppError::CliUsage {
                    message: "feedback label requires at least one of --gold, --tag, or --note"
                        .to_owned(),
                });
            }
            Ok(FeedbackCommand::Label {
                id: id.clone(),
                gold,
                tags,
                note,
            })
        }
        "review" => {
            let mut since = "7d".to_owned();
            let mut raw = false;
            let mut json = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--since" => {
                        i += 1;
                        since = require_value(rest, i, "--since")?.to_owned();
                    }
                    "--raw" => raw = true,
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback review` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Review { since, raw, json })
        }
        "clusters" => {
            let mut since = None;
            let mut raw = false;
            let mut json = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--since" => {
                        i += 1;
                        since = Some(require_value(rest, i, "--since")?.to_owned());
                    }
                    "--raw" => raw = true,
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback clusters` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Clusters { since, raw, json })
        }
        "export" => {
            let mut format = FeedbackExportFormat::EvalJsonl;
            let mut since = None;
            let mut out_path = None;
            let mut raw = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--format" => {
                        i += 1;
                        let val = require_value(rest, i, "--format")?;
                        format = match val {
                            "eval-jsonl" => FeedbackExportFormat::EvalJsonl,
                            "traces-jsonl" => FeedbackExportFormat::TracesJsonl,
                            _ => {
                                return Err(AppError::CliUsage {
                                    message: format!(
                                        "unsupported --format `{val}` (use eval-jsonl|traces-jsonl)"
                                    ),
                                });
                            }
                        };
                    }
                    "--since" => {
                        i += 1;
                        since = Some(require_value(rest, i, "--since")?.to_owned());
                    }
                    "--out" => {
                        i += 1;
                        out_path = Some(PathBuf::from(require_value(rest, i, "--out")?));
                    }
                    "--raw" => raw = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback export` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Export {
                format,
                since,
                out_path,
                raw,
            })
        }
        "dict-suggestions" => {
            let Some(action) = rest.first().map(String::as_str) else {
                return Err(AppError::CliUsage {
                    message:
                        "expected `feedback dict-suggestions list|approve <term>|reject <term>`"
                            .to_owned(),
                });
            };
            let action_rest = &rest[1..];
            match action {
                "list" => {
                    let mut json = false;
                    for arg in action_rest {
                        match arg.as_str() {
                            "--json" => json = true,
                            other => {
                                return Err(AppError::CliUsage {
                                    message: format!(
                                        "unknown `feedback dict-suggestions list` option `{other}`"
                                    ),
                                });
                            }
                        }
                    }
                    Ok(FeedbackCommand::DictSuggestions(
                        DictSuggestionsCommand::List { json },
                    ))
                }
                "approve" => {
                    let term = require_positional(
                        action_rest,
                        "feedback dict-suggestions approve <term>",
                    )?;
                    Ok(FeedbackCommand::DictSuggestions(
                        DictSuggestionsCommand::Approve {
                            term: term.to_owned(),
                        },
                    ))
                }
                "reject" => {
                    let term =
                        require_positional(action_rest, "feedback dict-suggestions reject <term>")?;
                    Ok(FeedbackCommand::DictSuggestions(
                        DictSuggestionsCommand::Reject {
                            term: term.to_owned(),
                        },
                    ))
                }
                other => Err(AppError::CliUsage {
                    message: format!("unknown `feedback dict-suggestions` action `{other}`"),
                }),
            }
        }
        "promote" => {
            let Some(id) = rest.first().filter(|s| !s.starts_with('-')) else {
                return Err(AppError::CliUsage {
                    message: "expected `feedback promote <id> --sanitize [--out <path>] [--category <cat>] [--json]`"
                        .to_owned(),
                });
            };
            let mut sanitize = false;
            let mut out_path = None;
            let mut category = None;
            let mut json = false;
            let mut i = 1;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--sanitize" => sanitize = true,
                    "--out" => {
                        i += 1;
                        out_path = Some(PathBuf::from(require_value(rest, i, "--out")?));
                    }
                    "--category" => {
                        i += 1;
                        category = Some(require_value(rest, i, "--category")?.to_owned());
                    }
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback promote` option `{other}`"),
                        });
                    }
                }
                i += 1;
            }
            Ok(FeedbackCommand::Promote {
                id: id.clone(),
                sanitize,
                out_path,
                category,
                json,
            })
        }
        "prune" => {
            let mut json = false;
            for arg in rest {
                match arg.as_str() {
                    "--json" => json = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback prune` option `{other}`"),
                        });
                    }
                }
            }
            Ok(FeedbackCommand::Prune { json })
        }
        "purge" => {
            let mut yes = false;
            for arg in rest {
                match arg.as_str() {
                    "--yes" => yes = true,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!("unknown `feedback purge` option `{other}`"),
                        });
                    }
                }
            }
            Ok(FeedbackCommand::Purge { yes })
        }
        other => Err(AppError::CliUsage {
            message: format!("unknown `feedback` subcommand `{other}`"),
        }),
    }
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

fn parse_ui_export(args: &[String]) -> AppResult<CliCommand> {
    let mut out_path = None;
    let mut theme = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                let val = require_value(args, i, "--out")?;
                out_path = Some(PathBuf::from(val));
            }
            "--theme" => {
                i += 1;
                let val = require_value(args, i, "--theme")?;
                theme = Some(val.to_owned());
            }
            other => {
                return Err(AppError::CliUsage {
                    message: format!("unknown `ui-export` option `{other}`"),
                });
            }
        }
        i += 1;
    }
    Ok(CliCommand::UiExport { out_path, theme })
}

fn parse_internal_keychain_purge(args: &[String]) -> AppResult<CliCommand> {
    let mut target = None;
    let mut yes = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--account" => {
                i += 1;
                let val = require_value(args, i, "--account")?;
                target = Some(match val {
                    DEFAULT_KEYCHAIN_ACCOUNT => KeychainPurgeTarget::Transcript,
                    DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT => KeychainPurgeTarget::Feedback,
                    other => {
                        return Err(AppError::CliUsage {
                            message: format!(
                                "unsupported keychain account `{other}` (expected `{DEFAULT_KEYCHAIN_ACCOUNT}` or `{DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT}`)"
                            ),
                        });
                    }
                });
            }
            "--yes" => yes = true,
            other => {
                return Err(AppError::CliUsage {
                    message: format!("unknown `internal-keychain-purge` option `{other}`"),
                });
            }
        }
        i += 1;
    }
    let target = target.ok_or_else(|| AppError::CliUsage {
        message: "usage: owo-speak internal-keychain-purge --account <transcript-master-key-v1|feedback-master-key-v1> --yes".to_owned(),
    })?;
    Ok(CliCommand::InternalKeychainPurge { target, yes })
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
