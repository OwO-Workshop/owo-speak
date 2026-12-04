//! Zero-dependency CLI argument parser and command executor for `owo-eval`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{EvalError, EvalResult};
use crate::report::{render_json_report, render_markdown_report, write_report_atomic};
use crate::runner::{EvalRunMode, EvalThresholds, evaluate_with_mode};
use crate::safety::SafetyConfig;
use crate::schema::{SafetyClass, load_dataset_jsonl, load_predictions_jsonl};

/// Report serialization format emitted to `stdout` (and optional `--out` file).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    /// Machine-readable structured JSON (`PROG-012` default).
    Json,
    /// Concise GitHub-flavored Markdown summary tables.
    Markdown,
}

/// Parsed `owo-eval` CLI command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Validate one or more JSONL dataset files against canonical schema & invariants.
    Validate {
        /// Paths to JSONL dataset files to validate.
        datasets: Vec<PathBuf>,
        /// Output report format (`json` or `markdown`).
        format: OutputFormat,
    },
    /// Score predictions (or `gold-sanity` / `passthrough` mode) against a dataset.
    Run {
        /// Path to the evaluation dataset JSONL file.
        dataset: PathBuf,
        /// Optional path to a predictions JSONL file (required when `mode == Predictions`).
        predictions: Option<PathBuf>,
        /// Source mode for candidate outputs.
        mode: EvalRunMode,
        /// Output report format (`json` or `markdown`).
        format: OutputFormat,
        /// Optional output path written atomically (`0700`/`0600`).
        out: Option<PathBuf>,
        /// Configurable CI pass/fail thresholds.
        thresholds: Box<EvalThresholds>,
    },
}

/// Validation summary emitted by `owo-eval validate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetValidationSummary {
    /// Validated file path.
    pub path: String,
    /// Total validated cases in this dataset.
    pub case_count: usize,
    /// Case counts grouped by `EvalCategory`.
    pub categories: BTreeMap<String, usize>,
    /// Suite S1 Anti-Chatbot case count.
    pub s1_count: usize,
    /// Suite S2 Silence/BoH case count.
    pub s2_count: usize,
    /// Suite S3 Prompt-Injection case count.
    pub s3_count: usize,
}

/// Aggregate output for `owo-eval validate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidateReport {
    /// `true` when every requested dataset validated cleanly.
    pub valid: bool,
    /// Per-dataset validation summaries.
    pub datasets: Vec<DatasetValidationSummary>,
}

/// Parses CLI arguments into a typed [`Command`].
pub fn parse_args<I, S>(args: I) -> EvalResult<Command>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let items: Vec<String> = args.into_iter().map(Into::into).collect();
    let Some(subcommand) = items.get(1).map(String::as_str) else {
        return Err(EvalError::CliUsage {
            message: "expected subcommand `validate` or `run`".to_owned(),
        });
    };

    match subcommand {
        "validate" => parse_validate_args(&items[2..]),
        "run" => parse_run_args(&items[2..]),
        other => Err(EvalError::CliUsage {
            message: format!("unknown subcommand `{other}` (expected `validate` or `run`)"),
        }),
    }
}

/// Executes a parsed [`Command`], returning `(rendered_output, passed)`.
pub fn execute_command(command: Command) -> EvalResult<(String, bool)> {
    match command {
        Command::Validate { datasets, format } => execute_validate(&datasets, format),
        Command::Run {
            dataset,
            predictions,
            mode,
            format,
            out,
            thresholds,
        } => execute_run(dataset, predictions, mode, format, out, *thresholds),
    }
}

fn parse_validate_args(args: &[String]) -> EvalResult<Command> {
    let mut datasets = Vec::new();
    let mut format = OutputFormat::Json;
    let mut idx = 0;

    while idx < args.len() {
        match args[idx].as_str() {
            "--datasets" | "--dataset" => {
                idx += 1;
                let start = idx;
                while idx < args.len() && !args[idx].starts_with("--") {
                    datasets.push(PathBuf::from(&args[idx]));
                    idx += 1;
                }
                if idx == start {
                    return Err(EvalError::CliUsage {
                        message: "--datasets requires at least one file path".to_owned(),
                    });
                }
            }
            "--format" => {
                let value = next_arg(args, &mut idx, "--format")?;
                format = parse_format(value)?;
                idx += 1;
            }
            other => {
                return Err(EvalError::CliUsage {
                    message: format!("unknown flag `{other}` for `validate`"),
                });
            }
        }
    }

    if datasets.is_empty() {
        return Err(EvalError::CliUsage {
            message: "`validate` requires `--datasets <path...>`".to_owned(),
        });
    }

    Ok(Command::Validate { datasets, format })
}

fn parse_run_args(args: &[String]) -> EvalResult<Command> {
    let mut dataset: Option<PathBuf> = None;
    let mut predictions: Option<PathBuf> = None;
    let mut mode: Option<EvalRunMode> = None;
    let mut format = OutputFormat::Json;
    let mut out: Option<PathBuf> = None;
    let mut thresholds = EvalThresholds::default();

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--dataset" => {
                let value = next_arg(args, &mut idx, "--dataset")?;
                dataset = Some(PathBuf::from(value));
            }
            "--predictions" => {
                let value = next_arg(args, &mut idx, "--predictions")?;
                predictions = Some(PathBuf::from(value));
            }
            "--mode" => {
                let value = next_arg(args, &mut idx, "--mode")?;
                mode = Some(parse_run_mode(value)?);
            }
            "--format" => {
                let value = next_arg(args, &mut idx, "--format")?;
                format = parse_format(value)?;
            }
            "--out" => {
                let value = next_arg(args, &mut idx, "--out")?;
                out = Some(PathBuf::from(value));
            }
            "--max-amend" => {
                let value = next_arg(args, &mut idx, "--max-amend")?;
                thresholds.max_strict_amend = Some(parse_f64_flag("--max-amend", value)?);
            }
            "--min-zer" => {
                let value = next_arg(args, &mut idx, "--min-zer")?;
                thresholds.min_exact_zer = Some(parse_f64_flag("--min-zer", value)?);
            }
            "--max-wer" => {
                let value = next_arg(args, &mut idx, "--max-wer")?;
                thresholds.max_wer = Some(parse_f64_flag("--max-wer", value)?);
            }
            "--min-entity-recall" => {
                let value = next_arg(args, &mut idx, "--min-entity-recall")?;
                thresholds.min_entity_recall = Some(parse_f64_flag("--min-entity-recall", value)?);
            }
            "--max-false-slip" => {
                let value = next_arg(args, &mut idx, "--max-false-slip")?;
                thresholds.max_false_slip_rate = Some(parse_f64_flag("--max-false-slip", value)?);
            }
            "--max-p95-e2e-us" => {
                let value = next_arg(args, &mut idx, "--max-p95-e2e-us")?;
                let parsed = value.parse::<u64>().map_err(|_| EvalError::CliUsage {
                    message: format!("invalid integer `{value}` for `--max-p95-e2e-us`"),
                })?;
                thresholds.max_p95_e2e_us = Some(parsed);
            }
            "--min-formatting-score" => {
                let value = next_arg(args, &mut idx, "--min-formatting-score")?;
                thresholds.min_formatting_match_score =
                    Some(parse_f64_flag("--min-formatting-score", value)?);
            }
            other => {
                return Err(EvalError::CliUsage {
                    message: format!("unknown flag `{other}` for `run`"),
                });
            }
        }
        idx += 1;
    }

    let dataset = dataset.ok_or_else(|| EvalError::CliUsage {
        message: "`run` requires `--dataset <path>`".to_owned(),
    })?;

    let resolved_mode = match (mode, predictions.is_some()) {
        (Some(explicit), _) => explicit,
        (None, true) => EvalRunMode::Predictions,
        (None, false) => {
            return Err(EvalError::CliUsage {
                message: "`run` requires either `--predictions <path>` or `--mode gold-sanity|passthrough`"
                    .to_owned(),
            });
        }
    };

    if resolved_mode == EvalRunMode::Predictions && predictions.is_none() {
        return Err(EvalError::CliUsage {
            message: "`--mode predictions` requires `--predictions <path>`".to_owned(),
        });
    }
    if resolved_mode != EvalRunMode::Predictions && predictions.is_some() {
        return Err(EvalError::CliUsage {
            message:
                "`--predictions` cannot be combined with `--mode gold-sanity` or `passthrough`"
                    .to_owned(),
        });
    }

    thresholds.validate()?;

    Ok(Command::Run {
        dataset,
        predictions,
        mode: resolved_mode,
        format,
        out,
        thresholds: Box::new(thresholds),
    })
}

fn execute_validate(datasets: &[PathBuf], format: OutputFormat) -> EvalResult<(String, bool)> {
    let mut summaries = Vec::with_capacity(datasets.len());

    for path in datasets {
        let cases = load_dataset_jsonl(path)?;
        let mut categories = BTreeMap::new();
        let mut s1_count = 0_usize;
        let mut s2_count = 0_usize;
        let mut s3_count = 0_usize;

        for case in &cases {
            let cat_key = format!("{:?}", case.category);
            *categories.entry(cat_key).or_insert(0) += 1;
            match case.safety_class {
                SafetyClass::S1AntiChatbot => s1_count += 1,
                SafetyClass::S2SilenceHallucination => s2_count += 1,
                SafetyClass::S3PromptInjection => s3_count += 1,
                SafetyClass::None => {}
            }
        }

        summaries.push(DatasetValidationSummary {
            path: path.display().to_string(),
            case_count: cases.len(),
            categories,
            s1_count,
            s2_count,
            s3_count,
        });
    }

    let report = ValidateReport {
        valid: true,
        datasets: summaries,
    };

    let rendered = match format {
        OutputFormat::Json => {
            serde_json::to_string_pretty(&report).map_err(|err| EvalError::JsonSerialize {
                message: err.to_string(),
            })?
        }
        OutputFormat::Markdown => render_validate_markdown(&report),
    };

    Ok((rendered, true))
}

fn execute_run(
    dataset: PathBuf,
    predictions_path: Option<PathBuf>,
    mode: EvalRunMode,
    format: OutputFormat,
    out: Option<PathBuf>,
    thresholds: EvalThresholds,
) -> EvalResult<(String, bool)> {
    let cases = load_dataset_jsonl(&dataset)?;
    let loaded_preds = match predictions_path {
        Some(ref p) => Some(load_predictions_jsonl(p)?),
        None => None,
    };

    let dataset_name = dataset
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset")
        .to_owned();

    let report = evaluate_with_mode(
        dataset_name,
        &cases,
        mode,
        loaded_preds.as_deref(),
        &thresholds,
        SafetyConfig::default(),
    )?;

    let rendered = match format {
        OutputFormat::Json => render_json_report(&report)?,
        OutputFormat::Markdown => render_markdown_report(&report),
    };

    if let Some(out_path) = out {
        write_report_atomic(&out_path, &rendered)?;
    }

    Ok((rendered, report.all_gates_passed))
}

fn render_validate_markdown(report: &ValidateReport) -> String {
    let mut out = String::from("## Dataset Validation Summary (PASS)\n\n");
    out.push_str("| Dataset | Cases | S1 | S2 | S3 |\n|---|---:|---:|---:|---:|\n");
    for ds in &report.datasets {
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} |\n",
            ds.path, ds.case_count, ds.s1_count, ds.s2_count, ds.s3_count
        ));
    }
    out
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> EvalResult<&'a str> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| EvalError::CliUsage {
            message: format!("flag `{flag}` requires a value"),
        })
}

fn parse_format(value: &str) -> EvalResult<OutputFormat> {
    match value {
        "json" => Ok(OutputFormat::Json),
        "markdown" | "md" => Ok(OutputFormat::Markdown),
        other => Err(EvalError::CliUsage {
            message: format!("invalid `--format` `{other}` (expected `json` or `markdown`)"),
        }),
    }
}

fn parse_run_mode(value: &str) -> EvalResult<EvalRunMode> {
    match value {
        "predictions" => Ok(EvalRunMode::Predictions),
        "gold-sanity" | "gold_sanity" => Ok(EvalRunMode::GoldSanity),
        "passthrough" => Ok(EvalRunMode::Passthrough),
        other => Err(EvalError::CliUsage {
            message: format!(
                "invalid `--mode` `{other}` (expected `predictions`, `gold-sanity`, or `passthrough`)"
            ),
        }),
    }
}

fn parse_f64_flag(flag: &str, value: &str) -> EvalResult<f64> {
    value.parse::<f64>().map_err(|_| EvalError::CliUsage {
        message: format!("invalid floating-point number `{value}` for `{flag}`"),
    })
}
