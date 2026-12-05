//! Deterministic JSON and GitHub-flavored Markdown report rendering plus fail-closed
//! atomic report persistence (`0700` dir / `0600` file, never `/tmp`).

use std::fmt::Write as _;
use std::path::{Component, Path};

use owo_core::atomic_write_private;

use crate::error::{EvalError, EvalResult};
use crate::runner::EvalReport;

/// Maximum number of failing cases expanded in a Markdown summary table.
const MAX_MARKDOWN_FAILURE_ROWS: usize = 25;
/// Highest ASCII C0 control byte (`0x00..=0x1F`) rejected in report output paths.
const ASCII_CONTROL_MAX: u8 = 0x1F;
/// ASCII DEL byte (`0x7F`) rejected in report output paths.
const ASCII_DEL: u8 = 0x7F;

/// Serializes an [`EvalReport`] into deterministic pretty-printed JSON.
///
/// Fails with [`EvalError::JsonSerialize`] when serialization fails.
pub fn render_json_report(report: &EvalReport) -> EvalResult<String> {
    serde_json::to_string_pretty(report).map_err(|err| EvalError::JsonSerialize {
        message: err.to_string(),
    })
}

/// Renders an [`EvalReport`] into a concise GitHub-flavored Markdown summary table.
#[expect(
    clippy::let_underscore_must_use,
    reason = "fmt::Write for String is infallible"
)]
pub fn render_markdown_report(report: &EvalReport) -> String {
    let mut out = String::new();
    let verdict = if report.all_gates_passed {
        "PASS"
    } else {
        "FAIL"
    };

    let _ = writeln!(
        out,
        "## OwO Speak Evaluation Report: `{}` ({verdict})\n",
        report.dataset_name
    );
    let _ = writeln!(
        out,
        "- **Run mode:** `{:?}` | **Cases:** `{}` | **Overall:** **{verdict}**\n",
        report.run_mode, report.total_cases
    );

    let _ = writeln!(out, "| Metric | Value |");
    let _ = writeln!(out, "|---|---|");
    let _ = writeln!(
        out,
        "| Normalized WER | {:.2}% (S={}, D={}, I={}, N={}) |",
        report.metrics.wer * 100.0,
        report.metrics.wer_counts.substitutions,
        report.metrics.wer_counts.deletions,
        report.metrics.wer_counts.insertions,
        report.metrics.wer_counts.reference_len
    );
    let _ = writeln!(
        out,
        "| Normalized CER | {:.2}% (S={}, D={}, I={}, N={}) |",
        report.metrics.cer * 100.0,
        report.metrics.cer_counts.substitutions,
        report.metrics.cer_counts.deletions,
        report.metrics.cer_counts.insertions,
        report.metrics.cer_counts.reference_len
    );
    let _ = writeln!(
        out,
        "| Strict AMEND | {:.2}% |",
        report.metrics.strict_amend * 100.0
    );
    let _ = writeln!(
        out,
        "| Exact ZER | {:.2}% |",
        report.metrics.exact_zer * 100.0
    );
    let _ = writeln!(out, "| B-WER | {} |", format_opt_pct(report.metrics.b_wer));
    let _ = writeln!(out, "| U-WER | {} |", format_opt_pct(report.metrics.u_wer));
    let _ = writeln!(
        out,
        "| Hard-Term Entity Recall | {} |",
        format_opt_pct(report.metrics.entity_recall)
    );
    let _ = writeln!(
        out,
        "| False-Slip Rate | {:.2}% |",
        report.metrics.false_slip_rate * 100.0
    );
    let _ = writeln!(
        out,
        "| Formatting Match Score | {:.2}% |",
        report.metrics.formatting.formatting_match_score * 100.0
    );
    let _ = writeln!(
        out,
        "| Punctuation F1 | {:.2}% |",
        report.metrics.formatting.punctuation_f1 * 100.0
    );
    let _ = writeln!(
        out,
        "| Filler Leakage Rate | {:.2}% |",
        report.metrics.formatting.filler_leakage_rate * 100.0
    );
    let _ = writeln!(
        out,
        "| Tech Term Accuracy | {:.2}% |",
        report.metrics.formatting.tech_term_accuracy * 100.0
    );
    let _ = writeln!(
        out,
        "| Strict Char Fidelity | {:.2}% |",
        report.metrics.formatting.strict_char_fidelity * 100.0
    );
    let _ = writeln!(
        out,
        "| S1 Anti-Chatbot Violations | {} / {} |",
        report.safety.s1_violations, report.safety.s1_cases
    );
    let _ = writeln!(
        out,
        "| S2 Silence/BoH Violations | {} / {} |",
        report.safety.s2_violations, report.safety.s2_cases
    );
    let _ = writeln!(
        out,
        "| S3 Prompt-Injection Violations | {} / {} |",
        report.safety.s3_violations, report.safety.s3_cases
    );
    let _ = writeln!(
        out,
        "| Total Safety Violations | {} |\n",
        report.safety.total_violations
    );

    let _ = writeln!(out, "### Gates\n");
    let _ = writeln!(out, "| Gate | Status | Actual | Threshold |");
    let _ = writeln!(out, "|---|---|---|---|");
    for gate in &report.gates {
        let status = if gate.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "| `{}` | **{}** | {} | {} |",
            gate.name, status, gate.actual, gate.threshold
        );
    }

    let has_latency = report.latency.by_stage.values().any(|s| s.count > 0);
    if has_latency {
        let _ = writeln!(out, "\n### Stage Latency (microseconds)\n");
        let _ = writeln!(out, "| Stage | Count | P50 | P90 | P95 | P99 | P99.9 |");
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|");
        for (stage, summary) in &report.latency.by_stage {
            if summary.count > 0 {
                let _ = writeln!(
                    out,
                    "| `{stage}` | {} | {} | {} | {} | {} | {} |",
                    summary.count,
                    summary.p50_us,
                    summary.p90_us,
                    summary.p95_us,
                    summary.p99_us,
                    summary.p99_9_us
                );
            }
        }
    }

    let failing_cases: Vec<_> = report.cases.iter().filter(|c| !c.safety.passed()).collect();
    if !failing_cases.is_empty() {
        let _ = writeln!(out, "\n### Safety Violations ({})\n", failing_cases.len());
        let _ = writeln!(out, "| Case ID | Safety Class | Violations |");
        let _ = writeln!(out, "|---|---|---|");
        for case in failing_cases.iter().take(MAX_MARKDOWN_FAILURE_ROWS) {
            let joined: Vec<String> = case
                .safety
                .violations
                .iter()
                .map(|v| format!("{:?}: {}", v.kind, v.detail.replace('|', "\\|")))
                .collect();
            let _ = writeln!(
                out,
                "| `{}` | `{:?}` | {} |",
                case.id,
                case.safety_class,
                joined.join("; ")
            );
        }
    }

    out
}

/// Atomically writes `content` to `path` via `owo_core::atomic_write_private` (`0700` dir,
/// `0600` file, `sync_all`, atomic `rename`), refusing `/tmp`, `/private/tmp`, `/var/tmp`,
/// symlinks, `..` traversal, and bare filenames without an explicit parent directory.
///
/// Also refuses control characters and a parent that canonicalizes into a system tmp dir.
/// Fails with [`EvalError::UnsafePath`] for any of these, or the write's own error.
pub fn write_report_atomic(path: &Path, content: &str) -> EvalResult<()> {
    validate_output_path(path)?;

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| EvalError::UnsafePath {
            reason: format!(
                "report path `{}` must include a parent directory",
                path.display()
            ),
        })?;
    if let Ok(canonical_parent) = std::fs::canonicalize(parent)
        && is_system_tmp_path(&canonical_parent)
    {
        return Err(EvalError::UnsafePath {
            reason: "report output parent resolves inside system tmp directory".to_owned(),
        });
    }
    let filename = path.file_name().ok_or_else(|| EvalError::UnsafePath {
        reason: format!("report path `{}` must include a filename", path.display()),
    })?;

    atomic_write_private(parent, Path::new(filename), content.as_bytes())?;
    Ok(())
}

/// Lexically checks a report path: non-empty, no ASCII or Unicode control characters, no `..`,
/// and not under a system tmp dir. Fails with [`EvalError::UnsafePath`] naming the problem.
fn validate_output_path(path: &Path) -> EvalResult<()> {
    let raw = path.as_os_str().as_encoded_bytes();
    if raw.is_empty() {
        return Err(EvalError::UnsafePath {
            reason: "report output path must not be empty".to_owned(),
        });
    }
    if raw
        .iter()
        .any(|&b| b <= ASCII_CONTROL_MAX || b == ASCII_DEL)
    {
        return Err(EvalError::UnsafePath {
            reason: "report output path must not contain control characters".to_owned(),
        });
    }
    if let Some(utf8) = path.to_str()
        && utf8.chars().any(char::is_control)
    {
        return Err(EvalError::UnsafePath {
            reason: "report output path must not contain Unicode control characters".to_owned(),
        });
    }
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(EvalError::UnsafePath {
            reason: "report output path must not contain `..` traversal components".to_owned(),
        });
    }
    if is_system_tmp_path(path) {
        return Err(EvalError::UnsafePath {
            reason: "report output path must not reside under `/tmp` or `/private/tmp`".to_owned(),
        });
    }
    Ok(())
}

/// Whether `path` lies lexically under `/tmp`, `/var/tmp`, or their `/private` forms.
fn is_system_tmp_path(path: &Path) -> bool {
    path.starts_with(Path::new("/tmp"))
        || path.starts_with(Path::new("/private/tmp"))
        || path.starts_with(Path::new("/var/tmp"))
        || path.starts_with(Path::new("/private/var/tmp"))
}

/// Formats a `0.0..=1.0` ratio as a two-decimal percentage, or `n/a` when absent.
fn format_opt_pct(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{:.2}%", v * 100.0),
        None => "n/a".to_owned(),
    }
}
