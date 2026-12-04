//! Offline Wispr-parity evaluation harness, deterministic safety detectors,
//! contextual biasing scorers, and stage latency histograms for OwO Speak.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Zero-dependency CLI argument parser and command runner.
pub mod cli;
/// Typed domain errors for bounded loading, validation, scoring, and CLI execution.
pub mod error;
/// Decomposed Formatting Match Score (punctuation F1, filler leakage, tech terms, char fidelity).
pub mod formatting;
/// Stage-level microsecond latency tracker backed by `hdrhistogram`.
pub mod latency;
/// Dual-normalizer WER/CER, strict AMEND/ZER, and B-WER/U-WER/Entity-Recall/False-Slip scorers.
pub mod metrics;
/// Deterministic JSON/Markdown report renderers and atomic private persistence.
pub mod report;
/// Evaluation orchestrator and configurable CI threshold gates.
pub mod runner;
/// Deterministic zero-LLM-cost S1/S2/S3 safety, answer-leakage, and loop detectors.
pub mod safety;
/// Canonical JSONL schema, bounded loader, and invariant validator.
pub mod schema;
