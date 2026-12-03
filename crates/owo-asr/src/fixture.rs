//! Deterministic, zero-weight `FixtureAsrBackend` for headless CI and `owo-eval` benchmarking.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::error::{AsrError, AsrResult};
use crate::types::{AsrBackend, AsrMetrics, AsrRequest, AsrSegment, AsrTranscript, WordSpan};

/// Scripted response returned by [`FixtureAsrBackend`] for one [`AsrBackend::transcribe_segment`] call.
#[derive(Debug, Clone)]
pub enum FixtureResponse {
    /// Emit a deterministic transcript with uniform synthetic word spans and optional latency.
    Text {
        /// Raw transcript text to synthesize into segment + word spans.
        text: String,
        /// Confidence assigned to each synthesized word (`0.0..=1.0`).
        confidence: f32,
        /// Optional explicit sleep duration overriding simulated RTFx latency.
        delay: Option<Duration>,
    },
    /// Emit an error (e.g., to test fault handling and session teardown).
    Error(FixtureErrorKind),
}

/// Scripted error variant injectable via [`FixtureResponse::Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureErrorKind {
    /// Injects [`AsrError::InferenceFailed`].
    InferenceFailed,
    /// Injects [`AsrError::BackendUnavailable`].
    BackendUnavailable,
}

/// Deterministic mock [`AsrBackend`] compiled without feature flags for headless CI & `owo-eval`.
#[derive(Debug)]
pub struct FixtureAsrBackend {
    responses: VecDeque<FixtureResponse>,
    simulated_ms_per_audio_sec: f64,
    supports_hotwords: bool,
    calls: usize,
}

impl FixtureAsrBackend {
    /// Creates a scripted [`FixtureAsrBackend`] with zero simulated latency.
    #[must_use]
    pub fn new(responses: impl IntoIterator<Item = FixtureResponse>) -> Self {
        Self {
            responses: responses.into_iter().collect(),
            simulated_ms_per_audio_sec: 0.0,
            supports_hotwords: true,
            calls: 0,
        }
    }

    /// Configures simulated inference latency in milliseconds per second of input audio
    /// (e.g., `15.0` ms/s simulates `~66x` real-time ANE RTFx).
    #[must_use]
    pub fn with_simulated_ms_per_audio_sec(mut self, ms_per_sec: f64) -> Self {
        self.simulated_ms_per_audio_sec = if ms_per_sec.is_finite() && ms_per_sec > 0.0 {
            ms_per_sec
        } else {
            0.0
        };
        self
    }

    /// Configures whether [`AsrBackend::supports_hotwords`] returns `true`.
    #[must_use]
    pub fn with_hotwords_support(mut self, enabled: bool) -> Self {
        self.supports_hotwords = enabled;
        self
    }

    /// Returns the number of `transcribe_segment` calls executed so far.
    #[must_use]
    pub fn call_count(&self) -> usize {
        self.calls
    }
}

impl AsrBackend for FixtureAsrBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        self.calls = self.calls.saturating_add(1);
        let duration_ms = request.duration_ms();
        let start = Instant::now();

        let Some(response) = self.responses.pop_front() else {
            return Ok(AsrTranscript::empty(AsrMetrics {
                audio_duration_ms: duration_ms,
                inference_ms: start.elapsed().as_secs_f64() * 1_000.0,
                rtfx: 0.0,
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            }));
        };

        match response {
            FixtureResponse::Error(FixtureErrorKind::InferenceFailed) => {
                Err(AsrError::InferenceFailed {
                    backend: self.backend_name(),
                    detail: "injected fixture inference failure".to_owned(),
                })
            }
            FixtureResponse::Error(FixtureErrorKind::BackendUnavailable) => {
                Err(AsrError::BackendUnavailable {
                    backend: self.backend_name(),
                    reason: "injected fixture backend unavailable".to_owned(),
                })
            }
            FixtureResponse::Text {
                text,
                confidence,
                delay,
            } => {
                let sleep_duration = delay.unwrap_or_else(|| {
                    if self.simulated_ms_per_audio_sec > 0.0 {
                        let ms = ((duration_ms as f64) / 1_000.0) * self.simulated_ms_per_audio_sec;
                        Duration::from_secs_f64((ms / 1_000.0).max(0.0))
                    } else {
                        Duration::ZERO
                    }
                });
                if !sleep_duration.is_zero() {
                    std::thread::sleep(sleep_duration);
                }

                let trimmed = text.trim();
                let inference_ms = start.elapsed().as_secs_f64() * 1_000.0;
                let rtfx = AsrMetrics::compute_rtfx(duration_ms, inference_ms);
                if trimmed.is_empty() {
                    return Ok(AsrTranscript::empty(AsrMetrics {
                        audio_duration_ms: duration_ms,
                        inference_ms,
                        rtfx,
                        clauses_dispatched: 1,
                        clauses_suppressed: 0,
                        finalize_ms: 0.0,
                        diagnostic_flags: Vec::new(),
                    }));
                }

                let tokens: Vec<&str> = trimmed.split_whitespace().collect();
                let word_count = tokens.len() as u64;
                let mut words = Vec::with_capacity(tokens.len());
                for (idx, token) in tokens.iter().enumerate() {
                    let i = idx as u64;
                    let w_start = (duration_ms.saturating_mul(i)) / word_count;
                    let w_end = (duration_ms.saturating_mul(i + 1)) / word_count;
                    words.push(WordSpan::new(
                        *token,
                        w_start,
                        w_end.max(w_start),
                        confidence,
                    )?);
                }

                let segment = AsrSegment::new(trimmed, 0, duration_ms, words, confidence)?;
                Ok(AsrTranscript {
                    segments: vec![segment],
                    metrics: AsrMetrics {
                        audio_duration_ms: duration_ms,
                        inference_ms,
                        rtfx,
                        clauses_dispatched: 1,
                        clauses_suppressed: 0,
                        finalize_ms: 0.0,
                        diagnostic_flags: Vec::new(),
                    },
                })
            }
        }
    }

    fn supports_hotwords(&self) -> bool {
        self.supports_hotwords
    }

    fn backend_name(&self) -> &'static str {
        "fixture-asr"
    }
}
