//! Stage-level microsecond latency tracking backed by `hdrhistogram`, bucketed by
//! utterance duration with open-loop trigger-time support to prevent coordinated omission.

use std::collections::BTreeMap;

use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};

use crate::error::{EvalError, EvalResult};
use crate::schema::StageLatenciesUs;

/// Maximum recordable single-stage latency in microseconds (1 hour).
pub const MAX_LATENCY_US: u64 = 3_600_000_000;
/// Significant value digits maintained by `hdrhistogram` (3 digits = 0.1% relative precision).
pub const HISTOGRAM_SIGFIGS: u8 = 3;
/// Upper bound in milliseconds for the `Short` utterance bucket (`1–3s`, `< 4000 ms`).
pub const SHORT_BUCKET_MAX_MS: u64 = 3_999;
/// Upper bound in milliseconds for the `Medium` utterance bucket (`4–12s`, `< 15000 ms`).
pub const MEDIUM_BUCKET_MAX_MS: u64 = 14_999;

/// Pipeline stages instrumented by `LatencyTracker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    /// S0: Capture ring-buffer flush after hotkey release or VAD EOS.
    CaptureFlush,
    /// S1: VAD framing and speech endpointing.
    Vad,
    /// S2: Local ANE ASR inference.
    Asr,
    /// S3: Local Metal GPU cleanup LLM inference.
    Cleanup,
    /// S4: Text injection into the frontmost macOS application.
    Inject,
    /// Stop-speaking (`T0`) to text visible (`T5`) end-to-end latency.
    TotalE2e,
}

impl PipelineStage {
    /// Canonical ordered list of all pipeline stages.
    pub const ALL: [Self; 6] = [
        Self::CaptureFlush,
        Self::Vad,
        Self::Asr,
        Self::Cleanup,
        Self::Inject,
        Self::TotalE2e,
    ];

    /// Stable `snake_case` display label for reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CaptureFlush => "capture_flush",
            Self::Vad => "vad",
            Self::Asr => "asr",
            Self::Cleanup => "cleanup",
            Self::Inject => "inject",
            Self::TotalE2e => "total_e2e",
        }
    }
}

/// Utterance duration bucket used to prevent averaging latencies across clip lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurationBucket {
    /// Short utterances (`1–3s`, `< 4000 ms`).
    Short,
    /// Medium utterances (`4–12s`, `4000..15000 ms`).
    Medium,
    /// Long utterances (`15–60s+`, `>= 15000 ms`).
    Long,
}

impl DurationBucket {
    /// Canonical ordered list of all duration buckets.
    pub const ALL: [Self; 3] = [Self::Short, Self::Medium, Self::Long];

    /// Classifies an utterance duration in milliseconds into its canonical latency bucket.
    pub fn from_duration_ms(duration_ms: u64) -> Self {
        if duration_ms <= SHORT_BUCKET_MAX_MS {
            Self::Short
        } else if duration_ms <= MEDIUM_BUCKET_MAX_MS {
            Self::Medium
        } else {
            Self::Long
        }
    }

    /// Stable `snake_case` display label for reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Short => "short",
            Self::Medium => "medium",
            Self::Long => "long",
        }
    }
}

/// Exact quantile summary in microseconds for a stage or `(stage, bucket)` histogram.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct LatencySummary {
    /// Number of recorded samples.
    pub count: u64,
    /// Minimum recorded latency in microseconds (`0` when empty).
    pub min_us: u64,
    /// Maximum recorded latency in microseconds (`0` when empty).
    pub max_us: u64,
    /// Arithmetic mean latency in microseconds (`0.0` when empty).
    pub mean_us: f64,
    /// 50th percentile (median) latency in microseconds.
    pub p50_us: u64,
    /// 90th percentile latency in microseconds.
    pub p90_us: u64,
    /// 95th percentile latency in microseconds.
    pub p95_us: u64,
    /// 99th percentile latency in microseconds.
    pub p99_us: u64,
    /// 99.9th percentile latency in microseconds.
    pub p99_9_us: u64,
}

/// Serializable snapshot of all stage and bucket latency histograms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LatencyReport {
    /// Aggregate summary per pipeline stage across all utterance buckets.
    pub by_stage: BTreeMap<String, LatencySummary>,
    /// Per-stage summaries broken down by utterance duration bucket.
    pub by_stage_and_bucket: BTreeMap<String, BTreeMap<String, LatencySummary>>,
}

/// Multi-stage microsecond latency tracker backed by `hdrhistogram`.
pub struct LatencyTracker {
    stage_histograms: BTreeMap<PipelineStage, Histogram<u64>>,
    bucket_histograms: BTreeMap<(PipelineStage, DurationBucket), Histogram<u64>>,
}

impl LatencyTracker {
    /// Creates an empty [`LatencyTracker`] with pre-allocated bounded `hdrhistogram` buckets.
    pub fn new() -> EvalResult<Self> {
        let mut stage_histograms = BTreeMap::new();
        let mut bucket_histograms = BTreeMap::new();

        for stage in PipelineStage::ALL {
            stage_histograms.insert(stage, build_histogram()?);
            for bucket in DurationBucket::ALL {
                bucket_histograms.insert((stage, bucket), build_histogram()?);
            }
        }

        Ok(Self {
            stage_histograms,
            bucket_histograms,
        })
    }

    /// Records a single microsecond duration sample for `(stage, bucket)`.
    pub fn record(
        &mut self,
        stage: PipelineStage,
        bucket: DurationBucket,
        duration_us: u64,
    ) -> EvalResult<()> {
        if duration_us > MAX_LATENCY_US {
            return Err(EvalError::InvalidLatencySample {
                reason: format!(
                    "latency {duration_us} us exceeds histogram ceiling {MAX_LATENCY_US} us"
                ),
            });
        }

        if let Some(hist) = self.stage_histograms.get_mut(&stage) {
            hist.record(duration_us)
                .map_err(|err| EvalError::HistogramBuild {
                    reason: err.to_string(),
                })?;
        }
        if let Some(hist) = self.bucket_histograms.get_mut(&(stage, bucket)) {
            hist.record(duration_us)
                .map_err(|err| EvalError::HistogramBuild {
                    reason: err.to_string(),
                })?;
        }
        Ok(())
    }

    /// Records an open-loop sample measured from `scheduled_trigger_us` to `completed_us`
    /// so queueing delays and GPU contention surface honestly without coordinated omission.
    pub fn record_open_loop(
        &mut self,
        stage: PipelineStage,
        bucket: DurationBucket,
        scheduled_trigger_us: u64,
        completed_us: u64,
    ) -> EvalResult<()> {
        let elapsed_us =
            completed_us
                .checked_sub(scheduled_trigger_us)
                .ok_or_else(|| EvalError::InvalidLatencySample {
                    reason: format!(
                        "completed_us ({completed_us}) precedes scheduled_trigger_us ({scheduled_trigger_us})"
                    ),
                })?;
        self.record(stage, bucket, elapsed_us)
    }

    /// Records all populated stage spans from a [`StageLatenciesUs`] prediction record.
    pub fn record_stage_latencies(&mut self, latencies: &StageLatenciesUs) -> EvalResult<()> {
        let bucket = DurationBucket::from_duration_ms(latencies.utterance_duration_ms);
        let samples = [
            (PipelineStage::CaptureFlush, latencies.capture_flush),
            (PipelineStage::Vad, latencies.vad),
            (PipelineStage::Asr, latencies.asr),
            (PipelineStage::Cleanup, latencies.cleanup),
            (PipelineStage::Inject, latencies.inject),
            (PipelineStage::TotalE2e, latencies.total_e2e),
        ];
        for (stage, sample) in samples {
            if let Some(us) = sample {
                self.record(stage, bucket, us)?;
            }
        }
        Ok(())
    }

    /// Returns the aggregate quantile summary for `stage` across all duration buckets.
    pub fn stage_summary(&self, stage: PipelineStage) -> LatencySummary {
        self.stage_histograms
            .get(&stage)
            .map_or_else(LatencySummary::default, summarize_histogram)
    }

    /// Returns the quantile summary for a specific `(stage, bucket)` pair.
    pub fn bucket_summary(&self, stage: PipelineStage, bucket: DurationBucket) -> LatencySummary {
        self.bucket_histograms
            .get(&(stage, bucket))
            .map_or_else(LatencySummary::default, summarize_histogram)
    }

    /// Builds a deterministic serializable [`LatencyReport`] across all stages and buckets.
    pub fn snapshot(&self) -> LatencyReport {
        let mut by_stage = BTreeMap::new();
        let mut by_stage_and_bucket = BTreeMap::new();

        for stage in PipelineStage::ALL {
            by_stage.insert(stage.as_str().to_owned(), self.stage_summary(stage));
            let mut per_bucket = BTreeMap::new();
            for bucket in DurationBucket::ALL {
                per_bucket.insert(
                    bucket.as_str().to_owned(),
                    self.bucket_summary(stage, bucket),
                );
            }
            by_stage_and_bucket.insert(stage.as_str().to_owned(), per_bucket);
        }

        LatencyReport {
            by_stage,
            by_stage_and_bucket,
        }
    }
}

fn build_histogram() -> EvalResult<Histogram<u64>> {
    Histogram::<u64>::new_with_max(MAX_LATENCY_US, HISTOGRAM_SIGFIGS).map_err(|err| {
        EvalError::HistogramBuild {
            reason: err.to_string(),
        }
    })
}

fn summarize_histogram(hist: &Histogram<u64>) -> LatencySummary {
    if hist.is_empty() {
        return LatencySummary::default();
    }
    LatencySummary {
        count: hist.len(),
        min_us: hist.min(),
        max_us: hist.max(),
        mean_us: hist.mean(),
        p50_us: hist.value_at_quantile(0.50),
        p90_us: hist.value_at_quantile(0.90),
        p95_us: hist.value_at_quantile(0.95),
        p99_us: hist.value_at_quantile(0.99),
        p99_9_us: hist.value_at_quantile(0.999),
    }
}
