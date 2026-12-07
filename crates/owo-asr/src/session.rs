//! Progressive VAD-segmented clause commit engine (`ProgressiveAsrSession`) keeping
//! post-release ASR flush latency `< 100 ms` independent of total utterance length.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use owo_audio::{VadDecision, rms_safe};
use owo_core::SensitiveText;
use zeroize::Zeroizing;

use crate::error::{AsrError, AsrResult};
use crate::filter::{
    AcousticSummary, HallucinationFilter, HallucinationFilterConfig, PreAsrGateDecision,
};
use crate::types::{
    ASR_SAMPLE_RATE_HZ, AsrBackend, AsrMetrics, AsrRequest, AsrSegment, AsrTranscript,
    FilterDiagnosticFlag, HotwordHints, MAX_SEGMENT_SAMPLES, samples_to_duration_ms,
    zeroize_f32_vec,
};

/// Default inter-clause VAD silence pause trigger (`1_400 ms`, avoids splitting mid-sentence pauses).
pub const DEFAULT_CLAUSE_PAUSE_MS: u64 = 1_400;

/// Minimum allowed inter-clause VAD silence pause (`250 ms`).
pub const MIN_CLAUSE_PAUSE_MS: u64 = 250;

/// Maximum allowed inter-clause VAD silence pause (`5_000 ms`, matches `SpeakConfig.dictation.vad_pause_ms`).
pub const MAX_CLAUSE_PAUSE_MS: u64 = 5_000;

/// Default maximum active speech window before forced lowest-energy split (`10_000 ms`).
pub const DEFAULT_MAX_SPEECH_WINDOW_MS: u64 = 10_000;

/// Minimum allowed max speech window cap (`8_000 ms`).
pub const MIN_MAX_SPEECH_WINDOW_MS: u64 = 8_000;

/// Maximum allowed max speech window cap (`12_000 ms`).
pub const MAX_MAX_SPEECH_WINDOW_MS: u64 = 12_000;

/// Default tail window (`1_500 ms`) searched for the lowest-energy split frame on a max-window split.
pub const DEFAULT_SPLIT_SEARCH_WINDOW_MS: u64 = 1_500;

/// Rolling pre-speech onset lookback window (`200 ms` = `3_200` samples @ 16 kHz) prepended when
/// speech begins so soft plosive/fricative/aspirated word onsets are never clipped.
pub const DEFAULT_PRE_SPEECH_LOOKBACK_MS: u64 = 200;

/// Pre-speech lookback capacity in 16 kHz mono samples (`3_200` samples = `200 ms`).
const PRE_SPEECH_LOOKBACK_SAMPLES: usize =
    ((DEFAULT_PRE_SPEECH_LOOKBACK_MS as usize) * (ASR_SAMPLE_RATE_HZ as usize)) / 1_000;

/// Asymmetric VAD hysteresis speech-onset probability threshold (`0.42`).
pub const VAD_START_THRESHOLD: f32 = 0.42;

/// Asymmetric VAD hysteresis speech-continuation probability threshold (`0.30`).
pub const VAD_CONTINUE_THRESHOLD: f32 = 0.30;

/// Asymmetric VAD hysteresis hangover duration (`180 ms`) maintaining the lower continuation
/// threshold across brief voiceless stop-consonant closures and breaths.
pub const VAD_HANGOVER_MS: u64 = 180;

/// Trailing silence pad (`160 ms`) retained at the end of a pause-dispatched clause
/// so final plosive/fricative phonemes are never truncated.
pub const TRAILING_SILENCE_PAD_MS: u64 = 160;

/// Audio overlap (`320 ms`) preserved across `max_window_ms` forced splits so words straddling
/// the split boundary retain full acoustic context in both adjacent clauses.
pub const MAX_WINDOW_SPLIT_OVERLAP_MS: u64 = 320;

/// Maximum bounded queue depth of in-flight clauses awaiting serialized backend execution.
/// Once full, dispatching blocks `push_frame`, so a stalled backend caps queued audio instead
/// of growing it.
const MAX_IN_FLIGHT_CLAUSES: usize = 32;

/// Validated configuration for [`ProgressiveAsrSession`].
#[derive(Debug, Clone)]
pub struct ProgressiveConfig {
    /// Inter-clause silence pause threshold (`250..=5_000 ms`, default `1_400 ms`).
    pub pause_threshold_ms: u64,
    /// Maximum continuous speech window (`8_000..=12_000 ms`, default `10_000 ms`).
    pub max_window_ms: u64,
    /// Tail search window (`ms`) used to find the lowest-energy split boundary on max-window cap.
    pub split_search_window_ms: u64,
    /// Hallucination and silence filter thresholds.
    pub filter_config: HallucinationFilterConfig,
    /// Optional custom-vocabulary hints forwarded to every clause request.
    pub hotwords: Option<HotwordHints>,
    /// Optional BCP-47 language tag forwarded to every clause request.
    pub language_tag: Option<String>,
    /// Whether progressive chunk splitting is active (disables per-chunk ASR auto-punctuation).
    pub progressive_splitting: bool,
}

impl Default for ProgressiveConfig {
    fn default() -> Self {
        Self {
            pause_threshold_ms: DEFAULT_CLAUSE_PAUSE_MS,
            max_window_ms: DEFAULT_MAX_SPEECH_WINDOW_MS,
            split_search_window_ms: DEFAULT_SPLIT_SEARCH_WINDOW_MS,
            filter_config: HallucinationFilterConfig::default(),
            hotwords: None,
            language_tag: None,
            progressive_splitting: true,
        }
    }
}

impl ProgressiveConfig {
    /// Validates progressive session timing and filter parameters (`PROG-075`).
    ///
    /// Fails with [`AsrError::InvalidConfig`] when `pause_threshold_ms` or `max_window_ms` is
    /// out of range, or `split_search_window_ms` is not in `1..max_window_ms`; otherwise
    /// returns the filter config's own validation result.
    pub fn validate(&self) -> AsrResult<()> {
        if !(MIN_CLAUSE_PAUSE_MS..=MAX_CLAUSE_PAUSE_MS).contains(&self.pause_threshold_ms) {
            return Err(AsrError::InvalidConfig {
                field: "pause_threshold_ms",
                reason: format!(
                    "must be in {MIN_CLAUSE_PAUSE_MS}..={MAX_CLAUSE_PAUSE_MS} ms, got {}",
                    self.pause_threshold_ms
                ),
            });
        }
        if !(MIN_MAX_SPEECH_WINDOW_MS..=MAX_MAX_SPEECH_WINDOW_MS).contains(&self.max_window_ms) {
            return Err(AsrError::InvalidConfig {
                field: "max_window_ms",
                reason: format!(
                    "must be in {MIN_MAX_SPEECH_WINDOW_MS}..={MAX_MAX_SPEECH_WINDOW_MS} ms, got {}",
                    self.max_window_ms
                ),
            });
        }
        if self.split_search_window_ms == 0 || self.split_search_window_ms >= self.max_window_ms {
            return Err(AsrError::InvalidConfig {
                field: "split_search_window_ms",
                reason: format!(
                    "must be in 1..{} ms, got {}",
                    self.max_window_ms, self.split_search_window_ms
                ),
            });
        }
        self.filter_config.validate()?;
        Ok(())
    }
}

/// Non-PII snapshot of live progressive session progress.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionProgress {
    /// Total clauses dispatched asynchronously to the background worker so far.
    pub clauses_dispatched: usize,
    /// Total clauses completed and received back in sequence order so far.
    pub clauses_committed: usize,
    /// Total clauses gated/suppressed before ASR as silence or non-speech.
    pub clauses_suppressed: usize,
    /// Active buffered audio samples awaiting next clause boundary or `finalize()`.
    pub active_buffer_samples: usize,
}

/// Bookkeeping for one frame held in the open clause's `active_buffer`.
#[derive(Debug, Clone, Copy)]
struct FrameRecord {
    /// Exclusive end index of this frame in `active_buffer`; rebased whenever the buffer advances.
    end_sample: usize,
    /// Frame RMS, used to pick the lowest-energy split frame.
    rms: f32,
    /// Hysteresis-smoothed voiced decision; always `false` for frames drained from the lookback.
    is_speech: bool,
    /// Frame length in milliseconds.
    duration_ms: u64,
    /// Caller's host clock at the frame's first sample.
    host_time: u64,
}

/// An idle frame held in the pre-speech lookback ring until speech starts or it ages out.
struct LookbackFrame {
    /// The frame's PCM, zeroized on drop.
    samples: Zeroizing<Vec<f32>>,
    /// Frame RMS, carried into the [`FrameRecord`] when the frame moves into the clause.
    rms: f32,
    /// Frame length in milliseconds.
    duration_ms: u64,
    /// Caller's host clock at the frame's first sample; the clause start time if it leads.
    host_time: u64,
}

/// One dispatched clause queued for the background worker.
struct WorkerJob {
    /// Dispatch order; keys the committed map so stitching stays chronological.
    seq: u64,
    /// Clause start on the session's audio timeline, added to every returned timestamp.
    offset_ms: u64,
    /// The clause PCM and hints; the worker drops it right after inference.
    request: AsrRequest,
    /// Acoustic summary the worker's post-ASR filter checks the transcript against.
    acoustic: AcousticSummary,
    /// Whether this clause begins with audio overlap retained from a forced max-window split.
    overlap_with_prev: bool,
}

/// The worker's result for one [`WorkerJob`].
struct WorkerOutcome {
    /// The job's `seq`.
    seq: u64,
    /// The job's `offset_ms`.
    offset_ms: u64,
    /// Whether this clause began with audio overlap retained from a forced max-window split.
    overlap_with_prev: bool,
    /// The filtered transcript, or the backend's error.
    result: AsrResult<AsrTranscript>,
}

/// A successfully transcribed clause awaiting stitching in `finalize()`.
struct CompletedClause {
    /// Clause start on the session's audio timeline.
    offset_ms: u64,
    /// Whether this clause began with audio overlap retained from a forced max-window split.
    overlap_with_prev: bool,
    /// The filtered clause transcript, with clause-relative timestamps.
    transcript: AsrTranscript,
}

/// Streaming dictation session that overlaps background ASR on completed VAD clauses
/// while the user continues speaking, leaving only a short trailing tail for `finalize()`.
///
/// Every audio buffer it holds is zeroized on `finalize()`, `cancel()` or drop.
pub struct ProgressiveAsrSession {
    /// The validated configuration.
    config: ProgressiveConfig,
    /// Pre-ASR silence gate; a clone runs the post-ASR filter in the worker.
    filter: HallucinationFilter,
    /// Shared cancel flag; the worker checks it before and after every job.
    cancelled: Arc<AtomicBool>,
    /// Bounded job sender; `None` once closed, which ends the worker's receive loop.
    job_tx: Option<SyncSender<WorkerJob>>,
    /// Outcomes from the worker, in completion order.
    outcome_rx: Receiver<WorkerOutcome>,
    /// The worker thread; `None` once joined.
    worker_handle: Option<JoinHandle<()>>,

    /// PCM of the open clause, zeroized whenever it is cleared.
    active_buffer: Zeroizing<Vec<f32>>,
    /// One record per frame in `active_buffer`, in order.
    active_frames: Vec<FrameRecord>,
    /// The latest idle frames, trimmed to about `PRE_SPEECH_LOOKBACK_SAMPLES`, prepended on onset.
    pre_speech_lookback: VecDeque<LookbackFrame>,
    /// Sample total of `pre_speech_lookback`, cached so trimming needn't re-sum the ring; every
    /// push and pop must keep it in step.
    pre_speech_lookback_samples: usize,
    /// Whether a clause is open.
    in_speech: bool,
    /// Milliseconds left in which the lower continuation threshold still applies.
    hangover_remaining_ms: u64,
    /// Unvoiced milliseconds since the last voiced frame; drives the pause trigger.
    trailing_silence_ms: u64,
    /// Milliseconds of audio pushed so far, idle frames included: the session timeline.
    total_audio_ms: u64,
    /// Timeline offset of the open clause's first sample.
    clause_start_offset_ms: u64,
    /// Host clock at the open clause's first sample, passed to its [`AsrRequest`].
    clause_start_host_time: u64,
    /// Whether the open clause starts with overlap frames retained from a forced max-window split.
    active_starts_with_overlap: bool,

    /// Sequence number the next dispatched clause gets.
    next_seq: u64,
    /// Clauses sent to the worker.
    clauses_dispatched: usize,
    /// Clauses the pre-ASR gate suppressed as silence or non-speech.
    clauses_suppressed: usize,
    /// Deduplicated flags from suppressed clauses, merged into the final metrics.
    diagnostic_flags: Vec<FilterDiagnosticFlag>,
    /// Transcribed clauses keyed by sequence number.
    committed: BTreeMap<u64, CompletedClause>,
    /// The first worker error; later ones are dropped. Returned by the next `push_frame` or
    /// `finalize()`.
    first_worker_error: Option<AsrError>,
}

impl ProgressiveAsrSession {
    /// Starts a new progressive dictation session backed by a serialized worker thread.
    ///
    /// Spawns the `owo-asr-worker` thread, which owns `backend` from then on. Fails with the
    /// config's or filter's validation error, or [`AsrError::InferenceFailed`] if the thread
    /// cannot be spawned.
    pub fn start(backend: Box<dyn AsrBackend>, config: ProgressiveConfig) -> AsrResult<Self> {
        config.validate()?;
        let filter = HallucinationFilter::new(config.filter_config.clone())?;
        let worker_filter = filter.clone();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);

        let (job_tx, job_rx) = mpsc::sync_channel::<WorkerJob>(MAX_IN_FLIGHT_CLAUSES);
        let (outcome_tx, outcome_rx) = mpsc::channel::<WorkerOutcome>();

        let worker_handle = thread::Builder::new()
            .name("owo-asr-worker".to_owned())
            .spawn(move || {
                run_worker_loop(backend, worker_filter, worker_cancelled, job_rx, outcome_tx);
            })
            .map_err(|err| AsrError::InferenceFailed {
                backend: "progressive-session",
                detail: format!("failed to spawn ASR worker thread: {err}"),
            })?;

        let prealloc_samples = duration_ms_to_samples(
            config
                .max_window_ms
                .saturating_add(config.pause_threshold_ms)
                .saturating_add(512),
        )
        .min(MAX_SEGMENT_SAMPLES);

        Ok(Self {
            config,
            filter,
            cancelled,
            job_tx: Some(job_tx),
            outcome_rx,
            worker_handle: Some(worker_handle),
            active_buffer: Zeroizing::new(Vec::with_capacity(prealloc_samples)),
            active_frames: Vec::with_capacity(1_024),
            pre_speech_lookback: VecDeque::with_capacity(16),
            pre_speech_lookback_samples: 0,
            in_speech: false,
            hangover_remaining_ms: 0,
            trailing_silence_ms: 0,
            total_audio_ms: 0,
            clause_start_offset_ms: 0,
            clause_start_host_time: 0,
            active_starts_with_overlap: false,
            next_seq: 0,
            clauses_dispatched: 0,
            clauses_suppressed: 0,
            diagnostic_flags: Vec::new(),
            committed: BTreeMap::new(),
            first_worker_error: None,
        })
    }

    /// Returns the validated session configuration.
    #[must_use]
    pub fn config(&self) -> &ProgressiveConfig {
        &self.config
    }

    /// Streams a 16 kHz mono PCM frame and its [`VadDecision`] from `owo-audio`.
    ///
    /// Before speech starts, frames go into the pre-speech lookback ring. Asymmetric hysteresis
    /// then decides each frame's voicing, and a clause is dispatched to the worker when trailing
    /// silence reaches `pause_threshold_ms` (keeping [`TRAILING_SILENCE_PAD_MS`]), when the open
    /// clause reaches `max_window_ms` (split at the lowest-energy frame in the search tail,
    /// keeping [`MAX_WINDOW_SPLIT_OVERLAP_MS`] for the next clause), or before the buffer would
    /// pass `MAX_SEGMENT_SAMPLES`. Dispatch blocks while `MAX_IN_FLIGHT_CLAUSES` are queued.
    ///
    /// Fails with [`AsrError::InvalidAudio`] on an empty, oversized or non-finite frame, with
    /// the first error a worker clause returned, or with the dispatch error
    /// ([`AsrError::WorkerDisconnected`], [`AsrError::ArithmeticOverflow`], or the request's
    /// validation error).
    pub fn push_frame(
        &mut self,
        samples_16k: &[f32],
        vad: VadDecision,
        frame_start_host_time: u64,
    ) -> AsrResult<()> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(AsrError::Cancelled);
        }
        if samples_16k.is_empty() {
            return Err(AsrError::InvalidAudio {
                reason: "streaming frame must not be empty".to_owned(),
            });
        }
        if samples_16k.len() > MAX_SEGMENT_SAMPLES {
            return Err(AsrError::InvalidAudio {
                reason: format!(
                    "streaming frame length {} exceeds maximum {MAX_SEGMENT_SAMPLES}",
                    samples_16k.len()
                ),
            });
        }
        if let Some((index, sample)) = samples_16k.iter().enumerate().find(|(_, s)| !s.is_finite())
        {
            return Err(AsrError::InvalidAudio {
                reason: format!("non-finite sample {sample} at index {index}"),
            });
        }

        self.drain_ready_outcomes();
        if let Some(err) = self.first_worker_error.take() {
            return Err(err);
        }

        let frame_ms = samples_to_duration_ms(samples_16k.len());
        let frame_rms = rms_safe(samples_16k);

        let is_voiced = if !self.in_speech {
            let speech_started = vad.is_speech || vad.probability >= VAD_START_THRESHOLD;
            if !speech_started {
                self.push_lookback_frame(samples_16k, frame_rms, frame_ms, frame_start_host_time);
                self.total_audio_ms = self.total_audio_ms.saturating_add(frame_ms);
                return Ok(());
            }
            self.in_speech = true;
            self.trailing_silence_ms = 0;
            self.hangover_remaining_ms = VAD_HANGOVER_MS;
            let lookback_ms = samples_to_duration_ms(self.pre_speech_lookback_samples);
            self.clause_start_offset_ms = self.total_audio_ms.saturating_sub(lookback_ms);
            self.clause_start_host_time = self
                .pre_speech_lookback
                .front()
                .map_or(frame_start_host_time, |f| f.host_time);
            self.drain_lookback_into_active();
            true
        } else if self.hangover_remaining_ms > 0 {
            vad.is_speech || vad.probability >= VAD_CONTINUE_THRESHOLD
        } else {
            vad.is_speech || vad.probability >= VAD_START_THRESHOLD
        };

        // `AsrRequest::new` rejects clauses over `MAX_SEGMENT_SAMPLES`, so split before passing it.
        if self.active_buffer.len().saturating_add(samples_16k.len()) > MAX_SEGMENT_SAMPLES
            && !self.active_frames.is_empty()
        {
            let last_idx = self.active_frames.len() - 1;
            self.dispatch_clause_prefix(last_idx, true, 0)?;
            if is_voiced {
                self.in_speech = true;
                self.hangover_remaining_ms = VAD_HANGOVER_MS;
                self.clause_start_offset_ms = self.total_audio_ms;
                self.clause_start_host_time = frame_start_host_time;
            }
        }

        self.append_active_frame(
            samples_16k,
            frame_rms,
            is_voiced,
            frame_ms,
            frame_start_host_time,
        );
        self.total_audio_ms = self.total_audio_ms.saturating_add(frame_ms);

        if is_voiced {
            self.trailing_silence_ms = 0;
            self.hangover_remaining_ms = VAD_HANGOVER_MS;
        } else {
            self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(frame_ms);
            self.hangover_remaining_ms = self.hangover_remaining_ms.saturating_sub(frame_ms);
        }

        if self.trailing_silence_ms >= self.config.pause_threshold_ms {
            let cut_idx = self.frame_index_with_silence_pad();
            self.dispatch_clause_prefix(cut_idx, true, 0)?;
            return Ok(());
        }

        let active_ms = samples_to_duration_ms(self.active_buffer.len());
        if active_ms >= self.config.max_window_ms {
            let split_idx = self.find_lowest_energy_split_frame();
            self.dispatch_clause_prefix(split_idx, false, MAX_WINDOW_SPLIT_OVERLAP_MS)?;
        }

        Ok(())
    }

    /// Returns non-PII live progress counters after polling any completed worker outcomes.
    pub fn progress(&mut self) -> SessionProgress {
        self.drain_ready_outcomes();
        SessionProgress {
            clauses_dispatched: self.clauses_dispatched,
            clauses_committed: self.committed.len(),
            clauses_suppressed: self.clauses_suppressed,
            active_buffer_samples: self.active_buffer.len(),
        }
    }

    /// Polls any newly completed background ASR clauses and returns all committed
    /// `(sequence_id, text)` pairs in strict chronological order without consuming them,
    /// allowing live pause-triggered formatting while preserving full stitching in [`Self::finalize`].
    pub fn committed_clauses_snapshot(&mut self) -> Vec<(u64, String)> {
        self.drain_ready_outcomes();
        self.committed
            .iter()
            .filter_map(|(&seq, clause)| {
                let text = clause.transcript.full_text().expose().trim().to_owned();
                if text.is_empty() {
                    None
                } else {
                    Some((seq, text))
                }
            })
            .collect()
    }

    /// Flushes only the remaining trailing audio tail, awaits in-flight clauses in strict
    /// chronological sequence order, stitches boundaries, and zeroizes all scratch buffers.
    ///
    /// Fails with the first worker error, or with [`AsrError::InferenceFailed`] if the worker
    /// thread panicked; either way the committed clauses are cleared, never returned partially.
    pub fn finalize(mut self) -> AsrResult<AsrTranscript> {
        let finalize_start = Instant::now();

        if self.in_speech && !self.active_frames.is_empty() {
            let last_idx = self.active_frames.len() - 1;
            self.dispatch_clause_prefix(last_idx, true, 0)?;
        } else {
            self.clear_active_buffer();
        }
        self.clear_lookback();

        // Close job channel so the worker terminates cleanly after completing in-flight clauses.
        self.job_tx.take();

        while let Ok(outcome) = self.outcome_rx.recv() {
            self.record_outcome(outcome);
        }

        if let Some(handle) = self.worker_handle.take()
            && handle.join().is_err()
            && self.first_worker_error.is_none()
        {
            self.first_worker_error = Some(AsrError::InferenceFailed {
                backend: "progressive-session",
                detail: "ASR worker thread panicked before finishing in-flight clauses".to_owned(),
            });
        }

        if let Some(err) = self.first_worker_error.take() {
            self.committed.clear();
            return Err(err);
        }

        let finalize_ms = finalize_start.elapsed().as_secs_f64() * 1_000.0;
        let stitched = self.stitch_committed_clauses(finalize_ms);
        Ok(stitched)
    }

    /// Aborts any pending background work and zeroizes all audio and intermediate buffers.
    pub fn cancel(mut self) {
        self.abort_and_zeroize();
    }

    /// Appends an idle frame to the lookback ring, then drops the oldest frames while the rest
    /// still cover `PRE_SPEECH_LOOKBACK_SAMPLES`. A frame longer than that replaces the whole
    /// ring with its last `PRE_SPEECH_LOOKBACK_SAMPLES` samples.
    fn push_lookback_frame(
        &mut self,
        samples_16k: &[f32],
        rms: f32,
        duration_ms: u64,
        host_time: u64,
    ) {
        if samples_16k.len() > PRE_SPEECH_LOOKBACK_SAMPLES {
            self.clear_lookback();
            let tail = &samples_16k[samples_16k.len() - PRE_SPEECH_LOOKBACK_SAMPLES..];
            self.pre_speech_lookback.push_back(LookbackFrame {
                samples: Zeroizing::new(tail.to_vec()),
                rms: rms_safe(tail),
                duration_ms: samples_to_duration_ms(tail.len()),
                host_time,
            });
            self.pre_speech_lookback_samples = tail.len();
            return;
        }

        self.pre_speech_lookback.push_back(LookbackFrame {
            samples: Zeroizing::new(samples_16k.to_vec()),
            rms,
            duration_ms,
            host_time,
        });
        self.pre_speech_lookback_samples = self
            .pre_speech_lookback_samples
            .saturating_add(samples_16k.len());

        while self.pre_speech_lookback.len() > 1
            && let Some(front) = self.pre_speech_lookback.front()
            && self
                .pre_speech_lookback_samples
                .saturating_sub(front.samples.len())
                >= PRE_SPEECH_LOOKBACK_SAMPLES
        {
            if let Some(removed) = self.pre_speech_lookback.pop_front() {
                self.pre_speech_lookback_samples = self
                    .pre_speech_lookback_samples
                    .saturating_sub(removed.samples.len());
            }
        }
    }

    /// Moves every lookback frame, oldest first, into the open clause as an unvoiced frame,
    /// leaving the ring empty.
    fn drain_lookback_into_active(&mut self) {
        while let Some(frame) = self.pre_speech_lookback.pop_front() {
            self.pre_speech_lookback_samples = self
                .pre_speech_lookback_samples
                .saturating_sub(frame.samples.len());
            self.append_active_frame(
                &frame.samples,
                frame.rms,
                false,
                frame.duration_ms,
                frame.host_time,
            );
        }
        self.pre_speech_lookback_samples = 0;
    }

    /// Empties the lookback ring (its frames zeroize on drop) and resets its sample total.
    fn clear_lookback(&mut self) {
        self.pre_speech_lookback.clear();
        self.pre_speech_lookback_samples = 0;
    }

    /// Appends a frame's samples to `active_buffer` and records it, ending at the new length.
    fn append_active_frame(
        &mut self,
        samples_16k: &[f32],
        rms: f32,
        is_speech: bool,
        duration_ms: u64,
        host_time: u64,
    ) {
        self.active_buffer.extend_from_slice(samples_16k);
        self.active_frames.push(FrameRecord {
            end_sample: self.active_buffer.len(),
            rms,
            is_speech,
            duration_ms,
            host_time,
        });
    }

    /// Returns the index of the last frame a pause-dispatched clause keeps: the last voiced
    /// frame plus following silence frames up to and including the one that reaches
    /// [`TRAILING_SILENCE_PAD_MS`]. With no voiced frame it starts from the last frame; with
    /// no frames it returns `0`.
    fn frame_index_with_silence_pad(&self) -> usize {
        if self.active_frames.is_empty() {
            return 0;
        }
        let mut last_speech_idx = self.active_frames.len() - 1;
        for (idx, frame) in self.active_frames.iter().enumerate().rev() {
            if frame.is_speech {
                last_speech_idx = idx;
                break;
            }
        }
        let mut pad_ms = 0_u64;
        let mut cut_idx = last_speech_idx;
        for (idx, frame) in self
            .active_frames
            .iter()
            .enumerate()
            .skip(last_speech_idx + 1)
        {
            pad_ms = pad_ms.saturating_add(frame.duration_ms);
            cut_idx = idx;
            if pad_ms >= TRAILING_SILENCE_PAD_MS {
                break;
            }
        }
        cut_idx
    }

    /// Returns the index of the last frame a max-window split keeps in the dispatched clause.
    ///
    /// Searches the trailing `split_search_window_ms` of frames, so both sides keep audio:
    /// never frame `0`, and the last frame only when it alone fills the window or there are
    /// just two. Picks the lowest-RMS unvoiced frame there, else the lowest-RMS frame.
    /// Returns `0` for one frame or none.
    fn find_lowest_energy_split_frame(&self) -> usize {
        let len = self.active_frames.len();
        if len <= 1 {
            return 0;
        }

        let mut window_ms = 0_u64;
        let mut start_idx = len - 1;
        for (idx, frame) in self.active_frames.iter().enumerate().skip(1).rev() {
            window_ms = window_ms.saturating_add(frame.duration_ms);
            start_idx = idx;
            if window_ms >= self.config.split_search_window_ms {
                break;
            }
        }

        let end_inclusive = (len - 2).max(start_idx);
        let mut best_non_speech: Option<(usize, f32)> = None;
        let mut best_overall: (usize, f32) = (end_inclusive, f32::INFINITY);

        for (idx, &frame) in self
            .active_frames
            .iter()
            .enumerate()
            .take(end_inclusive + 1)
            .skip(start_idx)
        {
            if !frame.is_speech {
                match best_non_speech {
                    None => best_non_speech = Some((idx, frame.rms)),
                    Some((_, best_rms)) if frame.rms < best_rms => {
                        best_non_speech = Some((idx, frame.rms));
                    }
                    _ => {}
                }
            }
            if frame.rms < best_overall.1 {
                best_overall = (idx, frame.rms);
            }
        }

        best_non_speech.map_or(best_overall.0, |(idx, _)| idx)
    }

    /// Cuts frames `..=cut_frame_idx` (clamped to the last frame) into a clause, gates it, and
    /// queues it for the worker.
    ///
    /// With `reset_all`, or a cut at the last frame, the open clause closes and any frames
    /// after the cut seed the lookback ring. Otherwise the buffer advances to keep the frames
    /// after the cut plus `overlap_ms` of frames before it (never frame `0`), and the clause
    /// start and hysteresis state are recomputed from what remains. A clause the pre-ASR gate
    /// suppresses is counted, its flag recorded and its PCM zeroized, and the call returns `Ok`.
    /// Blocks while `MAX_IN_FLIGHT_CLAUSES` are queued.
    ///
    /// The buffer advances before the request is built, so on error the clause audio is
    /// dropped (zeroized). Fails with the request's validation error,
    /// [`AsrError::ArithmeticOverflow`] when sequence numbers run out, or
    /// [`AsrError::WorkerDisconnected`] when the job channel is closed.
    fn dispatch_clause_prefix(
        &mut self,
        cut_frame_idx: usize,
        reset_all: bool,
        overlap_ms: u64,
    ) -> AsrResult<()> {
        if self.active_frames.is_empty() {
            self.clear_active_buffer();
            return Ok(());
        }
        let clamped_idx = cut_frame_idx.min(self.active_frames.len() - 1);
        let split_sample = self.active_frames[clamped_idx].end_sample;

        let clause_frames = &self.active_frames[..=clamped_idx];
        let total_frames = clause_frames.len();
        let speech_frames = clause_frames.iter().filter(|f| f.is_speech).count();
        let speech_duration_ms: u64 = clause_frames
            .iter()
            .filter(|f| f.is_speech)
            .map(|f| f.duration_ms)
            .sum();

        let slice = &self.active_buffer[..split_sample];
        let voiced_rms = compute_voiced_rms(slice, clause_frames);
        let acoustic = AcousticSummary::from_samples_with_voiced_rms(
            slice,
            voiced_rms,
            total_frames,
            speech_frames,
            speech_duration_ms,
        );
        let clause_offset_ms = self.clause_start_offset_ms;
        let clause_host_time = self.clause_start_host_time;
        let clause_overlap_with_prev = self.active_starts_with_overlap;

        let mut dispatch_payload = Zeroizing::new(slice.to_vec());

        // Advance/zeroize active buffer before blocking on channel send so memory stays bounded.
        if reset_all || clamped_idx + 1 >= self.active_frames.len() {
            // Seed the rolling pre-speech onset lookback ring with any post-cut silence frames
            // already observed after the pause pad so the next clause retains onset context.
            self.clear_lookback();
            if clamped_idx + 1 < self.active_frames.len() {
                let mut prev_end = split_sample;
                let tail_frames: Vec<(usize, usize, f32, u64, u64)> = self
                    .active_frames
                    .iter()
                    .skip(clamped_idx + 1)
                    .map(|f| {
                        let start = prev_end;
                        prev_end = f.end_sample;
                        (start, f.end_sample, f.rms, f.duration_ms, f.host_time)
                    })
                    .collect();
                for (start, end, rms, duration_ms, host_time) in tail_frames {
                    if end > start && end <= self.active_buffer.len() {
                        let frame_pcm = self.active_buffer[start..end].to_vec();
                        self.push_lookback_frame(&frame_pcm, rms, duration_ms, host_time);
                    }
                }
            }
            self.clear_active_buffer();
        } else {
            let mut keep_start_idx = clamped_idx + 1;
            if overlap_ms > 0 {
                let mut retained_ms = 0_u64;
                for idx in (1..=clamped_idx).rev() {
                    keep_start_idx = idx;
                    retained_ms = retained_ms.saturating_add(self.active_frames[idx].duration_ms);
                    if retained_ms >= overlap_ms {
                        break;
                    }
                }
            }
            let keep_start_sample = if keep_start_idx == 0 {
                0
            } else {
                self.active_frames[keep_start_idx - 1].end_sample
            };
            let rem_start_frame = self.active_frames[keep_start_idx];
            let advanced_ms = samples_to_duration_ms(keep_start_sample);
            self.clause_start_offset_ms = self.clause_start_offset_ms.saturating_add(advanced_ms);
            self.clause_start_host_time = rem_start_frame.host_time;

            let total_len = self.active_buffer.len();
            let rem_len = total_len - keep_start_sample;
            self.active_buffer
                .copy_within(keep_start_sample..total_len, 0);
            for slot in &mut self.active_buffer[rem_len..total_len] {
                *slot = 0.0;
            }
            self.active_buffer.truncate(rem_len);

            let mut next_frames = Vec::with_capacity(self.active_frames.len() - keep_start_idx);
            for frame in self.active_frames.iter().skip(keep_start_idx) {
                next_frames.push(FrameRecord {
                    end_sample: frame.end_sample - keep_start_sample,
                    ..*frame
                });
            }
            self.active_frames = next_frames;
            self.active_starts_with_overlap = keep_start_idx <= clamped_idx;
            self.trailing_silence_ms = compute_trailing_silence_ms(&self.active_frames);
            self.in_speech = self.active_frames.iter().any(|f| f.is_speech);
            self.hangover_remaining_ms = if self.in_speech {
                VAD_HANGOVER_MS.saturating_sub(self.trailing_silence_ms)
            } else {
                0
            };
        }

        match self.filter.check_pre_asr(&acoustic) {
            PreAsrGateDecision::Suppress(flag) => {
                self.active_starts_with_overlap = false;
                self.clauses_suppressed = self.clauses_suppressed.saturating_add(1);
                if !self.diagnostic_flags.contains(&flag) {
                    self.diagnostic_flags.push(flag);
                }
                zeroize_f32_vec(&mut dispatch_payload);
                return Ok(());
            }
            PreAsrGateDecision::Allow => {}
        }

        let owned_pcm = std::mem::take(&mut *dispatch_payload);
        let request = AsrRequest::new(
            owned_pcm,
            self.config.hotwords.clone(),
            self.config.language_tag.clone(),
            clause_host_time,
        )?
        .with_progressive_chunk(self.config.progressive_splitting);

        let seq = self.next_seq;
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or(AsrError::ArithmeticOverflow {
                context: "progressive clause sequence number",
            })?;

        let tx = self.job_tx.as_ref().ok_or(AsrError::WorkerDisconnected)?;
        tx.send(WorkerJob {
            seq,
            offset_ms: clause_offset_ms,
            request,
            acoustic,
            overlap_with_prev: clause_overlap_with_prev,
        })
        .map_err(|_| AsrError::WorkerDisconnected)?;
        self.clauses_dispatched = self.clauses_dispatched.saturating_add(1);
        Ok(())
    }

    /// Records every worker outcome already waiting, without blocking.
    fn drain_ready_outcomes(&mut self) {
        while let Ok(outcome) = self.outcome_rx.try_recv() {
            self.record_outcome(outcome);
        }
    }

    /// Commits a transcribed clause under its sequence number, or keeps its error if it is
    /// the first one.
    fn record_outcome(&mut self, outcome: WorkerOutcome) {
        match outcome.result {
            Ok(transcript) => {
                self.committed.insert(
                    outcome.seq,
                    CompletedClause {
                        offset_ms: outcome.offset_ms,
                        overlap_with_prev: outcome.overlap_with_prev,
                        transcript,
                    },
                );
            }
            Err(err) => {
                if self.first_worker_error.is_none() {
                    self.first_worker_error = Some(err);
                }
            }
        }
    }

    /// Stitches the committed clauses, in sequence order, into one transcript.
    ///
    /// Shifts each clause's timestamps by its offset and clamps them so segments and words
    /// never step back in time, drops blank segments, sums the metrics and merges
    /// deduplicated diagnostic flags. Leaves `committed` and `diagnostic_flags` empty.
    fn stitch_committed_clauses(&mut self, finalize_ms: f64) -> AsrTranscript {
        let mut segments: Vec<AsrSegment> = Vec::new();
        let mut total_audio_ms = 0_u64;
        let mut total_inference_ms = 0.0_f64;
        let mut total_suppressed = self.clauses_suppressed;
        let mut flags = std::mem::take(&mut self.diagnostic_flags);
        let mut cursor_ms = 0_u64;

        let committed = std::mem::take(&mut self.committed);
        let mut prev_clause_emitted = false;
        for (_, mut clause) in committed {
            total_audio_ms =
                total_audio_ms.saturating_add(clause.transcript.metrics.audio_duration_ms);
            total_inference_ms += clause.transcript.metrics.inference_ms;
            total_suppressed =
                total_suppressed.saturating_add(clause.transcript.metrics.clauses_suppressed);
            for flag in clause.transcript.metrics.diagnostic_flags.drain(..) {
                if !flags.contains(&flag) {
                    flags.push(flag);
                }
            }

            let base_offset = clause.offset_ms;
            let mut check_overlap = clause.overlap_with_prev && prev_clause_emitted;
            let mut clause_emitted = false;
            for mut seg in clause.transcript.segments.drain(..) {
                if seg.text.expose().trim().is_empty() {
                    continue;
                }
                if check_overlap {
                    check_overlap = false;
                    if let Some(prev_seg) = segments.last() {
                        let k = overlap_word_count(prev_seg.text.expose(), seg.text.expose());
                        if k > 0 {
                            let remaining: Vec<&str> =
                                seg.text.expose().split_whitespace().skip(k).collect();
                            if remaining.is_empty()
                                || !remaining
                                    .iter()
                                    .any(|w| w.chars().any(char::is_alphanumeric))
                            {
                                continue;
                            }
                            seg.text = SensitiveText::new(remaining.join(" "));
                            if seg.words.len() >= k {
                                seg.words.drain(..k);
                            } else {
                                seg.words.clear();
                            }
                        }
                    }
                }
                let shifted_start = base_offset.saturating_add(seg.start_ms).max(cursor_ms);
                let shifted_end = base_offset.saturating_add(seg.end_ms).max(shifted_start);
                let mut word_cursor = shifted_start;
                for word in &mut seg.words {
                    let w_start = base_offset.saturating_add(word.start_ms).max(word_cursor);
                    let w_end = base_offset.saturating_add(word.end_ms).max(w_start);
                    word.start_ms = w_start;
                    word.end_ms = w_end;
                    word_cursor = w_end;
                }
                seg.start_ms = shifted_start;
                seg.end_ms = shifted_end.max(word_cursor);
                cursor_ms = seg.end_ms;
                segments.push(seg);
                clause_emitted = true;
            }
            prev_clause_emitted = clause_emitted;
        }

        let metrics = AsrMetrics {
            audio_duration_ms: total_audio_ms,
            inference_ms: total_inference_ms,
            rtfx: AsrMetrics::compute_rtfx(total_audio_ms, total_inference_ms),
            clauses_dispatched: self.clauses_dispatched,
            clauses_suppressed: total_suppressed,
            finalize_ms,
            diagnostic_flags: flags,
        };

        AsrTranscript { segments, metrics }
    }

    /// Closes the open clause: zeroizes `active_buffer`, drops its frame records and resets
    /// the speech and hysteresis state. The lookback ring is left alone.
    fn clear_active_buffer(&mut self) {
        zeroize_f32_vec(&mut self.active_buffer);
        self.active_frames.clear();
        self.in_speech = false;
        self.active_starts_with_overlap = false;
        self.hangover_remaining_ms = 0;
        self.trailing_silence_ms = 0;
    }

    /// Signals cancellation, closes the job channel, joins the worker, and zeroizes every
    /// audio and transcript buffer. Runs from `cancel()` and `Drop`, so it cannot fail: a
    /// worker panic is logged to stderr and zeroizing still happens.
    fn abort_and_zeroize(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.job_tx.take();
        if let Some(handle) = self.worker_handle.take()
            && handle.join().is_err()
        {
            eprintln!("owo-asr: ASR worker thread panicked while aborting session");
        }
        self.clear_active_buffer();
        self.clear_lookback();
        self.committed.clear();
        self.diagnostic_flags.clear();
    }
}

impl Drop for ProgressiveAsrSession {
    fn drop(&mut self) {
        self.abort_and_zeroize();
    }
}

/// The worker thread's body: transcribes jobs one at a time in queue order, runs the post-ASR
/// filter, and sends each outcome back, backend errors included.
///
/// Stops when the job channel closes, when `cancelled` is set before or after a job (that
/// job's outcome is dropped), or when the outcome receiver is gone.
fn run_worker_loop(
    mut backend: Box<dyn AsrBackend>,
    filter: HallucinationFilter,
    cancelled: Arc<AtomicBool>,
    job_rx: Receiver<WorkerJob>,
    outcome_tx: mpsc::Sender<WorkerOutcome>,
) {
    while let Ok(job) = job_rx.recv() {
        if cancelled.load(Ordering::Acquire) {
            drop(job);
            break;
        }
        let result = backend
            .transcribe_segment(&job.request)
            .map(|raw| filter.filter_transcript(raw, &job.acoustic));

        // Explicitly drop request PCM immediately after inference so audio is zeroized promptly.
        drop(job.request);

        if cancelled.load(Ordering::Acquire) {
            break;
        }
        if outcome_tx
            .send(WorkerOutcome {
                seq: job.seq,
                offset_ms: job.offset_ms,
                overlap_with_prev: job.overlap_with_prev,
                result,
            })
            .is_err()
        {
            break;
        }
    }
}

/// Returns the RMS of the samples in `slice` that fall in voiced `frames`, skipping
/// non-finite samples; `0.0` when there are none.
fn compute_voiced_rms(slice: &[f32], frames: &[FrameRecord]) -> f32 {
    let mut sum_sq = 0.0_f64;
    let mut voiced_samples = 0_usize;
    let mut start = 0_usize;
    for frame in frames {
        let end = frame.end_sample.min(slice.len());
        if frame.is_speech && end > start {
            for &sample in &slice[start..end] {
                if sample.is_finite() {
                    let s = f64::from(sample);
                    sum_sq += s * s;
                    voiced_samples += 1;
                }
            }
        }
        start = end;
    }
    if voiced_samples == 0 {
        0.0
    } else {
        (sum_sq / (voiced_samples as f64)).sqrt() as f32
    }
}

/// Returns the total duration of the unvoiced frames after the last voiced one.
fn compute_trailing_silence_ms(frames: &[FrameRecord]) -> u64 {
    let mut ms = 0_u64;
    for frame in frames.iter().rev() {
        if frame.is_speech {
            break;
        }
        ms = ms.saturating_add(frame.duration_ms);
    }
    ms
}

/// Converts milliseconds to 16 kHz sample counts, saturating at `MAX_SEGMENT_SAMPLES` if the
/// count does not fit in `usize`.
fn duration_ms_to_samples(ms: u64) -> usize {
    let samples = (u128::from(ms) * u128::from(ASR_SAMPLE_RATE_HZ)) / 1_000;
    usize::try_from(samples).unwrap_or(MAX_SEGMENT_SAMPLES)
}

/// Compares two whitespace-separated tokens after trimming edge punctuation, case-insensitively,
/// rejecting empty trimmed tokens without heap allocation.
fn boundary_words_match(a: &str, b: &str) -> bool {
    let a = a.trim_matches(|c: char| !c.is_alphanumeric());
    let b = b.trim_matches(|c: char| !c.is_alphanumeric());
    !a.is_empty()
        && !b.is_empty()
        && a.chars()
            .flat_map(char::to_lowercase)
            .eq(b.chars().flat_map(char::to_lowercase))
}

/// Returns the largest `1..=3` word suffix/prefix overlap between `prev_text` and `next_text`
/// using zero-allocation case-insensitive, edge-punctuation-trimmed word comparison, or `0`.
fn overlap_word_count(prev_text: &str, next_text: &str) -> usize {
    let mut prev_tail = [""; 3];
    let mut prev_len = 0_usize;
    for tok in prev_text.split_whitespace().rev().take(3) {
        prev_tail[prev_len] = tok;
        prev_len += 1;
    }
    prev_tail[..prev_len].reverse();

    let mut next_head = [""; 3];
    let mut next_len = 0_usize;
    for tok in next_text.split_whitespace().take(3) {
        next_head[next_len] = tok;
        next_len += 1;
    }

    let max_k = prev_len.min(next_len);
    for k in (1..=max_k).rev() {
        let suffix = &prev_tail[prev_len - k..prev_len];
        let prefix = &next_head[..k];
        if suffix
            .iter()
            .zip(prefix.iter())
            .all(|(a, b)| boundary_words_match(a, b))
        {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::sync::mpsc::{Receiver, RecvError, Sender, TryRecvError};
    use std::time::Duration;

    use owo_audio::VAD_FRAME_SAMPLES;

    use super::*;

    /// Backend that reports each call on `entered`, then blocks until the test drops the gate.
    struct GatedBackend {
        /// Signalled once per call, before the call blocks.
        entered: Sender<()>,
        /// Never carries a value; every call returns once the test drops the sender.
        gate: Receiver<Infallible>,
    }

    impl AsrBackend for GatedBackend {
        fn transcribe_segment(&mut self, _request: &AsrRequest) -> AsrResult<AsrTranscript> {
            self.entered
                .send(())
                .map_err(|_| AsrError::WorkerDisconnected)?;
            let Err(RecvError) = self.gate.recv();
            Ok(AsrTranscript::empty(AsrMetrics::default()))
        }
        fn supports_hotwords(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &'static str {
            "gated"
        }
    }

    /// Wraps a test failure message in [`AsrError::InferenceFailed`] so the test can return it.
    fn test_failure(detail: &str) -> AsrError {
        AsrError::InferenceFailed {
            backend: "gated",
            detail: detail.to_owned(),
        }
    }

    /// Pushes `frames` VAD frames of constant voiced (`0.2`, probability `0.92`) or silent
    /// (`0.0`, probability `0.02`) audio, advancing `host_time` by 16 ms in nanoseconds per
    /// frame. Returns the first `push_frame` error.
    fn push_frames(
        session: &mut ProgressiveAsrSession,
        frames: usize,
        is_speech: bool,
        host_time: &mut u64,
    ) -> AsrResult<()> {
        let (sample, probability) = if is_speech { (0.2, 0.92) } else { (0.0, 0.02) };
        let frame = vec![sample; VAD_FRAME_SAMPLES];
        for _ in 0..frames {
            session.push_frame(
                &frame,
                VadDecision {
                    is_speech,
                    probability,
                },
                *host_time,
            )?;
            *host_time += 16_000_000;
        }
        Ok(())
    }

    /// Deterministic twin of the ignored `cancel_aborts_queued_clauses_cleanly_without_hanging`
    /// wall-clock gate in `tests/progressive_session_tests.rs`: clause 0 is held in flight with
    /// 4 clauses queued behind it, so the worker's flag checks decide the outcome, not the clock.
    #[test]
    fn cancel_never_transcribes_clauses_queued_behind_the_in_flight_one() -> AsrResult<()> {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (gate_tx, gate_rx) = mpsc::channel::<Infallible>();
        let mut session = ProgressiveAsrSession::start(
            Box::new(GatedBackend {
                entered: entered_tx,
                gate: gate_rx,
            }),
            ProgressiveConfig::default(),
        )?;
        // Rebound so it drops before `session` on an early return; Drop joins the gated worker.
        let gate_tx = gate_tx;
        let mut host_time = 0_u64;
        for _ in 0..5 {
            push_frames(&mut session, 38, true, &mut host_time)?;
            push_frames(&mut session, 88, false, &mut host_time)?;
        }
        assert_eq!(session.clauses_dispatched, 5);

        // Hang guard only: the worker takes clause 0 at once, so 10 s means a deadlock.
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| test_failure("worker never took clause 0 within the 10 s hang guard"))?;
        assert_eq!(entered_rx.try_recv(), Err(TryRecvError::Empty));

        // cancel() joins the gated worker, so it runs on its own thread and the gate opens only
        // once cancel() has set the flag; the 10 s deadline is a hang guard only.
        let cancelled = Arc::clone(&session.cancelled);
        let canceller = thread::spawn(move || session.cancel());
        let deadline = Instant::now() + Duration::from_secs(10);
        while !cancelled.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                return Err(test_failure("cancel() never set its flag"));
            }
            thread::yield_now();
        }
        drop(gate_tx);
        canceller
            .join()
            .map_err(|_| test_failure("cancel() panicked"))?;

        assert_eq!(
            entered_rx.try_recv(),
            Err(TryRecvError::Disconnected),
            "cancel() must skip every queued clause and join the worker, dropping the backend"
        );
        Ok(())
    }
}
