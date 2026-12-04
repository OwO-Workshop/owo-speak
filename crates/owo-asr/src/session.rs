//! Progressive VAD-segmented clause commit engine (`ProgressiveAsrSession`) keeping
//! post-release ASR flush latency `< 100 ms` independent of total utterance length.

use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use owo_audio::{VadDecision, rms_safe};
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

/// Default inter-clause VAD silence pause trigger (`250 ms`).
pub const DEFAULT_CLAUSE_PAUSE_MS: u64 = 250;

/// Minimum allowed inter-clause VAD silence pause (`250 ms`).
pub const MIN_CLAUSE_PAUSE_MS: u64 = 250;

/// Maximum allowed inter-clause VAD silence pause (`320 ms`).
pub const MAX_CLAUSE_PAUSE_MS: u64 = 320;

/// Default maximum active speech window before forced lowest-energy split (`10_000 ms`).
pub const DEFAULT_MAX_SPEECH_WINDOW_MS: u64 = 10_000;

/// Minimum allowed max speech window cap (`8_000 ms`).
pub const MIN_MAX_SPEECH_WINDOW_MS: u64 = 8_000;

/// Maximum allowed max speech window cap (`12_000 ms`).
pub const MAX_MAX_SPEECH_WINDOW_MS: u64 = 12_000;

/// Default tail window (`1_500 ms`) searched for the lowest-energy split frame when capping at 10 s.
pub const DEFAULT_SPLIT_SEARCH_WINDOW_MS: u64 = 1_500;

/// Small trailing silence pad (`64 ms`) retained at the end of a pause-dispatched clause
/// so final plosive/fricative phonemes are never truncated.
const TRAILING_SILENCE_PAD_MS: u64 = 64;

/// Maximum bounded queue depth of in-flight clauses awaiting serialized backend execution.
const MAX_IN_FLIGHT_CLAUSES: usize = 32;

/// Validated configuration for [`ProgressiveAsrSession`].
#[derive(Debug, Clone)]
pub struct ProgressiveConfig {
    /// Inter-clause silence pause threshold (`250..=320 ms`, default `250 ms`).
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
        }
    }
}

impl ProgressiveConfig {
    /// Validates progressive session timing and filter parameters (`PROG-075`).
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

#[derive(Debug, Clone, Copy)]
struct FrameRecord {
    end_sample: usize,
    rms: f32,
    is_speech: bool,
    duration_ms: u64,
    host_time: u64,
}

struct WorkerJob {
    seq: u64,
    offset_ms: u64,
    request: AsrRequest,
    acoustic: AcousticSummary,
}

struct WorkerOutcome {
    seq: u64,
    offset_ms: u64,
    result: AsrResult<AsrTranscript>,
}

struct CompletedClause {
    offset_ms: u64,
    transcript: AsrTranscript,
}

/// Streaming dictation session that overlaps background ASR on completed VAD clauses
/// while the user continues speaking, leaving only a short trailing tail for `finalize()`.
pub struct ProgressiveAsrSession {
    config: ProgressiveConfig,
    filter: HallucinationFilter,
    cancelled: Arc<AtomicBool>,
    job_tx: Option<SyncSender<WorkerJob>>,
    outcome_rx: Receiver<WorkerOutcome>,
    worker_handle: Option<JoinHandle<()>>,

    active_buffer: Zeroizing<Vec<f32>>,
    active_frames: Vec<FrameRecord>,
    in_speech: bool,
    trailing_silence_ms: u64,
    total_audio_ms: u64,
    clause_start_offset_ms: u64,
    clause_start_host_time: u64,

    next_seq: u64,
    clauses_dispatched: usize,
    clauses_suppressed: usize,
    diagnostic_flags: Vec<FilterDiagnosticFlag>,
    committed: BTreeMap<u64, CompletedClause>,
    first_worker_error: Option<AsrError>,
}

impl ProgressiveAsrSession {
    /// Starts a new progressive dictation session backed by a serialized worker thread.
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
            in_speech: false,
            trailing_silence_ms: 0,
            total_audio_ms: 0,
            clause_start_offset_ms: 0,
            clause_start_host_time: 0,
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

        if !self.in_speech {
            if vad.is_speech {
                self.in_speech = true;
                self.clause_start_offset_ms = self.total_audio_ms;
                self.clause_start_host_time = frame_start_host_time;
                self.trailing_silence_ms = 0;
                self.append_active_frame(
                    samples_16k,
                    frame_rms,
                    true,
                    frame_ms,
                    frame_start_host_time,
                );
            }
            self.total_audio_ms = self.total_audio_ms.saturating_add(frame_ms);
            return Ok(());
        }

        // Never allow `active_buffer` to exceed `MAX_SEGMENT_SAMPLES` before splitting.
        if self.active_buffer.len().saturating_add(samples_16k.len()) > MAX_SEGMENT_SAMPLES
            && !self.active_frames.is_empty()
        {
            let last_idx = self.active_frames.len() - 1;
            self.dispatch_clause_prefix(last_idx, true)?;
            if vad.is_speech {
                self.in_speech = true;
                self.clause_start_offset_ms = self.total_audio_ms;
                self.clause_start_host_time = frame_start_host_time;
            }
        }

        self.append_active_frame(
            samples_16k,
            frame_rms,
            vad.is_speech,
            frame_ms,
            frame_start_host_time,
        );
        self.total_audio_ms = self.total_audio_ms.saturating_add(frame_ms);

        if vad.is_speech {
            self.trailing_silence_ms = 0;
        } else {
            self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(frame_ms);
        }

        // Trigger 1: Inter-clause VAD silence pause >= pause_threshold_ms (250-320 ms).
        if self.trailing_silence_ms >= self.config.pause_threshold_ms {
            let cut_idx = self.frame_index_with_silence_pad();
            self.dispatch_clause_prefix(cut_idx, true)?;
            return Ok(());
        }

        // Trigger 2: Continuous active speech reached max_window_ms (8-12 s);
        // split cleanly at the lowest-energy frame boundary in the search tail.
        let active_ms = samples_to_duration_ms(self.active_buffer.len());
        if active_ms >= self.config.max_window_ms {
            let split_idx = self.find_lowest_energy_split_frame();
            self.dispatch_clause_prefix(split_idx, false)?;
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
    pub fn finalize(mut self) -> AsrResult<AsrTranscript> {
        let finalize_start = Instant::now();

        if self.in_speech && !self.active_frames.is_empty() {
            let last_idx = self.active_frames.len() - 1;
            self.dispatch_clause_prefix(last_idx, true)?;
        } else {
            self.clear_active_buffer();
        }

        // Close job channel so the worker terminates cleanly after completing in-flight clauses.
        self.job_tx.take();

        while let Ok(outcome) = self.outcome_rx.recv() {
            self.record_outcome(outcome);
        }

        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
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
        // Keep up to TRAILING_SILENCE_PAD_MS of trailing silence frames after last speech frame.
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

    fn find_lowest_energy_split_frame(&self) -> usize {
        let len = self.active_frames.len();
        if len <= 1 {
            return 0;
        }

        // Walk backwards across the configured search window (default 1.5 s), ensuring we keep
        // at least one frame on the left and leave remainder frames on the right when possible.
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

    fn dispatch_clause_prefix(&mut self, cut_frame_idx: usize, reset_all: bool) -> AsrResult<()> {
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
        let acoustic =
            AcousticSummary::from_samples(slice, total_frames, speech_frames, speech_duration_ms);
        let clause_offset_ms = self.clause_start_offset_ms;
        let clause_host_time = self.clause_start_host_time;

        let mut dispatch_payload = Zeroizing::new(slice.to_vec());

        // Advance/zeroize active buffer before blocking on channel send so memory stays bounded.
        if reset_all || clamped_idx + 1 >= self.active_frames.len() {
            self.clear_active_buffer();
        } else {
            let rem_start_frame = self.active_frames[clamped_idx + 1];
            let dispatched_ms = samples_to_duration_ms(split_sample);
            self.clause_start_offset_ms = self.clause_start_offset_ms.saturating_add(dispatched_ms);
            self.clause_start_host_time = rem_start_frame.host_time;

            let total_len = self.active_buffer.len();
            let rem_len = total_len - split_sample;
            self.active_buffer.copy_within(split_sample..total_len, 0);
            for slot in &mut self.active_buffer[rem_len..total_len] {
                *slot = 0.0;
            }
            self.active_buffer.truncate(rem_len);

            let mut next_frames = Vec::with_capacity(self.active_frames.len() - (clamped_idx + 1));
            for frame in self.active_frames.iter().skip(clamped_idx + 1) {
                next_frames.push(FrameRecord {
                    end_sample: frame.end_sample - split_sample,
                    ..*frame
                });
            }
            self.active_frames = next_frames;
            self.trailing_silence_ms = compute_trailing_silence_ms(&self.active_frames);
            self.in_speech = self.active_frames.iter().any(|f| f.is_speech);
        }

        match self.filter.check_pre_asr(&acoustic) {
            PreAsrGateDecision::Suppress(flag) => {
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
        )?;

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
        })
        .map_err(|_| AsrError::WorkerDisconnected)?;
        self.clauses_dispatched = self.clauses_dispatched.saturating_add(1);
        Ok(())
    }

    fn drain_ready_outcomes(&mut self) {
        while let Ok(outcome) = self.outcome_rx.try_recv() {
            self.record_outcome(outcome);
        }
    }

    fn record_outcome(&mut self, outcome: WorkerOutcome) {
        match outcome.result {
            Ok(transcript) => {
                self.committed.insert(
                    outcome.seq,
                    CompletedClause {
                        offset_ms: outcome.offset_ms,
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

    fn stitch_committed_clauses(&mut self, finalize_ms: f64) -> AsrTranscript {
        let mut segments: Vec<AsrSegment> = Vec::new();
        let mut total_audio_ms = 0_u64;
        let mut total_inference_ms = 0.0_f64;
        let mut total_suppressed = self.clauses_suppressed;
        let mut flags = std::mem::take(&mut self.diagnostic_flags);
        let mut cursor_ms = 0_u64;

        let committed = std::mem::take(&mut self.committed);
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
            for mut seg in clause.transcript.segments.drain(..) {
                if seg.text.expose().trim().is_empty() {
                    continue;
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
            }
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

    fn clear_active_buffer(&mut self) {
        zeroize_f32_vec(&mut self.active_buffer);
        self.active_frames.clear();
        self.in_speech = false;
        self.trailing_silence_ms = 0;
    }

    fn abort_and_zeroize(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.job_tx.take();
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.clear_active_buffer();
        self.committed.clear();
        self.diagnostic_flags.clear();
    }
}

impl Drop for ProgressiveAsrSession {
    fn drop(&mut self) {
        self.abort_and_zeroize();
    }
}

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
                result,
            })
            .is_err()
        {
            break;
        }
    }
}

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

fn duration_ms_to_samples(ms: u64) -> usize {
    let samples = (u128::from(ms) * u128::from(ASR_SAMPLE_RATE_HZ)) / 1_000;
    usize::try_from(samples).unwrap_or(MAX_SEGMENT_SAMPLES)
}
