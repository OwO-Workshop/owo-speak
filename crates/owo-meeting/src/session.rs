//! Dual-channel Meeting Mode session orchestrator (`MeetingSession`).
//!
//! Wires two strictly independent capture streams (`Ch0: Me` mic + `Ch1: Others` process tap)
//! through independent resampling (`vDSP_desamp` 48 -> 16 kHz), optional built-in speaker bleed
//! gating (`SpeakerBleedGate`), independent VAD (`EarshotVad` / `VadEngine`), one shared
//! serialized `AsrBackend` queue (`SerialAsrQueue`, `0 MB` LLM RAM), chronological `mHostTime`
//! merging (`ChronologicalMerger`), and incremental AEAD-encrypted streaming persistence into
//! `owo-store` (`<record_id>.owot` + `index.enc`) with zero raw audio or plaintext files on disk.

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use owo_asr::AsrBackend;
use owo_audio::{
    AudioResampler, HighPassBiquad, HostTimeBase, TARGET_SAMPLE_RATE_HZ, TransportType,
    VAD_FRAME_SAMPLES, VadEngine,
};
use owo_core::{KeyProvider, SessionMode, TranscriptRecord};
use owo_store::{StoredTranscript, TranscriptStore, TranscriptSummary};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::bleed::{SpeakerBleedGate, TranscriptBleedDeduplicator, requires_speaker_bleed_guard};
use crate::config::{ChannelVadConfig, MeetingConfig};
use crate::error::MeetingResult;
use crate::merger::{
    ChronologicalMerger, MeetingClock, MeetingSegment, MeetingSpeaker, PendingUtterance,
    SerialAsrQueue,
};
use crate::permission::{PermissionCheckOutcome, TapPermissionMonitor};
use crate::tap::{AudioTapSource, MicAudioSource};

/// Scratch buffer capacity per `drain_chunk` step (100 ms @ 48 kHz = 4,800 samples).
const DRAIN_CHUNK_SAMPLES: usize = 4_800;

/// Typed event emitted during a live [`MeetingSession`] for UI/HUD and status updates.
#[derive(Debug)]
pub enum MeetingEvent {
    /// A finalized chronological segment was persisted atomically to encrypted `owo-store`.
    SegmentCommitted {
        /// Newly committed segment (text redacted in `Debug`, zeroized on drop).
        segment: MeetingSegment,
        /// Updated encrypted store summary after incremental persistence.
        summary: TranscriptSummary,
    },
    /// Silent-zero `kTCCServiceAudioCapture` detector fired on `Ch1 (Others)`.
    AudioCapturePermissionDenied {
        /// Cumulative milliseconds of consecutive all-zero `Ch1` frames while output was active.
        sustained_zero_ms: u64,
        /// System Settings location where the user can enable `System Audio Recording Only`.
        settings_path: &'static str,
    },
    /// Non-zero `Ch1 (Others)` audio resumed after a previous permission-denied alert.
    AudioCapturePermissionRecovered,
    /// Built-in speaker bleed suppressed one or more `Ch0` acoustic frames or duplicated text spans.
    BleedSuppressed {
        /// Number of `Ch0` acoustic frames gated in this step.
        acoustic_frames_gated: usize,
        /// Number of `Ch0` duplicate text segments attributed to `Others` in this step.
        transcript_duplicates_dropped: usize,
    },
    /// Meeting session stopped cleanly and all RAM-only audio buffers were zeroized.
    SessionStopped {
        /// Total chronological segments persisted in encrypted `owo-store`.
        total_segments: usize,
    },
}

/// Non-PII operational telemetry counters for a [`MeetingSession`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeetingStats {
    /// Total 16 kHz samples processed on `Ch0 (Me)`.
    pub ch0_samples_16k: u64,
    /// Total 16 kHz samples processed on `Ch1 (Others)`.
    pub ch1_samples_16k: u64,
    /// Total `Ch0` acoustic frames gated as built-in speaker bleed.
    pub acoustic_bleed_frames_gated: usize,
    /// Total `Ch0` duplicate segments suppressed by `±500 ms` transcript deduplication.
    pub transcript_bleed_segments_suppressed: usize,
    /// Total finalized segments persisted incrementally to encrypted `owo-store`.
    pub segments_committed: usize,
    /// Total incremental encrypted `owo-store` writes performed during the session.
    pub incremental_store_writes: usize,
}

/// Per-channel streaming 16 kHz VAD segmenter backed strictly by RAM-only [`Zeroizing`] buffers.
struct ChannelSegmenter {
    speaker: MeetingSpeaker,
    config: ChannelVadConfig,
    vad: Box<dyn VadEngine>,
    timebase: HostTimeBase,
    /// Pending 16 kHz mono samples awaiting full 256-sample (16 ms) VAD frames.
    frame_queue: Zeroizing<Vec<f32>>,
    /// Timestamp anchor of `frame_queue[0]` (when `frame_queue` is non-empty).
    next_frame_host_time: Option<u64>,
    /// Leading pre-roll ring (`pre_roll_ms` @ 16 kHz) kept in RAM and zeroized on drop.
    pre_roll: VecDeque<(Zeroizing<Vec<f32>>, u64)>,
    pre_roll_max_frames: usize,
    /// Active utterance accumulation buffer (RAM-only `Zeroizing`).
    active_samples: Zeroizing<Vec<f32>>,
    active_start_host_time: Option<u64>,
    active_voiced_ms: u64,
    trailing_silence_ms: u64,
    in_speech: bool,
    ticks_per_vad_frame: u64,
}

impl ChannelSegmenter {
    fn new(
        speaker: MeetingSpeaker,
        config: ChannelVadConfig,
        vad: Box<dyn VadEngine>,
        timebase: HostTimeBase,
    ) -> MeetingResult<Self> {
        let ticks_per_vad_frame =
            timebase.samples_to_ticks(VAD_FRAME_SAMPLES as u64, TARGET_SAMPLE_RATE_HZ)?;
        let frame_ms = (VAD_FRAME_SAMPLES as u64 * 1_000) / u64::from(TARGET_SAMPLE_RATE_HZ);
        let pre_roll_max_frames = config.pre_roll_ms.checked_div(frame_ms).unwrap_or(0) as usize;
        Ok(Self {
            speaker,
            config,
            vad,
            timebase,
            frame_queue: Zeroizing::new(Vec::with_capacity(VAD_FRAME_SAMPLES * 4)),
            next_frame_host_time: None,
            pre_roll: VecDeque::with_capacity(pre_roll_max_frames + 1),
            pre_roll_max_frames,
            active_samples: Zeroizing::new(Vec::new()),
            active_start_host_time: None,
            active_voiced_ms: 0,
            trailing_silence_ms: 0,
            in_speech: false,
            ticks_per_vad_frame,
        })
    }

    /// Appends 16 kHz mono samples stamped with `start_host_time` and invokes `on_frame` on
    /// every complete 256-sample frame before VAD evaluation. Returns any completed utterances.
    fn push_16k<F>(
        &mut self,
        samples_16k: &[f32],
        start_host_time: u64,
        mut on_frame: F,
    ) -> MeetingResult<(Vec<PendingUtterance>, Option<u64>)>
    where
        F: FnMut(&mut [f32]) -> MeetingResult<()>,
    {
        if samples_16k.is_empty() {
            return Ok((Vec::new(), None));
        }

        if self.frame_queue.is_empty() {
            self.next_frame_host_time = Some(start_host_time);
        } else if let Some(expected_ht) = self.next_frame_host_time {
            // Keep timestamp anchored to hardware `mHostTime` if the stream had an idle gap.
            let queued_ticks = self
                .timebase
                .samples_to_ticks(self.frame_queue.len() as u64, TARGET_SAMPLE_RATE_HZ)?;
            let projected_next = expected_ht.saturating_add(queued_ticks);
            let gap_ticks = self
                .timebase
                .samples_to_ticks(VAD_FRAME_SAMPLES as u64 * 4, TARGET_SAMPLE_RATE_HZ)?;
            if start_host_time > projected_next.saturating_add(gap_ticks) {
                self.next_frame_host_time = Some(start_host_time.saturating_sub(queued_ticks));
            }
        }

        self.frame_queue.extend_from_slice(samples_16k);

        let mut completed = Vec::new();
        let mut latest_host_time = None;
        let frame_ms = (VAD_FRAME_SAMPLES as u64 * 1_000) / u64::from(TARGET_SAMPLE_RATE_HZ);
        let max_samples =
            ((self.config.max_utterance_ms as usize) * (TARGET_SAMPLE_RATE_HZ as usize)) / 1_000;

        while self.frame_queue.len() >= VAD_FRAME_SAMPLES {
            let mut frame = Zeroizing::new(self.frame_queue[..VAD_FRAME_SAMPLES].to_vec());
            self.frame_queue.drain(..VAD_FRAME_SAMPLES);
            let frame_ht = self.next_frame_host_time.unwrap_or(start_host_time);
            self.next_frame_host_time = Some(frame_ht.saturating_add(self.ticks_per_vad_frame));
            latest_host_time = Some(frame_ht.saturating_add(self.ticks_per_vad_frame));

            on_frame(&mut frame)?;

            let decision = self.vad.process_frame(&frame)?;
            if decision.is_speech {
                if !self.in_speech {
                    self.in_speech = true;
                    self.trailing_silence_ms = 0;
                    self.active_voiced_ms = 0;
                    // Drain leading pre-roll frames so speech onsets are never clipped.
                    while let Some((pre_frame, pre_ht)) = self.pre_roll.pop_front() {
                        if self.active_start_host_time.is_none() {
                            self.active_start_host_time = Some(pre_ht);
                        }
                        self.active_samples.extend_from_slice(&pre_frame);
                    }
                    if self.active_start_host_time.is_none() {
                        self.active_start_host_time = Some(frame_ht);
                    }
                }
                self.active_samples.extend_from_slice(&frame);
                self.active_voiced_ms = self.active_voiced_ms.saturating_add(frame_ms);
                self.trailing_silence_ms = 0;

                if self.active_samples.len() >= max_samples
                    && let Some(utt) =
                        self.finalize_active(frame_ht.saturating_add(self.ticks_per_vad_frame))
                {
                    completed.push(utt);
                }
            } else if self.in_speech {
                self.active_samples.extend_from_slice(&frame);
                self.trailing_silence_ms = self.trailing_silence_ms.saturating_add(frame_ms);
                if (self.trailing_silence_ms >= self.config.clause_pause_ms
                    || self.active_samples.len() >= max_samples)
                    && let Some(utt) =
                        self.finalize_active(frame_ht.saturating_add(self.ticks_per_vad_frame))
                {
                    completed.push(utt);
                }
            } else if self.pre_roll_max_frames > 0 {
                if self.pre_roll.len() >= self.pre_roll_max_frames {
                    let _ = self.pre_roll.pop_front();
                }
                self.pre_roll.push_back((frame, frame_ht));
            }
        }

        Ok((completed, latest_host_time))
    }

    /// Flushes any active voiced utterance at session stop and wipes all RAM buffers.
    fn flush(&mut self) -> Option<PendingUtterance> {
        let end_ht = self
            .next_frame_host_time
            .or(self.active_start_host_time)
            .unwrap_or(0);
        let utt = self.finalize_active(end_ht);
        self.wipe_ram();
        utt
    }

    fn finalize_active(&mut self, end_host_time: u64) -> Option<PendingUtterance> {
        let start_ht = self.active_start_host_time.take();
        let voiced_ms = self.active_voiced_ms;
        self.in_speech = false;
        self.active_voiced_ms = 0;
        self.trailing_silence_ms = 0;

        if voiced_ms < self.config.min_utterance_ms || self.active_samples.is_empty() {
            for s in self.active_samples.iter_mut() {
                *s = 0.0;
            }
            self.active_samples.zeroize();
            self.active_samples.clear();
            return None;
        }

        let pcm = std::mem::take(&mut *self.active_samples);
        Some(PendingUtterance {
            speaker: self.speaker,
            start_host_time: start_ht.unwrap_or(end_host_time),
            end_host_time,
            samples_16k: Zeroizing::new(pcm),
        })
    }

    fn wipe_ram(&mut self) {
        for s in self.frame_queue.iter_mut() {
            *s = 0.0;
        }
        self.frame_queue.zeroize();
        self.frame_queue.clear();
        for s in self.active_samples.iter_mut() {
            *s = 0.0;
        }
        self.active_samples.zeroize();
        self.active_samples.clear();
        self.pre_roll.clear();
        self.vad.reset();
        self.in_speech = false;
        self.active_start_host_time = None;
        self.active_voiced_ms = 0;
        self.trailing_silence_ms = 0;
    }
}

impl ZeroizeOnDrop for ChannelSegmenter {}

impl Drop for ChannelSegmenter {
    fn drop(&mut self) {
        self.wipe_ram();
    }
}

/// Live dual-channel Meeting Mode session streaming raw `Me` + `Others` segments into
/// encrypted `owo-store` (`*.owot` + `index.enc`) with 0 MB LLM RAM and zero raw audio on disk.
pub struct MeetingSession<M, T, B, K>
where
    M: MicAudioSource,
    T: AudioTapSource,
    B: AsrBackend,
    K: KeyProvider,
{
    config: MeetingConfig,
    mic: M,
    tap: T,
    ch0_hpf: HighPassBiquad,
    ch0_resampler: AudioResampler,
    ch1_resampler: AudioResampler,
    ch0_segmenter: ChannelSegmenter,
    ch1_segmenter: ChannelSegmenter,
    bleed_gate: SpeakerBleedGate,
    permission_monitor: TapPermissionMonitor,
    asr_queue: SerialAsrQueue<B>,
    clock: MeetingClock,
    merger: ChronologicalMerger,
    store: TranscriptStore<K>,
    record: TranscriptRecord,
    created_at_unix_ms: u64,
    drain_scratch: Zeroizing<Vec<f32>>,
    resampled_scratch: Zeroizing<Vec<f32>>,
    stats: MeetingStats,
    stopped: bool,
}

impl<M, T, B, K> MeetingSession<M, T, B, K>
where
    M: MicAudioSource,
    T: AudioTapSource,
    B: AsrBackend,
    K: KeyProvider,
{
    /// Starts a new dual-channel [`MeetingSession`] with strictly independent `Ch0 (Me)` and
    /// `Ch1 (Others)` streams, one shared [`AsrBackend`], and encrypted [`TranscriptStore`].
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        config: MeetingConfig,
        mic: M,
        tap: T,
        ch0_vad: Box<dyn VadEngine>,
        ch1_vad: Box<dyn VadEngine>,
        asr_backend: B,
        store: TranscriptStore<K>,
        timebase: HostTimeBase,
    ) -> MeetingResult<Self> {
        config.validate()?;

        let ch0_sr = mic.sample_rate_hz();
        let ch1_sr = tap.sample_rate_hz();
        let ch0_hpf = HighPassBiquad::new_80hz(ch0_sr)?;
        let ch0_resampler = AudioResampler::new(ch0_sr, DRAIN_CHUNK_SAMPLES)?;
        let ch1_resampler = AudioResampler::new(ch1_sr, DRAIN_CHUNK_SAMPLES)?;
        let resampled_cap = ch0_resampler
            .max_output_len(DRAIN_CHUNK_SAMPLES)
            .max(ch1_resampler.max_output_len(DRAIN_CHUNK_SAMPLES))
            .max(DRAIN_CHUNK_SAMPLES);

        let ch0_segmenter =
            ChannelSegmenter::new(MeetingSpeaker::Me, config.vad, ch0_vad, timebase)?;
        let ch1_segmenter =
            ChannelSegmenter::new(MeetingSpeaker::Others, config.vad, ch1_vad, timebase)?;

        let output_transport = tap
            .active_output_transport()
            .unwrap_or(TransportType::BuiltIn);
        let bleed_gate =
            SpeakerBleedGate::new(config.bleed_guard, output_transport, VAD_FRAME_SAMPLES)?;
        let permission_monitor = TapPermissionMonitor::new(config.permission_monitor)?;

        let deduplicator =
            if config.bleed_guard.enabled && requires_speaker_bleed_guard(output_transport) {
                Some(TranscriptBleedDeduplicator::new(config.bleed_guard)?)
            } else {
                None
            };
        let merger =
            ChronologicalMerger::new(deduplicator, config.bleed_guard.transcript_dedup_window_ms);

        let asr_queue = SerialAsrQueue::new(
            asr_backend,
            config.hotwords.clone(),
            config.language_tag.clone(),
        );
        let clock = MeetingClock::new(timebase);
        let created_at_unix_ms = now_unix_ms();

        let record = TranscriptRecord {
            record_id: config.record_id.clone(),
            mode: SessionMode::Meeting,
            created_at_unix_ms,
            host_time_ns: 0,
            segments: Vec::new(),
        };

        Ok(Self {
            config,
            mic,
            tap,
            ch0_hpf,
            ch0_resampler,
            ch1_resampler,
            ch0_segmenter,
            ch1_segmenter,
            bleed_gate,
            permission_monitor,
            asr_queue,
            clock,
            merger,
            store,
            record,
            created_at_unix_ms,
            drain_scratch: Zeroizing::new(vec![0.0_f32; DRAIN_CHUNK_SAMPLES]),
            resampled_scratch: Zeroizing::new(vec![0.0_f32; resampled_cap]),
            stats: MeetingStats::default(),
            stopped: false,
        })
    }

    /// Polls one incremental step across `Ch1 (Others)` and `Ch0 (Me)`, runs bleed gating,
    /// silent-zero permission monitoring, VAD segmentation, single-queue ASR decoding,
    /// chronological merging, and incremental encrypted persistence to `owo-store`.
    pub fn step(&mut self) -> MeetingResult<Vec<MeetingEvent>> {
        if self.stopped {
            return Ok(Vec::new());
        }

        let mut events = Vec::new();
        let mut step_acoustic_gated = 0_usize;

        // Refresh active output transport so hot-plugging headphones/AirPods immediately
        // bypasses the built-in speaker bleed guard (and unplugging re-engages it).
        if let Ok(transport) = self.tap.active_output_transport() {
            let was_active = self.bleed_gate.is_active();
            self.bleed_gate.set_output_transport(transport);
            let now_active = self.bleed_gate.is_active();
            if was_active != now_active {
                let dedup = if now_active {
                    Some(TranscriptBleedDeduplicator::new(self.config.bleed_guard)?)
                } else {
                    None
                };
                self.merger
                    .set_deduplicator(dedup, self.config.bleed_guard.transcript_dedup_window_ms);
            }
        }

        // 1. Drain `Ch1 (Others)` FIRST so `SpeakerBleedGate` has up-to-date `Ch1` reference
        //    audio before evaluating `Ch0 (Me)`.
        let mut completed_utterances = Vec::new();

        if let Some((n_ch1, ch1_ht)) = self.tap.drain_chunk(&mut self.drain_scratch)? {
            self.clock.observe_origin(ch1_ht)?;
            if self.record.host_time_ns == 0 {
                self.record.host_time_ns = self.clock.origin_host_time_ns();
            }

            let ch1_sr = self.tap.sample_rate_hz();
            let running_output = self.tap.any_tapped_process_running_output()?;
            match self.permission_monitor.observe(
                &self.drain_scratch[..n_ch1],
                ch1_sr,
                running_output,
            )? {
                PermissionCheckOutcome::Ok => {}
                PermissionCheckOutcome::Denied {
                    sustained_zero_ms,
                    settings_path,
                } => {
                    events.push(MeetingEvent::AudioCapturePermissionDenied {
                        sustained_zero_ms,
                        settings_path,
                    });
                }
                PermissionCheckOutcome::Recovered => {
                    events.push(MeetingEvent::AudioCapturePermissionRecovered);
                }
            }

            let out_len = self
                .ch1_resampler
                .process(&self.drain_scratch[..n_ch1], &mut self.resampled_scratch)?;
            self.stats.ch1_samples_16k = self.stats.ch1_samples_16k.saturating_add(out_len as u64);

            self.bleed_gate
                .push_ch1_reference(&self.resampled_scratch[..out_len])?;

            let (utts, latest_ht) =
                self.ch1_segmenter
                    .push_16k(&self.resampled_scratch[..out_len], ch1_ht, |_| Ok(()))?;
            completed_utterances.extend(utts);
            if let Some(ht) = latest_ht {
                let (wm_ms, _) = self.clock.host_time_to_session_ms(ht)?;
                self.merger.advance_watermark(MeetingSpeaker::Others, wm_ms);
            }
        }

        // 2. Drain `Ch0 (Me)` independently (never combined in an Aggregate Device with `Ch1`).
        if let Some((n_ch0, ch0_ht)) = self.mic.drain_chunk(&mut self.drain_scratch)? {
            self.clock.observe_origin(ch0_ht)?;
            if self.record.host_time_ns == 0 {
                self.record.host_time_ns = self.clock.origin_host_time_ns();
            }

            self.ch0_hpf
                .process_in_place(&mut self.drain_scratch[..n_ch0])?;
            let out_len = self
                .ch0_resampler
                .process(&self.drain_scratch[..n_ch0], &mut self.resampled_scratch)?;
            self.stats.ch0_samples_16k = self.stats.ch0_samples_16k.saturating_add(out_len as u64);

            let bleed_gate = &mut self.bleed_gate;
            let (utts, latest_ht) = self.ch0_segmenter.push_16k(
                &self.resampled_scratch[..out_len],
                ch0_ht,
                |frame| {
                    let decision = bleed_gate.process_ch0_frame(frame)?;
                    if decision.suppressed {
                        step_acoustic_gated += 1;
                    }
                    Ok(())
                },
            )?;
            completed_utterances.extend(utts);
            if let Some(ht) = latest_ht {
                let (wm_ms, _) = self.clock.host_time_to_session_ms(ht)?;
                self.merger.advance_watermark(MeetingSpeaker::Me, wm_ms);
            }
        }

        // 3. Submit all completed utterances from BOTH channels into ONE serialized `AsrBackend`.
        for utt in completed_utterances {
            let segments = self.asr_queue.transcribe(utt, &mut self.clock)?;
            for seg in segments {
                self.merger.push(seg);
            }
        }

        // 4. Release chronologically ready segments and stream incrementally to encrypted `owo-store`.
        let merge_out = self.merger.drain_ready();
        self.stats.acoustic_bleed_frames_gated += step_acoustic_gated;
        self.stats.transcript_bleed_segments_suppressed += merge_out.bleed_suppressed;

        if step_acoustic_gated > 0 || merge_out.bleed_suppressed > 0 {
            events.push(MeetingEvent::BleedSuppressed {
                acoustic_frames_gated: step_acoustic_gated,
                transcript_duplicates_dropped: merge_out.bleed_suppressed,
            });
        }

        for seg in merge_out.committed {
            let summary = self.persist_incremental_segment(&seg)?;
            events.push(MeetingEvent::SegmentCommitted {
                segment: seg,
                summary,
            });
        }

        // Wipe per-step scratch audio immediately after use.
        self.wipe_step_scratch();

        Ok(events)
    }

    /// Stops both independent audio streams, flushes any active utterances through the single
    /// shared `AsrBackend`, commits remaining chronological segments to encrypted `owo-store`,
    /// and zeroizes all RAM-only audio buffers.
    pub fn stop(&mut self) -> MeetingResult<Vec<MeetingEvent>> {
        if self.stopped {
            return Ok(Vec::new());
        }
        self.stopped = true;

        let mut events = Vec::new();
        let mic_stop = self.mic.stop();
        let tap_stop = self.tap.stop();

        let pending_ch1 = self.ch1_segmenter.flush();
        let pending_ch0 = self.ch0_segmenter.flush();

        for utt in [pending_ch1, pending_ch0].into_iter().flatten() {
            let segments = self.asr_queue.transcribe(utt, &mut self.clock)?;
            for seg in segments {
                self.merger.push(seg);
            }
        }

        let flushed = self.merger.flush();
        self.stats.transcript_bleed_segments_suppressed += flushed.bleed_suppressed;
        if flushed.bleed_suppressed > 0 {
            events.push(MeetingEvent::BleedSuppressed {
                acoustic_frames_gated: 0,
                transcript_duplicates_dropped: flushed.bleed_suppressed,
            });
        }

        for seg in flushed.committed {
            let summary = self.persist_incremental_segment(&seg)?;
            events.push(MeetingEvent::SegmentCommitted {
                segment: seg,
                summary,
            });
        }

        self.wipe_all_audio_ram();

        events.push(MeetingEvent::SessionStopped {
            total_segments: self.record.segments.len(),
        });

        mic_stop?;
        tap_stop?;

        Ok(events)
    }

    /// Returns current non-PII session statistics.
    #[must_use]
    pub fn stats(&self) -> MeetingStats {
        self.stats
    }

    /// Maximum concurrent `AsrBackend` calls observed across the session (always `<= 1`).
    #[must_use]
    pub fn max_asr_in_flight(&self) -> usize {
        self.asr_queue.max_in_flight_calls()
    }

    /// Returns a reference to the underlying encrypted [`TranscriptStore`].
    #[must_use]
    pub fn store(&self) -> &TranscriptStore<K> {
        &self.store
    }

    /// Returns whether built-in speaker bleed suppression is currently active.
    #[must_use]
    pub fn is_bleed_guard_active(&self) -> bool {
        self.bleed_gate.is_active()
    }

    fn persist_incremental_segment(
        &mut self,
        segment: &MeetingSegment,
    ) -> MeetingResult<TranscriptSummary> {
        self.record.segments.push(segment.to_transcript_segment());
        let clean_text = render_clean_meeting_text(&self.record);
        let updated_at = now_unix_ms().max(self.created_at_unix_ms);

        let stored = StoredTranscript::new(
            self.record.clone(),
            updated_at,
            self.config.title.clone(),
            None,
            clean_text.as_str(),
        )?;
        let summary = self.store.save(&stored)?;
        self.stats.segments_committed += 1;
        self.stats.incremental_store_writes += 1;
        Ok(summary)
    }

    fn wipe_step_scratch(&mut self) {
        self.drain_scratch.as_mut_slice().zeroize();
        self.resampled_scratch.as_mut_slice().zeroize();
    }

    fn wipe_all_audio_ram(&mut self) {
        self.wipe_step_scratch();
        self.ch0_hpf.reset();
        self.ch0_resampler.reset();
        self.ch1_resampler.reset();
        self.bleed_gate.reset();
        self.ch0_segmenter.wipe_ram();
        self.ch1_segmenter.wipe_ram();
        self.merger.clear();
    }
}

impl<M, T, B, K> Drop for MeetingSession<M, T, B, K>
where
    M: MicAudioSource,
    T: AudioTapSource,
    B: AsrBackend,
    K: KeyProvider,
{
    fn drop(&mut self) {
        let _ = self.mic.stop();
        let _ = self.tap.stop();
        self.wipe_all_audio_ram();
    }
}

/// Renders raw timestamped `Me` / `Others` lines inside a zeroizing buffer (no summaries, zero LLM).
fn render_clean_meeting_text(record: &TranscriptRecord) -> Zeroizing<String> {
    use std::fmt::Write as _;

    let mut out = Zeroizing::new(String::new());
    for seg in &record.segments {
        let ts = owo_store::format_timestamp_ms(seg.start_ms);
        let label = match seg.speaker {
            owo_core::SpeakerLabel::Me => "Me",
            owo_core::SpeakerLabel::Others => "Others",
            owo_core::SpeakerLabel::Speaker(_) => "Speaker",
        };
        if !out.is_empty() {
            out.push('\n');
        }
        let _ = write!(out, "[{ts}] {label}: {}", seg.text);
    }
    out
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
