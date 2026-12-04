//! Dual-channel `mHostTime` chronological merger and single shared serialized `AsrBackend` queue.
//!
//! Guarantees:
//! - Both `Ch0 (Me)` and `Ch1 (Others)` share **one** [`AsrBackend`] instance (`max in-flight == 1`)
//!   with zero duplicate model RAM and `0 MB` LLM overhead (no summaries).
//! - Every queued utterance's PCM buffer lives in a RAM-only [`Zeroizing`] allocation and is
//!   explicitly wiped immediately after transcription completes (or fails).
//! - Finalized segments from `Ch0` and `Ch1` are converted from Apple Silicon `mHostTime` ticks
//!   via `mach_timebase_info` ([`HostTimeBase`]) and emitted in deterministic monotonic order,
//!   applying transcript-level `±500 ms` bleed deduplication when built-in speakers are active.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use owo_asr::{AsrBackend, AsrRequest, HotwordHints, WordSpan};
use owo_audio::HostTimeBase;
use owo_core::{SensitiveText, SpeakerLabel, TranscriptSegment};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::bleed::TranscriptBleedDeduplicator;
use crate::error::{MeetingError, MeetingResult};

const REDACTED: &str = "[REDACTED]";

/// Canonical dual-channel meeting speaker identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MeetingSpeaker {
    /// Local microphone stream (`Ch0: Me`).
    Me,
    /// Remote system / app audio tap stream (`Ch1: Others`).
    Others,
}

impl MeetingSpeaker {
    /// Converts into `owo-core`'s [`SpeakerLabel`] for encrypted `owo-store` persistence.
    #[inline]
    #[must_use]
    pub const fn to_speaker_label(self) -> SpeakerLabel {
        match self {
            Self::Me => SpeakerLabel::Me,
            Self::Others => SpeakerLabel::Others,
        }
    }
}

/// Finalized timestamped raw meeting segment emitted straight from the shared [`AsrBackend`].
///
/// Redacts `text` and `words` in `Debug` output and zeroizes all sensitive fields on `Drop`.
pub struct MeetingSegment {
    /// Speaker channel that produced this segment (`Me` or `Others`).
    pub speaker: MeetingSpeaker,
    /// Session-relative start offset in milliseconds derived from `mHostTime`.
    pub start_ms: u64,
    /// Session-relative end offset in milliseconds (`>= start_ms`).
    pub end_ms: u64,
    /// Monotonic host timestamp in nanoseconds derived from `mHostTime` + `mach_timebase_info`.
    pub host_time_ns: u64,
    /// Raw punctuated transcript text from ASR (zero LLM rewrite, zero summary).
    pub text: SensitiveText,
    /// Word-level timestamps shifted into session-relative milliseconds.
    pub words: Vec<WordSpan>,
}

impl MeetingSegment {
    /// Exposes the segment text to authorized callers (never pass to logs).
    #[must_use]
    pub fn text(&self) -> &str {
        self.text.expose()
    }

    /// Converts this segment into an `owo-core` [`TranscriptSegment`] for `owo-store`.
    #[must_use]
    pub fn to_transcript_segment(&self) -> TranscriptSegment {
        TranscriptSegment {
            speaker: self.speaker.to_speaker_label(),
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            host_time_ns: self.host_time_ns,
            text: self.text.expose().to_owned(),
        }
    }
}

impl ZeroizeOnDrop for MeetingSegment {}

impl fmt::Debug for MeetingSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeetingSegment")
            .field("speaker", &self.speaker)
            .field("start_ms", &self.start_ms)
            .field("end_ms", &self.end_ms)
            .field("host_time_ns", &self.host_time_ns)
            .field("word_count", &self.words.len())
            .field("text", &REDACTED)
            .finish()
    }
}

/// Monotonic session clock converting Apple Silicon `AudioTimeStamp::mHostTime` ticks
/// into session-relative milliseconds and monotonic nanoseconds via `mach_timebase_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeetingClock {
    timebase: HostTimeBase,
    origin_host_time: Option<u64>,
    origin_host_time_ns: u64,
}

impl MeetingClock {
    /// Creates a [`MeetingClock`] using `timebase` (use [`HostTimeBase::system`] in production
    /// or [`HostTimeBase::APPLE_SILICON_24MHZ`] / [`HostTimeBase::NANOS_1TO1`] in tests).
    #[must_use]
    pub const fn new(timebase: HostTimeBase) -> Self {
        Self {
            timebase,
            origin_host_time: None,
            origin_host_time_ns: 0,
        }
    }

    /// Creates a [`MeetingClock`] pre-anchored to `origin_host_time` Mach ticks.
    pub fn with_origin(timebase: HostTimeBase, origin_host_time: u64) -> MeetingResult<Self> {
        let origin_host_time_ns = timebase.ticks_to_nanos(origin_host_time)?;
        Ok(Self {
            timebase,
            origin_host_time: Some(origin_host_time),
            origin_host_time_ns,
        })
    }

    /// Returns the underlying Mach timebase ratio.
    #[must_use]
    pub const fn timebase(&self) -> HostTimeBase {
        self.timebase
    }

    /// Returns the anchored session origin in monotonic nanoseconds (`0` before first sample).
    #[must_use]
    pub const fn origin_host_time_ns(&self) -> u64 {
        self.origin_host_time_ns
    }

    /// Anchors the session origin if not yet set, or pulls it earlier if a second channel
    /// arrives with an earlier `mHostTime` before any segment is emitted.
    pub fn observe_origin(&mut self, host_time: u64) -> MeetingResult<()> {
        let ns = self.timebase.ticks_to_nanos(host_time)?;
        match self.origin_host_time {
            None => {
                self.origin_host_time = Some(host_time);
                self.origin_host_time_ns = ns;
            }
            Some(existing) if host_time < existing => {
                self.origin_host_time = Some(host_time);
                self.origin_host_time_ns = ns;
            }
            Some(_) => {}
        }
        Ok(())
    }

    /// Converts raw Mach `mHostTime` ticks to `(session_relative_ms, monotonic_host_time_ns)`.
    pub fn host_time_to_session_ms(&mut self, host_time: u64) -> MeetingResult<(u64, u64)> {
        let ns = self.timebase.ticks_to_nanos(host_time)?;
        let origin_ns = match self.origin_host_time {
            Some(_) => self.origin_host_time_ns,
            None => {
                self.origin_host_time = Some(host_time);
                self.origin_host_time_ns = ns;
                ns
            }
        };
        let delta_ns = ns.saturating_sub(origin_ns);
        Ok((delta_ns / 1_000_000, ns))
    }
}

/// One completed VAD utterance slice waiting for serialized ASR transcription.
///
/// Audio lives strictly in a RAM-only [`Zeroizing`] buffer and is wiped on drop.
pub struct PendingUtterance {
    /// Channel speaker (`Me` or `Others`).
    pub speaker: MeetingSpeaker,
    /// Hardware `mHostTime` of the first sample in `samples_16k`.
    pub start_host_time: u64,
    /// Hardware `mHostTime` of the end of `samples_16k`.
    pub end_host_time: u64,
    /// Validated 16 kHz mono PCM utterance audio (RAM-only, zeroized on drop).
    pub samples_16k: Zeroizing<Vec<f32>>,
}

impl PendingUtterance {
    /// Explicitly wipes all PCM samples in RAM.
    pub fn wipe(&mut self) {
        for sample in self.samples_16k.iter_mut() {
            *sample = 0.0;
        }
        self.samples_16k.zeroize();
        self.samples_16k.clear();
    }
}

impl ZeroizeOnDrop for PendingUtterance {}

impl Drop for PendingUtterance {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl fmt::Debug for PendingUtterance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingUtterance")
            .field("speaker", &self.speaker)
            .field("start_host_time", &self.start_host_time)
            .field("end_host_time", &self.end_host_time)
            .field("sample_count", &self.samples_16k.len())
            .field("samples_16k", &REDACTED)
            .finish()
    }
}

/// Serialized single-instance [`AsrBackend`] queue shared by both `Ch0 (Me)` and `Ch1 (Others)`.
///
/// Enforces single-writer serialization (`max_in_flight == 1`), tracks concurrency invariants
/// atomically for verification, and immediately zeroizes every utterance PCM buffer once
/// transcription finishes.
pub struct SerialAsrQueue<B: AsrBackend> {
    backend: Mutex<B>,
    hotwords: Option<HotwordHints>,
    language_tag: Option<String>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    total_transcribed: AtomicUsize,
    zeroized_utterances: AtomicUsize,
}

impl<B: AsrBackend> SerialAsrQueue<B> {
    /// Wraps a single shared [`AsrBackend`] instance for serialized dual-channel meeting decoding.
    #[must_use]
    pub fn new(backend: B, hotwords: Option<HotwordHints>, language_tag: Option<String>) -> Self {
        Self {
            backend: Mutex::new(backend),
            hotwords,
            language_tag,
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            total_transcribed: AtomicUsize::new(0),
            zeroized_utterances: AtomicUsize::new(0),
        }
    }

    /// Transcribes one [`PendingUtterance`] on the single shared [`AsrBackend`], shifting
    /// returned segment/word timestamps onto `clock`, and unconditionally zeroizing the
    /// utterance PCM buffer before returning.
    pub fn transcribe(
        &self,
        mut utterance: PendingUtterance,
        clock: &mut MeetingClock,
    ) -> MeetingResult<Vec<MeetingSegment>> {
        let speaker = utterance.speaker;
        let start_host_time = utterance.start_host_time;
        let (base_start_ms, base_host_time_ns) = clock.host_time_to_session_ms(start_host_time)?;

        // Transfer PCM into `AsrRequest` (which also wraps in `Zeroizing`), wiping the
        // utterance container regardless of early validation or inference errors.
        let pcm = std::mem::take(&mut *utterance.samples_16k);
        let request = AsrRequest::new(
            pcm,
            self.hotwords.clone(),
            self.language_tag.clone(),
            start_host_time,
        );
        utterance.wipe();
        self.zeroized_utterances.fetch_add(1, Ordering::Relaxed);

        let request = request?;

        let transcript = {
            let mut backend = self
                .backend
                .lock()
                .map_err(|_| MeetingError::LockPoisoned {
                    context: "SerialAsrQueue::transcribe",
                })?;

            let active = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_in_flight.fetch_max(active, Ordering::AcqRel);
            let res = backend.transcribe_segment(&request);
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            res?
        };
        // Explicit drop guarantees `AsrRequest`'s `Zeroizing<Vec<f32>>` is wiped right now.
        drop(request);

        self.total_transcribed.fetch_add(1, Ordering::Relaxed);

        let mut out = Vec::with_capacity(transcript.segments.len());
        for seg in &transcript.segments {
            let trimmed = seg.text().trim();
            if trimmed.is_empty() {
                continue;
            }
            let start_ms = base_start_ms.saturating_add(seg.start_ms);
            let end_ms = base_start_ms.saturating_add(seg.end_ms).max(start_ms);
            let seg_host_time_ns =
                base_host_time_ns.saturating_add(seg.start_ms.saturating_mul(1_000_000));

            let mut shifted_words = Vec::with_capacity(seg.words.len());
            for word in &seg.words {
                let w_start = base_start_ms.saturating_add(word.start_ms);
                let w_end = base_start_ms.saturating_add(word.end_ms).max(w_start);
                shifted_words.push(WordSpan::new(word.text(), w_start, w_end, word.confidence)?);
            }

            out.push(MeetingSegment {
                speaker,
                start_ms,
                end_ms,
                host_time_ns: seg_host_time_ns,
                text: SensitiveText::new(trimmed.to_owned()),
                words: shifted_words,
            });
        }

        Ok(out)
    }

    /// Maximum concurrent `AsrBackend::transcribe_segment` calls observed (always `<= 1`).
    #[must_use]
    pub fn max_in_flight_calls(&self) -> usize {
        self.max_in_flight.load(Ordering::Acquire)
    }

    /// Total utterances transcribed by this shared queue.
    #[must_use]
    pub fn total_transcribed(&self) -> usize {
        self.total_transcribed.load(Ordering::Acquire)
    }

    /// Total utterance PCM buffers explicitly zeroized after handoff/completion.
    #[must_use]
    pub fn zeroized_utterances(&self) -> usize {
        self.zeroized_utterances.load(Ordering::Acquire)
    }
}

/// Result of pushing finalized segments into [`ChronologicalMerger`].
#[derive(Debug, Default)]
pub struct MergeOutput {
    /// Chronologically ordered segments ready to stream into `owo-store`.
    pub committed: Vec<MeetingSegment>,
    /// Number of `Ch0 (Me)` segments suppressed as `±500 ms` transcript-level speaker bleed.
    pub bleed_suppressed: usize,
}

/// Deterministic `mHostTime` chronological merger across `Ch0 (Me)` and `Ch1 (Others)`.
///
/// Buffers recently transcribed segments until both channel watermarks advance past the
/// deduplication/reordering horizon (or [`Self::flush`] is called at session end), then:
/// 1. Suppresses `Ch0 (Me)` segments that duplicate a `Ch1 (Others)` segment within `±500 ms`
///    when built-in speaker bleed deduplication is active.
/// 2. Emits remaining segments with guaranteed monotonic `(start_ms, host_time_ns)` ordering
///    compatible with `owo-store`'s strict monotonic validation.
pub struct ChronologicalMerger {
    pending: Vec<MeetingSegment>,
    recent_others: VecDeque<RecentOthersSpan>,
    deduplicator: Option<TranscriptBleedDeduplicator>,
    dedup_window_ms: u64,
    ch0_watermark_ms: u64,
    ch1_watermark_ms: u64,
    last_emitted_start_ms: u64,
    last_emitted_host_time_ns: u64,
}

struct RecentOthersSpan {
    start_ms: u64,
    end_ms: u64,
    text: SensitiveText,
}

impl ZeroizeOnDrop for RecentOthersSpan {}

impl ChronologicalMerger {
    /// Creates a chronological merger with optional transcript-level speaker-bleed deduplication.
    #[must_use]
    pub fn new(deduplicator: Option<TranscriptBleedDeduplicator>, dedup_window_ms: u64) -> Self {
        Self {
            pending: Vec::new(),
            recent_others: VecDeque::new(),
            deduplicator,
            dedup_window_ms,
            ch0_watermark_ms: 0,
            ch1_watermark_ms: 0,
            last_emitted_start_ms: 0,
            last_emitted_host_time_ns: 0,
        }
    }

    /// Updates or disables transcript-level bleed deduplication (e.g., when output transport changes).
    pub fn set_deduplicator(
        &mut self,
        deduplicator: Option<TranscriptBleedDeduplicator>,
        dedup_window_ms: u64,
    ) {
        self.deduplicator = deduplicator;
        self.dedup_window_ms = dedup_window_ms;
    }

    /// Advances the processed audio watermark (in session-relative ms) for `speaker`.
    pub fn advance_watermark(&mut self, speaker: MeetingSpeaker, watermark_ms: u64) {
        match speaker {
            MeetingSpeaker::Me => {
                self.ch0_watermark_ms = self.ch0_watermark_ms.max(watermark_ms);
            }
            MeetingSpeaker::Others => {
                self.ch1_watermark_ms = self.ch1_watermark_ms.max(watermark_ms);
            }
        }
    }

    /// Inserts a newly transcribed segment from either channel into the reordering buffer.
    pub fn push(&mut self, segment: MeetingSegment) {
        self.advance_watermark(segment.speaker, segment.end_ms);
        self.pending.push(segment);
    }

    /// Releases all pending segments whose timestamp lies safely behind both channel watermarks
    /// (plus the bleed-deduplication window when enabled), in strict monotonic order.
    pub fn drain_ready(&mut self) -> MergeOutput {
        let min_watermark = self.ch0_watermark_ms.min(self.ch1_watermark_ms);
        let hold_margin = if self.deduplicator.is_some() {
            self.dedup_window_ms
        } else {
            0
        };
        let safe_cutoff = min_watermark.saturating_sub(hold_margin);
        self.release_up_to(Some(safe_cutoff))
    }

    /// Flushes all remaining buffered segments in deterministic chronological order on session stop.
    pub fn flush(&mut self) -> MergeOutput {
        self.release_up_to(None)
    }

    fn release_up_to(&mut self, cutoff_ms: Option<u64>) -> MergeOutput {
        self.pending.sort_by(|a, b| {
            a.start_ms
                .cmp(&b.start_ms)
                .then_with(|| a.host_time_ns.cmp(&b.host_time_ns))
                .then_with(|| {
                    // Prefer `Others` before `Me` at identical timestamps so bleed dedup sees `Others` first.
                    let rank = |s: MeetingSpeaker| match s {
                        MeetingSpeaker::Others => 0_u8,
                        MeetingSpeaker::Me => 1_u8,
                    };
                    rank(a.speaker).cmp(&rank(b.speaker))
                })
        });

        let mut output = MergeOutput::default();

        // Snapshot all currently pending `Others` spans so `Ch0` bleed arriving slightly BEFORE
        // or AFTER `Ch1` within `±500 ms` can be detected symmetrically.
        let pending_others: Vec<(u64, u64, usize)> = self
            .pending
            .iter()
            .enumerate()
            .filter(|(_, s)| s.speaker == MeetingSpeaker::Others)
            .map(|(idx, s)| (s.start_ms, s.end_ms, idx))
            .collect();

        let mut remaining = Vec::with_capacity(self.pending.len());
        let pending_snapshot = std::mem::take(&mut self.pending);

        // First collect texts of pending `Others` spans (references into `pending_snapshot`).
        let mut is_suppressed = vec![false; pending_snapshot.len()];
        if let Some(dedup) = self.deduplicator {
            for (idx, seg) in pending_snapshot.iter().enumerate() {
                if seg.speaker != MeetingSpeaker::Me {
                    continue;
                }
                let ready = match cutoff_ms {
                    Some(cutoff) => seg.end_ms <= cutoff,
                    None => true,
                };
                if !ready {
                    continue;
                }

                let dup_recent = self.recent_others.iter().any(|other| {
                    dedup.is_duplicate_bleed(
                        seg.start_ms,
                        seg.end_ms,
                        seg.text(),
                        other.start_ms,
                        other.end_ms,
                        other.text.expose(),
                    )
                });
                let dup_pending = pending_others.iter().any(|&(o_start, o_end, o_idx)| {
                    dedup.is_duplicate_bleed(
                        seg.start_ms,
                        seg.end_ms,
                        seg.text(),
                        o_start,
                        o_end,
                        pending_snapshot[o_idx].text(),
                    )
                });

                if dup_recent || dup_pending {
                    is_suppressed[idx] = true;
                }
            }
        }

        for (idx, mut seg) in pending_snapshot.into_iter().enumerate() {
            let ready = match cutoff_ms {
                Some(cutoff) => seg.end_ms <= cutoff,
                None => true,
            };
            if !ready {
                remaining.push(seg);
                continue;
            }
            if is_suppressed[idx] {
                output.bleed_suppressed += 1;
                continue;
            }

            if seg.speaker == MeetingSpeaker::Others {
                self.recent_others.push_back(RecentOthersSpan {
                    start_ms: seg.start_ms,
                    end_ms: seg.end_ms,
                    text: SensitiveText::new(seg.text().to_owned()),
                });
                // Prune history well outside the deduplication window so RAM stays bounded in long meetings.
                let prune_before = seg
                    .start_ms
                    .saturating_sub(self.dedup_window_ms.saturating_mul(4).max(2_000));
                while self
                    .recent_others
                    .front()
                    .is_some_and(|front| front.end_ms < prune_before)
                {
                    let _ = self.recent_others.pop_front();
                }
            }

            // Guarantee strict monotonicity for `owo-store` even if a very late segment arrives
            // after an earlier watermark flush.
            if seg.start_ms < self.last_emitted_start_ms {
                seg.start_ms = self.last_emitted_start_ms;
                seg.end_ms = seg.end_ms.max(seg.start_ms);
            }
            if seg.host_time_ns < self.last_emitted_host_time_ns {
                seg.host_time_ns = self.last_emitted_host_time_ns;
            }
            self.last_emitted_start_ms = seg.start_ms;
            self.last_emitted_host_time_ns = seg.host_time_ns;

            output.committed.push(seg);
        }

        self.pending = remaining;
        output
    }

    /// Clears and zeroizes all buffered segments and recent deduplication history.
    pub fn clear(&mut self) {
        self.pending.clear();
        self.recent_others.clear();
    }
}

impl Drop for ChronologicalMerger {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;

    use owo_asr::{
        AsrMetrics, AsrResult, AsrSegment, AsrTranscript, FixtureAsrBackend, FixtureResponse,
    };

    use crate::config::BleedGuardConfig;

    use super::*;

    /// Test backend that sleeps briefly and asserts concurrent calls NEVER exceed 1.
    struct ConcurrencyProbingAsr {
        active: Arc<AtomicUsize>,
        observed_max: Arc<AtomicUsize>,
        total_calls: Arc<AtomicUsize>,
    }

    impl AsrBackend for ConcurrencyProbingAsr {
        fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
            let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.observed_max.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(5));
            let call_num = self.total_calls.fetch_add(1, Ordering::SeqCst);
            self.active.fetch_sub(1, Ordering::SeqCst);

            let seg = AsrSegment::new(
                format!("utterance-{call_num}"),
                0,
                request.duration_ms(),
                Vec::new(),
                0.95,
            )?;
            Ok(AsrTranscript {
                segments: vec![seg],
                metrics: AsrMetrics::default(),
            })
        }

        fn supports_hotwords(&self) -> bool {
            false
        }

        fn backend_name(&self) -> &'static str {
            "concurrency-probe"
        }
    }

    #[test]
    fn shared_serial_asr_queue_enforces_max_concurrency_one_across_both_channels()
    -> MeetingResult<()> {
        let active = Arc::new(AtomicUsize::new(0));
        let observed_max = Arc::new(AtomicUsize::new(0));
        let total_calls = Arc::new(AtomicUsize::new(0));

        let backend = ConcurrencyProbingAsr {
            active: Arc::clone(&active),
            observed_max: Arc::clone(&observed_max),
            total_calls: Arc::clone(&total_calls),
        };
        let queue = Arc::new(SerialAsrQueue::new(backend, None, None));

        // Spawn two concurrent threads representing `Ch0 (Me)` and `Ch1 (Others)` submitting
        // utterances simultaneously into the ONE shared `SerialAsrQueue`.
        let q0 = Arc::clone(&queue);
        let t0 = thread::spawn(move || -> MeetingResult<usize> {
            let mut clock = MeetingClock::with_origin(HostTimeBase::NANOS_1TO1, 1_000_000_000)?;
            let mut count = 0;
            for i in 0..4_u64 {
                let utt = PendingUtterance {
                    speaker: MeetingSpeaker::Me,
                    start_host_time: 1_000_000_000 + i * 500_000_000,
                    end_host_time: 1_000_000_000 + i * 500_000_000 + 200_000_000,
                    samples_16k: Zeroizing::new(vec![0.1_f32; 3_200]),
                };
                count += q0.transcribe(utt, &mut clock)?.len();
            }
            Ok(count)
        });

        let q1 = Arc::clone(&queue);
        let t1 = thread::spawn(move || -> MeetingResult<usize> {
            let mut clock = MeetingClock::with_origin(HostTimeBase::NANOS_1TO1, 1_000_000_000)?;
            let mut count = 0;
            for i in 0..4_u64 {
                let utt = PendingUtterance {
                    speaker: MeetingSpeaker::Others,
                    start_host_time: 1_000_000_000 + i * 500_000_000 + 100_000_000,
                    end_host_time: 1_000_000_000 + i * 500_000_000 + 300_000_000,
                    samples_16k: Zeroizing::new(vec![0.1_f32; 3_200]),
                };
                count += q1.transcribe(utt, &mut clock)?.len();
            }
            Ok(count)
        });

        let c0 = t0.join().map_err(|_| MeetingError::LockPoisoned {
            context: "test join t0",
        })??;
        let c1 = t1.join().map_err(|_| MeetingError::LockPoisoned {
            context: "test join t1",
        })??;

        assert_eq!(c0, 4);
        assert_eq!(c1, 4);
        assert_eq!(total_calls.load(Ordering::SeqCst), 8);
        assert_eq!(observed_max.load(Ordering::SeqCst), 1);
        assert_eq!(queue.max_in_flight_calls(), 1);
        assert_eq!(queue.zeroized_utterances(), 8);
        Ok(())
    }

    #[test]
    fn chronological_merger_orders_interleaved_crosstalk_and_out_of_order_asr_completions()
    -> MeetingResult<()> {
        let mut clock = MeetingClock::with_origin(
            HostTimeBase::APPLE_SILICON_24MHZ,
            24_000_000, // 1.000 s in 24 MHz ticks
        )?;

        let backend = FixtureAsrBackend::new([
            FixtureResponse::Text {
                text: "Second remark from Me".to_owned(),
                confidence: 0.95,
                delay: None,
            },
            FixtureResponse::Text {
                text: "First remark from Others".to_owned(),
                confidence: 0.94,
                delay: None,
            },
            FixtureResponse::Text {
                text: "Overlapping Me crosstalk".to_owned(),
                confidence: 0.92,
                delay: None,
            },
        ]);
        let queue = SerialAsrQueue::new(backend, None, None);

        // Simulate out-of-order ASR completion: t=2000ms arrives BEFORE t=500ms, followed by t=1000ms.
        let segs_late = queue.transcribe(
            PendingUtterance {
                speaker: MeetingSpeaker::Me,
                start_host_time: 24_000_000 + 24_000 * 2_000, // +2000 ms
                end_host_time: 24_000_000 + 24_000 * 2_800,
                samples_16k: Zeroizing::new(vec![0.1_f32; 12_800]),
            },
            &mut clock,
        )?;
        let segs_early = queue.transcribe(
            PendingUtterance {
                speaker: MeetingSpeaker::Others,
                start_host_time: 24_000_000 + 24_000 * 500, // +500 ms
                end_host_time: 24_000_000 + 24_000 * 1_400,
                samples_16k: Zeroizing::new(vec![0.1_f32; 14_400]),
            },
            &mut clock,
        )?;
        let segs_mid = queue.transcribe(
            PendingUtterance {
                speaker: MeetingSpeaker::Me,
                start_host_time: 24_000_000 + 24_000 * 1_000, // +1000 ms (overlaps Others)
                end_host_time: 24_000_000 + 24_000 * 1_700,
                samples_16k: Zeroizing::new(vec![0.1_f32; 11_200]),
            },
            &mut clock,
        )?;

        let dedup = TranscriptBleedDeduplicator::new(BleedGuardConfig::default())?;
        let mut merger = ChronologicalMerger::new(Some(dedup), 500);
        for s in segs_late.into_iter().chain(segs_early).chain(segs_mid) {
            merger.push(s);
        }

        let flushed = merger.flush();
        assert_eq!(flushed.bleed_suppressed, 0);
        assert_eq!(flushed.committed.len(), 3);
        assert_eq!(flushed.committed[0].speaker, MeetingSpeaker::Others);
        assert_eq!(flushed.committed[0].start_ms, 500);
        assert_eq!(flushed.committed[0].text(), "First remark from Others");

        assert_eq!(flushed.committed[1].speaker, MeetingSpeaker::Me);
        assert_eq!(flushed.committed[1].start_ms, 1_000);
        assert_eq!(flushed.committed[1].text(), "Overlapping Me crosstalk");

        assert_eq!(flushed.committed[2].speaker, MeetingSpeaker::Me);
        assert_eq!(flushed.committed[2].start_ms, 2_000);
        assert_eq!(flushed.committed[2].text(), "Second remark from Me");
        Ok(())
    }

    #[test]
    fn chronological_merger_drops_bleed_duplicate_from_me_and_attributes_to_others()
    -> MeetingResult<()> {
        let dedup = TranscriptBleedDeduplicator::new(BleedGuardConfig::default())?;
        let mut merger = ChronologicalMerger::new(Some(dedup), 500);

        merger.push(MeetingSegment {
            speaker: MeetingSpeaker::Me,
            start_ms: 1_040,
            end_ms: 2_240,
            host_time_ns: 2_040_000_000,
            text: SensitiveText::new("Welcome everyone to the roadmap review".to_owned()),
            words: Vec::new(),
        });
        merger.push(MeetingSegment {
            speaker: MeetingSpeaker::Others,
            start_ms: 1_000,
            end_ms: 2_200,
            host_time_ns: 2_000_000_000,
            text: SensitiveText::new("Welcome everyone to the roadmap review.".to_owned()),
            words: Vec::new(),
        });
        merger.push(MeetingSegment {
            speaker: MeetingSpeaker::Me,
            start_ms: 1_300,
            end_ms: 2_400,
            host_time_ns: 2_300_000_000,
            text: SensitiveText::new("Thanks, glad to be here today.".to_owned()),
            words: Vec::new(),
        });

        let flushed = merger.flush();
        assert_eq!(flushed.bleed_suppressed, 1);
        assert_eq!(flushed.committed.len(), 2);
        assert_eq!(flushed.committed[0].speaker, MeetingSpeaker::Others);
        assert_eq!(
            flushed.committed[0].text(),
            "Welcome everyone to the roadmap review."
        );
        assert_eq!(flushed.committed[1].speaker, MeetingSpeaker::Me);
        assert_eq!(
            flushed.committed[1].text(),
            "Thanks, glad to be here today."
        );
        Ok(())
    }
}
