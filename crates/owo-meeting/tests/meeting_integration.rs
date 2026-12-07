//! End-to-end headless TDD integration tests for `owo-meeting` (`SPEAK-11`).
//!
//! Runs with zero audio hardware, proving:
//! - Independent 48 kHz dual-channel `Ch0 (Me)` + `Ch1 (Others)` capture, `vDSP_desamp` 48->16 kHz,
//!   VAD segmentation, and chronological `mHostTime` merging under interleaving & crosstalk.
//! - Single shared `AsrBackend` queue (`max_in_flight == 1`, `0 MB` LLM, zero summaries).
//! - Built-in speaker bleed acoustic gate (15–60 ms delayed `Ch1` leakage into `Ch0`) and
//!   `±500 ms` transcript bleed deduplication, plus zero-overhead bypass on AirPods/headphones.
//! - Silent-zero `kTCCServiceAudioCapture` permission detection (`IsRunningOutput == 1` vs `0`).
//! - Incremental AEAD-encrypted live persistence into `owo-store` (`*.owoe` + `index.enc`) with
//!   zero plaintext `.md`/`.json` files and zero raw audio files anywhere on disk.

use std::collections::VecDeque;
use std::fs::{self, Permissions};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use owo_asr::{AsrBackend, AsrMetrics, AsrRequest, AsrResult, AsrSegment, AsrTranscript, WordSpan};
use owo_audio::{EnergySpectralVad, HostTimeBase, TransportType};
use owo_core::{InMemoryKeyProvider, PRIVATE_DIR_MODE, SessionMode, SpeakerLabel};
use owo_meeting::{
    AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH, FixtureAudioChunk, FixtureMicSource, FixtureTapSource,
    MeetingConfig, MeetingEvent, MeetingSession, PermissionMonitorConfig, ShmemAudioRing,
};
use owo_store::{INDEX_FILENAME, TranscriptStore};

/// Per-process counter that keeps each [`TestDir`] name unique across parallel tests.
static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Isolated `0700` test directory under Cargo's target tmpdir (never `/tmp`).
struct TestDir {
    /// The `0700` workspace directory; removed on drop.
    path: PathBuf,
}

impl TestDir {
    /// Creates a fresh `0700` dir `owo-mtg-<label>-<pid>-<n>`, wiping any stale one of that name.
    ///
    /// Fails on any filesystem error.
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-mtg-{label}-{pid}-{id}"));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        fs::set_permissions(&path, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    /// Restores `0700` and removes the tree; errors go to stderr.
    fn drop(&mut self) {
        if let Err(err) = fs::set_permissions(&self.path, Permissions::from_mode(0o700))
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-meeting test: failed to restore permissions on {}: {err}",
                self.path.display()
            );
        }
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-meeting test: failed to remove {}: {err}",
                self.path.display()
            );
        }
    }
}

/// Synthesizes `num_samples` of 48 kHz voiced formant speech at pitch `f0` Hz that triggers VAD.
///
/// 18 harmonics shaped by three vowel formants, with slow pitch and amplitude wobble, clamped to
/// `±0.95`. Deterministic.
fn synth_speech_48k(num_samples: usize, f0: f32) -> Vec<f32> {
    let sr = 48_000.0_f32;
    (0..num_samples)
        .map(|n| {
            let t = (n as f32) / sr;
            let f_inst = f0 * (1.0 + 0.04 * (2.0 * std::f32::consts::PI * 2.5 * t).sin());
            let env = 0.70 + 0.30 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
            let mut acc = 0.0_f32;
            for h in 1..=18 {
                let freq = f_inst * (h as f32);
                let g1 = (-((freq - 520.0) / 140.0).powi(2)).exp();
                let g2 = 0.75 * (-((freq - 1_350.0) / 220.0).powi(2)).exp();
                let g3 = 0.40 * (-((freq - 2_550.0) / 300.0).powi(2)).exp();
                let gain = (g1 + g2 + g3) / (h as f32).sqrt();
                acc += gain * (2.0 * std::f32::consts::PI * freq * t).sin();
            }
            (acc * env * 0.25).clamp(-0.95, 0.95)
        })
        .collect()
}

/// Scripted ASR backend tracking max concurrency (`<= 1`) and returning canned texts.
struct ScriptedSingleAsr {
    /// Texts returned in call order; `"fallback segment"` once empty.
    responses: VecDeque<String>,
    /// Calls in flight right now.
    active: Arc<AtomicUsize>,
    /// Highest `active` seen; shared so the test can read it after the session takes the backend.
    max_active: Arc<AtomicUsize>,
    /// Total calls; shared for the same reason.
    calls: Arc<AtomicUsize>,
}

impl ScriptedSingleAsr {
    /// Builds a backend that answers with `texts` in order, all counters at zero.
    fn new(texts: impl IntoIterator<Item = &'static str>) -> Self {
        Self {
            responses: texts.into_iter().map(str::to_owned).collect(),
            active: Arc::new(AtomicUsize::new(0)),
            max_active: Arc::new(AtomicUsize::new(0)),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl AsrBackend for ScriptedSingleAsr {
    /// Returns the next scripted text as one segment and one word spanning the whole request.
    ///
    /// Fails only if the span is rejected, which leaves `active` incremented.
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(cur, Ordering::SeqCst);
        self.calls.fetch_add(1, Ordering::SeqCst);

        let text = self
            .responses
            .pop_front()
            .unwrap_or_else(|| "fallback segment".to_owned());
        let dur_ms = request.duration_ms();
        let word = WordSpan::new(text.clone(), 0, dur_ms, 0.95)?;
        let seg = AsrSegment::new(text, 0, dur_ms, vec![word], 0.95)?;

        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(AsrTranscript {
            segments: vec![seg],
            metrics: AsrMetrics {
                audio_duration_ms: dur_ms,
                clauses_dispatched: 1,
                ..AsrMetrics::default()
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "scripted-single-asr"
    }
}

/// Recursively lists every non-directory path under `root`.
///
/// Fails on any `read_dir` error.
fn collect_all_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            out.extend(collect_all_files(&path)?);
        } else {
            out.push(path);
        }
    }
    Ok(out)
}

#[test]
fn end_to_end_dual_channel_meeting_streams_encrypted_segments_with_zero_plaintext_or_audio_files()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-encrypted")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::APPLE_SILICON_24MHZ;
    let origin_ht = 24_000_000_u64;
    let chunk_48k = 4_800_usize;
    let ticks_per_100ms = timebase.samples_to_ticks(chunk_48k as u64, 48_000)?;

    let me_voice = synth_speech_48k(chunk_48k * 6, 130.0);
    let others_voice = synth_speech_48k(chunk_48k * 6, 210.0);
    let silence = vec![0.0_f32; chunk_48k];

    // Timeline (30 x 100 ms = 3.0 s total):
    // - Others speaks at t = 200..800 ms, then silence -> commits utterance #1 ("Remote intro")
    // - Me speaks at t = 1100..1700 ms, then silence -> commits utterance #2 ("Local reply")
    // - Others speaks again at t = 2000..2600 ms -> commits on stop/flush ("Remote follow up")
    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();

    for step in 0..30_usize {
        let ht = origin_ht + (step as u64) * ticks_per_100ms;

        let ch1_pcm = if (2..8).contains(&step) {
            others_voice[(step - 2) * chunk_48k..(step - 1) * chunk_48k].to_vec()
        } else if (20..26).contains(&step) {
            others_voice[(step - 20) * chunk_48k..(step - 19) * chunk_48k].to_vec()
        } else {
            silence.clone()
        };
        ch1_chunks.push(FixtureAudioChunk::new(ch1_pcm, ht).with_running_output(true));

        let ch0_pcm = if (11..17).contains(&step) {
            me_voice[(step - 11) * chunk_48k..(step - 10) * chunk_48k].to_vec()
        } else {
            silence.clone()
        };
        ch0_chunks.push(FixtureAudioChunk::new(ch0_pcm, ht));
    }

    let mic = FixtureMicSource::new(48_000, ch0_chunks);
    // Headphones/AirPods transport bypasses acoustic speaker bleed gate.
    let tap = FixtureTapSource::new(48_000, ch1_chunks, TransportType::Bluetooth);

    let asr = ScriptedSingleAsr::new([
        "Remote intro from the team.",
        "Local reply confirming the plan.",
        "Remote follow up before wrapping.",
    ]);
    let asr_max_active = Arc::clone(&asr.max_active);

    let mut cfg = MeetingConfig::new("meeting-e2e-001");
    cfg.title = Some("Weekly Engineering Sync".to_owned());
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        asr,
        store,
        timebase,
    )?;
    assert!(
        !session.is_bleed_guard_active(),
        "AirPods/Bluetooth output must bypass built-in speaker bleed guard"
    );

    let mut committed_during_stream = 0_usize;
    for _ in 0..30 {
        for ev in session.step()? {
            if let MeetingEvent::SegmentCommitted { .. } = ev {
                committed_during_stream += 1;
            }
        }
    }
    assert!(
        committed_during_stream >= 2,
        "segments must stream incrementally into owo-store before stop() (got {committed_during_stream})"
    );

    let stop_events = session.stop()?;
    assert!(
        stop_events
            .iter()
            .any(|e| matches!(e, MeetingEvent::SessionStopped { total_segments: 3 }))
    );

    assert_eq!(session.max_asr_in_flight(), 1);
    assert_eq!(asr_max_active.load(Ordering::SeqCst), 1);

    let loaded = session
        .store()
        .load("meeting-e2e-001")?
        .ok_or("expected encrypted transcript in owo-store")?;
    assert_eq!(loaded.record.mode, SessionMode::Meeting);
    assert_eq!(loaded.record.segments.len(), 3);
    assert_eq!(loaded.record.segments[0].speaker, SpeakerLabel::Others);
    assert_eq!(
        loaded.record.segments[0].text,
        "Remote intro from the team."
    );
    assert_eq!(loaded.record.segments[1].speaker, SpeakerLabel::Me);
    assert_eq!(
        loaded.record.segments[1].text,
        "Local reply confirming the plan."
    );
    assert_eq!(loaded.record.segments[2].speaker, SpeakerLabel::Others);
    assert_eq!(
        loaded.record.segments[2].text,
        "Remote follow up before wrapping."
    );
    assert!(loaded.record.segments[0].start_ms < loaded.record.segments[1].start_ms);
    assert!(loaded.record.segments[1].start_ms < loaded.record.segments[2].start_ms);

    let files = collect_all_files(dir.path())?;
    assert_eq!(
        files.len(),
        2,
        "expected only <id>.owoe and index.enc on disk"
    );
    for path in &files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        assert!(
            name == "meeting-e2e-001.owoe" || name == INDEX_FILENAME,
            "unexpected file written to disk: {name}"
        );
        let raw_bytes = fs::read(path)?;
        let raw_lossy = String::from_utf8_lossy(&raw_bytes);
        assert!(
            !raw_lossy.contains("Remote intro from the team"),
            "encrypted store file must never contain plaintext transcript bytes"
        );
    }

    Ok(())
}

#[test]
fn end_to_end_builtin_speaker_bleed_suppresses_delayed_ch1_leakage_into_ch0()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-bleed")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::NANOS_1TO1;
    let origin_ht = 1_000_000_000_u64;
    let chunk_16k = 1_600_usize;
    // 60 ms: the far end of the speaker-to-mic delay the bleed gate must catch.
    let delay_samples = 960_usize;

    let mut seed = 0x4242_1337_9999_0001_u64;
    let ch1_speech: Vec<f32> = (0..chunk_16k * 10)
        .map(|n| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let noise = ((seed >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
            let t = (n as f32) / 16_000.0;
            let formant = 0.55 * (2.0 * std::f32::consts::PI * 520.0 * t).sin()
                + 0.35 * (2.0 * std::f32::consts::PI * 1_350.0 * t).sin();
            (0.30 * formant + 0.12 * noise).clamp(-0.95, 0.95)
        })
        .collect();

    let total_samples = chunk_16k * 16;
    let mut ch1_full = vec![0.0_f32; total_samples];
    ch1_full[chunk_16k..chunk_16k * 11].copy_from_slice(&ch1_speech);

    // Ch0 hears only Ch1's bleed (60 ms late, 0.40 gain), never speech of its own.
    let mut ch0_full = vec![0.0_f32; total_samples];
    for (dst, &src) in ch0_full[delay_samples..]
        .iter_mut()
        .zip(&ch1_full[..total_samples - delay_samples])
    {
        *dst = 0.40 * src;
    }

    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();
    for step in 0..16_usize {
        let start = step * chunk_16k;
        let end = start + chunk_16k;
        let ht = origin_ht + (step as u64) * 100_000_000;
        ch1_chunks.push(
            FixtureAudioChunk::new(ch1_full[start..end].to_vec(), ht).with_running_output(true),
        );
        ch0_chunks.push(FixtureAudioChunk::new(ch0_full[start..end].to_vec(), ht));
    }

    let mic = FixtureMicSource::new(16_000, ch0_chunks);
    let tap = FixtureTapSource::new(16_000, ch1_chunks, TransportType::BuiltIn);
    let asr = ScriptedSingleAsr::new(["Remote speaker discussing quarterly goals."]);
    let asr_calls = Arc::clone(&asr.calls);

    let mut cfg = MeetingConfig::new("meeting-bleed-001");
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        asr,
        store,
        timebase,
    )?;
    assert!(session.is_bleed_guard_active());

    for _ in 0..16 {
        let _ = session.step()?;
    }
    let _ = session.stop()?;

    let stats = session.stats();
    assert!(
        stats.acoustic_bleed_frames_gated >= 55,
        "lockstep acoustic echo gate must suppress almost all 60 ms delayed Ch1 bleed frames (gated {})",
        stats.acoustic_bleed_frames_gated
    );
    assert_eq!(
        asr_calls.load(Ordering::SeqCst),
        1,
        "acoustic echo gate should prevent pure 60 ms speaker bleed from ever triggering a ghost Ch0 ASR call"
    );

    let loaded = session
        .store()
        .load("meeting-bleed-001")?
        .ok_or("expected encrypted transcript")?;
    assert!(
        !loaded.record.segments.is_empty(),
        "Others utterance must be transcribed and saved"
    );
    assert!(
        loaded
            .record
            .segments
            .iter()
            .all(|seg| seg.speaker == SpeakerLabel::Others),
        "pure built-in speaker bleed must NEVER produce ghost Me segments"
    );

    Ok(())
}

#[test]
fn tap_ring_overflow_surfaces_as_ch1_dropped_samples_in_meeting_stats()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("tap-dropped")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let tap = ShmemAudioRing::new(1_024, 16_000, TransportType::BuiltIn)?;
    assert_eq!(tap.push_chunk(&[0.0_f32; 1_500], 1_000_000_000), 1_024);
    let mic = FixtureMicSource::new(16_000, Vec::new());

    let mut session = MeetingSession::start(
        MeetingConfig::new("meeting-dropped-001"),
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        ScriptedSingleAsr::new([]),
        store,
        HostTimeBase::NANOS_1TO1,
    )?;
    let _ = session.step()?;
    assert_eq!(session.stats().ch1_dropped_samples, 476);

    let _ = session.stop()?;
    assert_eq!(session.stats().ch1_dropped_samples, 476);
    Ok(())
}

#[test]
fn end_to_end_silent_zero_permission_monitor_fires_only_when_process_outputs_audio()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-perm")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::NANOS_1TO1;
    let origin_ht = 1_000_000_000_u64;
    let zeros_100ms = vec![0.0_f32; 1_600];

    // Phase 1: 2.0 s of zero Ch1 with IsRunningOutput == false (quiet meeting -> NO alert).
    // Phase 2: 1.6 s of zero Ch1 with IsRunningOutput == true (TCC denied -> MUST emit alert).
    let mut ch1_chunks = Vec::new();
    let mut ch0_chunks = Vec::new();
    for step in 0..36_usize {
        let ht = origin_ht + (step as u64) * 100_000_000;
        let running = step >= 20;
        ch1_chunks
            .push(FixtureAudioChunk::new(zeros_100ms.clone(), ht).with_running_output(running));
        ch0_chunks.push(FixtureAudioChunk::new(zeros_100ms.clone(), ht));
    }

    let mic = FixtureMicSource::new(16_000, ch0_chunks);
    let tap = FixtureTapSource::new(16_000, ch1_chunks, TransportType::BuiltIn);
    let asr = ScriptedSingleAsr::new([]);

    let mut cfg = MeetingConfig::new("meeting-perm-001");
    cfg.permission_monitor = PermissionMonitorConfig {
        sustained_zero_window_ms: 1_500,
        zero_rms_threshold: 1e-6,
    };

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        asr,
        store,
        timebase,
    )?;

    let mut denied_step: Option<usize> = None;
    for step in 0..36 {
        for ev in session.step()? {
            if let MeetingEvent::AudioCapturePermissionDenied {
                sustained_zero_ms,
                settings_path,
            } = ev
            {
                assert!(sustained_zero_ms >= 1_500);
                assert_eq!(settings_path, AUDIO_CAPTURE_PERMISSION_SETTINGS_PATH);
                denied_step = Some(step);
            }
        }
        if step < 20 {
            assert!(
                denied_step.is_none(),
                "must never false-trigger while IsRunningOutput == 0"
            );
        }
    }

    assert_eq!(
        denied_step,
        Some(34),
        "must fire after 15 x 100 ms chunks of sustained zeros during active output"
    );

    let _ = session.stop()?;
    Ok(())
}

#[test]
fn long_others_utterance_with_overlapping_short_me_crosstalk_preserves_chronological_order()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-long-crosstalk")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::NANOS_1TO1;
    let origin_ht = 1_000_000_000_u64;
    let chunk_48k = 4_800_usize;

    // Others speaks continuously from t = 100 ms .. 1900 ms (1.8 s).
    // Me interjects briefly from t = 500 ms .. 900 ms (400 ms) -> finishes VAD BEFORE Others!
    let others_voice = synth_speech_48k(chunk_48k * 18, 210.0);
    let me_voice = synth_speech_48k(chunk_48k * 4, 130.0);
    let silence = vec![0.0_f32; chunk_48k];

    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();
    for step in 0..24_usize {
        let ht = origin_ht + (step as u64) * 100_000_000;
        let ch1_pcm = if (1..19).contains(&step) {
            others_voice[(step - 1) * chunk_48k..step * chunk_48k].to_vec()
        } else {
            silence.clone()
        };
        let ch0_pcm = if (5..9).contains(&step) {
            me_voice[(step - 5) * chunk_48k..(step - 4) * chunk_48k].to_vec()
        } else {
            silence.clone()
        };
        ch1_chunks.push(FixtureAudioChunk::new(ch1_pcm, ht).with_running_output(true));
        ch0_chunks.push(FixtureAudioChunk::new(ch0_pcm, ht));
    }

    let mic = FixtureMicSource::new(48_000, ch0_chunks);
    let tap = FixtureTapSource::new(48_000, ch1_chunks, TransportType::Bluetooth);
    // Notice ASR order: Me finishes VAD first (at t=1100 ms), Others finishes second (at t=2100 ms)!
    let asr = ScriptedSingleAsr::new([
        "Quick local agreement.",
        "Long remote explanation spanning nearly two seconds.",
    ]);

    let mut cfg = MeetingConfig::new("meeting-crosstalk-order");
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        asr,
        store,
        timebase,
    )?;

    for _ in 0..24 {
        let _ = session.step()?;
    }
    let _ = session.stop()?;

    let loaded = session
        .store()
        .load("meeting-crosstalk-order")?
        .ok_or("expected encrypted transcript")?;
    assert_eq!(loaded.record.segments.len(), 2);
    // Even though Me completed VAD/ASR 1 second earlier, safe active-speech watermarking holds Me
    // so Others (start ~100 ms) is emitted strictly BEFORE Me (start ~500 ms)!
    assert_eq!(loaded.record.segments[0].speaker, SpeakerLabel::Others);
    assert_eq!(
        loaded.record.segments[0].text,
        "Long remote explanation spanning nearly two seconds."
    );
    assert_eq!(loaded.record.segments[1].speaker, SpeakerLabel::Me);
    assert_eq!(loaded.record.segments[1].text, "Quick local agreement.");
    assert!(
        loaded.record.segments[0].start_ms < loaded.record.segments[1].start_ms,
        "Others ({} ms) must strictly precede Me ({} ms) with no timestamp clamping",
        loaded.record.segments[0].start_ms,
        loaded.record.segments[1].start_ms
    );
    Ok(())
}

#[test]
fn end_to_end_earshot_vad_dual_channel_session_commits_clean_encrypted_transcript()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_audio::EarshotVad;

    let dir = TestDir::new("e2e-earshot")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::APPLE_SILICON_24MHZ;
    let origin_ht = 48_000_000_u64;
    let chunk_48k = 4_800_usize;
    let ticks_per_100ms = timebase.samples_to_ticks(chunk_48k as u64, 48_000)?;

    let voice = synth_speech_48k(chunk_48k * 6, 135.0);
    let silence = vec![0.0_f32; chunk_48k];

    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();
    for step in 0..14_usize {
        let ht = origin_ht + (step as u64) * ticks_per_100ms;
        let ch0_pcm = if (1..7).contains(&step) {
            voice[(step - 1) * chunk_48k..step * chunk_48k].to_vec()
        } else {
            silence.clone()
        };
        ch0_chunks.push(FixtureAudioChunk::new(ch0_pcm, ht));
        ch1_chunks.push(FixtureAudioChunk::new(silence.clone(), ht).with_running_output(false));
    }

    let mic = FixtureMicSource::new(48_000, ch0_chunks);
    let tap = FixtureTapSource::new(48_000, ch1_chunks, TransportType::Usb);
    let asr = ScriptedSingleAsr::new(["Earshot VAD dual-channel check."]);

    let mut cfg = MeetingConfig::new("meeting-earshot-001");
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EarshotVad::new()),
        Box::new(EarshotVad::new()),
        asr,
        store,
        timebase,
    )?;

    for _ in 0..14 {
        let _ = session.step()?;
    }
    let _ = session.stop()?;

    let loaded = session
        .store()
        .load("meeting-earshot-001")?
        .ok_or("expected encrypted transcript")?;
    assert_eq!(loaded.record.segments.len(), 1);
    assert_eq!(loaded.record.segments[0].speaker, SpeakerLabel::Me);
    assert_eq!(
        loaded.record.segments[0].text,
        "Earshot VAD dual-channel check."
    );
    Ok(())
}

/// Synthesizes 48 kHz voiced formant speech with custom pitch and formant centers for diarization tests.
fn synth_distinct_voice_48k(num_samples: usize, f0: f32, f1: f32, f2: f32) -> Vec<f32> {
    let sr = 48_000.0_f32;
    (0..num_samples)
        .map(|n| {
            let t = (n as f32) / sr;
            let f_inst = f0 * (1.0 + 0.02 * (2.0 * std::f32::consts::PI * 3.0 * t).sin());
            let mut acc = 0.0_f32;
            for h in 1..=16 {
                let freq = f_inst * (h as f32);
                let g1 = (-((freq - f1) / 140.0).powi(2)).exp();
                let g2 = 0.8 * (-((freq - f2) / 220.0).powi(2)).exp();
                let gain = (g1 + g2) / (h as f32).sqrt();
                acc += gain * (2.0 * std::f32::consts::PI * freq * t).sin();
            }
            (acc * 0.45).clamp(-0.95, 0.95)
        })
        .collect()
}

#[test]
fn end_to_end_multi_speaker_diarization_persists_and_exports_speaker_1_2_3_with_me()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-diarize")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let timebase = HostTimeBase::APPLE_SILICON_24MHZ;
    let ticks_per_100ms = 2_400_000_u64;
    let origin_ht = 24_000_000_u64;

    let silence_100ms = vec![0.0_f32; 4_800];
    let spk1_voice = synth_distinct_voice_48k(4_800 * 6, 105.0, 420.0, 1_100.0);
    let spk2_voice = synth_distinct_voice_48k(4_800 * 6, 195.0, 720.0, 1_850.0);
    let spk3_voice = synth_distinct_voice_48k(4_800 * 6, 295.0, 950.0, 2_600.0);
    let me_voice = synth_distinct_voice_48k(4_800 * 6, 150.0, 560.0, 1_450.0);

    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();
    for step in 0..52_usize {
        let ht = origin_ht + (step as u64) * ticks_per_100ms;

        let ch0 = if (11..17).contains(&step) {
            let off = (step - 11) * 4_800;
            me_voice[off..off + 4_800].to_vec()
        } else {
            silence_100ms.clone()
        };
        let ch1 = if (2..8).contains(&step) {
            let off = (step - 2) * 4_800;
            spk1_voice[off..off + 4_800].to_vec()
        } else if (20..26).contains(&step) {
            let off = (step - 20) * 4_800;
            spk2_voice[off..off + 4_800].to_vec()
        } else if (29..35).contains(&step) {
            let off = (step - 29) * 4_800;
            spk3_voice[off..off + 4_800].to_vec()
        } else if (38..44).contains(&step) {
            let off = (step - 38) * 4_800;
            spk1_voice[off..off + 4_800].to_vec()
        } else {
            silence_100ms.clone()
        };

        ch0_chunks.push(FixtureAudioChunk::new(ch0, ht));
        ch1_chunks.push(FixtureAudioChunk::new(ch1, ht).with_running_output(true));
    }

    let mic = FixtureMicSource::new(48_000, ch0_chunks);
    let tap = FixtureTapSource::new(48_000, ch1_chunks, TransportType::Bluetooth);
    let asr = ScriptedSingleAsr::new([
        "Speaker one kicks off the review.",
        "Me confirms the timeline.",
        "Speaker two shares design notes.",
        "Speaker three raises a security check.",
        "Speaker one wraps up action items.",
    ]);

    let mut cfg = MeetingConfig::new("meeting-diarize-001");
    cfg.title = Some("Architecture Review".to_owned());
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;
    cfg.diarizer.acoustic_fallback_enabled = true;

    let mut session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        asr,
        store,
        timebase,
    )?;
    assert_eq!(session.diarizer_backend_name(), "acoustic-cluster");

    let mut observed_event_speakers = Vec::new();
    for ev in session.drain_available(60)? {
        if let MeetingEvent::SegmentCommitted { segment, .. } = ev {
            observed_event_speakers.push(segment.speaker.to_speaker_label());
        }
    }
    for ev in session.stop()? {
        if let MeetingEvent::SegmentCommitted { segment, .. } = ev {
            observed_event_speakers.push(segment.speaker.to_speaker_label());
        }
    }

    let expected_speakers = vec![
        SpeakerLabel::Speaker(1),
        SpeakerLabel::Me,
        SpeakerLabel::Speaker(2),
        SpeakerLabel::Speaker(3),
        SpeakerLabel::Speaker(1),
    ];
    assert_eq!(observed_event_speakers, expected_speakers);

    let loaded = session
        .store()
        .load("meeting-diarize-001")?
        .ok_or("expected encrypted diarized transcript")?;
    let persisted_speakers: Vec<SpeakerLabel> =
        loaded.record.segments.iter().map(|s| s.speaker).collect();
    assert_eq!(persisted_speakers, expected_speakers);

    let rendered_md = owo_store::render_transcript_markdown(&loaded);
    for rendered in [loaded.clean_text.as_str(), rendered_md.as_str()] {
        assert!(
            rendered.contains("Me: Me confirms the timeline."),
            "{rendered}"
        );
        assert!(
            rendered.contains("Speaker 1: Speaker one kicks off the review."),
            "{rendered}"
        );
        assert!(
            rendered.contains("Speaker 2: Speaker two shares design notes."),
            "{rendered}"
        );
        assert!(
            rendered.contains("Speaker 3: Speaker three raises a security check."),
            "{rendered}"
        );
        assert!(
            rendered.contains("Speaker 1: Speaker one wraps up action items."),
            "{rendered}"
        );
    }
    Ok(())
}

#[test]
fn end_to_end_surfaces_mic_and_tap_audio_drops_as_events_and_stats()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("e2e-drops")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;

    let mic = FixtureMicSource::new(16_000, Vec::new()).with_dropped_samples(128);
    let tap = FixtureTapSource::new(16_000, Vec::new(), TransportType::Bluetooth)
        .with_dropped_samples(512);

    let mut session = MeetingSession::start(
        MeetingConfig::new("meeting-drops-001"),
        mic,
        tap,
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        ScriptedSingleAsr::new([]),
        store,
        HostTimeBase::NANOS_1TO1,
    )?;

    let events = session.step()?;
    assert!(events.iter().any(|ev| matches!(
        ev,
        MeetingEvent::AudioDropped {
            speaker: owo_meeting::MeetingSpeaker::Me,
            dropped_samples: 128,
            total_dropped_samples: 128,
        }
    )));
    assert!(events.iter().any(|ev| matches!(
        ev,
        MeetingEvent::AudioDropped {
            speaker: owo_meeting::MeetingSpeaker::Others,
            dropped_samples: 512,
            total_dropped_samples: 512,
        }
    )));

    let second = session.step()?;
    assert!(
        !second
            .iter()
            .any(|ev| matches!(ev, MeetingEvent::AudioDropped { .. }))
    );

    let stats = session.stats();
    assert_eq!(stats.ch0_dropped_samples, 128);
    assert_eq!(stats.ch1_dropped_samples, 512);

    let _ = session.stop()?;
    Ok(())
}

#[test]
fn remote_diarizer_returning_me_is_coerced_to_others_and_default_falls_back_gracefully()
-> Result<(), Box<dyn std::error::Error>> {
    struct MisbehavingMeDiarizer;
    impl owo_meeting::SpeakerDiarizer for MisbehavingMeDiarizer {
        fn identify_speaker(
            &mut self,
            _samples_16k: &[f32],
            _start_ms: u64,
            _end_ms: u64,
        ) -> owo_meeting::MeetingResult<SpeakerLabel> {
            Ok(SpeakerLabel::Me)
        }
        fn reset(&mut self) {}
        fn backend_name(&self) -> &'static str {
            "misbehaving-test"
        }
    }

    let dir = TestDir::new("e2e-diarize-coerce")?;
    let store = TranscriptStore::open(dir.path(), InMemoryKeyProvider::new())?;
    let timebase = HostTimeBase::APPLE_SILICON_24MHZ;
    let origin_ht = 24_000_000_u64;
    let voice = synth_distinct_voice_48k(4_800 * 5, 195.0, 720.0, 1_850.0);
    let silence = vec![0.0_f32; 4_800];

    let mut ch0_chunks = Vec::new();
    let mut ch1_chunks = Vec::new();
    for step in 0..12_usize {
        let ht = origin_ht + (step as u64) * 2_400_000;
        let ch1 = if (1..6).contains(&step) {
            let off = (step - 1) * 4_800;
            voice[off..off + 4_800].to_vec()
        } else {
            silence.clone()
        };
        ch0_chunks.push(FixtureAudioChunk::new(silence.clone(), ht));
        ch1_chunks.push(FixtureAudioChunk::new(ch1, ht).with_running_output(true));
    }

    let mut cfg = MeetingConfig::new("meeting-diarize-coerce");
    cfg.vad.clause_pause_ms = 200;
    cfg.vad.pre_roll_ms = 64;
    let mut session = MeetingSession::start(
        cfg,
        FixtureMicSource::new(48_000, ch0_chunks),
        FixtureTapSource::new(48_000, ch1_chunks, TransportType::Bluetooth),
        Box::new(EnergySpectralVad::new()),
        Box::new(EnergySpectralVad::new()),
        ScriptedSingleAsr::new(["Remote turn stays remote."]),
        store,
        timebase,
    )?;
    assert_eq!(session.diarizer_backend_name(), "none");
    session = session.with_diarizer(Box::new(MisbehavingMeDiarizer));
    assert_eq!(session.diarizer_backend_name(), "misbehaving-test");

    let _ = session.drain_available(20)?;
    let _ = session.stop()?;

    let loaded = session
        .store()
        .load("meeting-diarize-coerce")?
        .ok_or("expected encrypted transcript")?;
    assert_eq!(loaded.record.segments.len(), 1);
    assert_eq!(loaded.record.segments[0].speaker, SpeakerLabel::Others);
    Ok(())
}
