use std::sync::atomic::{AtomicUsize, Ordering};

use owo_asr::{AsrMetrics, AsrResult, AsrSegment, AsrTranscript, FilterDiagnosticFlag, WordSpan};
use owo_audio::{
    AudioTransferRing, DEFAULT_TRANSFER_RING_CAPACITY, MeterRing, VAD_FRAME_SAMPLES, VadDecision,
};

use super::*;

#[test]
fn mic_drops_count_from_the_dictation_start_and_restart_on_a_rebuilt_ring() {
    let (mut tx, _rx) = AudioTransferRing::channel(4_096);
    let stats = tx.stats();
    tx.push_chunk(&vec![0.0; 5_000], 0);
    let start = stats.dropped_samples();
    tx.push_chunk(&vec![0.0; 100], 0);
    assert_eq!(mic_drops_since(&stats, start, &stats), 100);

    let (mut rebuilt, _rebuilt_rx) = AudioTransferRing::channel(4_096);
    rebuilt.push_chunk(&vec![0.0; 4_106], 0);
    assert_eq!(mic_drops_since(&stats, start, &rebuilt.stats()), 10);
}

/// Fake ASR that records each request's sample count and answers `utterance<n>` for the n-th call.
struct RecordingAsrBackend {
    /// Calls so far, shared so the test reads it after the backend moves into the session.
    calls: Arc<AtomicUsize>,
    /// 16 kHz sample count of each request, in call order.
    received_samples: Arc<Mutex<Vec<usize>>>,
}

impl AsrBackend for RecordingAsrBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut guard) = self.received_samples.lock() {
            guard.push(request.samples_16k().len());
        }
        let dur = request.duration_ms().max(1);
        let label = format!("utterance{n}");
        let word = WordSpan::new(label.clone(), 0, dur, 0.95)?;
        let seg = AsrSegment::new(label, 0, dur, vec![word], 0.95)?;
        Ok(AsrTranscript {
            segments: vec![seg],
            metrics: AsrMetrics {
                audio_duration_ms: dur,
                inference_ms: 2.0,
                rtfx: AsrMetrics::compute_rtfx(dur, 2.0),
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        true
    }

    fn backend_name(&self) -> &'static str {
        "recording-test-asr"
    }
}

/// Deterministic threshold VAD for headless pipeline tests (no neural dependency on synthetic tones).
struct RmsTestVad(f32);

impl VadEngine for RmsTestVad {
    fn process_frame(&mut self, frame: &[f32]) -> owo_audio::AudioResult<VadDecision> {
        let rms = owo_audio::rms_safe(frame);
        if rms >= self.0 {
            Ok(VadDecision {
                is_speech: true,
                probability: 0.90,
            })
        } else {
            Ok(VadDecision {
                is_speech: false,
                probability: 0.05,
            })
        }
    }

    fn frame_samples(&self) -> usize {
        VAD_FRAME_SAMPLES
    }

    fn reset(&mut self) {}
}

/// `samples` of a 440 Hz sine at 48 kHz with peak `amplitude`; loud enough at 0.25 to pass
/// `RmsTestVad(0.05)` as speech.
fn synth_48k_tone(samples: usize, amplitude: f32) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = (i as f32) / 48_000.0;
            amplitude * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
        })
        .collect()
}

#[test]
fn xpc_asr_flavor_reports_a_missing_asr_as_unavailable() {
    let with = |name: Option<&str>| CoreBackends {
        asr_backend: name.map(str::to_owned),
        ..CoreBackends::default()
    };
    assert_eq!(
        asr_flavor_of(&with(Some("coreml-ane-parakeet-tdt"))),
        LiveAsrFlavor::CoreMlParakeetAne
    );
    assert_eq!(
        asr_flavor_of(&with(Some("apple-speech-macos26"))),
        LiveAsrFlavor::AppleOnDeviceSpeech
    );
    assert_eq!(
        asr_flavor_of(&with(Some("unavailable"))),
        LiveAsrFlavor::Unavailable
    );
    assert_eq!(asr_flavor_of(&with(None)), LiveAsrFlavor::Unavailable);
}

#[test]
fn empty_transcript_after_dispatched_speech_is_a_failure_not_silence() {
    let metrics = |clauses_dispatched, diagnostic_flags| AsrMetrics {
        audio_duration_ms: 1_000,
        inference_ms: 1.0,
        rtfx: 1.0,
        clauses_dispatched,
        clauses_suppressed: 0,
        finalize_ms: 0.0,
        diagnostic_flags,
    };
    assert!(matches!(
        empty_transcript_event(7, &metrics(0, vec![FilterDiagnosticFlag::SilenceGated])),
        WorkerEvent::DictationEmpty { session_id: 7 }
    ));
    assert!(matches!(
        empty_transcript_event(
            7,
            &metrics(1, vec![FilterDiagnosticFlag::BagOfHallucinationsSuppressed])
        ),
        WorkerEvent::DictationEmpty { session_id: 7 }
    ));
    assert!(matches!(
        empty_transcript_event(7, &metrics(2, vec![FilterDiagnosticFlag::NonSpeechGated])),
        WorkerEvent::DictationFailed { session_id: 7, ref reason } if reason.contains("no text")
    ));
}

#[test]
fn clamp_preroll_ms_respects_speak_config_default_and_ring_bounds() {
    assert_eq!(clamp_preroll_ms(owo_core::DEFAULT_PRE_ROLL_MS), 180);
    assert_eq!(clamp_preroll_ms(0), PRE_ROLL_MIN_MS);
    assert_eq!(clamp_preroll_ms(350), 350);
    assert_eq!(clamp_preroll_ms(2_000), PRE_ROLL_MAX_MS);
}

#[test]
fn post_release_tail_grace_constants_exceed_vad_hangover() {
    assert_eq!(POST_RELEASE_TAIL_GRACE_MS, 350);
    assert_eq!(POST_RELEASE_SILENCE_STOP_MS, 200);
    const { assert!(POST_RELEASE_SILENCE_STOP_MS >= owo_asr::VAD_HANGOVER_MS) };
}

#[test]
fn preroll_snapshot_injects_aligned_16ms_frames_into_asr_at_start_dictation()
-> Result<(), Box<dyn std::error::Error>> {
    let tb = HostTimeBase::NANOS_1TO1;
    let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
    let (meter_tx, _meter_rx) = MeterRing::channel(32);
    let mut dsp = DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

    let preroll_48k = synth_48k_tone(19_200, 0.25); // 400 ms @ 48 kHz -> 6400 samples @ 16 kHz
    for (idx, chunk) in preroll_48k.chunks(1_920).enumerate() {
        let ts = (idx as u64) * 40_000_000;
        tx.push_chunk(chunk, ts);
        let _ = dsp.poll_once()?;
    }

    // Snapshot 350 ms (5600 samples = 21 * 256 + 224 remainder) at StartDictation.
    let snap = dsp.snapshot_preroll(350)?;
    assert_eq!(snap.samples.len(), 5_600);
    dsp.clear_vad_accum();

    let calls = Arc::new(AtomicUsize::new(0));
    let received = Arc::new(Mutex::new(Vec::new()));
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::clone(&calls),
        received_samples: Arc::clone(&received),
    }));
    let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
    let mut preroll_vad = RmsTestVad(0.05);
    let injected = inject_preroll_snapshot_into_asr(&snap, &mut preroll_vad, &mut asr, tb)?;
    assert_eq!(injected, 5_600);

    let transcript = asr.finalize()?;
    assert_eq!(transcript.full_text().expose(), "utterance1");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let sizes = received.lock().map_err(|_| "lock poisoned")?;
    assert_eq!(sizes.as_slice(), &[5_600]);
    Ok(())
}

#[test]
fn drain_dsp_frames_into_asr_returns_the_error_instead_of_dropping_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let tb = HostTimeBase::NANOS_1TO1;
    let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
    let (meter_tx, _meter_rx) = MeterRing::channel(64);
    let mut dsp = DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::new(AtomicUsize::new(0)),
        received_samples: Arc::new(Mutex::new(Vec::new())),
    }));
    let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;

    let mut chunk = synth_48k_tone(7_680, 0.25);
    chunk[100] = f32::NAN;
    tx.push_chunk(&chunk, 1_000_000);
    let drained = drain_dsp_frames_into_asr(&mut dsp, &mut asr, |_| {});
    assert!(
        drained.is_err(),
        "a failed DSP step must fail the drain: {drained:?}"
    );
    Ok(())
}

#[test]
fn preroll_injection_returns_the_asr_error_instead_of_dropping_frames()
-> Result<(), Box<dyn std::error::Error>> {
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::new(AtomicUsize::new(0)),
        received_samples: Arc::new(Mutex::new(Vec::new())),
    }));
    let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
    let snap = PreRollSnapshot {
        samples: owo_core::SensitivePcm::from_samples(&[f32::NAN; 600]),
        start_host_time: 0,
        sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
    };
    let injected = inject_preroll_snapshot_into_asr(
        &snap,
        &mut RmsTestVad(0.05),
        &mut asr,
        HostTimeBase::NANOS_1TO1,
    );
    assert!(
        injected.is_err(),
        "a rejected push must fail the injection: {injected:?}"
    );
    Ok(())
}

#[test]
fn post_release_tail_grace_captures_trailing_speech_and_flushes_subframe_tail()
-> Result<(), Box<dyn std::error::Error>> {
    let tb = HostTimeBase::NANOS_1TO1;
    let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
    let (meter_tx, _meter_rx) = MeterRing::channel(64);
    let mut dsp = DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

    let calls = Arc::new(AtomicUsize::new(0));
    let received = Arc::new(Mutex::new(Vec::new()));
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::clone(&calls),
        received_samples: Arc::clone(&received),
    }));
    let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;

    // Initial active speech before hotkey release: 160 ms @ 48 kHz (7680 samples -> 2560 @ 16 kHz = 10 frames).
    let pre_speech = synth_48k_tone(7_680, 0.25);
    tx.push_chunk(&pre_speech, 1_000_000);
    let pre_forwarded = drain_dsp_frames_into_asr(&mut dsp, &mut asr, |_| {})?;
    assert_eq!(pre_forwarded, 2_560);

    // After hotkey release, user finishes their last word for ~80 ms PLUS a 128-sample (<256)
    // trailing sub-frame arriving during the grace window, then stops speaking.
    let mut step_idx = 0_u64;
    let mut stop_called = false;
    let post_forwarded = capture_post_release_tail(
        &mut dsp,
        &mut asr,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        Duration::from_millis(8),
        || {
            stop_called = true;
        },
        |_| {
            let ts = 200_000_000 + step_idx * 8_000_000;
            if step_idx < 11 {
                // 11 * 8 ms = 88 ms = 1408 samples @ 16 kHz (5 full frames + 128-sample tail).
                let chunk = synth_48k_tone(384, 0.25);
                tx.push_chunk(&chunk, ts);
            }
            step_idx += 1;
            true
        },
    )?;

    assert!(stop_called);
    assert_eq!(
        post_forwarded, 1_408,
        "all 5 post-release 16 ms frames + trailing 128-sample vad_accum tail must be forwarded"
    );
    assert_eq!(dsp.pending_vad_samples(), 0);

    let transcript = asr.finalize()?;
    assert_eq!(transcript.full_text().expose(), "utterance1");
    let sizes = received.lock().map_err(|_| "lock poisoned")?;
    assert_eq!(sizes.as_slice(), &[2_560 + 1_408]);
    Ok(())
}

#[test]
fn post_release_tail_grace_exits_early_after_200ms_confirmed_silence_and_reuses_cached_asr()
-> Result<(), Box<dyn std::error::Error>> {
    let tb = HostTimeBase::NANOS_1TO1;
    let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
    let (meter_tx, _meter_rx) = MeterRing::channel(64);
    let mut dsp = DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;

    let calls = Arc::new(AtomicUsize::new(0));
    let received = Arc::new(Mutex::new(Vec::new()));
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::clone(&calls),
        received_samples: Arc::clone(&received),
    }));

    // Session 1: speech then immediate silence after release -> must stop early at ~208 ms (< 350 ms).
    let mut asr1 =
        ProgressiveAsrSession::start(Box::new(shared.clone()), ProgressiveConfig::default())?;
    tx.push_chunk(&synth_48k_tone(7_680, 0.25), 1_000_000);
    drain_dsp_frames_into_asr(&mut dsp, &mut asr1, |_| {})?;

    let mut sleep_steps = 0_u64;
    capture_post_release_tail(
        &mut dsp,
        &mut asr1,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        Duration::from_millis(8),
        || {},
        |_| {
            sleep_steps += 1;
            // Push 8 ms of silence per tick (26 ticks = 208 ms >= 200 ms -> early exit).
            tx.push_chunk(&[0.0_f32; 384], 200_000_000 + sleep_steps * 8_000_000);
            true
        },
    )?;
    assert!(
        sleep_steps <= 28,
        "expected early exit near 200 ms silence (~26 ticks), ran {sleep_steps} ticks"
    );
    let t1 = asr1.finalize()?;
    assert_eq!(t1.full_text().expose(), "utterance1");

    let mut asr2 = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
    tx.push_chunk(&synth_48k_tone(7_680, 0.25), 500_000_000);
    drain_dsp_frames_into_asr(&mut dsp, &mut asr2, |_| {})?;
    let t2 = asr2.finalize()?;
    assert_eq!(t2.full_text().expose(), "utterance2");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    Ok(())
}

/// A feedback vault that cannot open (here a regular file) reports the store error, not
/// "nothing to flag" (#147).
#[test]
fn flag_feedback_event_reports_store_error() {
    let not_a_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let event = flag_feedback_event(
        &not_a_dir,
        owo_core::InMemoryKeyProvider::new(),
        Some("dict-1".to_owned()),
    );
    assert!(
        matches!(&event, WorkerEvent::TranscriptActionFailed { reason }
            if reason.starts_with("flagging the dictation failed: ")),
        "{event:?}"
    );
}

#[test]
fn hud_start_dictation_from_idle_starts_hands_free_and_is_noop_when_busy()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    let started = coord.on_hud_action(HudAction::StartDictation, 1_000_000_000);
    assert_eq!(
        started,
        vec![
            DesktopCommand::StartDictation {
                session_id: 1,
                command_mode: false,
            },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Starting);
    assert_eq!(
        coord.daemon_status().dictation,
        DictationDisplayState::Listening
    );

    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 1 },
        1_050_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Starting);
    let promoted = coord.on_tick(1_300_000_000);
    assert!(promoted.contains(&DesktopCommand::SyncUi));
    assert_eq!(coord.hud_state(), HudState::Listening);

    assert!(
        coord
            .on_hud_action(HudAction::StartDictation, 1_350_000_000)
            .is_empty()
    );
    assert_eq!(coord.hud_state(), HudState::Listening);

    let committed = coord.on_hud_action(HudAction::Commit, 2_000_000_000);
    assert_eq!(
        committed,
        vec![
            DesktopCommand::CommitDictation { session_id: 1 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Processing);
    assert_eq!(
        coord.daemon_status().dictation,
        DictationDisplayState::Transcribing
    );
    assert!(
        coord
            .on_hud_action(HudAction::StartDictation, 2_100_000_000)
            .is_empty()
    );
    assert_eq!(coord.hud_state(), HudState::Processing);

    let _ = coord.on_worker_event(WorkerEvent::DictationEmpty { session_id: 1 }, 2_500_000_000);
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    let _ = coord.start_meeting(3_000_000_000);
    assert_eq!(coord.hud_state(), HudState::MeetingRecording);
    assert!(coord.daemon_status().meeting.active);
    assert!(
        coord
            .on_hud_action(HudAction::StartDictation, 3_100_000_000)
            .is_empty()
    );
    assert_eq!(coord.hud_state(), HudState::MeetingRecording);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    let _ = coord.stop_meeting();
    let started2 = coord.on_hud_action(HudAction::StartDictation, 4_500_000_000);
    assert_eq!(
        started2,
        vec![
            DesktopCommand::StartDictation {
                session_id: 2,
                command_mode: false,
            },
            DesktopCommand::SyncUi,
        ]
    );
    let cancelled = coord.on_hud_action(HudAction::Cancel, 4_600_000_000);
    assert_eq!(
        cancelled,
        vec![
            DesktopCommand::CancelDictation { session_id: 2 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Resting);

    let started3 = coord.on_hud_action(HudAction::StartDictation, 5_000_000_000);
    assert_eq!(
        started3,
        vec![
            DesktopCommand::StartDictation {
                session_id: 3,
                command_mode: false,
            },
            DesktopCommand::SyncUi,
        ]
    );
    let esc_cancelled = coord.on_tap_event(RawTapEvent::KeyDown {
        timestamp_ns: 5_100_000_000,
        keycode: KVK_ESCAPE,
        flags: owo_macos::ModifierFlags::empty(),
    });
    assert_eq!(
        esc_cancelled,
        vec![
            DesktopCommand::CancelDictation { session_id: 3 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Resting);

    let started4 = coord.on_hud_action(HudAction::StartDictation, 6_000_000_000);
    assert_eq!(
        started4,
        vec![
            DesktopCommand::StartDictation {
                session_id: 4,
                command_mode: false,
            },
            DesktopCommand::SyncUi,
        ]
    );
    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 6_100_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    let tap_committed = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 6_180_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::empty(),
    });
    assert_eq!(
        tap_committed,
        vec![
            DesktopCommand::CommitDictation { session_id: 4 },
            DesktopCommand::SyncUi,
        ]
    );
    let _ = coord.on_worker_event(
        WorkerEvent::DictationFailed {
            session_id: 4,
            reason: "mic unavailable".to_owned(),
        },
        6_200_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Error);
    assert!(
        coord
            .on_hud_action(HudAction::StartDictation, 6_300_000_000)
            .is_empty()
    );

    let _ = coord.on_tick(10_000_000_000);
    assert_eq!(coord.hud_state(), HudState::Resting);
    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 11_000_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
    });
    assert_eq!(
        coord.daemon_status().dictation,
        DictationDisplayState::CommandMode
    );
    assert!(
        coord
            .on_hud_action(HudAction::StartDictation, 11_100_000_000)
            .is_empty()
    );
    Ok(())
}

#[test]
fn esc_cancels_during_transcribing_and_listening_and_is_noop_when_idle()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    let esc_event = |timestamp_ns| RawTapEvent::KeyDown {
        timestamp_ns,
        keycode: KVK_ESCAPE,
        flags: owo_macos::ModifierFlags::empty(),
    };

    assert!(coord.on_tap_event(esc_event(100_000_000)).is_empty());
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_000_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    assert_eq!(coord.hud_state(), HudState::Starting);
    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 1 },
        1_050_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Starting);
    let _ = coord.on_tick(1_300_000_000);
    assert_eq!(coord.hud_state(), HudState::Listening);
    let cancel_listening = coord.on_tap_event(esc_event(1_400_000_000));
    assert_eq!(
        cancel_listening,
        vec![
            DesktopCommand::CancelDictation { session_id: 1 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_000_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    let _ = coord.on_tap_event(RawTapEvent::Tick {
        timestamp_ns: 2_400_000_000,
    });
    let commit_cmds = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_500_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::empty(),
    });
    assert_eq!(
        commit_cmds,
        vec![
            DesktopCommand::CommitDictation { session_id: 2 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Processing);
    assert_eq!(
        coord.daemon_status().dictation,
        DictationDisplayState::Transcribing
    );

    let cancel_transcribing = coord.on_tap_event(esc_event(2_600_000_000));
    assert_eq!(
        cancel_transcribing,
        vec![
            DesktopCommand::CancelDictation { session_id: 2 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    assert!(
        coord
            .on_worker_event(
                WorkerEvent::DictationAborted {
                    session_id: 2,
                    reason: "cancelled by user".to_owned(),
                },
                2_700_000_000,
            )
            .is_empty()
    );
    assert_eq!(coord.hud_state(), HudState::Resting);

    let _ = coord.on_hud_action(HudAction::StartDictation, 3_000_000_000);
    let _ = coord.on_hud_action(HudAction::Commit, 3_500_000_000);
    assert_eq!(coord.hud_state(), HudState::Processing);
    assert_eq!(
        coord.daemon_status().dictation,
        DictationDisplayState::Transcribing
    );
    let pill_cancel = coord.on_hud_action(HudAction::Cancel, 3_600_000_000);
    assert_eq!(
        pill_cancel,
        vec![
            DesktopCommand::CancelDictation { session_id: 3 },
            DesktopCommand::SyncUi,
        ]
    );
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert_eq!(coord.daemon_status().dictation, DictationDisplayState::Idle);

    assert!(coord.on_tap_event(esc_event(3_700_000_000)).is_empty());
    Ok(())
}

#[test]
fn starting_state_handles_mic_active_upgrade_commit_and_cancel_races()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;

    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_000_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    assert_eq!(coord.hud_state(), HudState::Starting);

    let upgrade = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 1_050_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
    });
    assert!(upgrade.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
    assert_eq!(coord.hud_state(), HudState::Starting);

    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 1 },
        1_100_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Starting);
    let _ = coord.on_tick(1_300_000_000);
    assert_eq!(coord.hud_state(), HudState::CommandListening);

    let _ = coord.on_hud_action(HudAction::Cancel, 1_400_000_000);
    assert_eq!(coord.hud_state(), HudState::Resting);

    let _ = coord.on_hud_action(HudAction::StartDictation, 2_000_000_000);
    assert_eq!(coord.hud_state(), HudState::Starting);
    let commit_early = coord.on_hud_action(HudAction::Commit, 2_050_000_000);
    assert!(commit_early.contains(&DesktopCommand::CommitDictation { session_id: 2 }));
    assert_eq!(coord.hud_state(), HudState::Processing);

    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 2 },
        2_100_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Processing);
    assert_eq!(
        coord.feed_model().delivery_line(),
        "Transcribing locally on Apple Silicon…"
    );

    let upgrade_while_processing = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: 2_150_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
    });
    assert!(upgrade_while_processing.is_empty());
    assert_eq!(coord.hud_state(), HudState::Processing);
    assert!(
        coord
            .on_hud_action(HudAction::Commit, 2_200_000_000)
            .is_empty()
    );
    Ok(())
}

#[test]
fn spin_up_holds_visual_cue_while_capturing_immediately_and_handles_upgrade_and_double_tap()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    let t0 = 1_000_000_000u64;

    let started = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: t0,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    assert!(started.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));
    assert_eq!(coord.hud_state(), HudState::Starting);

    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 1 },
        t0 + 5_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Starting);

    let upgrade = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: t0 + 100_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN.union(owo_macos::ModifierFlags::COMMAND),
    });
    assert!(upgrade.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
    assert_eq!(coord.hud_state(), HudState::Starting);

    let _ = coord.on_tick(t0 + 299_000_000);
    assert_eq!(coord.hud_state(), HudState::Starting);
    let promoted = coord.on_tick(t0 + 300_000_000);
    assert!(promoted.contains(&DesktopCommand::SyncUi));
    assert_eq!(coord.hud_state(), HudState::CommandListening);

    let _ = coord.on_tap_event(RawTapEvent::KeyDown {
        timestamp_ns: t0 + 400_000_000,
        keycode: KVK_ESCAPE,
        flags: owo_macos::ModifierFlags::empty(),
    });
    assert_eq!(coord.hud_state(), HudState::Resting);

    let tap1_t0 = t0 + 2_000_000_000;
    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: tap1_t0,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::SECONDARY_FN,
    });
    let _ = coord.on_worker_event(
        WorkerEvent::MicrophoneActive { session_id: 2 },
        tap1_t0 + 5_000_000,
    );
    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        timestamp_ns: tap1_t0 + 80_000_000,
        keycode: owo_macos::KVK_FUNCTION,
        flags: owo_macos::ModifierFlags::empty(),
    });
    assert_eq!(coord.hud_state(), HudState::Starting);

    let _ = coord.on_tick(tap1_t0 + 310_000_000);
    assert_eq!(coord.hud_state(), HudState::Starting);

    let _ = coord.on_tick(tap1_t0 + 80_000_000 + owo_macos::DEFAULT_DOUBLE_TAP_WINDOW_NS);
    assert_eq!(coord.hud_state(), HudState::Resting);
    Ok(())
}

#[test]
fn worker_cancel_token_aborts_before_injection_and_preserves_monotonic_watermark() {
    let token = SessionCancelToken::new();
    assert!(!token.is_cancelled(0));
    assert!(!token.is_cancelled(1));

    token.cancel(1);
    let inject_ran = AtomicBool::new(false);
    let aborted = run_if_not_cancelled(1, &token, || {
        inject_ran.store(true, Ordering::SeqCst);
        "pasted"
    });
    assert!(matches!(
        aborted,
        Err(WorkerEvent::DictationAborted { session_id: 1, .. })
    ));
    assert!(!inject_ran.load(Ordering::SeqCst));

    let completed = run_if_not_cancelled(2, &token, || {
        inject_ran.store(true, Ordering::SeqCst);
        "pasted"
    });
    assert!(matches!(completed, Ok("pasted")));
    assert!(inject_ran.load(Ordering::SeqCst));

    token.cancel(3);
    token.cancel(4);
    assert!(token.is_cancelled(3));
    assert!(token.is_cancelled(4));
    assert!(!token.is_cancelled(5));
    assert!(!token.is_cancelled(0));
}

#[test]
fn post_release_tail_exits_early_when_session_is_cancelled()
-> Result<(), Box<dyn std::error::Error>> {
    let tb = HostTimeBase::NANOS_1TO1;
    let (mut tx, rx) = AudioTransferRing::channel(DEFAULT_TRANSFER_RING_CAPACITY);
    let (meter_tx, _meter_rx) = MeterRing::channel(64);
    let mut dsp = DspWorker::with_timebase(rx, 48_000, Box::new(RmsTestVad(0.05)), meter_tx, tb)?;
    let shared = SharedAsrBackend::new(Box::new(RecordingAsrBackend {
        calls: Arc::new(AtomicUsize::new(0)),
        received_samples: Arc::new(Mutex::new(Vec::new())),
    }));
    let mut asr = ProgressiveAsrSession::start(Box::new(shared), ProgressiveConfig::default())?;
    let token = SessionCancelToken::new();

    tx.push_chunk(&synth_48k_tone(7_680, 0.25), 1_000_000);
    let mut ticks = 0_u64;
    let mut stop_called = false;
    capture_post_release_tail(
        &mut dsp,
        &mut asr,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        Duration::from_millis(8),
        || {
            stop_called = true;
        },
        |_| {
            ticks += 1;
            if ticks == 2 {
                token.cancel(9);
            }
            !token.is_cancelled(9)
        },
    )?;
    assert!(stop_called);
    assert_eq!(ticks, 2, "tail grace must abort as soon as Esc cancels");
    Ok(())
}

struct MockPermissionBackend {
    mic_status: std::cell::Cell<MicrophoneTccStatus>,
    ax_status: std::cell::Cell<AccessibilityStatus>,
    mic_prompts: std::cell::Cell<usize>,
    ax_prompts: std::cell::Cell<usize>,
    opened_panes: RefCell<Vec<SystemSettingsPane>>,
    open_error: Option<String>,
}

impl MockPermissionBackend {
    fn new(mic: MicrophoneTccStatus, ax: AccessibilityStatus) -> Self {
        Self {
            mic_status: std::cell::Cell::new(mic),
            ax_status: std::cell::Cell::new(ax),
            mic_prompts: std::cell::Cell::new(0),
            ax_prompts: std::cell::Cell::new(0),
            opened_panes: RefCell::new(Vec::new()),
            open_error: None,
        }
    }
}

impl PermissionBackend for MockPermissionBackend {
    fn microphone_status(&self) -> MicrophoneTccStatus {
        self.mic_status.get()
    }

    fn request_microphone(&self) -> MicrophoneTccStatus {
        self.mic_prompts.set(self.mic_prompts.get() + 1);
        self.mic_status.get()
    }

    fn accessibility_status(&self) -> AccessibilityStatus {
        self.ax_status.get()
    }

    fn request_accessibility(&self) -> AccessibilityStatus {
        self.ax_prompts.set(self.ax_prompts.get() + 1);
        self.ax_status.get()
    }

    fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String> {
        if let Some(err) = &self.open_error {
            return Err(err.clone());
        }
        self.opened_panes.borrow_mut().push(pane);
        Ok(())
    }
}

#[test]
fn service_rpc_dictation_command_mode_and_cancel_transitions()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        false,
        AccessibilityStatus::NotTrusted,
    )?;
    let perms = MockPermissionBackend::new(
        MicrophoneTccStatus::NotDetermined,
        AccessibilityStatus::NotTrusted,
    );

    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::DictationStart { command_mode: true },
        100,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Dictation(DictationActionResponse {
                active: true,
                ref state
            })
        } if state == "command_mode"
    ));
    assert!(cmds.iter().any(|c| matches!(
        c,
        DesktopCommand::StartDictation {
            command_mode: true,
            ..
        }
    )));

    let (resp, cmds) =
        handle_service_rpc_request(&mut coord, ServiceRpcRequest::DictationCancel, 200, &perms);
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Dictation(DictationActionResponse {
                active: false,
                ref state
            })
        } if state == "idle"
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::CancelDictation { .. }))
    );
    Ok(())
}

#[test]
fn service_rpc_dispatch_covers_dictation_meeting_transcript_and_permissions()
-> Result<(), Box<dyn std::error::Error>> {
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        false,
        AccessibilityStatus::NotTrusted,
    )?;
    let perms = MockPermissionBackend::new(
        MicrophoneTccStatus::NotDetermined,
        AccessibilityStatus::NotTrusted,
    );

    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::DictationStart {
            command_mode: false,
        },
        100,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Dictation(DictationActionResponse { active: true, .. })
        }
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::StartDictation { .. }))
    );

    let (resp, cmds) =
        handle_service_rpc_request(&mut coord, ServiceRpcRequest::DictationStop, 200, &perms);
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Dictation(DictationActionResponse { .. })
        }
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::CommitDictation { .. }))
    );

    let (resp, cmds) =
        handle_service_rpc_request(&mut coord, ServiceRpcRequest::MeetingStart, 300, &perms);
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: true, .. })
        }
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::StartMeeting))
    );

    let (resp, cmds) =
        handle_service_rpc_request(&mut coord, ServiceRpcRequest::MeetingStop, 400, &perms);
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: false, .. })
        }
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::StopMeeting))
    );

    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::TranscriptCopyLast,
        500,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "not_found"
    ));
    assert!(cmds.is_empty());

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::TranscriptFlagLast,
        500,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "disabled"
    ));

    coord.set_feedback_enabled(true);
    let _ = coord.on_worker_event(
        WorkerEvent::DictationCommitted {
            session_id: 1,
            clean_text: "hello world".to_owned(),
            record_id: Some("dict-42".to_owned()),
            delivery: "Pasted".to_owned(),
        },
        600,
    );
    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::TranscriptCopyLast,
        650,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                copied: true,
                record_id: Some(ref id),
            })
        } if id == "dict-42"
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::CopyTextNow(_)))
    );

    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::TranscriptFlagLast,
        660,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::TranscriptFlag(TranscriptFlagResponse {
                flagged: true,
                trace_id: Some(ref id),
            })
        } if id == "dict-42"
    ));
    assert!(
        cmds.iter()
            .any(|c| matches!(c, DesktopCommand::FlagLastDictation))
    );

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsStatus,
        700,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionsStatus(PermissionsStatusResponse {
                ref microphone,
                ref accessibility,
                ref audio_capture,
            })
        } if microphone == "not_determined"
            && accessibility == "not_trusted"
            && audio_capture == "unverified_until_capture"
    ));

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsRequest {
            permission: ServicePermissionKind::Microphone,
        },
        710,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                permission: ServicePermissionKind::Microphone,
                action: PermissionRequestAction::Prompted,
                ..
            })
        }
    ));
    assert_eq!(perms.mic_prompts.get(), 1);

    perms.mic_status.set(MicrophoneTccStatus::Denied);
    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsRequest {
            permission: ServicePermissionKind::Microphone,
        },
        720,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                permission: ServicePermissionKind::Microphone,
                action: PermissionRequestAction::OpenedSettings,
                ..
            })
        }
    ));
    assert_eq!(
        perms.opened_panes.borrow().as_slice(),
        &[SystemSettingsPane::Microphone]
    );

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsRequest {
            permission: ServicePermissionKind::Accessibility,
        },
        730,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                permission: ServicePermissionKind::Accessibility,
                action: PermissionRequestAction::Prompted,
                ..
            })
        }
    ));
    assert_eq!(perms.ax_prompts.get(), 1);

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsRequest {
            permission: ServicePermissionKind::AudioCapture,
        },
        740,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                permission: ServicePermissionKind::AudioCapture,
                action: PermissionRequestAction::OpenedSettings,
                ..
            })
        }
    ));

    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsOpenSettings {
            permission: ServiceSettingsPane::Keyboard,
        },
        750,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::PermissionOpenSettings(PermissionOpenSettingsResponse {
                permission: ServiceSettingsPane::Keyboard,
                opened: true,
            })
        }
    ));
    assert_eq!(
        perms.opened_panes.borrow().as_slice(),
        &[
            SystemSettingsPane::Microphone,
            SystemSettingsPane::AudioCapture,
            SystemSettingsPane::Keyboard,
        ]
    );

    let mut failing_perms =
        MockPermissionBackend::new(MicrophoneTccStatus::Denied, AccessibilityStatus::Trusted);
    failing_perms.open_error = Some("NSWorkspace rejected URL".to_owned());
    let (resp, _) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::PermissionsOpenSettings {
            permission: ServiceSettingsPane::Microphone,
        },
        760,
        &failing_perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Err { ok: false, ref error } if error.code == "platform_error"
    ));

    let (resp, cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::ThemeSet {
            preset: "Tokyo-Night".to_owned(),
        },
        770,
        &perms,
    );
    assert!(matches!(
        resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                ref preset,
                applied: true,
            })
        } if preset == "tokyo_night"
    ));
    assert_eq!(
        cmds,
        vec![DesktopCommand::ApplyTheme {
            preset: "tokyo_night".to_owned(),
        }]
    );

    for invalid in ["", "   ", "nonexistent_palette"] {
        let (resp, cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::ThemeSet {
                preset: invalid.to_owned(),
            },
            780,
            &perms,
        );
        assert!(matches!(
            resp,
            ControlResponse::Err { ok: false, ref error } if error.code == "invalid_preset"
        ));
        assert!(cmds.is_empty());
    }
    Ok(())
}

fn zoom_audio_process(pid: i32) -> AudioProcessInfo {
    AudioProcessInfo {
        object_id: 100,
        pid,
        bundle_id: Some("us.zoom.xos".to_owned()),
        is_running_input: true,
        is_running_output: true,
    }
}

#[test]
fn meeting_detection_off_mode_never_prompts_or_auto_starts() -> AppResult<()> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    assert!(!coord.meeting_detection_enabled());

    let t0 = Instant::now();
    let zoom = [zoom_audio_process(4242)];
    assert!(coord.on_audio_processes(&zoom, t0, 1_000).is_empty());
    assert!(
        coord
            .on_audio_processes(&zoom, t0 + Duration::from_secs(30), 31_000)
            .is_empty()
    );
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(!coord.daemon_status().meeting.active);
    Ok(())
}

#[test]
fn meeting_detection_prompt_accept_dismiss_rpc_and_timeout_lifecycle() -> AppResult<()> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    let settings = MeetingDetectionSettings {
        mode: MeetingAutoDetectMode::Prompt,
        auto_stop: true,
        start_debounce_secs: 5,
        stop_grace_secs: 10,
        prompt_timeout_secs: 15,
        dismiss_cooldown_secs: 180,
        ..MeetingDetectionSettings::default()
    };
    assert!(coord.set_meeting_detection_settings(settings).is_empty());
    assert!(coord.meeting_detection_enabled());

    let t0 = Instant::now();
    let zoom = [zoom_audio_process(5001)];
    assert!(coord.on_audio_processes(&zoom, t0, 1_000).is_empty());

    let cmds = coord.on_audio_processes(&zoom, t0 + Duration::from_secs(5), 6_000);
    assert_eq!(coord.hud_state(), HudState::MeetingDetected);
    assert!(cmds.contains(&DesktopCommand::NotifyMeetingDetected {
        bundle_id: "us.zoom.xos".to_owned(),
        app_name: "Zoom".to_owned(),
        active: true,
    }));

    let dismiss_cmds =
        coord.on_hud_action_at(HudAction::Cancel, 7_000, t0 + Duration::from_secs(6));
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(
        dismiss_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: false,
        })
    );
    assert!(
        coord
            .on_audio_processes(&zoom, t0 + Duration::from_secs(30), 31_000)
            .is_empty()
    );

    let zoom_next = [zoom_audio_process(5002)];
    assert!(
        coord
            .on_audio_processes(&zoom_next, t0 + Duration::from_secs(32), 33_000)
            .is_empty()
    );
    let cmds = coord.on_audio_processes(&zoom_next, t0 + Duration::from_secs(37), 38_000);
    assert_eq!(coord.hud_state(), HudState::MeetingDetected);
    assert!(cmds.contains(&DesktopCommand::NotifyMeetingDetected {
        bundle_id: "us.zoom.xos".to_owned(),
        app_name: "Zoom".to_owned(),
        active: true,
    }));

    let perms =
        MockPermissionBackend::new(MicrophoneTccStatus::Granted, AccessibilityStatus::Trusted);
    let (rpc_resp, rpc_cmds) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::MeetingDismissPrompt,
        39_000,
        &perms,
    );
    assert!(matches!(
        rpc_resp,
        ControlResponse::Ok {
            ok: true,
            data: ServiceRpcResponse::Meeting(MeetingActionResponse { active: false, .. })
        }
    ));
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(rpc_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
        bundle_id: "us.zoom.xos".to_owned(),
        app_name: "Zoom".to_owned(),
        active: false,
    }));

    let zoom_timeout = [zoom_audio_process(5003)];
    let t_to = t0 + Duration::from_secs(40);
    assert!(
        coord
            .on_audio_processes(&zoom_timeout, t_to, 41_000)
            .is_empty()
    );
    let _ = coord.on_audio_processes(&zoom_timeout, t_to + Duration::from_secs(5), 46_000);
    assert_eq!(coord.hud_state(), HudState::MeetingDetected);

    let expired_cmds =
        coord.on_audio_processes(&zoom_timeout, t_to + Duration::from_secs(21), 62_000);
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(
        expired_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: false,
        })
    );

    let zoom_accept = [zoom_audio_process(5004)];
    let t_acc = t_to + Duration::from_secs(25);
    assert!(
        coord
            .on_audio_processes(&zoom_accept, t_acc, 66_000)
            .is_empty()
    );
    let _ = coord.on_audio_processes(&zoom_accept, t_acc + Duration::from_secs(5), 71_000);
    assert_eq!(coord.hud_state(), HudState::MeetingDetected);

    let accept_cmds =
        coord.on_hud_action_at(HudAction::Commit, 72_000, t_acc + Duration::from_secs(6));
    assert_eq!(coord.hud_state(), HudState::MeetingRecording);
    assert!(coord.daemon_status().meeting.active);
    assert!(accept_cmds.contains(&DesktopCommand::StartMeeting));
    assert!(accept_cmds.contains(&DesktopCommand::OpenMeetingSurface));
    assert!(
        accept_cmds.contains(&DesktopCommand::NotifyMeetingDetected {
            bundle_id: "us.zoom.xos".to_owned(),
            app_name: "Zoom".to_owned(),
            active: false,
        })
    );

    assert!(
        coord
            .on_audio_processes(&[], t_acc + Duration::from_secs(10), 76_000)
            .is_empty()
    );
    let stop_cmds = coord.on_audio_processes(&[], t_acc + Duration::from_secs(21), 87_000);
    assert!(!coord.daemon_status().meeting.active);
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(stop_cmds.contains(&DesktopCommand::StopMeeting));
    Ok(())
}

#[test]
fn meeting_detection_auto_record_and_dictation_non_interference() -> AppResult<()> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    let settings = MeetingDetectionSettings {
        mode: MeetingAutoDetectMode::AutoRecord,
        auto_stop: true,
        start_debounce_secs: 5,
        stop_grace_secs: 10,
        dismiss_cooldown_secs: 180,
        ..MeetingDetectionSettings::default()
    };
    let _ = coord.set_meeting_detection_settings(settings);

    let _ = coord.start_dictation(1_000);
    assert_eq!(coord.hud_state(), HudState::Starting);
    let t0 = Instant::now();
    let zoom = [zoom_audio_process(6001)];
    assert!(coord.on_audio_processes(&zoom, t0, 2_000).is_empty());
    assert!(
        coord
            .on_audio_processes(&zoom, t0 + Duration::from_secs(10), 12_000)
            .is_empty()
    );
    assert!(!coord.daemon_status().meeting.active);
    assert_eq!(coord.hud_state(), HudState::Starting);

    let active_id = coord.active_dictation_id().unwrap_or(0);
    let _ = coord.on_worker_event(
        WorkerEvent::DictationEmpty {
            session_id: active_id,
        },
        13_000,
    );
    assert_eq!(coord.hud_state(), HudState::Resting);

    let t1 = t0 + Duration::from_secs(15);
    assert!(coord.on_audio_processes(&zoom, t1, 16_000).is_empty());
    let start_cmds = coord.on_audio_processes(&zoom, t1 + Duration::from_secs(5), 21_000);
    assert!(coord.daemon_status().meeting.active);
    assert_eq!(coord.hud_state(), HudState::MeetingRecording);
    assert!(start_cmds.contains(&DesktopCommand::StartMeeting));
    assert!(start_cmds.contains(&DesktopCommand::OpenMeetingSurface));

    assert!(
        coord
            .on_audio_processes(&[], t1 + Duration::from_secs(8), 24_000)
            .is_empty()
    );
    let stop_cmds = coord.on_audio_processes(&[], t1 + Duration::from_secs(19), 35_000);
    assert!(!coord.daemon_status().meeting.active);
    assert_eq!(coord.hud_state(), HudState::Resting);
    assert!(stop_cmds.contains(&DesktopCommand::StopMeeting));
    Ok(())
}

#[test]
fn manual_meeting_and_manual_stop_snooze_do_not_misbehave() -> AppResult<()> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    let settings = MeetingDetectionSettings {
        mode: MeetingAutoDetectMode::AutoRecord,
        auto_stop: true,
        start_debounce_secs: 5,
        stop_grace_secs: 10,
        dismiss_cooldown_secs: 180,
        ..MeetingDetectionSettings::default()
    };
    let _ = coord.set_meeting_detection_settings(settings);

    let _ = coord.start_meeting(1_000);
    assert!(coord.daemon_status().meeting.active);
    let t0 = Instant::now();
    let zoom = [zoom_audio_process(7001)];
    assert!(coord.on_audio_processes(&zoom, t0, 2_000).is_empty());
    assert!(
        coord
            .on_audio_processes(&zoom, t0 + Duration::from_secs(6), 8_000)
            .is_empty()
    );
    assert!(
        coord
            .on_audio_processes(&[], t0 + Duration::from_secs(20), 22_000)
            .is_empty()
    );
    assert!(coord.daemon_status().meeting.active);

    let _ = coord.stop_meeting_at(t0 + Duration::from_secs(21));
    assert!(!coord.daemon_status().meeting.active);

    let t1 = t0 + Duration::from_secs(25);
    assert!(coord.on_audio_processes(&zoom, t1, 26_000).is_empty());
    let start_cmds = coord.on_audio_processes(&zoom, t1 + Duration::from_secs(5), 31_000);
    assert!(coord.daemon_status().meeting.active);
    assert!(start_cmds.contains(&DesktopCommand::StartMeeting));

    let _ = coord.stop_meeting_at(t1 + Duration::from_secs(6));
    assert!(!coord.daemon_status().meeting.active);
    assert!(
        coord
            .on_audio_processes(&zoom, t1 + Duration::from_secs(20), 46_000)
            .is_empty()
    );
    assert!(!coord.daemon_status().meeting.active);

    let zoom_debounced = [zoom_audio_process(7002)];
    let t2 = t1 + Duration::from_secs(30);
    assert!(
        coord
            .on_audio_processes(&zoom_debounced, t2, 56_000)
            .is_empty()
    );
    let _ = coord.start_dictation(57_000);
    let active_id = coord.active_dictation_id().unwrap_or(0);
    let _ = coord.on_worker_event(
        WorkerEvent::DictationEmpty {
            session_id: active_id,
        },
        58_000,
    );
    assert!(
        coord
            .on_audio_processes(&zoom_debounced, t2 + Duration::from_secs(10), 66_000)
            .is_empty()
    );
    assert!(!coord.daemon_status().meeting.active);
    Ok(())
}

#[test]
fn live_meeting_tap_disabled_is_mic_only_fallback() -> MeetingResult<()> {
    let mut tap = LiveMeetingTap::Disabled;
    let mut buf = [0.0f32; 64];
    assert_eq!(tap.sample_rate_hz(), TARGET_SAMPLE_RATE_HZ);
    assert_eq!(tap.drain_chunk(&mut buf)?, None);
    assert!(!tap.any_tapped_process_running_output()?);
    assert_eq!(tap.active_output_transport()?, TransportType::Other(0));
    assert_eq!(tap.dropped_samples(), 0);
    tap.stop()?;
    Ok(())
}

#[test]
fn vad_aggressiveness_maps_thresholds_and_builds_earshot_vad() -> Result<(), owo_audio::AudioError>
{
    let expected = [(0, 0.30_f32), (1, 0.40_f32), (2, 0.50_f32), (3, 0.70_f32)];
    let silence = [0.0_f32; owo_audio::VAD_FRAME_SAMPLES];
    for (tier, threshold) in expected {
        assert!((vad_threshold_for_aggressiveness(tier) - threshold).abs() < 1e-6);
        let mut vad = build_earshot_vad(tier);
        let decision = vad.process_frame(&silence)?;
        assert!(!decision.is_speech);
    }
    assert!((vad_threshold_for_aggressiveness(99) - owo_audio::DEFAULT_VAD_THRESHOLD).abs() < 1e-6);
    Ok(())
}

#[test]
fn resolve_asr_model_id_honors_env_override_and_falls_back_to_config() {
    let cfg = SpeakConfig::default();
    assert_eq!(resolve_asr_model_id(None, &cfg), cfg.asr.model.as_str());
    assert_eq!(resolve_asr_model_id(Some(""), &cfg), cfg.asr.model.as_str());
    assert_eq!(
        resolve_asr_model_id(Some("   "), &cfg),
        cfg.asr.model.as_str()
    );
    assert_eq!(resolve_asr_model_id(Some("v3"), &cfg), "v3");
    assert_eq!(
        resolve_asr_model_id(Some(" parakeet-tdt-0.6b-v3 "), &cfg),
        "parakeet-tdt-0.6b-v3"
    );
}

#[test]
fn resolve_sibling_owo_speak_bin_requires_sibling_and_never_falls_back_to_path()
-> Result<(), Box<dyn std::error::Error>> {
    struct TempRoot(PathBuf);
    impl Drop for TempRoot {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.0) {
                eprintln!("sibling test cleanup failed: {err}");
            }
        }
    }

    let base = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(Path::parent)
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
                .join("target")
        });
    std::fs::create_dir_all(&base)?;
    let root = base.join(format!("owo-sibling-test-{}", std::process::id()));
    if root.exists() {
        std::fs::remove_dir_all(&root)?;
    }
    let macos_dir = root.join("OwO Speak.app/Contents/MacOS");
    std::fs::create_dir_all(&macos_dir)?;
    let _guard = TempRoot(root.clone());

    let fake_ui = macos_dir.join("owo-ui");
    std::fs::write(&fake_ui, b"")?;

    assert_eq!(
        resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
        None,
        "missing sibling must fail closed instead of falling back to PATH"
    );

    let external_target = root.join("external-owo-speak");
    std::fs::write(&external_target, b"")?;
    let fake_helper = macos_dir.join("owo-speak");
    std::os::unix::fs::symlink(&external_target, &fake_helper)?;
    assert_eq!(
        resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
        None,
        "symlink sibling must fail closed"
    );
    std::fs::remove_file(&fake_helper)?;

    std::fs::write(&fake_helper, b"")?;
    assert_eq!(
        resolve_sibling_owo_speak_bin_for_exe(&fake_ui),
        Some(fake_helper)
    );

    Ok(())
}

#[test]
fn standalone_config_polling_suspends_when_owod_connected_and_resumes_on_disconnect() {
    let last = 1_000_000_000_u64;
    let after_interval = last + THEME_POLL_INTERVAL_NS;
    // Disconnected: polls once interval elapses (and immediately when last == 0).
    assert!(!should_poll_standalone_config(false, last + 100, last));
    assert!(should_poll_standalone_config(false, after_interval, last));
    assert!(should_poll_standalone_config(false, after_interval, 0));

    // Connected: suspended even well past the 500 ms poll interval.
    assert!(!should_poll_standalone_config(true, after_interval, last));
    assert!(!should_poll_standalone_config(
        true,
        last + THEME_POLL_INTERVAL_NS * 10,
        0
    ));
}

#[test]
fn owod_status_rpc_and_control_live_state_metadata_flags() -> AppResult<()> {
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        false,
        AccessibilityStatus::NotTrusted,
    )?;
    let initial = coord.control_live_state();
    assert_eq!(initial.live_state.as_deref(), Some("idle"));
    assert_eq!(initial.model_loaded, Some(false));
    assert_eq!(initial.permission_alert, Some(true));
    assert_eq!(initial.runtime_error, Some(false));

    let _ = coord.on_worker_event(
        WorkerEvent::BackendsUpdated {
            status: RuntimeBackendStatus {
                asr_flavor: LiveAsrFlavor::CoreMlParakeetAne,
                cleanup_backend: "qwen3-metal".to_owned(),
                ..RuntimeBackendStatus::default()
            },
        },
        10_000,
    );
    let _ = coord.set_tap_status(true, AccessibilityStatus::Trusted);
    let ready = coord.control_live_state();
    assert_eq!(ready.model_loaded, Some(true));
    assert_eq!(ready.permission_alert, Some(false));

    let (resp_on, cmds_on) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::OwodStatus { connected: true },
        20_000,
        &RealPermissionBackend,
    );
    assert!(matches!(
        resp_on,
        ControlResponse::Ok {
            data: ServiceRpcResponse::OwodStatus(OwodStatusResponse { connected: true }),
            ..
        }
    ));
    assert_eq!(cmds_on, vec![DesktopCommand::SetOwodConnected(true)]);

    let (resp_off, cmds_off) = handle_service_rpc_request(
        &mut coord,
        ServiceRpcRequest::OwodStatus { connected: false },
        30_000,
        &RealPermissionBackend,
    );
    assert!(matches!(
        resp_off,
        ControlResponse::Ok {
            data: ServiceRpcResponse::OwodStatus(OwodStatusResponse { connected: false }),
            ..
        }
    ));
    assert_eq!(cmds_off, vec![DesktopCommand::SetOwodConnected(false)]);
    Ok(())
}

#[test]
fn worker_camera_disclosure_sync_tracks_dictation_meeting_precedence_and_shutdown() -> AppResult<()>
{
    #[derive(Clone, Default)]
    struct CountNotifier(Arc<std::sync::atomic::AtomicUsize>);
    impl DarwinNotifier for CountNotifier {
        fn post(&self, _name: &str) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(manifest_dir.as_path());
    let base = workspace_root
        .join("target/test-tmp")
        .join(format!("owo-app-cam-{}", std::process::id()));
    if let Err(err) = std::fs::remove_dir_all(&base)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(AppError::Io {
            context: "clean prior test dir",
            source: err,
        });
    }
    std::fs::create_dir_all(&base).map_err(|source| AppError::Io {
        context: "create test dir",
        source,
    })?;
    std::fs::set_permissions(
        &base,
        std::os::unix::fs::PermissionsExt::from_mode(owo_core::PRIVATE_DIR_MODE),
    )
    .map_err(|source| AppError::Io {
        context: "chmod test dir",
        source,
    })?;
    let state_path = base.join("camera-state.json");
    let notifier = CountNotifier::default();
    let mut publisher = Some(CameraDisclosurePublisher::with_notifier(
        state_path.clone(),
        notifier.clone(),
    )?);
    let cfg = owo_core::CameraConfig {
        enabled: true,
        upstream_camera_id: Some("cam-live-1".to_owned()),
    };

    let read_state = || -> AppResult<owo_macos::CameraDisclosureState> {
        let bytes = std::fs::read(&state_path).map_err(|source| AppError::Io {
            context: "read camera state",
            source,
        })?;
        let payload: owo_macos::CameraDisclosurePayload =
            serde_json::from_slice(&bytes).map_err(|err| AppError::Config {
                context: "parse camera state",
                message: err.to_string(),
            })?;
        Ok(payload.state)
    };

    sync_camera_disclosure(&mut publisher, &cfg, true, false, 1_000);
    assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Dictating);

    sync_camera_disclosure(&mut publisher, &cfg, true, true, 1_100);
    assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Recording);

    drop(publisher);
    assert_eq!(read_state()?, owo_macos::CameraDisclosureState::Off);
    assert_eq!(notifier.0.load(std::sync::atomic::Ordering::Relaxed), 3);

    std::fs::remove_dir_all(&base).map_err(|source| AppError::Io {
        context: "remove test dir",
        source,
    })?;
    Ok(())
}

#[test]
fn menu_bar_quit_and_restart_emit_terminal_commands_and_flush_active_sessions() -> AppResult<()> {
    let mut coord =
        LiveDesktopCoordinator::new(&UiHostConfig::default(), true, AccessibilityStatus::Trusted)?;
    assert_eq!(
        coord.on_menu_bar_action(MenuBarAction::Quit, 1_000),
        vec![DesktopCommand::DrainAndExit]
    );
    assert_eq!(
        coord.on_menu_bar_action(MenuBarAction::Restart, 2_000),
        vec![DesktopCommand::RestartAndExit]
    );

    let _ = coord.start_dictation(3_000);
    let quit_cmds = coord.on_menu_bar_action(MenuBarAction::Quit, 4_000);
    assert!(
        quit_cmds
            .iter()
            .any(|c| matches!(c, DesktopCommand::CommitDictation { .. }))
    );
    assert_eq!(quit_cmds.last(), Some(&DesktopCommand::DrainAndExit));

    let _ = coord.start_meeting(5_000);
    let restart_cmds = coord.on_menu_bar_action(MenuBarAction::Restart, 6_000);
    assert!(restart_cmds.contains(&DesktopCommand::StopMeeting));
    assert_eq!(restart_cmds.last(), Some(&DesktopCommand::RestartAndExit));

    let pending_restart = PendingExit::merge(None, true, 10_000);
    assert!(pending_restart.restart);
    assert!(!pending_restart.ready_to_terminate(true, 10_000));
    assert!(pending_restart.ready_to_terminate(false, 10_000));
    assert!(pending_restart.ready_to_terminate(true, 10_000 + EXIT_DRAIN_TIMEOUT_NS));

    let overridden_by_quit = PendingExit::merge(Some(pending_restart), false, 11_000);
    assert!(!overridden_by_quit.restart);
    let restart_after_quit = PendingExit::merge(Some(overridden_by_quit), true, 12_000);
    assert!(!restart_after_quit.restart);
    Ok(())
}
