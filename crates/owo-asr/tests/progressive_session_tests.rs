//! TDD tests for `ProgressiveAsrSession`: VAD pause dispatch (default `1_400 ms`),
//! `10 s` lowest-energy window split, `< 100 ms` tail-only `finalize()` timing on
//! 20+ second utterances, strict chronological ordering, silence gating, and `cancel()`.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

use owo_asr::{
    ASR_SAMPLE_RATE_HZ, AsrBackend, AsrError, AsrMetrics, AsrRequest, AsrResult, AsrSegment,
    AsrTranscript, DEFAULT_PRE_SPEECH_LOOKBACK_MS, FixtureAsrBackend, FixtureResponse,
    ProgressiveAsrSession, ProgressiveConfig, WordSpan,
};
use owo_audio::{VAD_FRAME_SAMPLES, VadDecision};

/// Duration of one `VAD_FRAME_SAMPLES` frame at 16 kHz (`256` samples = `16 ms`).
const FRAME_DURATION_MS: u64 = 16;

/// Returns one VAD frame of a 320 Hz sine at `amplitude`.
fn speech_frame(amplitude: f32) -> Vec<f32> {
    (0..VAD_FRAME_SAMPLES)
        .map(|i| {
            let t = (i as f32) / (ASR_SAMPLE_RATE_HZ as f32);
            amplitude * (2.0 * std::f32::consts::PI * 320.0 * t).sin()
        })
        .collect()
}

/// Returns one VAD frame of digital silence.
fn silence_frame() -> Vec<f32> {
    vec![0.0_f32; VAD_FRAME_SAMPLES]
}

/// Pushes `ms` (rounded up to whole frames) of [`speech_frame`] audio flagged as speech
/// (probability `0.92`), advancing `host_time` by one frame in nanoseconds per frame.
/// Returns the first `push_frame` error.
fn push_speech_ms(
    session: &mut ProgressiveAsrSession,
    ms: u64,
    amplitude: f32,
    host_time: &mut u64,
) -> AsrResult<()> {
    let frames = ms.div_ceil(FRAME_DURATION_MS);
    let sample = speech_frame(amplitude);
    for _ in 0..frames {
        session.push_frame(
            &sample,
            VadDecision {
                is_speech: true,
                probability: 0.92,
            },
            *host_time,
        )?;
        *host_time += FRAME_DURATION_MS * 1_000_000;
    }
    Ok(())
}

/// Pushes `ms` (rounded up to whole frames) of silence flagged as non-speech (probability
/// `0.02`), advancing `host_time` by one frame in nanoseconds per frame. Returns the first
/// `push_frame` error.
fn push_silence_ms(
    session: &mut ProgressiveAsrSession,
    ms: u64,
    host_time: &mut u64,
) -> AsrResult<()> {
    let frames = ms.div_ceil(FRAME_DURATION_MS);
    let sample = silence_frame();
    for _ in 0..frames {
        session.push_frame(
            &sample,
            VadDecision {
                is_speech: false,
                probability: 0.02,
            },
            *host_time,
        )?;
        *host_time += FRAME_DURATION_MS * 1_000_000;
    }
    Ok(())
}

/// Custom backend recording the exact duration (ms) of every received clause.
/// Each call answers with one `clause<N>` word spanning the clause, at `5 ms` inference.
/// A poisoned shared list fails the call with `WorkerDisconnected`.
struct ClauseRecorderBackend {
    /// Duration of every clause received, in call order; shared with the test.
    clause_durations_ms: Arc<std::sync::Mutex<Vec<u64>>>,
    /// `N` for the next `clause<N>` label.
    next_index: usize,
}

impl AsrBackend for ClauseRecorderBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let dur = request.duration_ms();
        self.clause_durations_ms
            .lock()
            .map_err(|_| AsrError::WorkerDisconnected)?
            .push(dur);
        let label = format!("clause{}", self.next_index);
        self.next_index += 1;
        let word = WordSpan::new(label.clone(), 0, dur.max(1), 0.95)?;
        let seg = AsrSegment::new(label, 0, dur.max(1), vec![word], 0.95)?;
        Ok(AsrTranscript {
            segments: vec![seg],
            metrics: AsrMetrics {
                audio_duration_ms: dur,
                inference_ms: 5.0,
                rtfx: AsrMetrics::compute_rtfx(dur, 5.0),
                clauses_dispatched: 1,
                clauses_suppressed: 0,
                finalize_ms: 0.0,
                diagnostic_flags: Vec::new(),
            },
        })
    }

    fn supports_hotwords(&self) -> bool {
        false
    }

    fn backend_name(&self) -> &'static str {
        "clause-recorder"
    }
}

#[test]
fn progressive_config_validates_bounds_on_both_sides() {
    let mut cfg = ProgressiveConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(
        cfg.pause_threshold_ms, 1_400,
        "default clause pause should be 1_400 ms, got {}",
        cfg.pause_threshold_ms
    );

    cfg.pause_threshold_ms = 249;
    assert!(matches!(
        cfg.validate(),
        Err(AsrError::InvalidConfig { .. })
    ));
    cfg.pause_threshold_ms = owo_asr::MAX_CLAUSE_PAUSE_MS + 1;
    assert!(matches!(
        cfg.validate(),
        Err(AsrError::InvalidConfig { .. })
    ));
    cfg.pause_threshold_ms = 600;
    assert!(cfg.validate().is_ok());
    cfg.pause_threshold_ms = owo_asr::MAX_CLAUSE_PAUSE_MS;
    assert!(cfg.validate().is_ok());

    cfg.max_window_ms = 7_999;
    assert!(matches!(
        cfg.validate(),
        Err(AsrError::InvalidConfig { .. })
    ));
    cfg.max_window_ms = 12_001;
    assert!(matches!(
        cfg.validate(),
        Err(AsrError::InvalidConfig { .. })
    ));
    cfg.max_window_ms = 12_000;
    assert!(cfg.validate().is_ok());
}

#[test]
fn dispatches_clauses_on_vad_pause_and_stitches_monotonic_timestamps() -> AsrResult<()> {
    let backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "first clause here".to_owned(),
            confidence: 0.95,
            delay: None,
        },
        FixtureResponse::Text {
            text: "second clause done".to_owned(),
            confidence: 0.93,
            delay: None,
        },
    ]);

    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 1_000_000_u64;

    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;
    // 1_200 ms of silence stays under the default 1_400 ms clause pause, so nothing splits.
    push_silence_ms(&mut session, 1_200, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 0);
    // 224 ms more takes the pause to 1_424 ms, past 1_400 ms, so clause 0 dispatches.
    push_silence_ms(&mut session, 224, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 1);

    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;
    let transcript = session.finalize()?;

    assert_eq!(
        transcript.full_text().expose(),
        "first clause here second clause done"
    );
    assert_eq!(transcript.segments.len(), 2);
    assert_eq!(transcript.metrics.clauses_dispatched, 2);

    let mut prev_word_end = 0_u64;
    for seg in &transcript.segments {
        assert!(seg.end_ms >= seg.start_ms);
        for word in &seg.words {
            assert!(word.start_ms >= prev_word_end);
            assert!(word.end_ms >= word.start_ms);
            prev_word_end = word.end_ms;
        }
    }
    Ok(())
}

#[test]
fn splits_continuous_speech_at_max_window_using_lowest_energy_frame() -> AsrResult<()> {
    let durations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = ClauseRecorderBackend {
        clause_durations_ms: Arc::clone(&durations),
        next_index: 0,
    };

    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 10_000_u64;

    // 9.0 s loud speech, a 160 ms low-energy dip at 9.0-9.16 s, then 1.0 s loud speech: at the
    // 10 s cap the split must land in the dip, not at 10 s.
    push_speech_ms(&mut session, 9_000, 0.25, &mut host_time)?;
    push_speech_ms(&mut session, 160, 0.015, &mut host_time)?;
    push_speech_ms(&mut session, 1_000, 0.25, &mut host_time)?;

    assert_eq!(
        session.progress().clauses_dispatched,
        1,
        "continuous 10+ s speech must trigger max-window dispatch"
    );

    let transcript = session.finalize()?;
    assert_eq!(transcript.full_text().expose(), "clause0 clause1");

    let recorded = durations.lock().map_err(|_| AsrError::WorkerDisconnected)?;
    assert_eq!(recorded.len(), 2);
    assert!(
        recorded[0] >= 8_800 && recorded[0] <= 9_400,
        "expected split near low-energy dip (~9.0-9.2 s), got {} ms",
        recorded[0]
    );
    assert!(
        recorded[1] >= 1_000 && recorded[1] <= 1_700,
        "expected remainder tail including 320 ms overlap (~1.1-1.6 s), got {} ms",
        recorded[1]
    );
    Ok(())
}

/// Simulated ANE throughput (`15 ms` per audio second, `~66x` real time), as in the wall-clock gate.
const MODELED_ANE_MS_PER_AUDIO_SEC: f64 = 15.0;

/// Deterministic twin of the ignored wall-clock gate below: the budget holds because
/// `finalize()` transcribes only the tail, so this asserts the work it does, not the runner's
/// clock.
#[test]
fn twenty_second_multi_clause_finalize_sends_only_tail_within_100ms_modeled_budget() -> AsrResult<()>
{
    let durations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = ClauseRecorderBackend {
        clause_durations_ms: Arc::clone(&durations),
        next_index: 0,
    };
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    for clause_idx in 0..4 {
        push_speech_ms(&mut session, 5_000, 0.2, &mut host_time)?;
        push_silence_ms(&mut session, 1_408, &mut host_time)?;
        assert_eq!(session.progress().clauses_dispatched, clause_idx + 1);
    }
    // Hang guard only: the backend returns at once, so 10 s means the worker deadlocked.
    let wait_deadline = Instant::now() + Duration::from_secs(10);
    while session.progress().clauses_committed < 4 && Instant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(session.progress().clauses_committed, 4);

    push_speech_ms(&mut session, 1_500, 0.2, &mut host_time)?;
    let transcript = session.finalize()?;
    assert_eq!(
        transcript.full_text().expose(),
        "clause0 clause1 clause2 clause3 clause4"
    );

    let recorded = durations.lock().map_err(|_| AsrError::WorkerDisconnected)?;
    assert_eq!(
        recorded.len(),
        5,
        "finalize() must add exactly one tail call, got {recorded:?}"
    );
    assert!(
        recorded[..4].iter().all(|&ms| ms >= 5_000),
        "prior clauses must be dispatched whole before finalize(), got {recorded:?}"
    );
    let tail_ms = recorded[4];
    assert!(
        tail_ms <= 1_500 + DEFAULT_PRE_SPEECH_LOOKBACK_MS + 2 * FRAME_DURATION_MS,
        "finalize() tail must be the 1.5 s tail plus lookback only, got {tail_ms} ms"
    );
    let modeled_finalize_ms = (tail_ms as f64 / 1_000.0) * MODELED_ANE_MS_PER_AUDIO_SEC;
    assert!(
        modeled_finalize_ms < 100.0,
        "modeled tail inference {modeled_finalize_ms:.1} ms exceeds 100 ms tail-only budget"
    );
    Ok(())
}

/// Wall-clock gate on shared CI runners flakes on scheduler noise (#90); run it on an
/// Apple Silicon Mac with `cargo test -p owo-asr --test progressive_session_tests -- --ignored`.
#[test]
#[ignore = "wall-clock perf gate; run locally on Apple Silicon with -- --ignored"]
fn twenty_second_multi_clause_finalize_completes_under_100ms_tail_budget() -> AsrResult<()> {
    let backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "clause one alpha".to_owned(),
            confidence: 0.96,
            delay: None,
        },
        FixtureResponse::Text {
            text: "clause two beta".to_owned(),
            confidence: 0.96,
            delay: None,
        },
        FixtureResponse::Text {
            text: "clause three gamma".to_owned(),
            confidence: 0.96,
            delay: None,
        },
        FixtureResponse::Text {
            text: "clause four delta".to_owned(),
            confidence: 0.96,
            delay: None,
        },
        FixtureResponse::Text {
            text: "final short tail".to_owned(),
            confidence: 0.96,
            delay: None,
        },
    ])
    .with_simulated_ms_per_audio_sec(15.0);

    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    // 4 clauses * 5 s = 20 s of speech, each closed by a 1_408 ms pause (>= 1_400 ms default).
    for clause_idx in 0..4 {
        push_speech_ms(&mut session, 5_000, 0.2, &mut host_time)?;
        push_silence_ms(&mut session, 1_408, &mut host_time)?;
        assert_eq!(session.progress().clauses_dispatched, clause_idx + 1);
    }

    // Up to 2 s stands in for the user speaking the tail while the worker commits the clauses.
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while session.progress().clauses_committed < 4 && Instant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        session.progress().clauses_committed,
        4,
        "all 4 prior clauses should commit in background while user speaks tail"
    );
    let snapshot = session.committed_clauses_snapshot();
    assert_eq!(snapshot.len(), 4);
    assert_eq!(snapshot[0], (0, "clause one alpha".to_owned()));
    assert_eq!(snapshot[3], (3, "clause four delta".to_owned()));

    push_speech_ms(&mut session, 1_500, 0.2, &mut host_time)?;
    let start_finalize = Instant::now();
    let transcript = session.finalize()?;
    let finalize_elapsed = start_finalize.elapsed();

    assert_eq!(
        transcript.full_text().expose(),
        "clause one alpha clause two beta clause three gamma clause four delta final short tail"
    );
    assert!(
        finalize_elapsed < Duration::from_millis(100),
        "finalize() took {:?}, exceeding 100 ms tail-only budget",
        finalize_elapsed
    );
    assert!(transcript.metrics.finalize_ms < 100.0);
    Ok(())
}

#[test]
fn silence_only_session_emits_zero_output_without_invoking_backend() -> AsrResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));

    /// Counts its calls on the shared counter and returns an empty transcript.
    struct CountingBackend(Arc<AtomicUsize>);
    impl AsrBackend for CountingBackend {
        fn transcribe_segment(&mut self, _request: &AsrRequest) -> AsrResult<AsrTranscript> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(AsrTranscript::empty(AsrMetrics::default()))
        }
        fn supports_hotwords(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &'static str {
            "counting"
        }
    }

    let mut session = ProgressiveAsrSession::start(
        Box::new(CountingBackend(Arc::clone(&calls))),
        ProgressiveConfig::default(),
    )?;
    let mut host_time = 0_u64;
    push_silence_ms(&mut session, 2_000, &mut host_time)?;

    let transcript = session.finalize()?;
    assert!(transcript.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    Ok(())
}

/// Wall-clock gate on shared CI runners flakes on scheduler noise (#113); the deterministic
/// twin is `session::tests::cancel_never_transcribes_clauses_queued_behind_the_in_flight_one`.
/// Run this one on an Apple Silicon Mac with
/// `cargo test -p owo-asr --test progressive_session_tests -- --ignored`.
#[test]
#[ignore = "wall-clock perf gate; run locally on Apple Silicon with -- --ignored"]
fn cancel_aborts_queued_clauses_cleanly_without_hanging() -> AsrResult<()> {
    let calls = Arc::new(AtomicUsize::new(0));

    /// Counts its calls on the shared counter, then sleeps 25 ms per call.
    struct SlowCountingBackend(Arc<AtomicUsize>);
    impl AsrBackend for SlowCountingBackend {
        fn transcribe_segment(&mut self, _request: &AsrRequest) -> AsrResult<AsrTranscript> {
            self.0.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(25));
            Ok(AsrTranscript::empty(AsrMetrics::default()))
        }
        fn supports_hotwords(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &'static str {
            "slow-counting"
        }
    }

    let mut session = ProgressiveAsrSession::start(
        Box::new(SlowCountingBackend(Arc::clone(&calls))),
        ProgressiveConfig::default(),
    )?;
    let mut host_time = 0_u64;
    for _ in 0..5 {
        push_speech_ms(&mut session, 600, 0.2, &mut host_time)?;
        push_silence_ms(&mut session, 1_408, &mut host_time)?;
    }
    let start = Instant::now();
    session.cancel();
    assert!(
        start.elapsed() < Duration::from_millis(120),
        "cancel() should abort remaining queued jobs promptly"
    );
    assert!(calls.load(Ordering::SeqCst) < 5);
    Ok(())
}

#[test]
fn finalize_returns_error_when_worker_thread_panics() -> AsrResult<()> {
    /// Backend whose every call unwinds, standing in for a backend bug that `finalize` must
    /// surface as an error. `resume_unwind` skips the panic hook and the `clippy::panic` lint.
    struct PanickingBackend;
    impl AsrBackend for PanickingBackend {
        fn transcribe_segment(&mut self, _request: &AsrRequest) -> AsrResult<AsrTranscript> {
            std::panic::resume_unwind(Box::new("simulated ASR backend panic"))
        }
        fn supports_hotwords(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &'static str {
            "panicking"
        }
    }

    let mut session =
        ProgressiveAsrSession::start(Box::new(PanickingBackend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;
    push_speech_ms(&mut session, 600, 0.2, &mut host_time)?;
    push_silence_ms(&mut session, 1_408, &mut host_time)?;
    let result = session.finalize();
    assert!(
        matches!(&result, Err(AsrError::InferenceFailed { detail, .. }) if detail.contains("panicked")),
        "expected worker panic to surface as InferenceFailed, got {result:?}"
    );
    Ok(())
}

#[test]
fn variable_clause_latencies_preserve_strict_chronological_order_and_propagate_errors()
-> AsrResult<()> {
    let backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "first slow clause".to_owned(),
            confidence: 0.95,
            delay: Some(Duration::from_millis(20)),
        },
        FixtureResponse::Text {
            text: "second fast clause".to_owned(),
            confidence: 0.95,
            delay: Some(Duration::from_millis(1)),
        },
        FixtureResponse::Text {
            text: "third medium clause".to_owned(),
            confidence: 0.95,
            delay: Some(Duration::from_millis(8)),
        },
    ]);

    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;
    for _ in 0..2 {
        push_speech_ms(&mut session, 800, 0.2, &mut host_time)?;
        push_silence_ms(&mut session, 1_408, &mut host_time)?;
    }
    push_speech_ms(&mut session, 800, 0.2, &mut host_time)?;

    let transcript = session.finalize()?;
    assert_eq!(
        transcript.full_text().expose(),
        "first slow clause second fast clause third medium clause"
    );
    assert_eq!(transcript.segments.len(), 3);

    let failing_backend = FixtureAsrBackend::new(vec![FixtureResponse::Error(
        owo_asr::FixtureErrorKind::InferenceFailed,
    )]);
    let mut failing_session =
        ProgressiveAsrSession::start(Box::new(failing_backend), ProgressiveConfig::default())?;
    push_speech_ms(&mut failing_session, 600, 0.2, &mut host_time)?;
    assert!(matches!(
        failing_session.finalize(),
        Err(AsrError::InferenceFailed { .. })
    ));
    Ok(())
}

/// Backend capturing raw 16 kHz PCM slices delivered per clause for onset/overlap/padding assertions.
/// Each call answers with one `seg<N>` word, `N` being the clause's 1-based capture index.
/// A poisoned shared list fails the call with `WorkerDisconnected`.
struct PcmCaptureBackend {
    /// PCM of every clause received, in call order; shared with the test.
    clauses: Arc<std::sync::Mutex<Vec<Vec<f32>>>>,
}

impl AsrBackend for PcmCaptureBackend {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        let samples = request.samples_16k().to_vec();
        let dur = request.duration_ms().max(1);
        let idx = {
            let mut guard = self
                .clauses
                .lock()
                .map_err(|_| AsrError::WorkerDisconnected)?;
            guard.push(samples);
            guard.len()
        };
        let label = format!("seg{idx}");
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
        false
    }

    fn backend_name(&self) -> &'static str {
        "pcm-capture"
    }
}

#[test]
fn pre_speech_lookback_ring_prepends_200ms_and_retains_160ms_trailing_pad() -> AsrResult<()> {
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = PcmCaptureBackend {
        clauses: Arc::clone(&captured),
    };
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 10_000_000_u64;

    // 320 ms (20 frames) of marked onset audio at probability 0.15, under the 0.42 start threshold.
    for frame_idx in 0..20_u32 {
        let marker = 0.0005 * ((frame_idx + 1) as f32);
        let frame = vec![marker; VAD_FRAME_SAMPLES];
        session.push_frame(
            &frame,
            VadDecision {
                is_speech: false,
                probability: 0.15,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }

    // 160 ms (10 frames) of speech, then a 1_408 ms pause (88 frames, >= 1_400 ms default).
    push_speech_ms(&mut session, 160, 0.20, &mut host_time)?;
    push_silence_ms(&mut session, 1_408, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 1);

    let transcript = session.finalize()?;
    assert_eq!(transcript.full_text().expose(), "seg1");

    let clauses = captured.lock().map_err(|_| AsrError::WorkerDisconnected)?;
    assert_eq!(clauses.len(), 1);
    let pcm = &clauses[0];
    // >= 200 ms lookback (13 frames = 208 ms) + 160 ms speech + 160 ms pad = 528 ms (8448 samples).
    assert!(
        pcm.len() >= (200 + 160 + 160) * 16,
        "expected >= 520 ms (lookback + speech + 160 ms pad), got {} samples ({} ms)",
        pcm.len(),
        pcm.len() / 16
    );
    // The 13-frame lookback starts at onset frame 7 of 20, whose marker is 0.0005 * 8 = 0.0040.
    let expected_first_marker = 0.0005 * 8.0;
    assert!(
        (pcm[0] - expected_first_marker).abs() < 1e-6,
        "expected lookback onset marker {expected_first_marker}, got {}",
        pcm[0]
    );
    Ok(())
}

#[test]
fn asymmetric_vad_hysteresis_applies_start_continue_and_180ms_hangover() -> AsrResult<()> {
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = PcmCaptureBackend {
        clauses: Arc::clone(&captured),
    };
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;
    let tone = speech_frame(0.12);
    let silent = silence_frame();

    // 1. Idle: 0.35 is under the 0.42 start threshold, so speech must not start.
    for _ in 0..5 {
        session.push_frame(
            &tone,
            VadDecision {
                is_speech: false,
                probability: 0.35,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    assert_eq!(session.progress().active_buffer_samples, 0);

    // 2. Idle: 0.44 reaches the 0.42 start threshold, so speech starts even with is_speech false.
    for _ in 0..4 {
        session.push_frame(
            &tone,
            VadDecision {
                is_speech: false,
                probability: 0.44,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    assert!(session.progress().active_buffer_samples > 0);

    // 3. A 144 ms closure (9 frames) stays inside the 180 ms hangover, so 0.33 (>= 0.30
    //    continue threshold) keeps the same clause.
    for _ in 0..9 {
        session.push_frame(
            &silent,
            VadDecision {
                is_speech: false,
                probability: 0.05,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    for _ in 0..4 {
        session.push_frame(
            &tone,
            VadDecision {
                is_speech: false,
                probability: 0.33,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    assert_eq!(
        session.progress().clauses_dispatched,
        0,
        "144 ms gap + 0.33 continuation must stay in the same clause"
    );

    // 4. 12 silent frames (192 ms) outlast the hangover, so 0.33 (< 0.42) no longer resets the
    //    pause; 76 more frames reach 1_408 ms >= 1_400 ms default and dispatch the clause.
    for _ in 0..12 {
        session.push_frame(
            &silent,
            VadDecision {
                is_speech: false,
                probability: 0.05,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    for _ in 0..76 {
        session.push_frame(
            &silent,
            VadDecision {
                is_speech: false,
                probability: 0.33,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    assert_eq!(
        session.progress().clauses_dispatched,
        1,
        "post-hangover 0.33 noise bump must not reset pause timer"
    );

    let transcript = session.finalize()?;
    assert_eq!(transcript.full_text().expose(), "seg1");
    Ok(())
}

#[test]
fn max_window_split_preserves_320ms_audio_overlap_across_boundary() -> AsrResult<()> {
    let captured = Arc::new(std::sync::Mutex::new(Vec::new()));
    let backend = PcmCaptureBackend {
        clauses: Arc::clone(&captured),
    };
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    // 650 frames (10.4 s) with distinct amplitudes, so the 320 ms overlap can be compared sample
    // for sample; frames 560..570 are the low-energy dip the split should land in.
    for frame_idx in 0..650_u32 {
        let base_amp = if (560..570).contains(&frame_idx) {
            0.02
        } else {
            0.15 + ((frame_idx % 200) as f32) * 0.001
        };
        let frame = speech_frame(base_amp);
        session.push_frame(
            &frame,
            VadDecision {
                is_speech: true,
                probability: 0.95,
            },
            host_time,
        )?;
        host_time += FRAME_DURATION_MS * 1_000_000;
    }
    assert_eq!(session.progress().clauses_dispatched, 1);

    let _ = session.finalize()?;
    let clauses = captured.lock().map_err(|_| AsrError::WorkerDisconnected)?;
    assert_eq!(clauses.len(), 2);

    let overlap_samples = (owo_asr::MAX_WINDOW_SPLIT_OVERLAP_MS as usize) * 16;
    assert!(clauses[0].len() >= overlap_samples);
    assert!(clauses[1].len() >= overlap_samples);
    let c0_tail = &clauses[0][clauses[0].len() - overlap_samples..];
    let c1_head = &clauses[1][..overlap_samples];
    assert_eq!(
        c0_tail, c1_head,
        "clause 1 must begin with an exact 320 ms PCM overlap of clause 0's tail"
    );
    Ok(())
}

#[test]
fn progressive_session_marks_dispatched_requests_as_progressive_chunks() -> AsrResult<()> {
    let seen_flags = Arc::new(std::sync::Mutex::new(Vec::new()));

    /// Records each request's progressive-chunk flag on the shared list; a poisoned list fails
    /// the call with `WorkerDisconnected`.
    struct FlagRecorderBackend(Arc<std::sync::Mutex<Vec<bool>>>);
    impl AsrBackend for FlagRecorderBackend {
        fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
            self.0
                .lock()
                .map_err(|_| AsrError::WorkerDisconnected)?
                .push(request.is_progressive_chunk());
            Ok(AsrTranscript::empty(AsrMetrics::default()))
        }
        fn supports_hotwords(&self) -> bool {
            false
        }
        fn backend_name(&self) -> &'static str {
            "flag-recorder"
        }
    }

    let mut session = ProgressiveAsrSession::start(
        Box::new(FlagRecorderBackend(Arc::clone(&seen_flags))),
        ProgressiveConfig::default(),
    )?;
    let mut host_time = 0_u64;
    push_speech_ms(&mut session, 800, 0.2, &mut host_time)?;
    push_silence_ms(&mut session, 1_408, &mut host_time)?;
    push_speech_ms(&mut session, 800, 0.2, &mut host_time)?;
    let _ = session.finalize()?;

    let flags = seen_flags
        .lock()
        .map_err(|_| AsrError::WorkerDisconnected)?;
    assert_eq!(*flags, vec![true, true]);
    Ok(())
}

#[test]
fn natural_mid_sentence_pause_under_1400ms_does_not_split_utterance() -> AsrResult<()> {
    assert_eq!(owo_asr::DEFAULT_CLAUSE_PAUSE_MS, 1_400);
    let backend = FixtureAsrBackend::new(vec![FixtureResponse::Text {
        text: "continuous thought after thinking pause".to_owned(),
        confidence: 0.95,
        delay: None,
    }]);
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;
    push_silence_ms(&mut session, 512, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 0);
    push_silence_ms(&mut session, 784, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 0);

    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 0);

    push_silence_ms(&mut session, 1_408, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 1);

    let transcript = session.finalize()?;
    assert_eq!(
        transcript.full_text().expose(),
        "continuous thought after thinking pause"
    );
    assert_eq!(transcript.metrics.clauses_dispatched, 1);
    Ok(())
}

#[test]
fn max_window_overlap_split_deduplicates_1_to_3_word_boundary_overlaps() -> AsrResult<()> {
    let cases = [
        (
            "we should deploy the release",
            "release tomorrow morning",
            "we should deploy the release tomorrow morning",
            2_usize,
        ),
        (
            "we should deploy, the release.",
            "The release! tomorrow morning",
            "we should deploy, the release. tomorrow morning",
            2_usize,
        ),
        (
            "alpha beta gamma delta epsilon",
            "gamma delta epsilon zeta eta",
            "alpha beta gamma delta epsilon zeta eta",
            2_usize,
        ),
        (
            "hello world today",
            "World, today.",
            "hello world today",
            1_usize,
        ),
        (
            "hello world today",
            "world today ...",
            "hello world today",
            1_usize,
        ),
    ];

    for (first, second, expected, expected_segments) in cases {
        let backend = FixtureAsrBackend::new(vec![
            FixtureResponse::Text {
                text: first.to_owned(),
                confidence: 0.95,
                delay: None,
            },
            FixtureResponse::Text {
                text: second.to_owned(),
                confidence: 0.95,
                delay: None,
            },
        ]);
        let mut session =
            ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
        let mut host_time = 0_u64;
        push_speech_ms(&mut session, 9_000, 0.25, &mut host_time)?;
        push_speech_ms(&mut session, 160, 0.015, &mut host_time)?;
        push_speech_ms(&mut session, 1_000, 0.25, &mut host_time)?;
        assert_eq!(session.progress().clauses_dispatched, 1);

        let transcript = session.finalize()?;
        assert_eq!(
            transcript.full_text().expose(),
            expected,
            "failed overlap dedup for ({first:?}, {second:?})"
        );
        assert_eq!(transcript.segments.len(), expected_segments);

        let mut prev_word_end = 0_u64;
        for seg in &transcript.segments {
            assert_eq!(
                seg.words.len(),
                seg.text.expose().split_whitespace().count()
            );
            assert!(seg.end_ms >= seg.start_ms);
            for word in &seg.words {
                assert!(word.start_ms >= prev_word_end);
                assert!(word.end_ms >= word.start_ms);
                prev_word_end = word.end_ms;
            }
        }
    }
    Ok(())
}

#[test]
fn natural_vad_pause_split_preserves_intentional_boundary_word_repeats() -> AsrResult<()> {
    let backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "the team said yes".to_owned(),
            confidence: 0.95,
            delay: None,
        },
        FixtureResponse::Text {
            text: "yes indeed".to_owned(),
            confidence: 0.95,
            delay: None,
        },
    ]);
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;
    push_silence_ms(&mut session, 1_408, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 1);
    push_speech_ms(&mut session, 1_200, 0.2, &mut host_time)?;

    let transcript = session.finalize()?;
    assert_eq!(
        transcript.full_text().expose(),
        "the team said yes yes indeed"
    );
    assert_eq!(transcript.segments.len(), 2);
    Ok(())
}

#[test]
fn overlap_dedup_skipped_when_preceding_clause_suppressed_post_asr() -> AsrResult<()> {
    let backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "we should ship now".to_owned(),
            confidence: 0.95,
            delay: None,
        },
        FixtureResponse::Text {
            text: "[BLANK_AUDIO]".to_owned(),
            confidence: 0.95,
            delay: None,
        },
        FixtureResponse::Text {
            text: "now let us verify".to_owned(),
            confidence: 0.95,
            delay: None,
        },
    ]);
    let mut session =
        ProgressiveAsrSession::start(Box::new(backend), ProgressiveConfig::default())?;
    let mut host_time = 0_u64;

    push_speech_ms(&mut session, 9_000, 0.25, &mut host_time)?;
    push_speech_ms(&mut session, 160, 0.015, &mut host_time)?;
    push_speech_ms(&mut session, 1_000, 0.25, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 1);

    push_speech_ms(&mut session, 8_000, 0.25, &mut host_time)?;
    push_speech_ms(&mut session, 160, 0.015, &mut host_time)?;
    push_speech_ms(&mut session, 1_000, 0.25, &mut host_time)?;
    assert_eq!(session.progress().clauses_dispatched, 2);

    let transcript = session.finalize()?;
    assert_eq!(
        transcript.full_text().expose(),
        "we should ship now now let us verify"
    );
    assert_eq!(transcript.segments.len(), 2);
    Ok(())
}
