//! TDD tests for `AsrRequest`/`AsrTranscript` validation, redaction hygiene,
//! `FixtureAsrBackend`, and `HallucinationFilter` pre/post-ASR suppression.

use owo_asr::{
    ASR_SAMPLE_RATE_HZ, AcousticSummary, AsrBackend, AsrError, AsrMetrics, AsrRequest, AsrResult,
    AsrSegment, AsrTranscript, FilterDiagnosticFlag, FixtureAsrBackend, FixtureErrorKind,
    FixtureResponse, HallucinationFilter, HotwordEntry, HotwordHints, MAX_SEGMENT_SAMPLES,
    PreAsrGateDecision, WordSpan,
};

fn make_speech_samples(duration_ms: usize, amplitude: f32) -> Vec<f32> {
    let count = (ASR_SAMPLE_RATE_HZ as usize * duration_ms) / 1_000;
    (0..count)
        .map(|i| {
            let t = (i as f32) / (ASR_SAMPLE_RATE_HZ as f32);
            amplitude * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
        })
        .collect()
}

fn make_transcript(text: &str, duration_ms: u64, confidence: f32) -> AsrResult<AsrTranscript> {
    let words_raw: Vec<&str> = text.split_whitespace().collect();
    let step = if words_raw.is_empty() {
        0
    } else {
        (duration_ms / (words_raw.len() as u64)).max(1)
    };
    let mut words = Vec::with_capacity(words_raw.len());
    for (idx, word) in words_raw.iter().enumerate() {
        let start = (idx as u64) * step;
        let end = start + step;
        words.push(WordSpan::new(*word, start, end, confidence)?);
    }
    let segment = AsrSegment::new(text, 0, duration_ms.max(1), words, confidence)?;
    Ok(AsrTranscript {
        segments: vec![segment],
        metrics: AsrMetrics {
            audio_duration_ms: duration_ms,
            inference_ms: 10.0,
            rtfx: AsrMetrics::compute_rtfx(duration_ms, 10.0),
            clauses_dispatched: 1,
            clauses_suppressed: 0,
            finalize_ms: 0.0,
            diagnostic_flags: Vec::new(),
        },
    })
}

#[test]
fn asr_request_rejects_empty_nan_inf_and_oversized_buffers() {
    assert!(matches!(
        AsrRequest::new(Vec::new(), None, None, 0),
        Err(AsrError::InvalidAudio { .. })
    ));

    let mut with_nan = vec![0.1_f32; 256];
    with_nan[12] = f32::NAN;
    assert!(matches!(
        AsrRequest::new(with_nan, None, None, 0),
        Err(AsrError::InvalidAudio { .. })
    ));

    let mut with_inf = vec![0.1_f32; 256];
    with_inf[3] = f32::INFINITY;
    assert!(matches!(
        AsrRequest::new(with_inf, None, None, 0),
        Err(AsrError::InvalidAudio { .. })
    ));

    let mut with_neg_inf = vec![0.1_f32; 256];
    with_neg_inf[255] = f32::NEG_INFINITY;
    assert!(matches!(
        AsrRequest::new(with_neg_inf, None, None, 0),
        Err(AsrError::InvalidAudio { .. })
    ));

    // Boundary on both sides (PROG-020): MAX_SEGMENT_SAMPLES passes, MAX_SEGMENT_SAMPLES + 1 fails.
    let at_limit = vec![0.0_f32; MAX_SEGMENT_SAMPLES];
    assert!(AsrRequest::new(at_limit, None, Some("en-US".to_owned()), 42).is_ok());

    let over_limit = vec![0.0_f32; MAX_SEGMENT_SAMPLES + 1];
    assert!(matches!(
        AsrRequest::new(over_limit, None, None, 0),
        Err(AsrError::InvalidAudio { .. })
    ));
}

#[test]
fn sensitive_transcript_and_request_redact_debug_and_display() -> AsrResult<()> {
    let secret_phrase = "super secret dictation payload alpha99";
    let transcript = make_transcript(secret_phrase, 1_500, 0.96)?;
    let debug_out = format!("{transcript:?}");
    let display_out = format!("{transcript}");
    assert!(
        !debug_out.contains("super secret"),
        "Debug leaked transcript text: {debug_out}"
    );
    assert!(
        !debug_out.contains("alpha99"),
        "Debug leaked transcript token: {debug_out}"
    );
    assert!(debug_out.contains("[REDACTED]"));
    assert_eq!(display_out, "[REDACTED]");

    let hotwords = HotwordHints::new(vec![HotwordEntry::new(
        "ParakeetTDT",
        vec!["para keet".to_owned()],
    )?])?;
    let request = AsrRequest::new(vec![0.25_f32; 256], Some(hotwords), None, 100)?;
    let req_debug = format!("{request:?}");
    assert!(!req_debug.contains("ParakeetTDT"));
    assert!(req_debug.contains("[REDACTED]"));
    Ok(())
}

#[test]
fn fixture_backend_returns_deterministic_transcript_and_injects_errors() -> AsrResult<()> {
    let mut backend = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "deploy the release".to_owned(),
            confidence: 0.94,
            delay: None,
        },
        FixtureResponse::Error(FixtureErrorKind::InferenceFailed),
    ]);

    assert!(backend.supports_hotwords());
    assert_eq!(backend.backend_name(), "fixture-asr");

    let req = AsrRequest::new(make_speech_samples(1_000, 0.2), None, None, 10)?;
    let transcript = backend.transcribe_segment(&req)?;
    assert_eq!(transcript.full_text().expose(), "deploy the release");
    assert_eq!(transcript.total_words(), 3);
    assert_eq!(backend.call_count(), 1);

    let err = backend.transcribe_segment(&req);
    assert!(matches!(err, Err(AsrError::InferenceFailed { .. })));
    assert_eq!(backend.call_count(), 2);
    Ok(())
}

#[test]
fn pre_asr_gate_guarantees_zero_output_on_silence_and_ambient_noise() {
    let filter = HallucinationFilter::default();

    // Pure silence: 0% speech frames, 0 RMS.
    let pure_silence = vec![0.0_f32; 16_000];
    let silence_summary = AcousticSummary::from_samples(&pure_silence, 62, 0, 0);
    assert_eq!(
        filter.check_pre_asr(&silence_summary),
        PreAsrGateDecision::Suppress(FilterDiagnosticFlag::SilenceGated)
    );

    // Very low ambient room hum (RMS ~0.002 < 0.008 floor), even if VAD had false positive frames.
    let quiet_hum = make_speech_samples(1_000, 0.002);
    let hum_summary = AcousticSummary::from_samples(&quiet_hum, 62, 10, 160);
    assert_eq!(
        filter.check_pre_asr(&hum_summary),
        PreAsrGateDecision::Suppress(FilterDiagnosticFlag::SilenceGated)
    );

    // Brief keyboard tap (2 frames = 32 ms < 80 ms speech floor) over a 1 s clip.
    let click = make_speech_samples(1_000, 0.08);
    let click_summary = AcousticSummary::from_samples(&click, 62, 2, 32);
    assert_eq!(
        filter.check_pre_asr(&click_summary),
        PreAsrGateDecision::Suppress(FilterDiagnosticFlag::NonSpeechGated)
    );

    // Genuine speech passes pre-ASR gate.
    let speech = make_speech_samples(1_000, 0.15);
    let speech_summary = AcousticSummary::from_samples(&speech, 62, 48, 768);
    assert_eq!(
        filter.check_pre_asr(&speech_summary),
        PreAsrGateDecision::Allow
    );
}

#[test]
fn post_asr_filter_suppresses_boh_and_artifacts_while_preserving_real_speech() -> AsrResult<()> {
    let filter = HallucinationFilter::default();

    let short_low_speech = AcousticSummary {
        total_frames: 60,
        speech_frames: 10,
        rms: 0.04,
        peak: 0.1,
        duration_ms: 960,
        speech_duration_ms: 160,
    };

    for hallucination in [
        "Thank you for watching.",
        "Thanks for watching!",
        "Please subscribe.",
        "Like and subscribe",
        "Subtitles by Amara.org",
        "[BLANK_AUDIO]",
        "[MUSIC]",
        "...",
        "Thank you.",
        "MBC 뉴스",
    ] {
        let raw = make_transcript(hallucination, 960, 0.72)?;
        let filtered = filter.filter_transcript(raw, &short_low_speech);
        assert!(
            filtered.is_empty(),
            "expected BoH `{hallucination}` to be suppressed, got `{}`",
            filtered.full_text().expose()
        );
        assert!(
            !filtered.metrics.diagnostic_flags.is_empty(),
            "expected diagnostic flag for `{hallucination}`"
        );
    }

    // Negative tests: legitimate spoken sentences in active speech must pass through intact.
    let strong_speech = AcousticSummary {
        total_frames: 300,
        speech_frames: 240,
        rms: 0.18,
        peak: 0.55,
        duration_ms: 4_800,
        speech_duration_ms: 3_840,
    };

    for legitimate in [
        "Thank you for sending the quarterly architecture notes before our standup.",
        "Please subscribe the worker channel to the audio route event bus.",
        "We need to check the copyright header on the Apache license file.",
    ] {
        let raw = make_transcript(legitimate, 4_800, 0.93)?;
        let filtered = filter.filter_transcript(raw, &strong_speech);
        assert_eq!(filtered.full_text().expose(), legitimate);
    }
    Ok(())
}

#[test]
fn post_asr_filter_truncates_or_suppresses_repetition_loops() -> AsrResult<()> {
    let filter = HallucinationFilter::default();
    let active = AcousticSummary {
        total_frames: 250,
        speech_frames: 200,
        rms: 0.16,
        peak: 0.5,
        duration_ms: 4_000,
        speech_duration_ms: 3_200,
    };

    // Prefix + runaway 3-gram loop should preserve the prefix and truncate the loop.
    let prefix_plus_loop =
        "ship the build now on the server on the server on the server on the server";
    let raw = make_transcript(prefix_plus_loop, 4_000, 0.85)?;
    let filtered = filter.filter_transcript(raw, &active);
    assert_eq!(
        filtered.full_text().expose(),
        "ship the build now on the server"
    );
    assert!(
        filtered
            .metrics
            .diagnostic_flags
            .contains(&FilterDiagnosticFlag::RepetitionLoopTruncated)
    );

    // Pure runaway loop with no real prefix is suppressed cleanly.
    let pure_loop = "the same phrase the same phrase the same phrase the same phrase";
    let raw_pure = make_transcript(pure_loop, 4_000, 0.40)?;
    let filtered_pure = filter.filter_transcript(raw_pure, &active);
    assert!(
        filtered_pure
            .metrics
            .diagnostic_flags
            .iter()
            .any(|f| matches!(
                f,
                FilterDiagnosticFlag::RepetitionLoopTruncated
                    | FilterDiagnosticFlag::RepetitionLoopSuppressed
                    | FilterDiagnosticFlag::CompressionRatioExceeded
            ))
    );
    assert!(
        filtered_pure.full_text().expose().len() < pure_loop.len(),
        "expected runaway loop to be shortened or suppressed"
    );
    Ok(())
}
