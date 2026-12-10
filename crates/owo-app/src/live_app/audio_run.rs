use super::*;

/// Clamps `speak_config.dictation.pre_roll_ms` into `PreRollRing`'s validated `1..=500 ms` range.
#[must_use]
pub fn clamp_preroll_ms(configured_ms: u32) -> u16 {
    let clamped = configured_ms.clamp(u32::from(PRE_ROLL_MIN_MS), u32::from(PRE_ROLL_MAX_MS));
    u16::try_from(clamped).unwrap_or(PRE_ROLL_MAX_MS)
}

/// Injects a chronological [`PreRollSnapshot`] into [`ProgressiveAsrSession`] in aligned 16 ms
/// (`VAD_FRAME_SAMPLES`) frames evaluated by `vad` with exact interpolated `mHostTime` stamps.
///
/// Any trailing `< 256`-sample remainder is evaluated on a zero-padded scratch frame and pushed
/// with its exact unpadded sample count so zero onset audio is dropped.
///
/// Returns the injected sample count. Fails on the first VAD or ASR push error, since the onset
/// audio behind it is lost.
pub fn inject_preroll_snapshot_into_asr(
    preroll: &PreRollSnapshot,
    vad: &mut dyn VadEngine,
    asr_session: &mut ProgressiveAsrSession,
    timebase: HostTimeBase,
) -> Result<usize, String> {
    let samples = preroll.samples.expose();
    if samples.is_empty() {
        return Ok(0);
    }

    let frame_len = vad.frame_samples().max(1);
    let mut injected = 0_usize;
    let mut offset = 0_usize;

    while offset + frame_len <= samples.len() {
        let slice = &samples[offset..offset + frame_len];
        let decision = vad
            .process_frame(slice)
            .map_err(|err| format!("pre-roll VAD failed: {err}"))?;
        let delta_ticks = timebase
            .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
            .unwrap_or(0);
        let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
        asr_session
            .push_frame(slice, decision, frame_host_time)
            .map_err(|err| format!("ASR dropped pre-roll audio: {err}"))?;
        injected += slice.len();
        offset += frame_len;
    }

    if offset < samples.len() {
        let tail = &samples[offset..];
        let mut padded = vec![0.0_f32; frame_len];
        padded[..tail.len()].copy_from_slice(tail);
        let decision = vad
            .process_frame(&padded)
            .map_err(|err| format!("pre-roll VAD failed: {err}"))?;
        let delta_ticks = timebase
            .samples_to_ticks(offset as u64, TARGET_SAMPLE_RATE_HZ)
            .unwrap_or(0);
        let frame_host_time = preroll.start_host_time.saturating_add(delta_ticks);
        asr_session
            .push_frame(tail, decision, frame_host_time)
            .map_err(|err| format!("ASR dropped pre-roll audio: {err}"))?;
        injected += tail.len();
    }

    Ok(injected)
}

/// Loop-drains `dsp.poll_once()` until the Tier-1 transfer ring is empty, forwarding every aligned
/// 16 ms [`VadAudioFrame`] directly to [`ProgressiveAsrSession`] with zero fake VAD fallbacks.
///
/// Returns the forwarded sample count. Fails on the first DSP step or ASR push error, since the
/// audio behind it is lost and the dictation can no longer be trusted.
pub fn drain_dsp_frames_into_asr(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    mut on_frame: impl FnMut(&VadAudioFrame),
) -> Result<usize, String> {
    let mut forwarded_samples = 0_usize;
    loop {
        let report = dsp
            .poll_once()
            .map_err(|err| format!("audio processing failed: {err}"))?;
        if report.input_samples_drained == 0 {
            break;
        }
        for frame in &report.vad_frames {
            on_frame(frame);
            asr_session
                .push_frame(&frame.samples_16k, frame.decision, frame.start_host_time)
                .map_err(|err| format!("ASR dropped audio: {err}"))?;
            forwarded_samples += frame.samples_16k.len();
        }
    }
    Ok(forwarded_samples)
}

/// Runs the post-release capture tail grace window (`grace_ms`, stopping early once
/// `silence_stop_ms` of confirmed post-release VAD silence is observed), stops/ends dictation
/// capture via `on_stop_capture`, loop-drains remaining Tier-1 audio until empty, and flushes any
/// trailing `< 256`-sample `vad_accum` buffer into `asr_session`.
///
/// Fails like [`drain_dsp_frames_into_asr`]; capture is stopped first either way.
pub fn capture_post_release_tail<F, S>(
    dsp: &mut DspWorker,
    asr_session: &mut ProgressiveAsrSession,
    grace_ms: u64,
    silence_stop_ms: u64,
    poll_interval: Duration,
    mut on_stop_capture: F,
    mut sleep_step: S,
) -> Result<usize, String>
where
    F: FnMut(),
    S: FnMut(Duration) -> bool,
{
    let step_ms = u64::try_from(poll_interval.as_millis()).unwrap_or(8).max(1);
    let mut elapsed_ms = 0_u64;
    let mut confirmed_silence_ms = 0_u64;
    let mut total_forwarded = 0_usize;

    loop {
        let drained = drain_dsp_frames_into_asr(dsp, asr_session, |frame| {
            let is_silent =
                !frame.decision.is_speech && frame.decision.probability < VAD_CONTINUE_THRESHOLD;
            if is_silent {
                confirmed_silence_ms = confirmed_silence_ms
                    .saturating_add(samples_to_duration_ms(frame.samples_16k.len()));
            } else {
                confirmed_silence_ms = 0;
            }
        });
        match drained {
            Ok(samples) => total_forwarded += samples,
            Err(reason) => {
                on_stop_capture();
                return Err(reason);
            }
        }

        if confirmed_silence_ms >= silence_stop_ms || elapsed_ms >= grace_ms {
            break;
        }
        if !sleep_step(poll_interval) {
            break;
        }
        elapsed_ms = elapsed_ms.saturating_add(step_ms);
    }

    on_stop_capture();

    total_forwarded += drain_dsp_frames_into_asr(dsp, asr_session, |_| {})?;
    let tail = dsp
        .flush_vad_tail()
        .map_err(|err| format!("audio processing failed: {err}"))?;
    if let Some(tail_frame) = tail {
        asr_session
            .push_frame(
                &tail_frame.samples_16k,
                tail_frame.decision,
                tail_frame.start_host_time,
            )
            .map_err(|err| format!("ASR dropped audio: {err}"))?;
        total_forwarded += tail_frame.samples_16k.len();
    }

    Ok(total_forwarded)
}

/// Thread-safe handle reusing one warm [`AsrBackend`] instance across dictation sessions so
/// `AppleSpeechBackend` availability checks and CoreML `.mlmodelc` loads do not repeat per press.
#[derive(Clone)]
pub struct SharedAsrBackend(Arc<Mutex<Box<dyn AsrBackend>>>);

impl SharedAsrBackend {
    /// Wraps an opened [`AsrBackend`] for zero-reinit reuse across sequential dictation sessions.
    #[must_use]
    pub fn new(backend: Box<dyn AsrBackend>) -> Self {
        Self(Arc::new(Mutex::new(backend)))
    }
}

impl AsrBackend for SharedAsrBackend {
    fn transcribe_segment(
        &mut self,
        request: &AsrRequest,
    ) -> owo_asr::AsrResult<owo_asr::AsrTranscript> {
        let mut guard = self.0.lock().map_err(|_| AsrError::InferenceFailed {
            backend: "shared-live-asr",
            detail: "cached ASR backend lock poisoned".to_owned(),
        })?;
        guard.transcribe_segment(request)
    }

    fn supports_hotwords(&self) -> bool {
        self.0
            .lock()
            .map(|guard| guard.supports_hotwords())
            .unwrap_or(false)
    }

    fn backend_name(&self) -> &'static str {
        self.0
            .lock()
            .map(|guard| guard.backend_name())
            .unwrap_or("shared-live-asr")
    }
}

/// Maps `SpeakConfig.audio.vad_aggressiveness` (`0..=3`, default `2`) to an [`EarshotVad`]
/// probability threshold in `(0.0, 1.0)`.
pub(super) fn vad_threshold_for_aggressiveness(aggressiveness: u8) -> f32 {
    match aggressiveness {
        0 => 0.30,
        1 => 0.40,
        2 => 0.50,
        3 => 0.70,
        _ => owo_audio::DEFAULT_VAD_THRESHOLD,
    }
}

/// Constructs an [`EarshotVad`] configured for `aggressiveness`, falling back safely to
/// `EarshotVad::new()` if threshold validation ever fails.
pub(super) fn build_earshot_vad(aggressiveness: u8) -> EarshotVad {
    EarshotVad::with_threshold(vad_threshold_for_aggressiveness(aggressiveness))
        .unwrap_or_else(|_| EarshotVad::new())
}

/// The always-warm microphone pipeline: capture supervisor, DSP worker and meter, kept running
/// between dictations so the next hotkey press loses no audio.
pub(super) struct WarmAudioPipeline {
    /// Capture supervisor that owns the AUHAL session.
    pub(super) supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    /// DSP worker that drains captured audio, runs VAD and fills the pre-roll ring.
    pub(super) dsp: DspWorker,
    /// Consumer end of the level meter that drives the waveform.
    pub(super) meter_consumer: owo_audio::MeterConsumer,
    /// Configured VAD aggressiveness tier (`0..=3`) used when rebuilding `dsp` after route changes.
    pub(super) vad_aggressiveness: u8,
}

impl WarmAudioPipeline {
    /// Starts capture in `AlwaysWarm` mode and builds its DSP worker.
    ///
    /// Fails with a message when the microphone cannot init, capture cannot start or returns no session.
    pub(super) fn open_always_warm(vad_aggressiveness: u8) -> Result<Self, String> {
        let audio_cfg = AudioConfig {
            capture_mode: CaptureMode::AlwaysWarm,
            ..AudioConfig::default()
        };
        let mut supervisor =
            AudioSupervisor::new(audio_cfg, CoreAudioHardware, AuhalCaptureFactory)
                .map_err(|err| format!("microphone init failed: {err}"))?;
        let active_audio = supervisor
            .start()
            .map_err(|err| format!("microphone capture failed: {err}"))?
            .ok_or_else(|| "microphone capture returned no session".to_owned())?;
        let dsp = DspWorker::new(
            active_audio.transfer_consumer,
            active_audio.granted_format.sample_rate_hz,
            Box::new(build_earshot_vad(vad_aggressiveness)),
            active_audio.meter_producer,
        )
        .map_err(|err| format!("DSP worker init failed: {err}"))?;
        Ok(Self {
            supervisor,
            dsp,
            meter_consumer: active_audio.meter_consumer,
            vad_aggressiveness,
        })
    }

    /// Rebuilds the DSP worker and meter after an audio route change; keeps the old ones if the
    /// rebuild fails.
    pub(super) fn handle_route_events(&mut self) {
        if let Ok(RouteHandlingOutcome::Rebuilt { session, .. }) =
            self.supervisor.handle_route_events()
            && let Ok(dsp) = DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(build_earshot_vad(self.vad_aggressiveness)),
                session.meter_producer,
            )
        {
            self.dsp = dsp;
            self.meter_consumer = session.meter_consumer;
        }
    }

    /// Polls the DSP worker until it has no input left, so the pre-roll ring holds the latest audio.
    pub(super) fn drain_to_preroll(&mut self) {
        while let Ok(report) = self.dsp.poll_once() {
            if report.input_samples_drained == 0 {
                break;
            }
        }
    }

    /// Stops capture; a stop error is logged.
    pub(super) fn stop(&mut self) {
        if let Err(err) = self.supervisor.stop() {
            crate::logging::log_warn(
                "speak::audio",
                "audio.stop_failed",
                format!("stopping audio capture failed: {err}"),
            );
        }
    }

    /// Ends the dictation's capture (the mic stays warm in always-warm mode); an error is logged.
    pub(super) fn end_capture(&mut self) {
        if let Err(err) = self.supervisor.end_dictation() {
            crate::logging::log_warn(
                "speak::audio",
                "audio.end_dictation_failed",
                format!("ending dictation capture failed: {err}"),
            );
        }
    }
}

/// State of the one dictation in flight, from hotkey press to commit.
pub(super) struct ActiveDictationRun {
    /// Session id from the coordinator; commit and cancel commands must match it.
    pub(super) session_id: u64,
    /// Warm audio pipeline borrowed for the session and handed back when it ends.
    pub(super) audio: WarmAudioPipeline,
    /// Streaming ASR session that receives audio frames and commits clauses on VAD pauses.
    pub(super) asr_session: ProgressiveAsrSession,
    /// Context read from the focused window at start; `None` when extraction failed.
    pub(super) extracted_context: Option<ExtractedContext>,
    /// Focus snapshot taken when context extraction gave none, so paste can still target a window.
    pub(super) fallback_focus: Option<FocusSnapshot>,
    /// App profile, bundle id and tone the cleanup prompt uses.
    pub(super) app_context: AppContext,
    /// Code symbols from the focused repo that bias cleanup.
    pub(super) code_symbols: Vec<String>,
    /// Profile signals (browser host, AX subrole, placeholder, coding agent) behind profile selection.
    pub(super) profile_signals: ProfileSignalsOwned,
    /// Text before the caret in the focused field.
    pub(super) cursor_before: Option<String>,
    /// Text after the caret in the focused field.
    pub(super) cursor_after: Option<String>,
    /// Formats each clause as its VAD pause commits it.
    pub(super) clause_formatter: ProgressiveClauseFormatter,
    /// Whether per-pause clause cleanup runs for this session.
    pub(super) progressive_enabled: bool,
    /// Whether this session is Command Mode (a rewrite instruction), which skips clause cleanup.
    pub(super) command_mode: bool,
    /// Wall-clock start time, Unix milliseconds; also seeds the record id.
    pub(super) started_unix_ms: u64,
    /// Monotonic start, for the audio duration.
    pub(super) started_instant: Instant,
    /// Milliseconds the context extraction took (stage S0).
    pub(super) s0_context_ms: u64,
    /// Trace of each progressive clause, for the feedback record.
    pub(super) progressive_clauses: Vec<ProgressiveClauseTrace>,
    /// Guard violations and snippet use gathered across clause formatting.
    pub(super) clause_trace_accum: ClauseTraceAccum,
    /// 16 kHz audio kept for the feedback record; `Some` only when feedback audio capture is on.
    pub(super) captured_audio_16k: Option<Zeroizing<Vec<i16>>>,
    /// Mic transfer counters when the dictation started.
    pub(super) mic_stats_at_start: Arc<TransferStats>,
    /// `mic_stats_at_start`'s dropped samples when the dictation started.
    pub(super) mic_dropped_at_start: u64,
}

/// Mic samples dropped since `start_count` was read from `start`. A route rebuild swaps in a
/// fresh ring, so `now` then counts from zero and drops on the old ring after the start are lost.
pub(super) fn mic_drops_since(
    start: &Arc<TransferStats>,
    start_count: u64,
    now: &Arc<TransferStats>,
) -> u64 {
    if Arc::ptr_eq(start, now) {
        now.dropped_samples().saturating_sub(start_count)
    } else {
        now.dropped_samples()
    }
}

/// Adapter wrapping live CoreAudio AUHAL capture as `owo_meeting::MicAudioSource` (`Ch0: Me`).
pub(super) struct LiveAuhalMicSource {
    /// Capture supervisor that owns the on-demand microphone session.
    pub(super) supervisor: AudioSupervisor<CoreAudioHardware, AuhalCaptureFactory>,
    /// Consumer end of the microphone's transfer ring.
    pub(super) consumer: AudioTransferConsumer,
    /// Sample rate the capture granted.
    pub(super) sample_rate_hz: u32,
}

impl LiveAuhalMicSource {
    /// Starts an on-demand microphone capture session.
    ///
    /// Fails when the supervisor cannot init, capture cannot start or no session comes back.
    pub(super) fn open() -> MeetingResult<Self> {
        let cfg = AudioConfig {
            capture_mode: CaptureMode::OnDemand,
            ..AudioConfig::default()
        };
        let mut supervisor = AudioSupervisor::new(cfg, CoreAudioHardware, AuhalCaptureFactory)?;
        let session = supervisor
            .begin_dictation()?
            .ok_or(MeetingError::CoreAudio {
                operation: "AudioSupervisor::begin_dictation",
                status: -1,
            })?;
        let sample_rate_hz = session.granted_format.sample_rate_hz;
        Ok(Self {
            supervisor,
            consumer: session.transfer_consumer,
            sample_rate_hz,
        })
    }
}

impl MicAudioSource for LiveAuhalMicSource {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        let (count, anchor) = self.consumer.pop_chunk(dst);
        if count == 0 {
            return Ok(None);
        }
        let host_time = anchor.map_or(0, |a| a.host_time);
        Ok(Some((count, host_time)))
    }

    fn stop(&mut self) -> MeetingResult<()> {
        self.supervisor.stop()?;
        Ok(())
    }
}

/// Live `Ch1 (Others)` tap source honoring `meetings.capture_others_via_process_tap`.
pub(super) enum LiveMeetingTap {
    /// Active CoreAudio process tap capturing system/call audio.
    ProcessTap(CoreAudioProcessTap),
    /// Mic-only fallback when `meetings.capture_others_via_process_tap == false`.
    Disabled,
}

impl AudioTapSource for LiveMeetingTap {
    fn sample_rate_hz(&self) -> u32 {
        match self {
            Self::ProcessTap(tap) => tap.sample_rate_hz(),
            Self::Disabled => TARGET_SAMPLE_RATE_HZ,
        }
    }

    fn drain_chunk(&mut self, dst: &mut [f32]) -> MeetingResult<Option<(usize, u64)>> {
        match self {
            Self::ProcessTap(tap) => tap.drain_chunk(dst),
            Self::Disabled => Ok(None),
        }
    }

    fn any_tapped_process_running_output(&self) -> MeetingResult<bool> {
        match self {
            Self::ProcessTap(tap) => tap.any_tapped_process_running_output(),
            Self::Disabled => Ok(false),
        }
    }

    fn active_output_transport(&self) -> MeetingResult<TransportType> {
        match self {
            Self::ProcessTap(tap) => tap.active_output_transport(),
            Self::Disabled => Ok(TransportType::Other(0)),
        }
    }

    fn dropped_samples(&self) -> u64 {
        match self {
            Self::ProcessTap(tap) => tap.dropped_samples(),
            Self::Disabled => 0,
        }
    }

    fn stop(&mut self) -> MeetingResult<()> {
        match self {
            Self::ProcessTap(tap) => tap.stop(),
            Self::Disabled => Ok(()),
        }
    }
}

/// The meeting session type driven by the live worker.
pub(super) type LiveMeetingSession =
    MeetingSession<LiveAuhalMicSource, LiveMeetingTap, LiveAsrBox, KeychainKeyProvider>;

/// Synchronizes the virtual camera disclosure state publisher from live worker state, logging
/// errors without interrupting audio capture.
pub(super) fn sync_camera_disclosure<N: DarwinNotifier>(
    publisher: &mut Option<CameraDisclosurePublisher<N>>,
    config: &owo_core::CameraConfig,
    is_dictating: bool,
    is_recording: bool,
    now_unix_ms: u64,
) {
    if let Some(pub_state) = publisher.as_mut()
        && let Err(err) = pub_state.sync(config, is_dictating, is_recording, now_unix_ms)
    {
        crate::logging::log_warn(
            "speak::audio",
            "camera.disclosure_sync_failed",
            format!("camera disclosure state sync failed: {err}"),
        );
    }
}

/// Why a dictation did not start.
pub(super) enum DictationStartError {
    /// Context extraction aborted the dictation on a security gate; the message is shown to the user.
    Aborted(String),
    /// The microphone or ASR could not start; the message is shown to the user.
    Failed(String),
}

/// Starts a dictation: makes sure capture is live first so early speech is kept, extracts focus
/// context, opens the ASR session, and feeds it the pre-roll snapshot plus audio buffered during
/// extraction.
///
/// Returns the run with the ASR flavor and fallback reason, or a [`DictationStartError`]. The
/// warm audio pipeline is handed back on failure.
pub(super) fn begin_live_dictation(
    session_id: u64,
    context_worker: Option<&ContextWorker>,
    worker_state: &mut PersistentWorkerState,
    command_mode: bool,
) -> Result<(ActiveDictationRun, LiveAsrFlavor, Option<String>), DictationStartError> {
    let now_ms = now_unix_ms();
    let preroll_ms = clamp_preroll_ms(worker_state.speak_config.runtime.dictation.pre_roll_ms);
    let progressive_enabled = worker_state
        .speak_config
        .runtime
        .dictation
        .progressive_pause_cleanup;
    let capture_feedback_audio = worker_state.speak_config.runtime.feedback.enabled
        && worker_state.speak_config.runtime.feedback.capture_audio;
    let vad_aggressiveness = worker_state.speak_config.audio.vad_aggressiveness;

    // Capture must be live before the slow Accessibility extraction so early speech is not clipped.
    let warm_audio = match worker_state.warm_audio.take() {
        Some(mut warm) if warm.vad_aggressiveness != vad_aggressiveness => {
            warm.stop();
            None
        }
        other => other,
    };
    let (mut audio, preroll_snapshot) = if let Some(mut warm) = warm_audio {
        warm.handle_route_events();
        match warm.supervisor.begin_dictation() {
            Ok(None) => {}
            Ok(Some(session)) => match DspWorker::new(
                session.transfer_consumer,
                session.granted_format.sample_rate_hz,
                Box::new(build_earshot_vad(vad_aggressiveness)),
                session.meter_producer,
            ) {
                Ok(dsp) => {
                    warm.dsp = dsp;
                    warm.meter_consumer = session.meter_consumer;
                }
                Err(err) => {
                    let reason = format!("DSP worker init failed: {err}");
                    return Err(worker_state.fail_dictation_start(warm, reason));
                }
            },
            Err(err) => {
                let reason = format!("microphone capture failed: {err}");
                return Err(worker_state.fail_dictation_start(warm, reason));
            }
        }
        warm.drain_to_preroll();
        let snap = match warm.dsp.snapshot_preroll(preroll_ms) {
            Ok(snap) => Some(snap),
            Err(err) => {
                crate::logging::log_warn(
                    "speak::audio",
                    "audio.preroll_snapshot_failed",
                    format!("preroll snapshot failed: {err}"),
                );
                None
            }
        };
        warm.dsp.clear_vad_accum();
        (warm, snap)
    } else {
        let mut fresh = WarmAudioPipeline::open_always_warm(vad_aggressiveness)
            .map_err(DictationStartError::Failed)?;
        if let Err(err) = fresh.supervisor.begin_dictation() {
            let reason = format!("microphone capture failed: {err}");
            return Err(worker_state.fail_dictation_start(fresh, reason));
        }
        (fresh, None)
    };

    let mic_stats_at_start = audio.dsp.transfer_stats();
    let mic_dropped_at_start = mic_stats_at_start.dropped_samples();

    // Audio keeps buffering in the transfer ring while the context extracts.
    let s0_started = Instant::now();
    let extracted_context = if let Some(worker) = context_worker {
        match worker.extract_at(now_ms) {
            Ok(ctx) => Some(ctx),
            Err(ContextExtractError::Aborted(abort)) => {
                audio.end_capture();
                audio.dsp.reset();
                worker_state.warm_audio = Some(audio);
                return Err(DictationStartError::Aborted(format!("{abort:?}")));
            }
            Err(ContextExtractError::Failed(_)) => None,
        }
    } else {
        None
    };
    let s0_context_ms = u64::try_from(s0_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let fallback_focus = if extracted_context.is_none() {
        RealFocusProbeBackend
            .probe_security_and_focus()
            .ok()
            .map(|live| live.focus)
    } else {
        None
    };

    let app_context = extracted_context
        .as_ref()
        .map(|ctx| ctx.app_context.clone())
        .unwrap_or_else(|| AppContext {
            bundle_id: "com.apple.TextEdit".to_owned(),
            app_name: "Unknown".to_owned(),
            tone: ToneProfile::Structured,
            selected_text: None,
            surrounding_context: None,
            is_secure_field: false,
        });

    let repo_ref = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.repo_context.as_ref());

    let mut code_symbols: Vec<String> = Vec::new();
    if let Some(repo) = repo_ref {
        for cmd in &repo.slash_commands {
            code_symbols.push(format!("/{cmd}"));
        }
        for pkg in &repo.workspace_packages {
            code_symbols.push(pkg.clone());
        }
        for sym in &repo.symbols {
            code_symbols.push(sym.canonical.clone());
        }
        for fname in &repo.filenames {
            code_symbols.push(fname.clone());
        }
    }

    let profile_signals = extracted_context
        .as_ref()
        .map(|ctx| ProfileSignalsOwned {
            browser_host: ctx.browser_host.clone(),
            ax_subrole: ctx.subrole.clone(),
            ax_placeholder: ctx.placeholder.as_ref().map(|p| p.expose().to_owned()),
            coding_agent_process: ctx.active_coding_agent.clone(),
            repo_branch: ctx.repo_context.as_ref().and_then(|r| r.git_branch.clone()),
            repo_name: ctx.repo_context.as_ref().and_then(|r| r.repo_name.clone()),
            active_file: ctx
                .repo_context
                .as_ref()
                .and_then(|r| r.active_file.clone()),
        })
        .unwrap_or_default();
    let cursor_before = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_before.as_ref())
        .map(|s| s.expose().to_owned());
    let cursor_after = extracted_context
        .as_ref()
        .and_then(|ctx| ctx.cursor_after.as_ref())
        .map(|s| s.expose().to_owned());

    let (shared_asr, asr_flavor, asr_fallback_reason) = match worker_state.get_or_open_asr_backend()
    {
        Ok(res) => res,
        Err(reason) => return Err(worker_state.fail_dictation_start(audio, reason)),
    };

    let progressive_cfg = build_progressive_config(
        worker_state.speak_config.runtime.dictation.vad_pause_ms,
        build_hotword_hints_with_repo(&worker_state.dictionary_entries, repo_ref),
    );
    let mut asr_session = match ProgressiveAsrSession::start(Box::new(shared_asr), progressive_cfg)
    {
        Ok(session) => session,
        Err(err) => {
            let reason = format!("ASR session init failed: {err}");
            return Err(worker_state.fail_dictation_start(audio, reason));
        }
    };

    let mut captured_audio_16k = capture_feedback_audio.then(|| Zeroizing::new(Vec::new()));

    if let Some(ref preroll) = preroll_snapshot
        && !preroll.samples.is_empty()
    {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, preroll.samples.expose());
        }
        let mut preroll_vad = build_earshot_vad(vad_aggressiveness);
        let injected = inject_preroll_snapshot_into_asr(
            preroll,
            &mut preroll_vad,
            &mut asr_session,
            HostTimeBase::system(),
        );
        if let Err(reason) = injected {
            asr_session.cancel();
            return Err(worker_state.fail_dictation_start(audio, reason));
        }
    }
    let drained = drain_dsp_frames_into_asr(&mut audio.dsp, &mut asr_session, |frame| {
        if let Some(audio_buf) = captured_audio_16k.as_mut() {
            append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
        }
    });
    if let Err(reason) = drained {
        asr_session.cancel();
        return Err(worker_state.fail_dictation_start(audio, reason));
    }

    Ok((
        ActiveDictationRun {
            session_id,
            audio,
            asr_session,
            extracted_context,
            fallback_focus,
            app_context,
            code_symbols,
            profile_signals,
            cursor_before,
            cursor_after,
            clause_formatter: ProgressiveClauseFormatter::new(),
            progressive_enabled,
            command_mode,
            started_unix_ms: now_ms,
            started_instant: Instant::now(),
            s0_context_ms,
            progressive_clauses: Vec::new(),
            clause_trace_accum: ClauseTraceAccum::default(),
            captured_audio_16k,
            mic_stats_at_start,
            mic_dropped_at_start,
        },
        asr_flavor,
        asr_fallback_reason,
    ))
}

/// Empty text after clauses passed the pre-ASR speech gate, with nothing removed by the post-ASR
/// filter, is a backend failure surfaced as an error; otherwise it is plain silence or noise.
pub(super) fn empty_transcript_event(
    session_id: u64,
    metrics: &owo_asr::AsrMetrics,
) -> WorkerEvent {
    let post_asr_filtered = metrics.diagnostic_flags.iter().any(|flag| {
        !matches!(
            flag,
            owo_asr::FilterDiagnosticFlag::SilenceGated
                | owo_asr::FilterDiagnosticFlag::NonSpeechGated
        )
    });
    if metrics.clauses_dispatched == 0 || post_asr_filtered {
        return WorkerEvent::DictationEmpty { session_id };
    }
    WorkerEvent::DictationFailed {
        session_id,
        reason: format!(
            "speech detected but ASR returned no text ({} clause(s))",
            metrics.clauses_dispatched
        ),
    }
}

/// Ends a dictation: captures the post-release audio tail, finishes the ASR session, then
/// runs voice commands, cleanup, paste and the feedback hand-off.
///
/// Returns the `WorkerEvent` that reports the outcome (committed, empty, aborted or failed).
/// When the mic ring dropped samples during the dictation, `MicAudioDropped` goes out first.
pub(super) fn finish_live_dictation(
    mut run: ActiveDictationRun,
    worker_state: &mut PersistentWorkerState,
    paths: &AppPaths,
    shared_meter: &SharedMeterBuffer,
    feedback_worker: &FeedbackRecorderWorker,
    event_tx: &mpsc::Sender<WorkerEvent>,
    cancel_token: &SessionCancelToken,
) -> WorkerEvent {
    let session_id = run.session_id;
    let s1_audio_ms = u64::try_from(run.started_instant.elapsed().as_millis()).unwrap_or(u64::MAX);

    let tail = capture_post_release_tail(
        &mut run.audio.dsp,
        &mut run.asr_session,
        POST_RELEASE_TAIL_GRACE_MS,
        POST_RELEASE_SILENCE_STOP_MS,
        AUDIO_POLL_SLEEP,
        || {
            if let Err(err) = run.audio.supervisor.end_dictation() {
                crate::logging::log_warn(
                    "speak::audio",
                    "audio.end_dictation_failed",
                    format!("ending dictation capture failed: {err}"),
                );
            }
        },
        |step| {
            if cancel_token.is_cancelled(session_id) {
                return false;
            }
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);
            thread::sleep(step);
            !cancel_token.is_cancelled(session_id)
        },
    );
    shared_meter.clear();
    if cancel_token.is_cancelled(session_id) {
        worker_state.recycle_dictation_run(run);
        return cancelled_dictation_event(session_id);
    }
    let mic_dropped = mic_drops_since(
        &run.mic_stats_at_start,
        run.mic_dropped_at_start,
        &run.audio.dsp.transfer_stats(),
    );
    if mic_dropped > 0 {
        crate::logging::log_warn(
            "speak::audio",
            "audio.mic_samples_dropped",
            format!("dictation mic dropped {mic_dropped} samples"),
        );
        send_while_running(
            event_tx,
            WorkerEvent::MicAudioDropped {
                dropped_samples: mic_dropped,
            },
        );
    }
    if let Err(reason) = tail {
        worker_state.recycle_dictation_run(run);
        return WorkerEvent::DictationFailed { session_id, reason };
    }

    worker_state.warm_audio = Some(run.audio);

    let s2_started = Instant::now();
    let transcript = match run.asr_session.finalize() {
        Ok(t) => t,
        Err(err) => {
            if matches!(
                err,
                AsrError::BackendUnavailable {
                    backend: "owo-core.xpc",
                    ..
                }
            ) {
                worker_state.drop_xpc_clients();
            }
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("ASR finalize failed: {err}"),
            };
        }
    };
    let s2_asr_ms = u64::try_from(s2_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }

    let raw_text = transcript.full_text().expose().trim().to_owned();
    if raw_text.is_empty() {
        return empty_transcript_event(session_id, &transcript.metrics);
    }

    let focus = run
        .extracted_context
        .as_ref()
        .map(|ctx| ctx.focus_snapshot.clone())
        .or(run.fallback_focus.clone())
        .or_else(|| {
            RealFocusProbeBackend
                .probe_security_and_focus()
                .ok()
                .map(|live| live.focus)
        });

    match parse_voice_command(&raw_text) {
        Some(VoiceCommand::UndoLastDictation) => {
            return handle_voice_undo(session_id, worker_state, focus.as_ref());
        }
        Some(VoiceCommand::TeachSelection) => {
            let selected = run
                .app_context
                .selected_text
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            return match selected {
                Some(term) => handle_voice_teach_word(session_id, &term, worker_state, paths),
                None => WorkerEvent::DictationAborted {
                    session_id,
                    reason: "no selected text to teach".to_owned(),
                },
            };
        }
        Some(VoiceCommand::TeachWord { term }) => {
            return handle_voice_teach_word(session_id, &term, worker_state, paths);
        }
        Some(VoiceCommand::RephraseLast { .. }) | None => {}
    }

    if worker_state.engine.is_none() {
        let (engine, backend_status) = build_persistent_engine(
            paths,
            &worker_state.key_provider,
            &worker_state.speak_config,
        );
        worker_state.engine = engine;
        worker_state.backend_status = backend_status;
    }
    if worker_state.engine.is_none() {
        let reason = worker_state
            .backend_status
            .cleanup_fallback_reason
            .clone()
            .filter(|r| r.starts_with("owo-core.xpc unavailable"))
            .unwrap_or_else(|| {
                "encrypted transcript store or dictation pipeline unavailable".to_owned()
            });
        return WorkerEvent::DictationFailed { session_id, reason };
    }

    let record_id = format!("dict-{}", run.started_unix_ms);

    // Command Mode with no selection rewrites the last injection (undo, then re-paste).
    let has_selection = run
        .app_context
        .selected_text
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let mut effective_app_context = run.app_context.clone();
    let mut effective_command_mode = run.command_mode;
    let mut effective_raw_text = raw_text.clone();
    let mut undo_before_reinject: Option<LastInjection> = None;

    if let Some((instruction, last)) = resolve_no_selection_command_target(
        &raw_text,
        run.command_mode,
        has_selection,
        worker_state.last_injection.as_ref(),
    ) {
        let capped_last: String = last.text.chars().take(MAX_CONTEXT_CHARS).collect();
        effective_app_context.selected_text = Some(capped_last);
        effective_command_mode = true;
        effective_raw_text = instruction;
        undo_before_reinject = Some(last);
    }

    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }

    let s3_started = Instant::now();
    let (
        final_text,
        cleanup_input,
        cleanup_output,
        execution_path,
        guard_violations,
        used_snippet_hydration,
    ) = if should_use_progressive_tail_finalize(
        effective_command_mode,
        run.progressive_enabled,
        run.clause_formatter.ingested_count(),
        &effective_raw_text,
    ) {
        let app_ctx = &effective_app_context;
        let signals = &run.profile_signals;
        let symbols = &run.code_symbols;
        let combined = run
            .clause_formatter
            .finalize_tail(&effective_raw_text, |tail| {
                format_clause_with_engine(
                    worker_state.engine.as_mut(),
                    session_id,
                    u64::MAX,
                    tail,
                    app_ctx,
                    signals,
                    symbols,
                    &mut run.clause_trace_accum,
                )
            });
        let stitched = if run.cursor_before.is_some() || run.cursor_after.is_some() {
            stitch_at_caret(
                &combined,
                run.cursor_before.as_deref(),
                run.cursor_after.as_deref(),
            )
        } else {
            combined
        };
        let trimmed = stitched.trim().to_owned();
        let used_snip = run.clause_trace_accum.used_snippet_hydration;
        let c_in = (!used_snip).then(|| raw_text.clone());
        let c_out = (!used_snip).then(|| trimmed.clone());
        (
            trimmed,
            c_in,
            c_out,
            "progressive_clauses".to_owned(),
            std::mem::take(&mut run.clause_trace_accum.guard_violations),
            used_snip,
        )
    } else {
        let Some(engine) = worker_state.engine.as_mut() else {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: "encrypted transcript store or dictation pipeline unavailable".to_owned(),
            };
        };
        match engine.run_dictation_text_with_context(
            &record_id,
            &effective_raw_text,
            &effective_app_context,
            &run.profile_signals,
            run.cursor_before.as_deref(),
            run.cursor_after.as_deref(),
            &run.code_symbols,
            effective_command_mode,
            false,
        ) {
            Ok(reply) => (
                reply.clean_text.trim().to_owned(),
                reply.cleanup_input.clone(),
                reply.cleanup_output.clone(),
                reply.execution_path.clone(),
                reply.guard_violations.clone(),
                reply.used_snippet_hydration,
            ),
            Err(err) => {
                // The remote cleanup maps transport failures to `BackendUnavailable`.
                if matches!(err, XpcCoreError::Llm(LlmError::BackendUnavailable { .. })) {
                    worker_state.drop_xpc_clients();
                }
                return WorkerEvent::DictationFailed {
                    session_id,
                    reason: format!("dictation cleanup failed: {err}"),
                };
            }
        }
    };
    let s3_cleanup_ms = u64::try_from(s3_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if cancel_token.is_cancelled(session_id) {
        return cancelled_dictation_event(session_id);
    }
    if final_text.is_empty() {
        return WorkerEvent::DictationEmpty { session_id };
    }

    let active_profile = classify_profile_with_agent(
        &effective_app_context.bundle_id,
        run.profile_signals.browser_host.as_deref(),
        run.profile_signals.ax_subrole.as_deref(),
        run.profile_signals.ax_placeholder.as_deref(),
        run.profile_signals.coding_agent_process.as_deref(),
    );

    // shortcut: dictated text stays on the clipboard so Cmd+V works after the paste; only
    // OWO_SPEAK_RESTORE_CLIPBOARD=1 restores the prior clipboard, upgrade to a preferences toggle.
    let keep_on_clipboard =
        std::env::var("OWO_SPEAK_RESTORE_CLIPBOARD").ok().as_deref() != Some("1");
    let injection_cfg = InjectionConfig {
        restore_clipboard: !keep_on_clipboard,
        modifier_settle_ms: 35,
        terminal_multiline_shift_return: active_profile == AppProfile::AgentPrompt
            && worker_state
                .speak_config
                .runtime
                .dictation
                .agent_multiline_shift_return,
        ..InjectionConfig::default()
    };

    let mut delivery = "Saved locally".to_owned();
    let mut injection_outcome = InjectionOutcomeKind::NothingToInject;
    let mut resolved_focus: Option<FocusSnapshot> = None;
    let focused_subrole = run
        .extracted_context
        .as_ref()
        .and_then(|ctx| ctx.subrole.clone());
    let mut injected_target: Option<(String, i32)> = None;

    let s4_started = Instant::now();
    let injector = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    );
    if let Err(err) = &injector {
        crate::logging::log_warn(
            "speak::audio",
            "injector.unavailable",
            format!("text injector unavailable: {err}"),
        );
        delivery = format!("Saved locally (paste unavailable: {err})");
    }
    if let Ok(mut injector) = injector {
        if let Some(focus) = focus {
            resolved_focus = Some(focus.clone());
            if let Some(ref prev) = undo_before_reinject {
                if cancel_token.is_cancelled(session_id) {
                    return cancelled_dictation_event(session_id);
                }
                if let Err(err) =
                    injector.undo_last_injection(prev.is_terminal, prev.char_count, &focus)
                {
                    crate::logging::log_warn(
                        "speak::audio",
                        "injector.undo_failed",
                        format!("undoing the previous injection failed: {err}"),
                    );
                }
            }
            let inject_res = match run_if_not_cancelled(session_id, cancel_token, || {
                injector.inject(&final_text, &focus)
            }) {
                Ok(res) => res,
                Err(ev) => return ev,
            };
            match inject_res {
                Ok(InjectionResult::Aborted(abort)) => {
                    return WorkerEvent::DictationAborted {
                        session_id,
                        reason: format!("injection aborted: {abort:?}"),
                    };
                }
                Ok(InjectionResult::InsertedDirectAx) => {
                    injection_outcome = InjectionOutcomeKind::InsertedDirectAx;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    if keep_on_clipboard {
                        delivery = copy_for_user(
                            &final_text,
                            "Pasted at cursor (AX) + copied to clipboard",
                        );
                    } else {
                        delivery = "Pasted at cursor (AX)".to_owned();
                    }
                }
                Ok(InjectionResult::PastedAndRestored) => {
                    injection_outcome = InjectionOutcomeKind::PastedAndRestored;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = "Pasted at cursor (Cmd+V, clipboard restored)".to_owned();
                }
                Ok(InjectionResult::PastedWithoutRestore { .. }) => {
                    injection_outcome = InjectionOutcomeKind::PastedWithoutRestore;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = if keep_on_clipboard {
                        copy_for_user(
                            &final_text,
                            "Pasted at cursor (Cmd+V) + copied to clipboard",
                        )
                    } else {
                        "Pasted at cursor (Cmd+V) + copied to clipboard".to_owned()
                    };
                }
                Ok(InjectionResult::TypedUnicodeChunks { .. }) => {
                    injection_outcome = InjectionOutcomeKind::TypedUnicodeChunks;
                    injected_target = Some((focus.bundle_id.clone(), focus.pid));
                    delivery = if keep_on_clipboard {
                        copy_for_user(&final_text, "Typed at cursor + copied to clipboard")
                    } else {
                        "Typed at cursor + copied to clipboard".to_owned()
                    };
                }
                Ok(InjectionResult::NothingToInject) => {
                    injection_outcome = InjectionOutcomeKind::NothingToInject;
                    delivery = "Nothing to inject after sanitization".to_owned();
                }
                Ok(InjectionResult::FocusChanged(mismatch)) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    match classify_focus_mismatch(&mismatch) {
                        FocusMismatchRecovery::RetrySameApp => {
                            if let Ok(live) = RealFocusProbeBackend.probe_security_and_focus() {
                                if cancel_token.is_cancelled(session_id) {
                                    return cancelled_dictation_event(session_id);
                                }
                                if verify_focus_same_app(&focus, &live.focus).is_err() {
                                    injection_outcome =
                                        InjectionOutcomeKind::CopiedFallbackFocusChanged;
                                    delivery = copy_for_user(
                                        &final_text,
                                        "Copied to clipboard (focus changed)",
                                    );
                                } else {
                                    if let Some(ref prev) = undo_before_reinject
                                        && let Err(err) = injector
                                            .undo_last_injection_same_app_retry(
                                                prev.is_terminal,
                                                prev.char_count,
                                                &focus,
                                            )
                                    {
                                        crate::logging::log_warn(
                                            "speak::audio",
                                            "injector.undo_failed",
                                            format!("undoing the previous injection failed: {err}"),
                                        );
                                    }
                                    let retry_res =
                                        match run_if_not_cancelled(session_id, cancel_token, || {
                                            injector.inject_same_app_retry(&final_text, &focus)
                                        }) {
                                            Ok(res) => res,
                                            Err(ev) => return ev,
                                        };
                                    match retry_res {
                                        Ok(InjectionResult::Aborted(abort)) => {
                                            return WorkerEvent::DictationAborted {
                                                session_id,
                                                reason: format!("injection aborted: {abort:?}"),
                                            };
                                        }
                                        Err(MacOsError::Accessibility { status }) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                                            prompt_accessibility_once(status);
                                            delivery = copy_for_user(
                                                &final_text,
                                                accessibility_fallback_message(status),
                                            );
                                        }
                                        Ok(InjectionResult::FocusChanged(_)) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackFocusChanged;
                                            delivery =
                                                copy_for_user(&final_text, "Copied to clipboard");
                                        }
                                        Err(_) => {
                                            if cancel_token.is_cancelled(session_id) {
                                                return cancelled_dictation_event(session_id);
                                            }
                                            injection_outcome =
                                                InjectionOutcomeKind::CopiedFallbackError;
                                            delivery =
                                                copy_for_user(&final_text, "Copied to clipboard");
                                        }
                                        Ok(retry_ok) => {
                                            resolved_focus = Some(live.focus.clone());
                                            injection_outcome = match retry_ok {
                                                InjectionResult::InsertedDirectAx => {
                                                    InjectionOutcomeKind::InsertedDirectAx
                                                }
                                                InjectionResult::PastedAndRestored => {
                                                    InjectionOutcomeKind::PastedAndRestored
                                                }
                                                InjectionResult::PastedWithoutRestore {
                                                    ..
                                                } => InjectionOutcomeKind::PastedWithoutRestore,
                                                InjectionResult::TypedUnicodeChunks { .. } => {
                                                    InjectionOutcomeKind::TypedUnicodeChunks
                                                }
                                                _ => InjectionOutcomeKind::NothingToInject,
                                            };
                                            injected_target =
                                                Some((focus.bundle_id.clone(), focus.pid));
                                            if keep_on_clipboard {
                                                delivery = copy_for_user(
                                                    &final_text,
                                                    "Pasted at cursor + copied to clipboard",
                                                );
                                            } else {
                                                delivery = "Pasted at cursor".to_owned();
                                            }
                                        }
                                    }
                                }
                            } else {
                                if cancel_token.is_cancelled(session_id) {
                                    return cancelled_dictation_event(session_id);
                                }
                                injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
                                delivery = copy_for_user(&final_text, "Copied to clipboard");
                            }
                        }
                        FocusMismatchRecovery::CopyToClipboard => {
                            injection_outcome = InjectionOutcomeKind::CopiedFallbackFocusChanged;
                            delivery =
                                copy_for_user(&final_text, "Copied to clipboard (focus changed)");
                        }
                    }
                }
                Err(MacOsError::Accessibility { status }) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackNoAccessibility;
                    prompt_accessibility_once(status);
                    delivery = copy_for_user(&final_text, accessibility_fallback_message(status));
                }
                Err(err) => {
                    if cancel_token.is_cancelled(session_id) {
                        return cancelled_dictation_event(session_id);
                    }
                    injection_outcome = InjectionOutcomeKind::CopiedFallbackError;
                    delivery = copy_for_user(
                        &final_text,
                        &format!("Copied to clipboard (paste fallback: {err})"),
                    );
                }
            }
        } else {
            if cancel_token.is_cancelled(session_id) {
                return cancelled_dictation_event(session_id);
            }
            injection_outcome = InjectionOutcomeKind::CopiedFallbackNoFocus;
            delivery = copy_for_user(&final_text, "Copied to clipboard (no focused window)");
        }
    }
    let s4_inject_ms = u64::try_from(s4_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    if let Some((bundle_id, pid)) = injected_target {
        worker_state.last_injection = Some(LastInjection::new(
            final_text.clone(),
            bundle_id,
            pid,
            now_unix_ms(),
        ));
    }
    if let Some(engine) = worker_state.engine.as_ref()
        && let Err(err) =
            engine.save_preformatted_dictation(&record_id, &final_text, &effective_app_context)
    {
        return WorkerEvent::DictationFailed {
            session_id,
            reason: format!("encrypted transcript save failed: {err}"),
        };
    }

    // Feedback persistence and the edit watcher run on a background thread to keep them off the paste path.
    if worker_state.speak_config.runtime.feedback.enabled {
        let paste_completed_unix_ms = now_unix_ms();
        let security = FeedbackSecurityContext {
            is_secure_field: run.app_context.is_secure_field,
            focused_subrole: focused_subrole.clone(),
            bundle_id: run.app_context.bundle_id.clone(),
            contains_hydrated_snippet: used_snippet_hydration,
        };
        let trace = FeedbackTrace {
            payload_version: FEEDBACK_SCHEMA_VERSION,
            trace_id: record_id.clone(),
            created_at_unix_ms: run.started_unix_ms,
            app_bundle_id: run.app_context.bundle_id.clone(),
            app_name: run.app_context.app_name.clone(),
            raw_asr: raw_text,
            progressive_clauses: run.progressive_clauses,
            cleanup_input,
            cleanup_output,
            final_text: final_text.clone(),
            execution_path,
            guard_violations,
            latencies_ms: StageLatenciesMs {
                s0_context_ms: run.s0_context_ms,
                s1_audio_ms,
                s2_asr_ms,
                s3_cleanup_ms,
                s4_inject_ms,
                total_release_to_paste_ms: s2_asr_ms
                    .saturating_add(s3_cleanup_ms)
                    .saturating_add(s4_inject_ms),
            },
            injection_outcome,
            post_paste: None,
            flagged: false,
            flag_note: None,
            has_audio: false,
            gold_label: None,
            label_tags: Vec::new(),
        };
        feedback_worker.send(FeedbackJob::RecordAndWatch(Box::new(RecordFeedbackJob {
            feedback_dir: paths.feedback_dir(),
            vocab_dir: paths.vocab_dir.clone(),
            settings: worker_state.speak_config.runtime.feedback.clone(),
            trace,
            security,
            audio_pcm16: run.captured_audio_16k.take(),
            focus: resolved_focus,
            focused_subrole,
            paste_completed_unix_ms,
        })));
    }

    WorkerEvent::DictationCommitted {
        session_id,
        record_id: Some(record_id),
        clean_text: final_text,
        delivery,
    }
}

/// Undoes the last injection (backspaces in a terminal, Cmd+Z elsewhere) and reports it.
///
/// Empty when nothing was injected; aborted when there is no focused window or focus changed.
/// Fails when the injector or the undo fails.
pub(super) fn handle_voice_undo(
    session_id: u64,
    worker_state: &mut PersistentWorkerState,
    focus: Option<&FocusSnapshot>,
) -> WorkerEvent {
    let Some(last) = worker_state.last_injection.take() else {
        return WorkerEvent::DictationEmpty { session_id };
    };
    let Some(focus) = focus else {
        return WorkerEvent::DictationAborted {
            session_id,
            reason: "no focused window for undo".to_owned(),
        };
    };
    let injection_cfg = InjectionConfig {
        modifier_settle_ms: 35,
        ..InjectionConfig::default()
    };
    let Ok(mut injector) = TextInjector::new(
        RealPasteboardBackend,
        RealKeyEventBackend,
        RealDirectAxBackend,
        RealFocusProbeBackend,
        ThreadSleeper,
        injection_cfg,
    ) else {
        return WorkerEvent::DictationFailed {
            session_id,
            reason: "text injector unavailable for undo".to_owned(),
        };
    };

    let strategy = last.undo_strategy();
    match injector.undo_last_injection(last.is_terminal, last.char_count, focus) {
        Ok(InjectionResult::Aborted(abort)) => WorkerEvent::DictationAborted {
            session_id,
            reason: format!("undo aborted: {abort:?}"),
        },
        Ok(InjectionResult::FocusChanged(_)) => WorkerEvent::DictationAborted {
            session_id,
            reason: "undo aborted: focus changed".to_owned(),
        },
        Ok(_) => {
            let delivery = match strategy {
                UndoStrategy::TerminalBackspace { count } => {
                    format!("Undid last dictation ({count} backspaces)")
                }
                UndoStrategy::CmdZ => "Undid last dictation (Cmd+Z)".to_owned(),
            };
            WorkerEvent::DictationCommitted {
                session_id,
                record_id: None,
                clean_text: String::new(),
                delivery,
            }
        }
        Err(err) => WorkerEvent::DictationFailed {
            session_id,
            reason: format!("undo failed: {err}"),
        },
    }
}

/// Adds the spoken word to the personal dictionary, reloads the vocabulary, and reports it.
/// Fails when the word is invalid or cannot be saved.
pub(super) fn handle_voice_teach_word(
    session_id: u64,
    raw_term: &str,
    worker_state: &mut PersistentWorkerState,
    paths: &AppPaths,
) -> WorkerEvent {
    let trimmed = raw_term.trim();
    let entry = match DictionaryEntry::new(trimmed.to_owned(), Vec::new(), true) {
        Ok(entry) => entry,
        Err(err) => {
            return WorkerEvent::DictationFailed {
                session_id,
                reason: format!("invalid dictionary word: {err}"),
            };
        }
    };
    match add_dictionary_entry(&paths.vocab_dir, &worker_state.key_provider, entry.clone()) {
        Ok(_) => {
            worker_state.vocab_stamp = VocabMtimeStamp::default();
            worker_state.refresh_if_changed(paths);
            WorkerEvent::DictationCommitted {
                session_id,
                record_id: None,
                clean_text: entry.canonical.clone(),
                delivery: format!("Taught `{}` to personal dictionary (0600)", entry.canonical),
            }
        }
        Err(err) => WorkerEvent::DictationFailed {
            session_id,
            reason: format!("failed to save dictionary word: {err}"),
        },
    }
}

/// Loads up to `limit` of the newest transcripts for the feed, skipping empty ones and any that
/// fail to load; empty when the store cannot open or list. Every error is logged.
pub(super) fn load_recent_transcript_entries(
    paths: &AppPaths,
    limit: usize,
) -> Vec<TranscriptEntry> {
    let listed = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
        .and_then(|store| store.list(0, limit).map(|page| (store, page)));
    let (store, page) = match listed {
        Ok(listed) => listed,
        Err(err) => {
            crate::logging::log_warn(
                "speak::audio",
                "store.load_recent_failed",
                format!("loading recent transcripts failed: {err}"),
            );
            return Vec::new();
        }
    };
    let mut entries = Vec::with_capacity(page.transcripts.len());
    for summary in page.transcripts {
        let loaded = store.load(&summary.id).inspect_err(|err| {
            crate::logging::log_warn(
                "speak::audio",
                "store.load_transcript_failed",
                format!("loading transcript {} failed: {err}", summary.id),
            );
        });
        if let Ok(Some(stored)) = loaded {
            let text = stored.clean_text.trim().to_owned();
            if text.is_empty() {
                continue;
            }
            let label = match stored.record.mode {
                owo_core::SessionMode::Dictation => "Dictation".to_owned(),
                owo_core::SessionMode::Meeting => "Meeting".to_owned(),
            };
            entries.push(TranscriptEntry {
                id: summary.id.clone(),
                label,
                text,
                delivery: "Saved locally (encrypted)".to_owned(),
            });
        }
    }
    entries
}

/// Starts a meeting: opens ASR, the microphone and a global process tap (excluding this app),
/// then the meeting session under a `meeting-<unix ms>` record id.
///
/// Returns the session and record id; fails with a message from whichever step failed.
pub(super) fn begin_live_meeting(
    paths: &AppPaths,
    speak_config: &SpeakConfig,
) -> Result<(LiveMeetingSession, String), String> {
    let now_ms = now_unix_ms();
    let record_id = format!("meeting-{now_ms}");
    let (asr, _) = open_remote_asr(speak_config)?;
    let mic = LiveAuhalMicSource::open().map_err(|err| err.to_string())?;
    let tap = if speak_config.meetings.capture_others_via_process_tap {
        LiveMeetingTap::ProcessTap(
            CoreAudioProcessTap::open(TapMode::GlobalExcludeSelf {
                exclude_bundle_ids: Vec::new(),
            })
            .map_err(|err| err.to_string())?,
        )
    } else {
        LiveMeetingTap::Disabled
    };
    let ch0_vad = build_earshot_vad(speak_config.audio.vad_aggressiveness);
    let ch1_vad = build_earshot_vad(speak_config.audio.vad_aggressiveness);
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())
        .map_err(|err| err.to_string())?;

    let cfg = MeetingConfig::new(record_id.clone());

    let session = MeetingSession::start(
        cfg,
        mic,
        tap,
        Box::new(ch0_vad),
        Box::new(ch1_vad),
        LiveAsrBox(Box::new(asr)),
        store,
        HostTimeBase::system(),
    )
    .map_err(|err| err.to_string())?;
    Ok((session, record_id))
}

/// Copies the transcript's clean text to the pasteboard with the user-copy markers.
/// A missing record is a no-op; fails on store or pasteboard errors.
pub(super) fn copy_transcript_to_pasteboard(paths: &AppPaths, record_id: &str) -> AppResult<()> {
    let store = TranscriptStore::open(&paths.store_dir, KeychainKeyProvider::default_speak())?;
    let Some(stored) = store.load(record_id)? else {
        return Ok(());
    };
    let mut pb = RealPasteboardBackend;
    let _ = pb.write_transient_string(&stored.clean_text, USER_COPY_MARKERS)?;
    Ok(())
}

/// Writes `text` to the clipboard for the user and returns `delivery`, or, when the write fails,
/// a delivery line saying so (also logged).
pub(super) fn copy_for_user(text: &str, delivery: &str) -> String {
    let mut pb = RealPasteboardBackend;
    match pb.write_transient_string(text, USER_COPY_MARKERS) {
        Ok(_) => delivery.to_owned(),
        Err(err) => {
            crate::logging::log_warn(
                "speak::audio",
                "clipboard.write_failed",
                format!("clipboard write failed: {err}"),
            );
            format!("Clipboard write failed: {err}")
        }
    }
}

/// Short snake_case label for `profile`, as shown in the UI and traces.
pub(super) fn app_profile_label(profile: AppProfile) -> &'static str {
    match profile {
        AppProfile::Chat => "chat",
        AppProfile::EmailBody => "email_body",
        AppProfile::EmailSubject => "email_subject",
        AppProfile::NotesDocs => "notes_docs",
        AppProfile::IdeCode => "ide_code",
        AppProfile::Terminal => "terminal",
        AppProfile::AgentPrompt => "agent_prompt",
        AppProfile::AiPrompt => "ai_prompt",
        AppProfile::Search => "search",
        AppProfile::Default => "default",
    }
}
