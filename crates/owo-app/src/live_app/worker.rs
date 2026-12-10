use super::*;

/// Commands the UI thread sends the live-pipeline worker.
pub(super) enum WorkerCommand {
    /// Opens a dictation session.
    StartDictation {
        /// Session id from the coordinator.
        session_id: u64,
        /// Whether to start in Command Mode.
        command_mode: bool,
    },
    /// Turns the running session into Command Mode.
    UpgradeToCommandMode {
        /// Session to upgrade.
        session_id: u64,
    },
    /// Ends capture and runs transcription, cleanup and paste.
    CommitDictation {
        /// Session to commit.
        session_id: u64,
    },
    /// Drops the session without pasting.
    CancelDictation {
        /// Session to cancel.
        session_id: u64,
    },
    /// Starts a meeting recording.
    StartMeeting,
    /// Stops the meeting and saves it.
    StopMeeting,
    /// Copies a transcript to the pasteboard.
    CopyLastTranscript {
        /// Transcript to copy; `None` copies the worker's last one.
        record_id: Option<String>,
    },
    /// Flags a dictation's feedback trace as bad.
    FlagLastDictation {
        /// Record to flag; `None` flags the latest trace.
        record_id: Option<String>,
    },
    /// Stops the worker loop.
    Shutdown,
}

/// Guard violations and snippet use collected while clauses are formatted.
#[derive(Default)]
pub(super) struct ClauseTraceAccum {
    /// Guard violations from every formatted clause.
    pub(super) guard_violations: Vec<String>,
    /// Whether any clause expanded a snippet.
    pub(super) used_snippet_hydration: bool,
}

/// Payload for off-critical-path encrypted feedback trace recording + AX edit watching.
pub(super) struct RecordFeedbackJob {
    /// Directory of the encrypted feedback store.
    pub(super) feedback_dir: PathBuf,
    /// Directory of the vocabulary files the edit watcher may learn from.
    pub(super) vocab_dir: PathBuf,
    /// Feedback settings in force at paste time.
    pub(super) settings: FeedbackSettings,
    /// The trace to store.
    pub(super) trace: FeedbackTrace,
    /// Security context the trace was taken under.
    pub(super) security: FeedbackSecurityContext,
    /// Dictation audio to store alongside the trace; `None` unless audio capture is on.
    pub(super) audio_pcm16: Option<Zeroizing<Vec<i16>>>,
    /// Focused window to watch for post-paste edits.
    pub(super) focus: Option<FocusSnapshot>,
    /// AX subrole of the focused field.
    pub(super) focused_subrole: Option<String>,
    /// Unix ms when the paste finished.
    pub(super) paste_completed_unix_ms: u64,
}

/// Jobs executed strictly off the paste critical path on the dedicated `"owo-ui-feedback"` thread.
pub(super) enum FeedbackJob {
    /// Saves the trace (and audio), then watches the pasted text for edits.
    RecordAndWatch(Box<RecordFeedbackJob>),
    /// Flags a trace as a bad dictation and replies with the id flagged.
    FlagLastDictation {
        /// Feedback store directory.
        feedback_dir: PathBuf,
        /// Trace to flag; `None` flags the latest.
        trace_id: Option<String>,
        /// Channel the `FeedbackFlagged` reply goes to.
        reply_tx: mpsc::Sender<WorkerEvent>,
    },
    /// Stops the worker loop.
    Shutdown,
}

/// Off-critical-path background feedback recorder & post-paste AX edit watcher dispatcher.
///
/// Sending a [`FeedbackJob`] is a non-blocking channel push strictly after paste completes,
/// adding `0 ms` to the dictation paste critical path.
pub(super) struct FeedbackRecorderWorker {
    /// Channel to the worker thread.
    pub(super) tx: mpsc::Sender<FeedbackJob>,
    /// Worker thread handle; `None` after shutdown or a failed spawn.
    pub(super) join: Option<JoinHandle<()>>,
}

impl FeedbackRecorderWorker {
    /// Starts the `owo-ui-feedback` thread; if the spawn fails, that is logged and jobs are dropped.
    pub(super) fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<FeedbackJob>();
        let join = thread::Builder::new()
            .name("owo-ui-feedback".to_owned())
            .spawn(move || {
                run_feedback_worker_loop(rx);
            })
            .inspect_err(|err| {
                crate::logging::log_warn(
                    "speak::worker",
                    "feedback.thread_spawn_failed",
                    format!("feedback thread did not start: {err}"),
                );
            })
            .ok();
        Self { tx, join }
    }

    /// Queues `job`; a stopped worker drops it and that is logged.
    pub(super) fn send(&self, job: FeedbackJob) {
        if self.tx.send(job).is_err() {
            crate::logging::log_warn(
                "speak::worker",
                "feedback.job_dropped",
                "feedback worker is not running, feedback job dropped",
            );
        }
    }

    /// Sends `Shutdown` and joins the thread; safe to call twice.
    pub(super) fn shutdown(&mut self) {
        if let Some(join) = self.join.take() {
            if self.tx.send(FeedbackJob::Shutdown).is_err() {
                crate::logging::log_debug(
                    "speak::worker",
                    "feedback.already_stopped",
                    "feedback worker already stopped before shutdown",
                );
            }
            if join.join().is_err() {
                crate::logging::log_error(
                    "speak::worker",
                    "feedback.worker_panicked",
                    "feedback worker panicked",
                );
            }
        }
    }
}

impl Drop for FeedbackRecorderWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Runs feedback jobs until `Shutdown` or the channel closes.
///
/// A disabled setting, an unopenable store or a failed save (the last two logged), or a trace
/// the store excludes, skips the job; a saved trace may start an edit watcher thread and its
/// outcome is applied by [`apply_post_paste_outcome`].
pub(super) fn run_feedback_worker_loop(rx: mpsc::Receiver<FeedbackJob>) {
    while let Ok(job) = rx.recv() {
        match job {
            FeedbackJob::RecordAndWatch(job) => {
                let RecordFeedbackJob {
                    feedback_dir,
                    vocab_dir,
                    settings,
                    trace,
                    security,
                    audio_pcm16,
                    focus,
                    focused_subrole,
                    paste_completed_unix_ms,
                } = *job;
                if !settings.enabled {
                    continue;
                }
                let store = match FeedbackStore::open(
                    &feedback_dir,
                    KeychainKeyProvider::default_feedback(),
                ) {
                    Ok(store) => store,
                    Err(err) => {
                        crate::logging::log_warn(
                            "speak::worker",
                            "feedback.vault_open_failed",
                            format!("feedback vault did not open, trace not saved: {err}"),
                        );
                        continue;
                    }
                };
                let trace_id = trace.trace_id.clone();
                let pasted_text = trace.final_text.clone();
                let should_watch = settings.watch_post_paste_edits
                    && trace.injection_outcome.is_auto_paste_success();

                match store.save_trace(&trace, &security, &settings, paste_completed_unix_ms) {
                    Ok(SaveTraceOutcome::Saved) => {}
                    Ok(_) => continue,
                    Err(err) => {
                        crate::logging::log_warn(
                            "speak::worker",
                            "feedback.trace_save_failed",
                            format!("saving the feedback trace failed: {err}"),
                        );
                        continue;
                    }
                }

                if let Some(pcm16) = audio_pcm16
                    && settings.capture_audio
                    && let Err(err) = store.save_audio_pcm16(
                        &trace_id,
                        &pcm16,
                        FEEDBACK_AUDIO_SAMPLE_RATE_HZ,
                        &settings,
                        paste_completed_unix_ms,
                    )
                {
                    crate::logging::log_warn(
                        "speak::worker",
                        "feedback.audio_save_failed",
                        format!("saving feedback audio failed: {err}"),
                    );
                }

                if should_watch && let Some(focus_snap) = focus {
                    let watch_cfg = EditWatchConfig::from_feedback_settings(
                        &settings.edit_sample_delays_secs,
                        settings.excluded_bundles.clone(),
                    );
                    let watcher = PostPasteEditWatcher::start(
                        0,
                        &pasted_text,
                        &focus_snap,
                        focused_subrole.as_deref(),
                        watch_cfg,
                    );
                    if !watcher.is_finished() {
                        // Own thread: the 5s/15s edit watch must not delay later traces' saves.
                        let spawned = thread::Builder::new()
                            .name("owo-ui-edit-watch".to_owned())
                            .spawn(move || {
                                let mut backend = RealAxEditProbeBackend;
                                let mut sleeper = ThreadSleeper;
                                let outcome = watcher.run_blocking(&mut backend, &mut sleeper);
                                apply_post_paste_outcome(
                                    &feedback_dir,
                                    &vocab_dir,
                                    &settings,
                                    &trace_id,
                                    &pasted_text,
                                    outcome,
                                );
                            });
                        if let Err(err) = spawned {
                            crate::logging::log_warn(
                                "speak::worker",
                                "feedback.post_paste_watch_failed",
                                format!("post-paste edit watch did not start: {err}"),
                            );
                        }
                    }
                }
            }
            FeedbackJob::FlagLastDictation {
                feedback_dir,
                trace_id,
                reply_tx,
            } => {
                send_while_running(
                    &reply_tx,
                    flag_feedback_event(
                        &feedback_dir,
                        KeychainKeyProvider::default_feedback(),
                        trace_id,
                    ),
                );
            }
            FeedbackJob::Shutdown => break,
        }
    }
}

/// Flags `trace_id` (or, when it is `None` or not found, the latest trace) in the feedback vault
/// at `feedback_dir`. A store error comes back as `TranscriptActionFailed` so the menu shows the
/// real cause instead of "nothing to flag".
pub(super) fn flag_feedback_event<K: KeyProvider>(
    feedback_dir: &Path,
    key_provider: K,
    trace_id: Option<String>,
) -> WorkerEvent {
    let flagged = FeedbackStore::open(feedback_dir, key_provider).and_then(|store| {
        if let Some(id) = trace_id
            && store.flag_trace(&id, None)?
        {
            return Ok(Some(id));
        }
        store.flag_latest_trace(None)
    });
    match flagged {
        Ok(trace_id) => WorkerEvent::FeedbackFlagged { trace_id },
        Err(err) => {
            let reason = format!("flagging the dictation failed: {err}");
            crate::logging::log_warn("speak::worker", "feedback.flag_failed", &reason);
            WorkerEvent::TranscriptActionFailed { reason }
        }
    }
}

/// Records what the user did to the pasted text after the watch window (skipped, accepted,
/// reverted, edited) on the trace; an edit also teaches the vocabulary where eligible.
/// Returns without effect (logged) when the feedback store cannot open.
pub(super) fn apply_post_paste_outcome(
    feedback_dir: &Path,
    vocab_dir: &Path,
    settings: &FeedbackSettings,
    trace_id: &str,
    pasted_text: &str,
    outcome: EditOutcome,
) {
    let store = match FeedbackStore::open(feedback_dir, KeychainKeyProvider::default_feedback()) {
        Ok(store) => store,
        Err(err) => {
            crate::logging::log_warn(
                "speak::worker",
                "feedback.vault_open_failed",
                format!("feedback vault did not open, edit outcome not saved: {err}"),
            );
            return;
        }
    };
    let (record, maybe_edited) = match outcome {
        EditOutcome::Skipped(_) => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Skipped,
                chat_sent: false,
                edited_text: None,
                observed_after_ms: 0,
            },
            None,
        ),
        EditOutcome::Accepted {
            observed_after_ms,
            chat_sent,
        } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Accepted,
                chat_sent,
                edited_text: None,
                observed_after_ms,
            },
            None,
        ),
        EditOutcome::Reverted { observed_after_ms } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::Reverted,
                chat_sent: false,
                edited_text: None,
                observed_after_ms,
            },
            None,
        ),
        EditOutcome::Edited {
            edited_text,
            observed_after_ms,
        } => {
            let owned = edited_text.expose().to_owned();
            (
                PostPasteEditRecord {
                    outcome: PostPasteOutcomeKind::Edited,
                    chat_sent: false,
                    edited_text: Some(owned.clone()),
                    observed_after_ms,
                },
                Some(owned),
            )
        }
        EditOutcome::MajorRewrite {
            edited_text,
            observed_after_ms,
        } => (
            PostPasteEditRecord {
                outcome: PostPasteOutcomeKind::MajorRewrite,
                chat_sent: false,
                edited_text: Some(edited_text.expose().to_owned()),
                observed_after_ms,
            },
            None,
        ),
    };

    if let Err(err) = store.attach_post_paste_edit(trace_id, record) {
        crate::logging::log_warn(
            "speak::worker",
            "feedback.post_paste_save_failed",
            format!("saving the post-paste edit outcome failed: {err}"),
        );
    }

    if let Some(edited) = maybe_edited {
        let corrections = extract_dictionary_candidates(pasted_text, &edited);
        if !corrections.is_empty() {
            let vocab_kp = KeychainKeyProvider::default_speak();
            if let Err(err) = store.record_learned_corrections(
                &corrections,
                settings,
                vocab_dir,
                &vocab_kp,
                now_unix_ms(),
            ) {
                crate::logging::log_warn(
                    "speak::worker",
                    "feedback.dictionary_learn_failed",
                    format!("learning dictionary corrections failed: {err}"),
                );
            }
        }
    }
}

/// Lock-free cancellation watermark shared between the UI thread and the live pipeline worker.
///
/// Tracks the highest cancelled `session_id` via `fetch_max` so cancelling a newer session cannot
/// erase an earlier in-flight session's cancellation while it is still finishing.
#[derive(Clone, Default)]
pub(super) struct SessionCancelToken {
    /// Highest cancelled dictation `session_id` (`0` means none cancelled yet).
    pub(super) cancelled_through: Arc<AtomicU64>,
}

impl SessionCancelToken {
    /// Creates a fresh cancellation token with no cancelled sessions.
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Marks `session_id` (and any earlier session) as cancelled immediately across threads.
    pub(super) fn cancel(&self, session_id: u64) {
        self.cancelled_through
            .fetch_max(session_id, Ordering::AcqRel);
    }

    /// Returns `true` if `session_id` has been cancelled.
    pub(super) fn is_cancelled(&self, session_id: u64) -> bool {
        session_id > 0 && self.cancelled_through.load(Ordering::Acquire) >= session_id
    }
}

/// Builds the worker abort event emitted when the user cancels an in-flight dictation.
pub(super) fn cancelled_dictation_event(session_id: u64) -> WorkerEvent {
    WorkerEvent::DictationAborted {
        session_id,
        reason: "cancelled by user".to_owned(),
    }
}

/// Runs `op` only while `session_id` has not been cancelled; otherwise returns `Err(DictationAborted)`.
pub(super) fn run_if_not_cancelled<T>(
    session_id: u64,
    cancel_token: &SessionCancelToken,
    op: impl FnOnce() -> T,
) -> Result<T, WorkerEvent> {
    if cancel_token.is_cancelled(session_id) {
        return Err(cancelled_dictation_event(session_id));
    }
    Ok(op())
}

/// Handle to the live-pipeline worker thread: commands go in, events come out.
pub(super) struct LivePipelineWorker {
    /// Command channel into the worker.
    pub(super) cmd_tx: mpsc::Sender<WorkerCommand>,
    /// Event channel out of the worker, polled from the UI tick.
    pub(super) event_rx: mpsc::Receiver<WorkerEvent>,
    /// Shared cancellation token read by in-flight `finish_live_dictation` before side effects.
    pub(super) cancel_token: SessionCancelToken,
    /// Worker thread handle; `None` after shutdown.
    pub(super) join: Option<JoinHandle<()>>,
}

impl LivePipelineWorker {
    /// Starts the `owo-ui-live-pipeline` thread. Fails with `AppError::Io` when the spawn fails.
    pub(super) fn spawn(paths: AppPaths, shared_meter: Arc<SharedMeterBuffer>) -> AppResult<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let cancel_token = SessionCancelToken::new();
        let worker_cancel_token = cancel_token.clone();

        let join = thread::Builder::new()
            .name("owo-ui-live-pipeline".to_owned())
            .spawn(move || {
                run_pipeline_worker_loop(
                    paths,
                    shared_meter,
                    cmd_rx,
                    event_tx,
                    worker_cancel_token,
                );
            })
            .map_err(|source| AppError::Io {
                context: "spawn owo-ui live pipeline worker",
                source,
            })?;

        Ok(Self {
            cmd_tx,
            event_rx,
            cancel_token,
            join: Some(join),
        })
    }

    /// Queues `cmd`; a stopped worker drops it and that is logged.
    pub(super) fn send(&self, cmd: WorkerCommand) {
        if let WorkerCommand::CancelDictation { session_id } = cmd {
            self.cancel_token.cancel(session_id);
        }
        if self.cmd_tx.send(cmd).is_err() {
            crate::logging::log_warn(
                "speak::worker",
                "worker.command_dropped",
                "live pipeline worker is not running, command dropped",
            );
        }
    }

    /// Takes one pending worker event without blocking.
    pub(super) fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }

    /// Sends `Shutdown` and joins the thread; safe to call twice.
    pub(super) fn shutdown(&mut self) {
        if let Some(join) = self.join.take() {
            if self.cmd_tx.send(WorkerCommand::Shutdown).is_err() {
                crate::logging::log_debug(
                    "speak::worker",
                    "worker.already_stopped",
                    "live pipeline worker already stopped before shutdown",
                );
            }
            if join.join().is_err() {
                crate::logging::log_error(
                    "speak::worker",
                    "worker.panicked",
                    "live pipeline worker panicked",
                );
            }
        }
    }
}

impl Drop for LivePipelineWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Dictation engine whose cleanup runs over XPC; ASR stays on the separate shared XPC connection.
pub(super) type PersistentCoreEngine =
    CoreEngine<FixtureAsrBackend, RemoteCleanupBackend<XpcCoreClient>, KeychainKeyProvider>;

/// Snapshot of config and encrypted vault vocabulary file mtimes used to detect live reloads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VocabMtimeStamp {
    /// `speak.toml` modification time.
    pub(super) config_mtime: Option<SystemTime>,
    /// Sibling `speak.local.toml` modification time.
    pub(super) local_config_mtime: Option<SystemTime>,
    /// Encrypted `dictionary.owoe` modification time.
    pub(super) dict_owoe_mtime: Option<SystemTime>,
    /// Encrypted `snippets.owoe` modification time.
    pub(super) snip_owoe_mtime: Option<SystemTime>,
}

impl VocabMtimeStamp {
    /// Captures current modification times for `speak.toml`, `speak.local.toml`,
    /// `dictionary.owoe`, and `snippets.owoe`.
    #[must_use]
    pub fn capture(paths: &AppPaths) -> Self {
        let mtime = |p: PathBuf| std::fs::metadata(p).ok().and_then(|m| m.modified().ok());
        Self {
            config_mtime: mtime(paths.config_path.clone()),
            local_config_mtime: mtime(
                paths
                    .config_path
                    .with_file_name(crate::commands::LOCAL_RUNTIME_CONFIG_FILE),
            ),
            dict_owoe_mtime: mtime(paths.vocab_dir.join(DICTIONARY_ENCRYPTED_FILENAME)),
            snip_owoe_mtime: mtime(paths.vocab_dir.join(SNIPPETS_ENCRYPTED_FILENAME)),
        }
    }
}

/// Everything the worker thread keeps between dictations.
pub(super) struct PersistentWorkerState {
    /// Keychain key for the transcript store and encrypted vocabulary.
    pub(super) key_provider: KeychainKeyProvider,
    /// Config as last loaded from `speak.toml`.
    pub(super) speak_config: SpeakConfig,
    /// Personal dictionary used for hotword hints.
    pub(super) dictionary_entries: Vec<DictionaryEntry>,
    /// File times at the last load, to detect edits.
    pub(super) vocab_stamp: VocabMtimeStamp,
    /// Dictation engine; `None` when the XPC or store was unavailable (dictation then fails).
    pub(super) engine: Option<PersistentCoreEngine>,
    /// Shared ASR connection, reused across dictations; `None` until it opens.
    pub(super) cached_asr: Option<SharedAsrBackend>,
    /// Warm microphone pipeline; `None` when it failed to open (reopened on the next dictation).
    pub(super) warm_audio: Option<WarmAudioPipeline>,
    /// Backends the XPC last reported.
    pub(super) backend_status: RuntimeBackendStatus,
    /// The last paste, for undo.
    pub(super) last_injection: Option<LastInjection>,
    /// Last dictation or wake time, for the idle RAM timers.
    pub(super) last_activity: Instant,
    /// Idle timeouts for standby and deep sleep.
    pub(super) lifecycle: LifecycleConfig,
    /// Whether the last idle RAM transition failed; only the first failure of a streak is logged.
    pub(super) ram_transition_failing: bool,
}

impl PersistentWorkerState {
    /// Loads config, vocabulary and the engine, opens the shared ASR and warm audio; each part
    /// that fails to open is left `None` and logged.
    pub(super) fn init(paths: &AppPaths) -> Self {
        let key_provider = KeychainKeyProvider::default_speak();
        let speak_config = load_speak_config_or_default(&paths.config_path);
        let vocab_stamp = VocabMtimeStamp::capture(paths);
        let dictionary_entries = load_dictionary_entries(paths, &key_provider);
        let (engine, backend_status) = build_persistent_engine(paths, &key_provider, &speak_config);
        let cached_asr = match open_remote_asr(&speak_config) {
            Ok((asr, _)) => Some(SharedAsrBackend::new(Box::new(asr))),
            Err(reason) => {
                // Retried at the next dictation start, which fails with this reason if it persists.
                crate::logging::log_warn(
                    "speak::worker",
                    "startup.asr_unavailable",
                    format!("live ASR unavailable at startup: {reason}"),
                );
                None
            }
        };
        crate::logging::log_info(
            "speak::worker",
            "startup.backends_ready",
            format!(
                "active backends — asr={} cleanup={} lora_active={}",
                backend_status.asr_flavor.label(),
                backend_status.cleanup_backend,
                backend_status.lora_adapter.is_some()
            ),
        );
        let warm_audio = WarmAudioPipeline::open_always_warm(speak_config.audio.vad_aggressiveness)
            .inspect_err(|reason| {
                crate::logging::log_warn(
                    "speak::worker",
                    "startup.warm_mic_unavailable",
                    format!("warm microphone unavailable at startup: {reason}"),
                );
            })
            .ok();
        Self {
            key_provider,
            speak_config,
            dictionary_entries,
            vocab_stamp,
            engine,
            cached_asr,
            warm_audio,
            backend_status,
            last_injection: None,
            last_activity: Instant::now(),
            lifecycle: LifecycleConfig::default(),
            ram_transition_failing: false,
        }
    }

    /// Drops the XPC-backed engine and ASR after a transport failure, so the next dictation
    /// reconnects instead of reusing a dead connection.
    pub(super) fn drop_xpc_clients(&mut self) {
        self.engine = None;
        self.cached_asr = None;
    }

    /// Returns the cached ASR backend with its flavor and fallback reason, opening one over XPC
    /// when none is cached. Fails with the XPC's reason when no usable ASR exists.
    pub(super) fn get_or_open_asr_backend(
        &mut self,
    ) -> Result<(SharedAsrBackend, LiveAsrFlavor, Option<String>), String> {
        if let Some(ref cached) = self.cached_asr {
            return Ok((
                cached.clone(),
                self.backend_status.asr_flavor,
                self.backend_status.asr_fallback_reason.clone(),
            ));
        }
        let (backend, backends) = open_remote_asr(&self.speak_config)?;
        let shared = SharedAsrBackend::new(Box::new(backend));
        self.cached_asr = Some(shared.clone());
        Ok((
            shared,
            asr_flavor_of(&backends),
            backends.asr_fallback_reason,
        ))
    }

    /// Reloads config and vocabulary when a file changed on disk (or the engine is missing).
    ///
    /// A changed backend setting rebuilds the engine, which sends `Configure` to the XPC; any other
    /// change only swaps in a fresh dictation pipeline. Returns `true` when the engine was rebuilt.
    pub(super) fn refresh_if_changed(&mut self, paths: &AppPaths) -> bool {
        let current_stamp = VocabMtimeStamp::capture(paths);
        if current_stamp == self.vocab_stamp && self.engine.is_some() {
            return false;
        }
        let next_config = load_speak_config_or_default(&paths.config_path);
        let backend_changed = next_config.runtime.dictation.cleanup_provider
            != self.speak_config.runtime.dictation.cleanup_provider
            || next_config.cleanup.model != self.speak_config.cleanup.model
            || next_config.runtime.lora_adapter_path != self.speak_config.runtime.lora_adapter_path
            || next_config.asr.model != self.speak_config.asr.model;
        self.speak_config = next_config;
        if let Some(warm) = self.warm_audio.as_mut()
            && warm.vad_aggressiveness != self.speak_config.audio.vad_aggressiveness
        {
            warm.stop();
            self.warm_audio = None;
        }
        self.dictionary_entries = load_dictionary_entries(paths, &self.key_provider);
        self.vocab_stamp = current_stamp;

        if self.engine.is_none() || backend_changed {
            self.cached_asr = None;
            // Sends the new `Configure`, so `owo-core.xpc` reopens its backends now.
            let (engine, backend_status) =
                build_persistent_engine(paths, &self.key_provider, &self.speak_config);
            self.engine = engine;
            self.backend_status = backend_status;
            return true;
        } else if let Some(engine) = self.engine.as_mut()
            && let Ok(pipeline) =
                build_dictation_pipeline_with_config(paths, &self.key_provider, &self.speak_config)
        {
            engine.set_dictation_pipeline(pipeline);
        }
        false
    }

    /// Ends `audio`'s capture and keeps it warm after a dictation failed to start, returning the
    /// failure to report.
    pub(super) fn fail_dictation_start(
        &mut self,
        mut audio: WarmAudioPipeline,
        reason: String,
    ) -> DictationStartError {
        audio.end_capture();
        audio.dsp.reset();
        self.warm_audio = Some(audio);
        DictationStartError::Failed(reason)
    }

    /// Ends `run`'s capture, cancels its ASR session and keeps its audio pipeline warm for the
    /// next dictation.
    pub(super) fn recycle_dictation_run(&mut self, mut run: ActiveDictationRun) {
        run.audio.end_capture();
        run.audio.dsp.reset();
        self.warm_audio = Some(run.audio);
        run.asr_session.cancel();
    }

    /// Marks activity and wakes the engine from standby or deep sleep.
    pub(super) fn wake_for_dictation(&mut self) {
        self.last_activity = Instant::now();
        if let Some(engine) = self.engine.as_mut()
            && let Err(err) = engine.ensure_active()
        {
            crate::logging::log_warn(
                "speak::worker",
                "engine.wake_failed",
                format!("waking the dictation engine failed: {err}"),
            );
        }
    }

    /// Marks activity so the idle RAM timers restart.
    pub(super) fn record_activity(&mut self) {
        self.last_activity = Instant::now();
    }

    /// Moves the engine to deep sleep or standby once idle past the lifecycle thresholds.
    pub(super) fn poll_idle_ram_lifecycle(&mut self) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let idle_ms = u64::try_from(self.last_activity.elapsed().as_millis()).unwrap_or(u64::MAX);
        let outcome = if idle_ms >= self.lifecycle.deep_sleep_after_ms {
            if engine.ram_state() == RamState::DeepSleep {
                return;
            }
            engine
                .enter_deep_sleep()
                .map_err(|err| format!("deep sleep failed: {err}"))
        } else if idle_ms >= self.lifecycle.standby_after_ms
            && engine.ram_state() == RamState::Active
        {
            engine
                .enter_standby()
                .map_err(|err| format!("standby failed: {err}"))
        } else {
            return;
        };
        match outcome {
            Ok(_) => self.ram_transition_failing = false,
            Err(reason) => {
                if !self.ram_transition_failing {
                    crate::logging::log_warn(
                        "speak::worker",
                        "engine.ram_transition_failed",
                        format!("engine {reason}"),
                    );
                }
                self.ram_transition_failing = true;
            }
        }
    }
}

/// Loads `speak.toml`, falling back to the defaults (and logging why) when it cannot be read.
pub fn load_speak_config_or_default(config_path: &Path) -> SpeakConfig {
    load_speak_config(config_path).unwrap_or_else(|err| {
        crate::logging::log_warn(
            "speak::worker",
            "config.speak_unreadable",
            format!("speak.toml unreadable, using defaults: {err}"),
        );
        SpeakConfig::default()
    })
}

/// Runs `runs` timed S2 (ASR) + S3 (cleanup) passes over a 16 kHz mono WAV through the live
/// backends (after one untimed warm-up) and returns a JSON report. Never opens the microphone.
pub fn bench_dictation_wav(wav_path: &Path, runs: usize) -> AppResult<String> {
    let wav = crate::wav::read_wav_mono_f32(wav_path)?;
    if wav.sample_rate_hz != TARGET_SAMPLE_RATE_HZ {
        return Err(AppError::Config {
            context: "bench-dictation",
            message: format!(
                "WAV must be {TARGET_SAMPLE_RATE_HZ} Hz mono, got {} Hz",
                wav.sample_rate_hz
            ),
        });
    }
    let paths = AppPaths::from_default_env()?;
    let key_provider = KeychainKeyProvider::default_speak();
    let speak_config = load_speak_config_or_default(&paths.config_path);
    let (mut asr, _) = open_remote_asr(&speak_config).map_err(|message| AppError::Config {
        context: "bench-dictation",
        message,
    })?;
    let (engine, status) = build_persistent_engine(&paths, &key_provider, &speak_config);
    let (asr_fallback, cleanup_label, cleanup_fallback) = (
        status.asr_fallback_reason,
        status.cleanup_backend,
        status.cleanup_fallback_reason,
    );
    let mut engine = engine.ok_or_else(|| AppError::Config {
        context: "bench-dictation",
        message: "dictation engine unavailable".to_owned(),
    })?;
    let app_context = AppContext {
        bundle_id: "com.apple.TextEdit".to_owned(),
        app_name: "TextEdit".to_owned(),
        tone: ToneProfile::Structured,
        selected_text: None,
        surrounding_context: None,
        is_secure_field: false,
    };
    let mut asr_ms = Vec::with_capacity(runs);
    let mut cleanup_ms = Vec::with_capacity(runs);
    let mut last = (String::new(), String::new(), String::new());
    for run in 0..=runs {
        let started = Instant::now();
        let request = AsrRequest::new(wav.samples.to_vec(), None, Some("en-US".to_owned()), 0)?;
        let transcript = asr.transcribe_segment(&request)?;
        let s2 = started.elapsed().as_secs_f64() * 1_000.0;
        let raw = transcript.full_text().expose().to_owned();
        let started = Instant::now();
        let reply = engine.run_dictation_text_with_context(
            &format!("bench-{run}"),
            &raw,
            &app_context,
            &ProfileSignalsOwned::default(),
            None,
            None,
            &[],
            false,
            false,
        )?;
        let s3 = started.elapsed().as_secs_f64() * 1_000.0;
        if run > 0 {
            asr_ms.push(s2);
            cleanup_ms.push(s3);
        }
        last = (raw, reply.clean_text.clone(), reply.execution_path.clone());
    }
    let pct = |v: &[f64], p: f64| -> f64 {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        s.get(((s.len().saturating_sub(1)) as f64 * p).round() as usize)
            .copied()
            .unwrap_or(0.0)
    };
    let total: Vec<f64> = asr_ms.iter().zip(&cleanup_ms).map(|(a, c)| a + c).collect();
    Ok(serde_json::json!({
        "asr_backend": asr.backend_name(),
        "asr_fallback": asr_fallback,
        "cleanup_backend": cleanup_label,
        "cleanup_fallback": cleanup_fallback,
        "audio_ms": samples_to_duration_ms(wav.samples.len()),
        "runs": runs,
        "asr_ms": {"p50": pct(&asr_ms, 0.5), "p90": pct(&asr_ms, 0.9), "all": asr_ms},
        "cleanup_ms": {"p50": pct(&cleanup_ms, 0.5), "p90": pct(&cleanup_ms, 0.9), "all": cleanup_ms},
        "total_ms": {"p50": pct(&total, 0.5), "p90": pct(&total, 0.9)},
        "raw_asr": last.0,
        "clean_text": last.1,
        "execution_path": last.2,
    })
    .to_string())
}

/// Loads the personal dictionary from encrypted `dictionary.owoe`; empty when it cannot load.
pub(super) fn load_dictionary_entries(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
) -> Vec<DictionaryEntry> {
    load_dictionary(&paths.vocab_dir, key_provider).unwrap_or_default()
}

/// Prefixes an `owo-core.xpc` connect/configure error the way dictation failures report it.
pub(super) fn xpc_unavailable(err: &XpcCoreError) -> String {
    format!("owo-core.xpc unavailable: {err}")
}

/// Resolves the preferred ASR model ID, honoring a non-empty `OWO_SPEAK_ASR_MODEL` override
/// before falling back to `cfg.asr.model`.
#[must_use]
pub(crate) fn resolve_asr_model_id(env_override: Option<&str>, cfg: &SpeakConfig) -> String {
    env_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map_or_else(|| cfg.asr.model.as_str().to_owned(), str::to_owned)
}

/// Maps `speak_config` onto the XPC `Configure` payload (models, cleanup provider, LoRA path).
pub(super) fn backend_config(speak_config: &SpeakConfig) -> BackendConfig {
    let env_asr = std::env::var("OWO_SPEAK_ASR_MODEL").ok();
    BackendConfig {
        asr_model_id: resolve_asr_model_id(env_asr.as_deref(), speak_config),
        cleanup_provider: speak_config.runtime.dictation.cleanup_provider,
        cleanup_model_id: speak_config.cleanup.model.as_str().to_owned(),
        lora_adapter_path: speak_config.runtime.lora_adapter_path.clone(),
    }
}

/// Opens an authenticated client connection to `owo-core.xpc`, pinned to its bundle id.
pub(super) fn connect_core() -> XpcCoreResult<XpcCoreClient> {
    XpcClientConnection::connect(
        OWO_CORE_XPC_SERVICE_ID,
        &XpcPeerAuthPolicy::bundle_identifier_pinned(OWO_CORE_XPC_SERVICE_ID),
    )
    .map(XpcCoreClient::new)
}

/// Connects a [`RemoteAsrBackend`] on its own XPC connection, configured from `speak_config`.
/// Fails when `owo-core.xpc` has no usable ASR, so dictation fails at start with the reason.
pub(super) fn open_remote_asr(
    speak_config: &SpeakConfig,
) -> Result<(RemoteAsrBackend<XpcCoreClient>, CoreBackends), String> {
    let (asr, backends) = connect_core()
        .and_then(|client| RemoteAsrBackend::connect(client, backend_config(speak_config)))
        .map_err(|err| xpc_unavailable(&err))?;
    if asr_flavor_of(&backends) == LiveAsrFlavor::Unavailable {
        return Err(backends
            .asr_fallback_reason
            .unwrap_or_else(|| "owo-core.xpc has no usable ASR backend".to_owned()));
    }
    Ok((asr, backends))
}

/// `"unavailable"` is the stand-in ASR `owo-core.xpc` installs when nothing opens.
pub(super) fn asr_flavor_of(backends: &CoreBackends) -> LiveAsrFlavor {
    match backends.asr_backend.as_deref() {
        Some("coreml-ane-parakeet-tdt") => LiveAsrFlavor::CoreMlParakeetAne,
        Some("unavailable") | None => LiveAsrFlavor::Unavailable,
        Some(_) => LiveAsrFlavor::AppleOnDeviceSpeech,
    }
}

/// Builds the UI status from the backends `owo-core.xpc` reported for `speak_config`.
pub(super) fn runtime_status(
    backends: &CoreBackends,
    speak_config: &SpeakConfig,
) -> RuntimeBackendStatus {
    let cleanup_backend = backends
        .cleanup_backend
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    // The XPC falls back to deterministic when a configured LoRA fails, so Qwen3 without a
    // fallback means the adapter is attached.
    let lora_attached =
        cleanup_backend == "qwen3-metal" && backends.cleanup_fallback_reason.is_none();
    RuntimeBackendStatus {
        asr_flavor: asr_flavor_of(backends),
        lora_adapter: speak_config
            .runtime
            .lora_adapter_path
            .clone()
            .filter(|_| lora_attached),
        cleanup_backend,
        asr_fallback_reason: backends.asr_fallback_reason.clone(),
        cleanup_fallback_reason: backends.cleanup_fallback_reason.clone(),
    }
}

/// Connects to the XPC and builds the dictation engine over its cleanup backend, the encrypted
/// transcript store and the dictation pipeline, plus the backend status to show.
///
/// Fails closed: when the XPC is unreachable the engine is `None` and the status reads
/// unavailable. A store or pipeline failure also gives `None`, with the XPC's status.
pub(super) fn build_persistent_engine(
    paths: &AppPaths,
    key_provider: &KeychainKeyProvider,
    speak_config: &SpeakConfig,
) -> (Option<PersistentCoreEngine>, RuntimeBackendStatus) {
    let (cleanup, backends) = match connect_core()
        .and_then(|client| RemoteCleanupBackend::connect(client, backend_config(speak_config)))
    {
        Ok(connected) => connected,
        Err(err) => {
            // Fail closed: no in-process ASR/cleanup fallback when the XPC is unreachable.
            let reason = xpc_unavailable(&err);
            crate::logging::log_warn("speak::worker", "xpc.unavailable", &reason);
            let status = RuntimeBackendStatus {
                asr_flavor: LiveAsrFlavor::Unavailable,
                cleanup_backend: "unavailable".to_owned(),
                lora_adapter: None,
                asr_fallback_reason: Some(reason.clone()),
                cleanup_fallback_reason: Some(reason),
            };
            return (None, status);
        }
    };
    let status = runtime_status(&backends, speak_config);

    let store = match TranscriptStore::open(&paths.store_dir, key_provider.clone()) {
        Ok(s) => s,
        Err(err) => {
            crate::logging::log_error(
                "speak::worker",
                "store.open_failed",
                format!("failed to open encrypted transcript store: {err}"),
            );
            return (None, status);
        }
    };
    let pipeline = match build_dictation_pipeline_with_config(paths, key_provider, speak_config) {
        Ok(p) => p,
        Err(err) => {
            crate::logging::log_error(
                "speak::worker",
                "pipeline.init_failed",
                format!("failed to initialize dictation pipeline: {err}"),
            );
            return (None, status);
        }
    };
    let engine = CoreEngine::new(
        FixtureAsrBackend::new(Vec::new()),
        cleanup,
        pipeline,
        store,
        disable_core_dumps().is_ok(),
    );
    (Some(engine), status)
}

/// Maximum hotword hints passed to live ASR backends (matches Apple Speech 100-term cap).
pub const MAX_LIVE_HOTWORDS: usize = 100;

/// Maximum stitched raw word count that runs one unified whole-utterance Stage 2 cleanup pass
/// on hotkey release (fits within the 2048-token Stage 2 LLM context window while preserving
/// cross-clause numbered lists and paragraphs on long dictations `> 150` words).
pub const WHOLE_UTTERANCE_WORD_LIMIT: usize = 500;

/// Builds a validated [`ProgressiveConfig`] with `speak_config.dictation.vad_pause_ms` clamped
/// into the progressive clause pause range (`MIN_CLAUSE_PAUSE_MS..=MAX_CLAUSE_PAUSE_MS`).
#[must_use]
pub fn build_progressive_config(
    vad_pause_ms: u32,
    hotwords: Option<HotwordHints>,
) -> ProgressiveConfig {
    let pause_threshold_ms =
        u64::from(vad_pause_ms).clamp(MIN_CLAUSE_PAUSE_MS, MAX_CLAUSE_PAUSE_MS);
    ProgressiveConfig {
        pause_threshold_ms,
        hotwords,
        progressive_splitting: true,
        ..ProgressiveConfig::default()
    }
}

/// Returns `true` only when hotkey release must fall back to progressive tail finalization
/// (`> WHOLE_UTTERANCE_WORD_LIMIT` words so single-pass Stage 2 stays within the 2048-token LLM
/// context budget); utterances `<= 500` words run one whole-utterance Stage 2 cleanup pass on
/// release so cross-clause numbered lists and paragraphs are preserved.
#[must_use]
pub fn should_use_progressive_tail_finalize(
    command_mode: bool,
    progressive_enabled: bool,
    ingested_clauses: usize,
    raw_text: &str,
) -> bool {
    !command_mode
        && progressive_enabled
        && ingested_clauses > 0
        && raw_text.split_whitespace().count() > WHOLE_UTTERANCE_WORD_LIMIT
}

/// Builds bounded [`HotwordHints`] (`<= MAX_LIVE_HOTWORDS`) combining personal dictionary entries
/// (preserving `phonetic_aliases`), extracted IDE/terminal [`RepoSymbol`]s (preserving
/// `spoken_aliases`), and repository filenames for Parakeet/Apple Speech biasing.
#[must_use]
pub fn build_hotword_hints(
    dictionary_entries: &[DictionaryEntry],
    repo_symbols: &[RepoSymbol],
    filenames: &[String],
) -> Option<HotwordHints> {
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    let push_entry = |term: &str,
                      raw_aliases: &[String],
                      seen: &mut BTreeSet<String>,
                      entries: &mut Vec<HotwordEntry>| {
        if entries.len() >= MAX_LIVE_HOTWORDS {
            return;
        }
        let trimmed = term.trim();
        if trimmed.len() < 2 || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
            return;
        }
        let canon_lower = trimmed.to_ascii_lowercase();
        if !seen.insert(canon_lower.clone()) {
            return;
        }
        let mut alias_seen = BTreeSet::new();
        alias_seen.insert(canon_lower);
        let mut bounded_aliases = Vec::new();
        for alias in raw_aliases {
            if bounded_aliases.len() >= MAX_HOTWORD_ALIASES {
                break;
            }
            let clean = alias.trim();
            if clean.len() < 2 || clean.len() > 64 || clean.chars().any(char::is_control) {
                continue;
            }
            if alias_seen.insert(clean.to_ascii_lowercase()) {
                bounded_aliases.push(clean.to_owned());
            }
        }
        if let Ok(entry) = HotwordEntry::new(trimmed.to_owned(), bounded_aliases) {
            entries.push(entry);
        }
    };

    for entry in dictionary_entries {
        push_entry(
            &entry.canonical,
            &entry.phonetic_aliases,
            &mut seen,
            &mut entries,
        );
    }
    for sym in repo_symbols {
        push_entry(&sym.canonical, &sym.spoken_aliases, &mut seen, &mut entries);
    }
    for filename in filenames {
        push_entry(filename, &[], &mut seen, &mut entries);
    }

    if entries.is_empty() {
        None
    } else {
        HotwordHints::new(entries).ok()
    }
}

/// Builds priority-ranked bounded [`HotwordHints`] (`<= MAX_LIVE_HOTWORDS`) using full live
/// [`RepoContext`] intelligence while preserving dictionary `phonetic_aliases` and symbol
/// `spoken_aliases`:
/// 1. Personal dictionary entries (`phonetic_aliases`)
/// 2. Live repo branch, workspace crates/packages, and repo slash commands
/// 3. Active/recent declaration symbols (`spoken_aliases`)
/// 4. Repository filenames
#[must_use]
pub fn build_hotword_hints_with_repo(
    dictionary_entries: &[DictionaryEntry],
    repo: Option<&RepoContext>,
) -> Option<HotwordHints> {
    let Some(repo_ctx) = repo else {
        return build_hotword_hints(dictionary_entries, &[], &[]);
    };

    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    let push_entry = |term: &str,
                      raw_aliases: &[String],
                      seen: &mut BTreeSet<String>,
                      entries: &mut Vec<HotwordEntry>| {
        if entries.len() >= MAX_LIVE_HOTWORDS {
            return;
        }
        let trimmed = term.trim();
        if trimmed.len() < 2 || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
            return;
        }
        let canon_lower = trimmed.to_ascii_lowercase();
        if !seen.insert(canon_lower.clone()) {
            return;
        }
        let mut alias_seen = BTreeSet::new();
        alias_seen.insert(canon_lower);
        let mut bounded_aliases = Vec::new();
        for alias in raw_aliases {
            if bounded_aliases.len() >= MAX_HOTWORD_ALIASES {
                break;
            }
            let clean = alias.trim();
            if clean.len() < 2 || clean.len() > 64 || clean.chars().any(char::is_control) {
                continue;
            }
            if alias_seen.insert(clean.to_ascii_lowercase()) {
                bounded_aliases.push(clean.to_owned());
            }
        }
        if let Ok(entry) = HotwordEntry::new(trimmed.to_owned(), bounded_aliases) {
            entries.push(entry);
        }
    };

    for entry in dictionary_entries {
        push_entry(
            &entry.canonical,
            &entry.phonetic_aliases,
            &mut seen,
            &mut entries,
        );
    }

    if let Some(branch) = repo_ctx.git_branch.as_deref() {
        push_entry(branch, &[], &mut seen, &mut entries);
        for part in branch.split(['/', '-', '_']) {
            if part.len() >= 3 && !part.bytes().all(|b| b.is_ascii_digit()) {
                push_entry(part, &[], &mut seen, &mut entries);
            }
        }
    }
    for pkg in &repo_ctx.workspace_packages {
        push_entry(pkg, &[], &mut seen, &mut entries);
    }
    for cmd in &repo_ctx.slash_commands {
        push_entry(&format!("/{cmd}"), &[], &mut seen, &mut entries);
        push_entry(cmd, &[], &mut seen, &mut entries);
    }

    for sym in &repo_ctx.symbols {
        push_entry(&sym.canonical, &sym.spoken_aliases, &mut seen, &mut entries);
    }

    for filename in &repo_ctx.filenames {
        push_entry(filename, &[], &mut seen, &mut entries);
    }

    if entries.is_empty() {
        None
    } else {
        HotwordHints::new(entries).ok()
    }
}

/// Cleans one committed clause through the engine, recording snippet use and guard violations
/// in `accum`. An empty clause gives an empty string; with no engine, or on an engine error, the
/// trimmed clause is returned as is.
#[allow(clippy::too_many_arguments)]
pub(super) fn format_clause_with_engine(
    engine: Option<&mut PersistentCoreEngine>,
    session_id: u64,
    clause_seq: u64,
    raw_clause: &str,
    app_context: &AppContext,
    profile_signals: &ProfileSignalsOwned,
    code_symbols: &[String],
    accum: &mut ClauseTraceAccum,
) -> String {
    let trimmed = raw_clause.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Some(engine) = engine else {
        return trimmed.to_owned();
    };
    let scratch_id = format!("live-{session_id}-{clause_seq}");
    match engine.run_dictation_text_with_context(
        &scratch_id,
        trimmed,
        app_context,
        profile_signals,
        None,
        None,
        code_symbols,
        false,
        false,
    ) {
        Ok(reply) => {
            if reply.used_snippet_hydration {
                accum.used_snippet_hydration = true;
            }
            accum
                .guard_violations
                .extend(reply.guard_violations.iter().cloned());
            reply.clean_text.trim().to_owned()
        }
        Err(err) => {
            crate::logging::log_warn(
                "speak::worker",
                "dictation.clause_cleanup_failed",
                format!("live clause cleanup failed, showing the raw clause: {err}"),
            );
            trimmed.to_owned()
        }
    }
}

/// Appends `src` to `dst` as 16-bit PCM clamped to `[-1, 1]`, stopping at
/// `MAX_FEEDBACK_AUDIO_SAMPLES` in total.
pub(super) fn append_pcm_f32_clamped_i16(dst: &mut Vec<i16>, src: &[f32]) {
    let remaining = MAX_FEEDBACK_AUDIO_SAMPLES.saturating_sub(dst.len());
    if remaining == 0 {
        return;
    }
    for &sample in src.iter().take(remaining) {
        let clamped = sample.clamp(-1.0, 1.0);
        dst.push((clamped * f32::from(i16::MAX)) as i16);
    }
}

/// The live-pipeline worker thread: owns the audio, ASR, engine and meeting state and runs
/// `WorkerCommand`s until `Shutdown`, sending `WorkerEvent`s back. Publishes the level meter while
/// audio runs and polls for config reloads and idle RAM transitions.
pub(super) fn run_pipeline_worker_loop(
    paths: AppPaths,
    shared_meter: Arc<SharedMeterBuffer>,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    event_tx: mpsc::Sender<WorkerEvent>,
    cancel_token: SessionCancelToken,
) {
    let context_worker =
        ContextExtractor::new(RealContextBackend, ContextExtractorConfig::default())
            .inspect_err(|err| {
                crate::logging::log_warn(
                    "speak::worker",
                    "context.extractor_unavailable",
                    format!("context extractor unavailable: {err}"),
                );
            })
            .ok()
            .and_then(|ex| {
                ContextWorker::spawn(ex)
                    .inspect_err(|err| {
                        crate::logging::log_warn(
                            "speak::worker",
                            "context.worker_spawn_failed",
                            format!("context worker did not start: {err}"),
                        );
                    })
                    .ok()
            });

    let mut worker_state = PersistentWorkerState::init(&paths);
    send_while_running(
        &event_tx,
        WorkerEvent::BackendsUpdated {
            status: worker_state.backend_status.clone(),
        },
    );
    let mut feedback_worker = FeedbackRecorderWorker::spawn();

    let initial_entries = load_recent_transcript_entries(&paths, 20);
    if !initial_entries.is_empty() {
        send_while_running(
            &event_tx,
            WorkerEvent::InitialTranscriptsLoaded {
                entries: initial_entries,
            },
        );
    }

    let mut active_dictation: Option<ActiveDictationRun> = None;
    let mut active_meeting: Option<LiveMeetingSession> = None;
    let mut active_meeting_id: Option<String> = None;
    let mut last_lifecycle_poll = Instant::now();
    let mut camera_publisher = CameraDisclosurePublisher::new(paths.camera_state_path())
        .inspect_err(|err| {
            crate::logging::log_warn(
                "speak::worker",
                "camera.publisher_unavailable",
                format!("camera disclosure publisher unavailable: {err}"),
            );
        })
        .ok();
    sync_camera_disclosure(
        &mut camera_publisher,
        &worker_state.speak_config.camera,
        false,
        false,
        current_unix_ms(),
    );

    loop {
        let next_cmd = if active_dictation.is_some() || active_meeting.is_some() {
            match cmd_rx.try_recv() {
                Ok(cmd) => Some(cmd),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        } else if worker_state.warm_audio.is_some() {
            match cmd_rx.recv_timeout(WARM_IDLE_POLL_INTERVAL) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(audio) = worker_state.warm_audio.as_mut() {
                        audio.handle_route_events();
                        audio.drain_to_preroll();
                    }
                    if last_lifecycle_poll.elapsed() >= Duration::from_secs(5) {
                        worker_state.poll_idle_ram_lifecycle();
                        last_lifecycle_poll = Instant::now();
                    }
                    None
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match cmd_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    worker_state.poll_idle_ram_lifecycle();
                    last_lifecycle_poll = Instant::now();
                    None
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };

        if let Some(cmd) = next_cmd {
            match cmd {
                WorkerCommand::StartDictation {
                    session_id,
                    command_mode,
                } => {
                    if let Some(old) = active_dictation.take() {
                        worker_state.recycle_dictation_run(old);
                    }
                    if worker_state.refresh_if_changed(&paths) {
                        send_while_running(
                            &event_tx,
                            WorkerEvent::BackendsUpdated {
                                status: worker_state.backend_status.clone(),
                            },
                        );
                    }
                    worker_state.wake_for_dictation();
                    match begin_live_dictation(
                        session_id,
                        context_worker.as_ref(),
                        &mut worker_state,
                        command_mode,
                    ) {
                        Ok((run, asr_flavor, asr_fallback_reason)) => {
                            if worker_state.backend_status.asr_flavor != asr_flavor
                                || worker_state.backend_status.asr_fallback_reason
                                    != asr_fallback_reason
                            {
                                worker_state.backend_status.asr_flavor = asr_flavor;
                                worker_state.backend_status.asr_fallback_reason =
                                    asr_fallback_reason;
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::BackendsUpdated {
                                        status: worker_state.backend_status.clone(),
                                    },
                                );
                            }
                            let observed_profile = Some(
                                app_profile_label(classify_from_context(
                                    &run.app_context,
                                    &run.profile_signals.as_borrowed(),
                                ))
                                .to_owned(),
                            );
                            let observed_repo = run
                                .extracted_context
                                .as_ref()
                                .and_then(|c| c.repo_context.as_ref())
                                .and_then(|r| r.repo_root.file_name())
                                .and_then(|n| n.to_str())
                                .map(ToOwned::to_owned);
                            send_while_running(
                                &event_tx,
                                WorkerEvent::ContextObserved {
                                    active_profile: observed_profile,
                                    active_repo: observed_repo,
                                },
                            );
                            active_dictation = Some(run);
                            send_while_running(
                                &event_tx,
                                WorkerEvent::MicrophoneActive { session_id },
                            );
                        }
                        Err(DictationStartError::Aborted(reason)) => {
                            send_while_running(
                                &event_tx,
                                WorkerEvent::DictationAborted { session_id, reason },
                            );
                        }
                        Err(DictationStartError::Failed(reason)) => {
                            crate::logging::log_error(
                                "speak::worker",
                                "dictation.start_failed",
                                format!("dictation start failed: {reason}"),
                            );
                            send_while_running(
                                &event_tx,
                                WorkerEvent::DictationFailed { session_id, reason },
                            );
                        }
                    }
                }
                WorkerCommand::UpgradeToCommandMode { session_id } => {
                    if let Some(run) = active_dictation.as_mut()
                        && run.session_id == session_id
                    {
                        run.command_mode = true;
                        run.clause_formatter = ProgressiveClauseFormatter::new();
                    }
                }
                WorkerCommand::CommitDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(run) = active_dictation.take()
                    {
                        if cancel_token.is_cancelled(session_id) {
                            worker_state.recycle_dictation_run(run);
                            shared_meter.clear();
                            send_while_running(&event_tx, cancelled_dictation_event(session_id));
                        } else {
                            if worker_state.refresh_if_changed(&paths) {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::BackendsUpdated {
                                        status: worker_state.backend_status.clone(),
                                    },
                                );
                            }
                            worker_state.record_activity();
                            let outcome = finish_live_dictation(
                                run,
                                &mut worker_state,
                                &paths,
                                &shared_meter,
                                &feedback_worker,
                                &event_tx,
                                &cancel_token,
                            );
                            send_while_running(&event_tx, outcome);
                        }
                    }
                }
                WorkerCommand::CancelDictation { session_id } => {
                    if active_dictation
                        .as_ref()
                        .is_some_and(|r| r.session_id == session_id)
                        && let Some(run) = active_dictation.take()
                    {
                        worker_state.recycle_dictation_run(run);
                        shared_meter.clear();
                    }
                }
                WorkerCommand::StartMeeting => {
                    if active_meeting.is_none() {
                        worker_state.refresh_if_changed(&paths);
                        if let Some(mut warm) = worker_state.warm_audio.take() {
                            warm.stop();
                        }
                        match begin_live_meeting(&paths, &worker_state.speak_config) {
                            Ok((session, record_id)) => {
                                active_meeting = Some(session);
                                active_meeting_id = Some(record_id.clone());
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingStarted { record_id },
                                );
                            }
                            Err(reason) => {
                                crate::logging::log_error(
                                    "speak::worker",
                                    "meeting.start_failed",
                                    format!("meeting start failed: {reason}"),
                                );
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingFailed { reason },
                                );
                            }
                        }
                    }
                }
                WorkerCommand::StopMeeting => {
                    if let Some(mut session) = active_meeting.take() {
                        let record_id = active_meeting_id.take().unwrap_or_default();
                        match session.stop() {
                            Ok(events) => {
                                for ev in events {
                                    if let MeetingEvent::SegmentCommitted { segment, .. } = ev {
                                        send_while_running(
                                            &event_tx,
                                            WorkerEvent::MeetingSegmentCommitted {
                                                timestamp_ms: segment.start_ms,
                                                speaker: segment.speaker.to_speaker_label(),
                                                text: segment.text().to_owned(),
                                            },
                                        );
                                    }
                                }
                                let dropped_samples = session.stats().ch1_dropped_samples;
                                if dropped_samples > 0 {
                                    crate::logging::log_warn(
                                        "speak::worker",
                                        "meeting.tap_samples_dropped",
                                        format!("meeting tap dropped {dropped_samples} samples"),
                                    );
                                }
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingStopped {
                                        record_id,
                                        dropped_samples,
                                    },
                                );
                            }
                            Err(err) => {
                                let reason = format!(
                                    "meeting stop failed, the record may be incomplete: {err}"
                                );
                                crate::logging::log_error(
                                    "speak::worker",
                                    "meeting.stop_failed",
                                    &reason,
                                );
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingFailed { reason },
                                );
                            }
                        }
                    }
                }
                WorkerCommand::CopyLastTranscript { record_id } => {
                    if let Some(id) = record_id
                        && let Err(err) = copy_transcript_to_pasteboard(&paths, &id)
                    {
                        let reason = format!("copying the transcript failed: {err}");
                        crate::logging::log_warn(
                            "speak::worker",
                            "transcript.copy_failed",
                            &reason,
                        );
                        send_while_running(
                            &event_tx,
                            WorkerEvent::TranscriptActionFailed { reason },
                        );
                    }
                }
                WorkerCommand::FlagLastDictation { record_id } => {
                    feedback_worker.send(FeedbackJob::FlagLastDictation {
                        feedback_dir: paths.feedback_dir(),
                        trace_id: record_id,
                        reply_tx: event_tx.clone(),
                    });
                }
                WorkerCommand::Shutdown => {
                    if let Some(mut run) = active_dictation.take() {
                        run.audio.stop();
                        run.asr_session.cancel();
                    }
                    if let Some(mut warm) = worker_state.warm_audio.take() {
                        warm.stop();
                    }
                    if let Some(mut session) = active_meeting.take()
                        && let Err(err) = session.stop()
                    {
                        crate::logging::log_warn(
                            "speak::worker",
                            "meeting.shutdown_stop_failed",
                            format!("meeting stop at shutdown failed: {err}"),
                        );
                    }
                    drop(camera_publisher.take());
                    feedback_worker.shutdown();
                    break;
                }
            }
        }

        let mut drain_failure = None;
        if let Some(run) = active_dictation.as_mut() {
            run.audio.handle_route_events();
            let captured_audio = &mut run.captured_audio_16k;
            let drained =
                drain_dsp_frames_into_asr(&mut run.audio.dsp, &mut run.asr_session, |frame| {
                    if let Some(audio_buf) = captured_audio.as_mut() {
                        append_pcm_f32_clamped_i16(audio_buf, &frame.samples_16k);
                    }
                });
            drain_failure = drained.err();
            let _ = shared_meter.publish_latest_from_consumer(&mut run.audio.meter_consumer);

            if drain_failure.is_none() && !run.command_mode && run.progressive_enabled {
                let committed_clauses = run.asr_session.committed_clauses_snapshot();
                for (seq, raw_clause) in committed_clauses {
                    let session_id = run.session_id;
                    let app_ctx = &run.app_context;
                    let signals = &run.profile_signals;
                    let symbols = &run.code_symbols;
                    let mut clause_formatted_out: Option<String> = None;
                    if let Some(live_text) =
                        run.clause_formatter.push_clause(seq, &raw_clause, |chunk| {
                            let formatted = format_clause_with_engine(
                                worker_state.engine.as_mut(),
                                session_id,
                                seq,
                                chunk,
                                app_ctx,
                                signals,
                                symbols,
                                &mut run.clause_trace_accum,
                            );
                            clause_formatted_out = Some(formatted.clone());
                            formatted
                        })
                        && !live_text.is_empty()
                    {
                        if let Some(formatted_clause) = clause_formatted_out {
                            run.progressive_clauses.push(ProgressiveClauseTrace {
                                seq,
                                raw_clause: raw_clause.clone(),
                                formatted_clause,
                            });
                        }
                        worker_state.record_activity();
                        send_while_running(
                            &event_tx,
                            WorkerEvent::DictationPartial {
                                session_id,
                                live_text,
                            },
                        );
                    }
                }
            }
        }

        if let Some(reason) = drain_failure
            && let Some(run) = active_dictation.take()
        {
            crate::logging::log_error(
                "speak::worker",
                "dictation.run_failed",
                format!("live dictation failed: {reason}"),
            );
            let session_id = run.session_id;
            worker_state.recycle_dictation_run(run);
            shared_meter.clear();
            send_while_running(
                &event_tx,
                WorkerEvent::DictationFailed { session_id, reason },
            );
        }

        if let Some(session) = active_meeting.as_mut() {
            match session.step() {
                Ok(events) => {
                    for ev in events {
                        match ev {
                            MeetingEvent::AudioCapturePermissionDenied { .. } => {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingAudioCaptureDenied,
                                );
                            }
                            MeetingEvent::SegmentCommitted { segment, .. } => {
                                send_while_running(
                                    &event_tx,
                                    WorkerEvent::MeetingSegmentCommitted {
                                        timestamp_ms: segment.start_ms,
                                        speaker: segment.speaker.to_speaker_label(),
                                        text: segment.text().to_owned(),
                                    },
                                );
                            }
                            _ => {}
                        }
                    }
                }
                Err(err) => {
                    if let Err(stop_err) = session.stop() {
                        crate::logging::log_warn(
                            "speak::worker",
                            "meeting.stop_after_error_failed",
                            format!("meeting stop after a failed step failed: {stop_err}"),
                        );
                    }
                    active_meeting = None;
                    active_meeting_id = None;
                    let reason = format!("meeting recording failed: {err}");
                    crate::logging::log_error("speak::worker", "meeting.recording_failed", &reason);
                    send_while_running(&event_tx, WorkerEvent::MeetingFailed { reason });
                }
            }
        }

        sync_camera_disclosure(
            &mut camera_publisher,
            &worker_state.speak_config.camera,
            active_dictation.is_some(),
            active_meeting.is_some(),
            current_unix_ms(),
        );

        if active_dictation.is_some() || active_meeting.is_some() {
            thread::sleep(AUDIO_POLL_SLEEP);
        }
    }
}
