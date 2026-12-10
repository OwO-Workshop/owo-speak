use super::*;

/// Pure, clock-injected desktop coordinator testable headlessly without an AppKit window server.
pub struct LiveDesktopCoordinator {
    /// Maps hotkey events to dictation start, commit and cancel (and double-tap upgrades to Command Mode).
    pub(super) hotkey_sm: HotkeyStateMachine,
    /// Trigger the user chose in `speak.toml`; while `Fn` lacks Accessibility the active trigger falls back to `Cmd+O`.
    pub(super) desired_trigger: TriggerKey,
    /// Drives the HUD pill's visual state.
    pub(super) hud_sm: HudStateMachine,
    /// Headless daemon status: dictation label, permissions, hotkey, notice.
    pub(super) daemon_status: DaemonStatus,
    /// Backends the XPC last reported, shown in the status line.
    pub(super) backends: RuntimeBackendStatus,
    /// `true` once the background worker has emitted `WorkerEvent::BackendsUpdated`.
    pub(super) backends_initialized: bool,
    /// Classified profile label of the frontmost app at the last dictation start.
    pub(super) active_profile: Option<String>,
    /// Git repository basename observed at the last dictation start (never a full path).
    pub(super) active_repo: Option<String>,
    /// Transcript feed kept in RAM for copy-last and status reporting.
    pub(super) feed: TranscriptFeedModel,
    /// Whether the `CGEventTap` is armed.
    pub(super) tap_armed: bool,
    /// Whether the last arming left no hotkey at all (tap unarmed, no Carbon `Cmd+O`).
    pub(super) hotkey_unarmed: bool,
    /// Monotonic ns of the last tap re-arm attempt, to rate-limit retries.
    pub(super) last_tap_retry_ns: u64,
    /// Monotonic ns when the running meeting started; `None` when no meeting runs.
    pub(super) meeting_started_ns: Option<u64>,
    /// Record id of the most recent committed transcript, for copy and export.
    pub(super) last_transcript_id: Option<String>,
    /// Id of the dictation session in flight; `None` when idle.
    pub(super) active_dictation_id: Option<u64>,
    /// Id handed to the next dictation session; increments on every start.
    pub(super) next_dictation_id: u64,
    /// Monotonic ns at which the HUD returns to idle after a short tap, or `None` when no hide is pending.
    pub(super) pending_short_tap_hide_deadline_ns: Option<u64>,
    /// Automatic CoreAudio process-based meeting detection settings (`Off` by default).
    pub(super) meeting_detection_settings: MeetingDetectionSettings,
    /// Pure, clock-injected automatic meeting detector state machine.
    pub(super) meeting_detector: MeetingDetector,
    /// Currently surfaced meeting detection prompt awaiting user accept/dismiss/timeout.
    pub(super) pending_meeting_prompt: Option<DetectedMeetingApp>,
    /// Whether the currently active meeting was initiated via automatic meeting detection.
    pub(super) auto_started_meeting: bool,
}

impl LiveDesktopCoordinator {
    /// Creates a coordinator initialized with `config` and observed Accessibility trust.
    pub fn new(
        config: &UiHostConfig,
        tap_armed: bool,
        initial_accessibility: AccessibilityStatus,
    ) -> AppResult<Self> {
        let hotkey_sm = HotkeyStateMachine::new(config.hotkey)?;
        let hud_sm = HudStateMachine::new(config.hud)?;
        let daemon_status = DaemonStatus {
            dictation: DictationDisplayState::Idle,
            hotkey: HotkeySummary::from_trigger(config.hotkey.trigger, false),
            fn_conflict: check_fn_conflict(config.hotkey.trigger),
            permissions: TccPermissionsState {
                accessibility: initial_accessibility,
                microphone: MicrophoneTccStatus::NotDetermined,
                audio_capture: AudioCaptureTccStatus::UnverifiedUntilCapture,
            },
            ..DaemonStatus::default()
        };
        let backends = RuntimeBackendStatus::default();
        let status_line = format_status_line(&daemon_status, &backends);
        Ok(Self {
            hotkey_sm,
            desired_trigger: config.hotkey.trigger,
            hud_sm,
            daemon_status,
            backends,
            backends_initialized: false,
            active_profile: None,
            active_repo: None,
            feed: TranscriptFeedModel::with_trigger(status_line, config.hotkey.trigger),
            tap_armed,
            hotkey_unarmed: false,
            last_tap_retry_ns: 0,
            meeting_started_ns: None,
            last_transcript_id: None,
            active_dictation_id: None,
            next_dictation_id: 1,
            pending_short_tap_hide_deadline_ns: None,
            meeting_detection_settings: MeetingDetectionSettings::default(),
            meeting_detector: MeetingDetector::new(MeetingDetectionSettings::default()),
            pending_meeting_prompt: None,
            auto_started_meeting: false,
        })
    }

    /// Active runtime backend status (`asr_flavor`, `cleanup_backend`, optional LoRA & fallback reasons).
    #[must_use]
    pub const fn runtime_backends(&self) -> &RuntimeBackendStatus {
        &self.backends
    }

    /// Snapshot of live desktop runtime metadata piped as JSONL into `owo-speak control-socket serve`.
    #[must_use]
    pub fn control_live_state(&self) -> ControlLiveState {
        let live_state = if self.daemon_status.meeting.active {
            "meeting"
        } else {
            match self.daemon_status.dictation {
                DictationDisplayState::Idle => match self.hud_sm.state() {
                    HudState::Committed => "committed",
                    HudState::Sleeping => "sleeping",
                    _ => "idle",
                },
                DictationDisplayState::Listening => "listening",
                DictationDisplayState::Transcribing => "transcribing",
                DictationDisplayState::CommandMode => "command_mode",
            }
        };
        let permission_alert = self.daemon_status.permissions.microphone
            == MicrophoneTccStatus::Denied
            || self.daemon_status.permissions.accessibility != AccessibilityStatus::Trusted;
        let runtime_error = self.hud_sm.state() == HudState::Error;
        ControlLiveState {
            live_state: Some(live_state.to_owned()),
            active_profile: self.active_profile.clone(),
            asr_flavor: Some(self.backends.asr_flavor.label().to_owned()),
            cleanup_backend: Some(self.backends.cleanup_backend.clone()),
            active_repo: self.active_repo.clone(),
            model_loaded: Some(self.backends_initialized),
            permission_alert: Some(permission_alert),
            runtime_error: Some(runtime_error),
        }
    }

    /// Current live transcript feed model (copy-last, status and delivery lines).
    #[must_use]
    pub const fn feed_model(&self) -> &TranscriptFeedModel {
        &self.feed
    }

    /// Active physical trigger key (`Fn`, `RightOption`, or `Cmd+O`).
    #[must_use]
    pub fn trigger_key(&self) -> TriggerKey {
        self.hotkey_sm.config().trigger
    }

    /// User-configured desired trigger key (differs from [`Self::trigger_key`] only while a
    /// temporary Carbon `Cmd+O` fallback is active awaiting Accessibility TCC for `Fn`).
    #[must_use]
    pub const fn desired_trigger(&self) -> TriggerKey {
        self.desired_trigger
    }

    /// Switches the active [`HotkeyStateMachine`], daemon status summary, and feed copy to `trigger`
    /// (used for temporary Carbon `Cmd+O` fallback and promotion back to `Fn`).
    pub fn set_active_trigger(&mut self, trigger: TriggerKey) -> AppResult<bool> {
        if self.hotkey_sm.config().trigger == trigger {
            return Ok(false);
        }
        let mut next_cfg = self.hotkey_sm.config();
        next_cfg.trigger = trigger;
        self.hotkey_sm = HotkeyStateMachine::new(next_cfg)?;
        self.daemon_status.hotkey = HotkeySummary::from_trigger(trigger, false);
        self.daemon_status.fn_conflict = check_fn_conflict(trigger);
        self.feed.set_trigger(trigger);
        if self.active_dictation_id.is_none() {
            self.feed.set_delivery(ready_delivery_line(trigger));
        }
        self.refresh_trigger_notice();
        self.refresh_feed_status();
        Ok(true)
    }

    /// Records a fresh hotkey arming result for `desired` (startup or `speak.toml` reload):
    /// `Fn` without an armed tap but with the Carbon fallback runs on `Cmd+O` and says so in the menu.
    pub fn apply_armed_trigger(
        &mut self,
        desired: TriggerKey,
        tap_armed: bool,
        ax_status: AccessibilityStatus,
        cmd_o_fallback: bool,
    ) -> AppResult<()> {
        self.desired_trigger = desired;
        self.hotkey_unarmed = !tap_armed && !cmd_o_fallback;
        let active = if desired == TriggerKey::Fn && !tap_armed && cmd_o_fallback {
            TriggerKey::CommandO
        } else {
            desired
        };
        self.set_active_trigger(active)?;
        self.set_tap_status(tap_armed, ax_status);
        self.refresh_trigger_notice();
        Ok(())
    }

    /// Sets the runtime notice to [`Self::trigger_notice`], clearing it when that is `None`.
    pub(super) fn refresh_trigger_notice(&mut self) {
        self.daemon_status.notice = self.trigger_notice();
    }

    /// The "No hotkey armed" notice, or the fallback notice when the active trigger differs from
    /// the desired one; `None` otherwise. The cause reads "event tap is down" when the stored
    /// Accessibility status is `TapUnavailable` (granted, but the tap died), else
    /// "needs Accessibility".
    pub(super) fn trigger_notice(&self) -> Option<String> {
        let (cause, until) = if self.daemon_status.permissions.accessibility
            == AccessibilityStatus::TapUnavailable
        {
            (
                "event tap is down (re-toggle Accessibility if it persists)",
                "it re-arms",
            )
        } else {
            ("needs Accessibility", "granted")
        };
        if self.hotkey_unarmed {
            let fallback = if matches!(self.desired_trigger, TriggerKey::Fn | TriggerKey::CommandO)
            {
                " and Cmd+O registration failed"
            } else {
                ""
            };
            return Some(format!(
                "No hotkey armed: {} {cause}{fallback}",
                trigger_display_label(self.desired_trigger)
            ));
        }
        let active = self.hotkey_sm.config().trigger;
        (active != self.desired_trigger).then(|| {
            format!(
                "{} {cause} — using {} until {until}",
                trigger_display_label(self.desired_trigger),
                trigger_display_label(active)
            )
        })
    }

    /// Applies periodic `EventTapHandle::is_healthy()` and live `check_fn_conflict()` probe
    /// results, scheduling immediate tap recreation when a post-sleep dead tap or TCC revocation
    /// is detected and refreshing the `Fn` conflict banner without requiring a restart.
    /// A dead tap with no Carbon `Cmd+O` (`cmd_o_armed == false`) shows "No hotkey armed".
    /// While a session runs, the re-arm is left to [`Self::on_tick`] once it ends.
    pub fn on_tap_health_check(
        &mut self,
        tap_healthy: bool,
        ax_status: AccessibilityStatus,
        fn_conflict: FnConflictStatus,
        cmd_o_armed: bool,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        let mut changed = false;

        if self.daemon_status.fn_conflict != fn_conflict {
            self.daemon_status.fn_conflict = fn_conflict;
            changed = true;
        }

        if self.tap_armed && !tap_healthy {
            self.tap_armed = false;
            self.hotkey_unarmed = !cmd_o_armed;
            let reported = if ax_status == AccessibilityStatus::Trusted {
                AccessibilityStatus::TapUnavailable
            } else {
                ax_status
            };
            self.daemon_status.permissions.accessibility = reported;
            self.refresh_trigger_notice();
            self.refresh_feed_status();
            changed = true;
            if !self.is_session_active() {
                out.push(DesktopCommand::RetryEventTap);
            }
        }

        if changed {
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Current HUD state (`Hidden`, `Resting`, `Starting`, `Listening`, `Processing`, `MeetingDetected`, `MeetingRecording`, `Committed`, `Error`).
    #[must_use]
    pub const fn hud_state(&self) -> HudState {
        self.hud_sm.state()
    }

    /// Orders out the floating OwO Pill HUD without terminating the app or active sessions.
    ///
    /// Returns `(closed_count, cmds)` where `closed_count` is `1` when the pill was visible
    /// and ordered out, or `0` when already hidden.
    pub fn dismiss_hud(&mut self) -> (u64, Vec<DesktopCommand>) {
        let transition = self.hud_sm.handle_event(HudEvent::Hide);
        if transition.previous.is_visible() {
            (1, vec![DesktopCommand::SyncUi])
        } else {
            (0, Vec::new())
        }
    }

    /// Current headless daemon status snapshot.
    #[must_use]
    pub const fn daemon_status(&self) -> &DaemonStatus {
        &self.daemon_status
    }

    /// Whether a dictation or meeting runs. Hotkey swaps (`speak.toml` reload, tap re-arm) wait
    /// until it ends, since a swap mid-session drops its key-up / stop trigger.
    #[must_use]
    pub(super) const fn is_session_active(&self) -> bool {
        self.daemon_status.dictation.is_active() || self.daemon_status.meeting.active
    }

    /// Whether the `CGEventTap` is currently armed.
    #[must_use]
    pub const fn is_tap_armed(&self) -> bool {
        self.tap_armed
    }

    /// Most recently persisted transcript record ID, if any.
    #[must_use]
    pub fn last_transcript_id(&self) -> Option<&str> {
        self.last_transcript_id.as_deref()
    }

    /// Active dictation session identifier, or `None` when no dictation is in flight.
    #[must_use]
    pub const fn active_dictation_id(&self) -> Option<u64> {
        self.active_dictation_id
    }

    /// Synchronizes the local `control.sock` flag (loaded from `speak.toml` at startup).
    pub fn set_control_socket_enabled(&mut self, enabled: bool) {
        self.daemon_status.control_socket_enabled = enabled;
    }

    /// Synchronizes the opt-in feedback vault flag (loaded from `speak.toml` at startup).
    pub fn set_feedback_enabled(&mut self, enabled: bool) {
        self.daemon_status.feedback_enabled = enabled;
    }

    /// Returns `true` when automatic meeting detection is enabled (`mode != Off`).
    #[must_use]
    pub const fn meeting_detection_enabled(&self) -> bool {
        !matches!(
            self.meeting_detection_settings.mode,
            MeetingAutoDetectMode::Off
        )
    }

    /// Updates automatic meeting detection settings, resetting the detector and clearing any
    /// active meeting prompt when settings change.
    pub fn set_meeting_detection_settings(
        &mut self,
        settings: MeetingDetectionSettings,
    ) -> Vec<DesktopCommand> {
        if self.meeting_detection_settings == settings {
            return Vec::new();
        }
        self.meeting_detection_settings = settings.clone();
        self.meeting_detector = MeetingDetector::new(settings);
        let mut out = Vec::new();
        self.clear_meeting_prompt(&mut out);
        out
    }

    /// Feeds one CoreAudio process snapshot into [`MeetingDetector`], deferring prompts and
    /// auto-starts whenever dictation, command mode, or a manually-started meeting is active.
    pub fn on_audio_processes(
        &mut self,
        processes: &[AudioProcessInfo],
        now: Instant,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        if !self.meeting_detection_enabled() {
            return Vec::new();
        }
        if self.daemon_status.dictation.is_active()
            || self.active_dictation_id.is_some()
            || (self.daemon_status.meeting.active && !self.auto_started_meeting)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        let Some(event) = self.meeting_detector.poll(processes, now) else {
            return out;
        };
        match event {
            DetectorEvent::PromptMeeting(app) => {
                if !self.daemon_status.meeting.active {
                    self.pending_short_tap_hide_deadline_ns = None;
                    self.pending_meeting_prompt = Some(app.clone());
                    let _ = self.hud_sm.handle_event(HudEvent::ShowMeetingDetected {
                        timestamp_ns: now_ns,
                    });
                    out.push(DesktopCommand::NotifyMeetingDetected {
                        bundle_id: app.bundle_id,
                        app_name: app.display_name,
                        active: true,
                    });
                    out.push(DesktopCommand::SyncUi);
                }
            }
            DetectorEvent::PromptExpired(_app) => {
                self.clear_meeting_prompt(&mut out);
            }
            DetectorEvent::AutoStartMeeting(_app) => {
                if !self.daemon_status.meeting.active {
                    self.auto_started_meeting = true;
                    out.extend(self.start_meeting(now_ns));
                }
            }
            DetectorEvent::AutoStopMeeting(_app) => {
                if self.daemon_status.meeting.active && self.auto_started_meeting {
                    self.auto_started_meeting = false;
                    out.extend(self.stop_meeting_inner());
                }
            }
        }
        out
    }

    /// Dismisses and snoozes an active automatic meeting detection prompt (pill `×` or
    /// `meeting.dismiss_prompt` Service RPC).
    pub fn dismiss_meeting_prompt(&mut self, now: Instant) -> Vec<DesktopCommand> {
        self.meeting_detector.dismiss_prompt(now);
        let mut out = Vec::new();
        self.clear_meeting_prompt(&mut out);
        out
    }

    /// Clears any active meeting prompt, collapses `HudState::MeetingDetected` to idle, and
    /// emits `NotifyMeetingDetected { active: false }` plus a single `SyncUi` when state changed.
    pub(super) fn clear_meeting_prompt(&mut self, out: &mut Vec<DesktopCommand>) {
        let mut changed = false;
        if let Some(app) = self.pending_meeting_prompt.take() {
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
            changed = true;
        }
        if self.hud_sm.state() == HudState::MeetingDetected {
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            changed = true;
        }
        if changed {
            out.push(DesktopCommand::SyncUi);
        }
    }

    /// Handles the optional global Carbon `Cmd+Shift+B` hotkey press when `feedback.enabled == true`.
    pub fn on_flag_hotkey(&mut self) -> Vec<DesktopCommand> {
        if !self.daemon_status.feedback_enabled {
            return Vec::new();
        }
        self.feed
            .set_delivery("Flagged last dictation in encrypted local feedback vault.".to_owned());
        vec![DesktopCommand::FlagLastDictation, DesktopCommand::SyncUi]
    }

    /// Updates `CGEventTap` armed status after an initial start or retry attempt, refreshing the
    /// trigger notice and feed status line. Returns `true` when the armed flag or status changed.
    pub fn set_tap_status(&mut self, armed: bool, status: AccessibilityStatus) -> bool {
        let changed =
            self.tap_armed != armed || self.daemon_status.permissions.accessibility != status;
        self.tap_armed = armed;
        self.daemon_status.permissions.accessibility = status;
        let newly_armed = armed && self.hotkey_unarmed;
        if newly_armed {
            self.hotkey_unarmed = false;
        }
        if changed || newly_armed {
            self.refresh_trigger_notice();
        }
        if changed {
            self.refresh_feed_status();
        }
        changed
    }

    /// Feeds one raw `CGEventTap` event through [`HotkeyStateMachine`] and maps actions to commands.
    ///
    /// `Esc` also cancels an active dictation session (e.g. during in-flight transcription or
    /// cleanup) after [`HotkeyStateMachine`] has already returned to `Idle`.
    pub fn on_tap_event(&mut self, event: RawTapEvent) -> Vec<DesktopCommand> {
        let escape_timestamp_ns = match event {
            RawTapEvent::KeyDown {
                timestamp_ns,
                keycode: KVK_ESCAPE,
                ..
            } => Some(timestamp_ns),
            _ => None,
        };
        let immediate_cancel =
            escape_timestamp_ns.is_some() || matches!(event, RawTapEvent::OtherKeyPressed { .. });
        let actions = self.hotkey_sm.handle_event(event);
        let mut out = Vec::new();
        for action in actions {
            match action {
                HotkeyAction::CaptureStart { timestamp_ns } => {
                    self.start_dictation_transition(false, timestamp_ns, &mut out);
                }
                HotkeyAction::StartCommandMode { timestamp_ns } => {
                    self.start_dictation_transition(true, timestamp_ns, &mut out);
                }
                HotkeyAction::CommitDictation { timestamp_ns }
                | HotkeyAction::CommitCommandMode { timestamp_ns } => {
                    self.commit_dictation_transition(timestamp_ns, &mut out);
                }
                HotkeyAction::CancelDictation { timestamp_ns } => {
                    self.cancel_dictation_transition(timestamp_ns, !immediate_cancel, &mut out);
                }
                HotkeyAction::EnterHandsFree { .. } | HotkeyAction::TapReenabled { .. } => {}
            }
        }
        if let Some(timestamp_ns) = escape_timestamp_ns
            && self.active_dictation_id.is_some()
        {
            self.cancel_dictation_transition(timestamp_ns, false, &mut out);
        }
        out
    }

    /// Handles a click on the floating OwO Pill (resting capsule or active `×`/`✓` buttons).
    pub fn on_hud_action(&mut self, action: HudAction, now_ns: u64) -> Vec<DesktopCommand> {
        self.on_hud_action_at(action, now_ns, Instant::now())
    }

    /// Clock-injected variant of [`Self::on_hud_action`] for deterministic meeting prompt tests.
    pub fn on_hud_action_at(
        &mut self,
        action: HudAction,
        now_ns: u64,
        now: Instant,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if action == HudAction::StartDictation
            && (self.is_session_active()
                || self.active_dictation_id.is_some()
                || self.hud_sm.state() != HudState::Resting)
        {
            return out;
        }
        if self.hud_sm.state() == HudState::MeetingDetected {
            match action {
                HudAction::Commit => {
                    out.extend(self.start_meeting(now_ns));
                }
                HudAction::Cancel => {
                    out.extend(self.dismiss_meeting_prompt(now));
                }
                HudAction::StartDictation => {}
            }
            return out;
        }
        let _ = self.hud_sm.handle_event(HudEvent::ButtonClicked {
            action,
            timestamp_ns: now_ns,
        });
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        match action {
            HudAction::StartDictation => {
                self.hotkey_sm.enter_hands_free();
                self.start_dictation_transition(false, now_ns, &mut out);
            }
            HudAction::Cancel => self.cancel_dictation_transition(now_ns, false, &mut out),
            HudAction::Commit => self.commit_dictation_transition(now_ns, &mut out),
        }
        out
    }

    /// Dispatches a native top menu bar action (`Quit` or `Restart`), flushing any active
    /// dictation or meeting session before emitting the terminal exit command.
    pub fn on_menu_bar_action(
        &mut self,
        action: MenuBarAction,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status().dictation.is_active() {
            out.extend(self.stop_dictation(now_ns));
        }
        if self.daemon_status().meeting.active {
            out.extend(self.stop_meeting());
        }
        match action {
            MenuBarAction::Quit => out.push(DesktopCommand::DrainAndExit),
            MenuBarAction::Restart => out.push(DesktopCommand::RestartAndExit),
        }
        out
    }

    /// Starts a hands-free dictation session (called by Service RPC `dictation.start`).
    pub fn start_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        self.start_dictation_with_mode(false, now_ns)
    }

    /// Starts a hands-free dictation or Command Mode session (called by Service RPC `dictation.start`).
    pub fn start_dictation_with_mode(
        &mut self,
        command_mode: bool,
        now_ns: u64,
    ) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        self.start_dictation_transition(command_mode, now_ns, &mut out);
        out
    }

    /// Cancels the active dictation session without pasting (called by Service RPC `dictation.cancel`).
    pub fn cancel_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        self.cancel_dictation_transition(now_ns, false, &mut out);
        out
    }

    /// Commits the active dictation session (called by Service RPC `dictation.stop`).
    pub fn stop_dictation(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config()) {
            self.hotkey_sm = fresh;
        }
        self.commit_dictation_transition(now_ns, &mut out);
        out
    }

    /// Starts dual-channel Meeting Mode recording (called by Service RPC `meeting.start`).
    pub fn start_meeting(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        self.pending_short_tap_hide_deadline_ns = None;
        if let Some(app) = self.pending_meeting_prompt.take() {
            let _ = self.meeting_detector.accept_prompt();
            self.auto_started_meeting = true;
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
        }
        if !self.daemon_status.meeting.active {
            self.daemon_status.meeting.active = true;
            self.daemon_status.meeting.elapsed_secs = 0;
            self.meeting_started_ns = Some(now_ns);
            let _ = self.hud_sm.handle_event(HudEvent::StartMeeting {
                timestamp_ns: now_ns,
            });
            out.push(DesktopCommand::StartMeeting);
            out.push(DesktopCommand::OpenMeetingSurface);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Stops dual-channel Meeting Mode recording (called by Service RPC `meeting.stop`) and
    /// snoozes any active detected call so it does not immediately re-trigger.
    pub fn stop_meeting(&mut self) -> Vec<DesktopCommand> {
        self.stop_meeting_at(Instant::now())
    }

    /// Clock-injected variant of [`Self::stop_meeting`] for deterministic snooze tests.
    pub fn stop_meeting_at(&mut self, now: Instant) -> Vec<DesktopCommand> {
        self.meeting_detector.notify_manual_stop(now);
        self.auto_started_meeting = false;
        self.stop_meeting_inner()
    }

    /// Stops the active meeting session without modifying detector snooze state.
    pub(super) fn stop_meeting_inner(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status.meeting.active {
            self.daemon_status.meeting.active = false;
            self.meeting_started_ns = None;
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            out.push(DesktopCommand::StopMeeting);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Copies the latest transcript to the clipboard (called by Service RPC `transcript.copy_last`).
    pub fn copy_last_transcript(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if let Some(text) = self.feed.latest_text() {
            let owned = text.to_owned();
            self.feed
                .set_delivery("Copied latest transcript to clipboard.".to_owned());
            out.push(DesktopCommand::CopyTextNow(owned));
            out.push(DesktopCommand::SyncUi);
        } else {
            out.push(DesktopCommand::CopyLastTranscript);
        }
        out
    }

    /// Flags the most recent dictation trace in the opt-in feedback vault
    /// (called by Service RPC `transcript.flag_last`).
    pub fn flag_last_dictation(&mut self) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        if self.daemon_status.feedback_enabled {
            self.feed.set_delivery(
                "Flagged last dictation in encrypted local feedback vault.".to_owned(),
            );
            out.push(DesktopCommand::FlagLastDictation);
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Handles an asynchronous [`WorkerEvent`] reported by the background pipeline worker.
    pub fn on_worker_event(&mut self, event: WorkerEvent, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = Vec::new();
        match event {
            WorkerEvent::BackendsUpdated { status } => {
                self.backends = status;
                self.backends_initialized = true;
                self.refresh_feed_status();
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::InitialTranscriptsLoaded { entries } => {
                if let Some(first) = entries.first() {
                    self.last_transcript_id = Some(first.id.clone());
                    self.daemon_status.has_last_transcript = true;
                    self.feed.set_delivery(format!(
                        "Loaded {} saved transcript(s) from encrypted local store.",
                        entries.len()
                    ));
                }
                self.feed.set_initial_entries(entries);
                self.refresh_feed_status();
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MicrophoneActive { session_id } => {
                if self.active_dictation_id == Some(session_id) {
                    self.daemon_status.permissions.microphone = MicrophoneTccStatus::Granted;
                    let is_command_mode =
                        self.daemon_status.dictation == DictationDisplayState::CommandMode;
                    if self.hud_sm.state() == HudState::Starting {
                        let hud_event = if is_command_mode {
                            HudEvent::StartCommandListening {
                                timestamp_ns: now_ns,
                            }
                        } else {
                            HudEvent::StartListening {
                                timestamp_ns: now_ns,
                            }
                        };
                        let _ = self.hud_sm.handle_event(hud_event);
                    }
                    if self.daemon_status.dictation != DictationDisplayState::Transcribing {
                        let delivery = if is_command_mode {
                            "Command Mode active — speak rewrite instruction…".to_owned()
                        } else {
                            "Listening to microphone… pauses format live, release hotkey to paste."
                                .to_owned()
                        };
                        self.feed.set_delivery(delivery);
                    }
                    self.refresh_feed_status();
                    out.push(DesktopCommand::SyncUi);
                }
            }
            WorkerEvent::DictationPartial {
                session_id,
                live_text,
            } => {
                if self.active_dictation_id == Some(session_id)
                    && self.daemon_status.dictation != DictationDisplayState::CommandMode
                    && !live_text.trim().is_empty()
                {
                    self.feed.push_entry(TranscriptEntry {
                        id: format!("live-{session_id}"),
                        label: "Live (formatting…)".to_owned(),
                        text: live_text,
                        delivery: "Formatting clauses on pauses…".to_owned(),
                    });
                    self.feed
                        .set_delivery("Listening — clauses formatted live on pauses…".to_owned());
                    out.push(DesktopCommand::SyncUi);
                }
            }
            WorkerEvent::DictationCommitted {
                session_id,
                record_id,
                clean_text,
                delivery,
            } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                let entry_id = record_id
                    .clone()
                    .unwrap_or_else(|| format!("dict-{now_ns}"));
                if let Some(id) = record_id {
                    self.last_transcript_id = Some(id);
                    self.daemon_status.has_last_transcript = true;
                }
                self.feed.push_entry(TranscriptEntry {
                    id: entry_id,
                    label: "Dictation".to_owned(),
                    text: clean_text,
                    delivery: delivery.clone(),
                });
                self.feed.set_delivery(format!("Last: {delivery}"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::CommitSuccess {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationEmpty { session_id } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(
                    "Last: No speech recognized (check mic input / hold slightly longer)"
                        .to_owned(),
                );
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationAborted { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                self.feed.set_delivery(format!("Last: Aborted ({reason})"));
                self.refresh_feed_status();
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::DictationFailed { session_id, reason } => {
                if self.active_dictation_id != Some(session_id) {
                    return out;
                }
                self.active_dictation_id = None;
                self.clear_hands_free_hotkey_state();
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::Idle;
                if reason.to_ascii_lowercase().contains("microphone") {
                    self.daemon_status.permissions.microphone = MicrophoneTccStatus::Denied;
                }
                self.show_last_error(&reason);
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStarted { record_id } => {
                self.refresh_trigger_notice();
                self.last_transcript_id = Some(record_id);
                self.daemon_status.has_last_transcript = true;
                self.daemon_status.permissions.audio_capture =
                    AudioCaptureTccStatus::ActiveAudioDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingSegmentCommitted { .. } => {}
            WorkerEvent::MeetingAudioCaptureDenied => {
                self.daemon_status.permissions.audio_capture =
                    AudioCaptureTccStatus::SilentZeroDetected;
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingStopped {
                record_id,
                dropped_samples,
            } => {
                self.daemon_status.meeting.active = false;
                self.meeting_started_ns = None;
                self.auto_started_meeting = false;
                self.last_transcript_id = Some(record_id);
                self.daemon_status.has_last_transcript = true;
                if dropped_samples > 0 {
                    self.show_last_error(&format!(
                        "meeting audio dropped {dropped_samples} samples; the transcript may have gaps"
                    ));
                }
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MicAudioDropped { dropped_samples } => {
                self.show_last_error(&format!(
                    "dictation audio dropped {dropped_samples} samples; the transcript may have gaps"
                ));
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::MeetingFailed { reason } => {
                self.daemon_status.meeting.active = false;
                self.meeting_started_ns = None;
                self.auto_started_meeting = false;
                self.meeting_detector.notify_manual_stop(Instant::now());
                self.show_last_error(&reason);
                let _ = self.hud_sm.handle_event(HudEvent::ShowError {
                    timestamp_ns: now_ns,
                });
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::TranscriptActionFailed { reason } => {
                self.show_last_error(&reason);
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::FeedbackFlagged { trace_id } => {
                if let Some(id) = trace_id {
                    self.feed
                        .set_delivery(format!("Flagged dictation `{id}` in feedback vault."));
                } else {
                    self.feed
                        .set_delivery("No recorded feedback trace available to flag.".to_owned());
                }
                out.push(DesktopCommand::SyncUi);
            }
            WorkerEvent::ContextObserved {
                active_profile,
                active_repo,
            } => {
                self.active_profile = active_profile;
                self.active_repo = active_repo;
                out.push(DesktopCommand::SyncUi);
            }
        }
        out
    }

    /// Periodic monotonic tick advancing hotkey hold promotion, HUD timers, Meeting clock, and tap retries.
    /// A tap retry is asked for every [`ACCESSIBILITY_RETRY_INTERVAL_NS`] while the tap is down
    /// and no session runs.
    pub fn on_tick(&mut self, now_ns: u64) -> Vec<DesktopCommand> {
        let mut out = self.on_tap_event(RawTapEvent::Tick {
            timestamp_ns: now_ns,
        });
        let mut need_sync = false;

        let hud_before = self.hud_sm.state();
        if let Some(deadline_ns) = self.pending_short_tap_hide_deadline_ns
            && now_ns >= deadline_ns
        {
            self.pending_short_tap_hide_deadline_ns = None;
            if self.active_dictation_id.is_none()
                && !self.daemon_status.meeting.active
                && self.pending_meeting_prompt.is_none()
            {
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            }
        }
        let _ = self.hud_sm.tick(now_ns);
        if self.hud_sm.state() != hud_before {
            need_sync = true;
        }

        if let Some(started_ns) = self.meeting_started_ns
            && self.daemon_status.meeting.active
        {
            let elapsed_secs = now_ns.saturating_sub(started_ns) / 1_000_000_000;
            if elapsed_secs != self.daemon_status.meeting.elapsed_secs {
                self.daemon_status.meeting.elapsed_secs = elapsed_secs;
                need_sync = true;
            }
        }

        if !self.tap_armed
            && !self.is_session_active()
            && now_ns.saturating_sub(self.last_tap_retry_ns) >= ACCESSIBILITY_RETRY_INTERVAL_NS
        {
            self.last_tap_retry_ns = now_ns;
            out.push(DesktopCommand::RetryEventTap);
        }

        if need_sync {
            out.push(DesktopCommand::SyncUi);
        }
        out
    }

    /// Resets `hotkey_sm` to `Idle` if a dictation ends while `HandsFreeActive`.
    pub(super) fn clear_hands_free_hotkey_state(&mut self) {
        if self.hotkey_sm.state() == HotkeyState::HandsFreeActive
            && let Ok(fresh) = HotkeyStateMachine::new(self.hotkey_sm.config())
        {
            self.hotkey_sm = fresh;
        }
    }

    /// Shows `reason` in the feed's delivery line and runtime notice until the next
    /// dictation or meeting starts. An Accessibility fallback notice stays first, since it is
    /// the one the user can act on.
    pub(super) fn show_last_error(&mut self, reason: &str) {
        let error = format!("Last error: {reason}");
        self.feed.set_delivery(error.clone());
        self.daemon_status.notice = Some(match self.trigger_notice() {
            Some(fallback) => format!("{fallback} · {error}"),
            None => error,
        });
        self.refresh_feed_status();
    }

    /// Pushes the status line and whether dictation is active into the transcript feed.
    pub(super) fn refresh_feed_status(&mut self) {
        self.feed.set_status(
            format_status_line(&self.daemon_status, &self.backends),
            self.daemon_status.dictation.is_active(),
        );
    }

    /// Opens a dictation session.
    ///
    /// If one is already active and not yet transcribing, `command_mode` upgrades it to Command
    /// Mode and nothing else changes. Otherwise allocates a session id, moves HUD into `Starting`
    /// warmup (`HudEvent::StartWarmup`) until `WorkerEvent::MicrophoneActive` arrives, and emits
    /// `StartDictation` plus `SyncUi`.
    pub(super) fn start_dictation_transition(
        &mut self,
        command_mode: bool,
        now_ns: u64,
        out: &mut Vec<DesktopCommand>,
    ) {
        self.pending_short_tap_hide_deadline_ns = None;
        if self.meeting_detector.state() == DetectorState::DebouncingStart {
            let _ = self.meeting_detector.poll(&[], Instant::now());
        }
        if let Some(app) = self.pending_meeting_prompt.take() {
            self.meeting_detector.dismiss_prompt(Instant::now());
            out.push(DesktopCommand::NotifyMeetingDetected {
                bundle_id: app.bundle_id,
                app_name: app.display_name,
                active: false,
            });
        }
        if let Some(session_id) = self.active_dictation_id {
            if command_mode && self.daemon_status.dictation != DictationDisplayState::Transcribing {
                self.feed.remove_entry(&format!("live-{session_id}"));
                self.daemon_status.dictation = DictationDisplayState::CommandMode;
                self.feed
                    .set_delivery("Command Mode active — speak rewrite instruction…".to_owned());
                self.refresh_feed_status();
                if self.hud_sm.state() != HudState::Starting || self.hud_sm.has_pending_ready() {
                    let _ = self.hud_sm.handle_event(HudEvent::StartCommandListening {
                        timestamp_ns: now_ns,
                    });
                }
                out.push(DesktopCommand::UpgradeToCommandMode { session_id });
                out.push(DesktopCommand::SyncUi);
            }
            return;
        }
        let session_id = self.next_dictation_id;
        self.next_dictation_id = self.next_dictation_id.saturating_add(1);
        self.active_dictation_id = Some(session_id);
        self.daemon_status.dictation = if command_mode {
            DictationDisplayState::CommandMode
        } else {
            DictationDisplayState::Listening
        };
        self.refresh_trigger_notice();
        self.feed.set_delivery("Opening microphone…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartWarmup {
            timestamp_ns: now_ns,
        });
        out.push(DesktopCommand::StartDictation {
            session_id,
            command_mode,
        });
        out.push(DesktopCommand::SyncUi);
    }

    /// Moves the active session to transcribing and emits `CommitDictation`; no-op when idle.
    pub(super) fn commit_dictation_transition(
        &mut self,
        now_ns: u64,
        out: &mut Vec<DesktopCommand>,
    ) {
        let Some(session_id) = self.active_dictation_id else {
            return;
        };
        if self.daemon_status.dictation == DictationDisplayState::Transcribing {
            return;
        }
        self.daemon_status.dictation = DictationDisplayState::Transcribing;
        self.feed
            .set_delivery("Transcribing locally on Apple Silicon…".to_owned());
        self.refresh_feed_status();
        let _ = self.hud_sm.handle_event(HudEvent::StartProcessing {
            timestamp_ns: now_ns,
        });
        out.push(DesktopCommand::CommitDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }

    /// Ends the active session and emits `CancelDictation`, dropping its live feed entry.
    ///
    /// With no active session it only returns the HUD to idle, unless `defer_hud_hide_for_double_tap`
    /// holds it up for the double-tap window.
    pub(super) fn cancel_dictation_transition(
        &mut self,
        now_ns: u64,
        defer_hud_hide_for_double_tap: bool,
        out: &mut Vec<DesktopCommand>,
    ) {
        let Some(session_id) = self.active_dictation_id.take() else {
            if !defer_hud_hide_for_double_tap {
                self.pending_short_tap_hide_deadline_ns = None;
                let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
            }
            return;
        };
        self.feed.remove_entry(&format!("live-{session_id}"));
        self.daemon_status.dictation = DictationDisplayState::Idle;
        self.refresh_feed_status();
        if defer_hud_hide_for_double_tap {
            // Keep the pill smoothly visible across the double-tap window so Tap 1 -> Tap 2
            // never strobes the HUD off and back on; `on_tick` returns to idle if no Tap 2 arrives.
            self.hud_sm.clear_pending_ready();
            self.pending_short_tap_hide_deadline_ns =
                Some(now_ns.saturating_add(self.hotkey_sm.config().double_tap_window_ns));
        } else {
            self.pending_short_tap_hide_deadline_ns = None;
            let _ = self.hud_sm.handle_event(HudEvent::ReturnToIdle);
        }
        out.push(DesktopCommand::CancelDictation { session_id });
        out.push(DesktopCommand::SyncUi);
    }
}

/// One-line status text: dictation state, hotkey, ASR and cleanup backends (marking fallbacks,
/// and LoRA when attached) and Accessibility.
pub(super) fn format_status_line(status: &DaemonStatus, backends: &RuntimeBackendStatus) -> String {
    let ax_label = match status.permissions.accessibility {
        AccessibilityStatus::Trusted => "Granted",
        AccessibilityStatus::NotTrusted => "Not Granted",
        AccessibilityStatus::TapUnavailable => "Re-toggle in Settings",
    };
    let cleanup_suffix = if backends.lora_adapter.is_some() {
        format!("{} + LoRA", backends.cleanup_backend)
    } else {
        backends.cleanup_backend.clone()
    };
    let fallback = |reason: &Option<String>| if reason.is_some() { " (FALLBACK)" } else { "" };
    format!(
        "Status: {}  •  {}  •  ASR: {}{}  •  Cleanup: {}{}  •  Accessibility: {ax_label}",
        status.dictation.label(),
        status.hotkey.label(),
        backends.asr_flavor.label(),
        fallback(&backends.asr_fallback_reason),
        cleanup_suffix,
        fallback(&backends.cleanup_fallback_reason),
    )
}

/// Returns [`owo_core_xpc::default_models_dir`] when it exists on disk.
#[must_use]
pub fn discover_models_dir() -> Option<PathBuf> {
    owo_core_xpc::default_models_dir().filter(|dir| dir.is_dir())
}
