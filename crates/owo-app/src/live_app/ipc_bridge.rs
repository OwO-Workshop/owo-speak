use super::*;

/// Injectable TCC permission backend so Service RPC permission tools can be tested headlessly.
pub(super) trait PermissionBackend {
    fn microphone_status(&self) -> MicrophoneTccStatus;
    fn request_microphone(&self) -> MicrophoneTccStatus;
    fn accessibility_status(&self) -> AccessibilityStatus;
    fn request_accessibility(&self) -> AccessibilityStatus;
    fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String>;
}

/// Real macOS TCC backend running in-process inside `OwO Speak.app` (`owo-ui`).
pub(super) struct RealPermissionBackend;

impl PermissionBackend for RealPermissionBackend {
    fn microphone_status(&self) -> MicrophoneTccStatus {
        microphone_authorization_status()
    }

    fn request_microphone(&self) -> MicrophoneTccStatus {
        request_microphone_access_prompt()
    }

    fn accessibility_status(&self) -> AccessibilityStatus {
        accessibility_status()
    }

    fn request_accessibility(&self) -> AccessibilityStatus {
        request_accessibility_trust_prompt()
    }

    fn open_system_settings(&self, pane: SystemSettingsPane) -> Result<(), String> {
        open_system_settings_pane(pane).map_err(|err| err.to_string())
    }
}

pub(super) fn dictation_state_slug(state: DictationDisplayState) -> String {
    match state {
        DictationDisplayState::Idle => "idle",
        DictationDisplayState::Listening => "listening",
        DictationDisplayState::Transcribing => "transcribing",
        DictationDisplayState::CommandMode => "command_mode",
    }
    .to_owned()
}

pub(super) fn microphone_status_slug(status: MicrophoneTccStatus) -> String {
    match status {
        MicrophoneTccStatus::NotDetermined => "not_determined",
        MicrophoneTccStatus::Granted => "granted",
        MicrophoneTccStatus::Denied => "denied",
    }
    .to_owned()
}

pub(super) fn accessibility_status_slug(status: AccessibilityStatus) -> String {
    match status {
        AccessibilityStatus::Trusted => "trusted",
        AccessibilityStatus::NotTrusted => "not_trusted",
        AccessibilityStatus::TapUnavailable => "tap_unavailable",
    }
    .to_owned()
}

pub(super) fn audio_capture_status_slug(status: AudioCaptureTccStatus) -> String {
    match status {
        AudioCaptureTccStatus::UnverifiedUntilCapture => "unverified_until_capture",
        AudioCaptureTccStatus::ActiveAudioDetected => "active_audio_detected",
        AudioCaptureTccStatus::SilentZeroDetected => "silent_zero_detected",
    }
    .to_owned()
}

pub(super) fn to_system_settings_pane(pane: ServiceSettingsPane) -> SystemSettingsPane {
    match pane {
        ServiceSettingsPane::Microphone => SystemSettingsPane::Microphone,
        ServiceSettingsPane::Accessibility => SystemSettingsPane::Accessibility,
        ServiceSettingsPane::AudioCapture => SystemSettingsPane::AudioCapture,
        ServiceSettingsPane::Keyboard => SystemSettingsPane::Keyboard,
    }
}

pub(super) fn rpc_ok(data: ServiceRpcResponse) -> ControlResponse<ServiceRpcResponse> {
    ControlResponse::Ok { ok: true, data }
}

pub(super) fn rpc_err(
    code: &str,
    message: impl Into<String>,
) -> ControlResponse<ServiceRpcResponse> {
    ControlResponse::Err {
        ok: false,
        error: ControlErrorBody {
            code: code.to_owned(),
            message: message.into(),
        },
    }
}

/// Preserves `TapUnavailable` when `AXIsProcessTrusted()` is true but the tap died.
pub(super) fn resolve_ax_status(
    coordinator: &LiveDesktopCoordinator,
    perms: &dyn PermissionBackend,
) -> AccessibilityStatus {
    let live_ax = perms.accessibility_status();
    if live_ax == AccessibilityStatus::Trusted
        && coordinator.daemon_status.permissions.accessibility
            == AccessibilityStatus::TapUnavailable
    {
        AccessibilityStatus::TapUnavailable
    } else {
        live_ax
    }
}

/// Opens `pane` as the `permissions.request` fallback when macOS cannot re-raise the TCC prompt.
pub(super) fn open_settings_fallback(
    perms: &dyn PermissionBackend,
    permission: ServicePermissionKind,
    pane: SystemSettingsPane,
    label: &str,
    status: String,
    sync_ui: bool,
) -> (ControlResponse<ServiceRpcResponse>, Vec<DesktopCommand>) {
    match perms.open_system_settings(pane) {
        Ok(()) => (
            rpc_ok(ServiceRpcResponse::PermissionRequest(
                PermissionRequestResponse {
                    permission,
                    action: PermissionRequestAction::OpenedSettings,
                    status,
                },
            )),
            if sync_ui {
                vec![DesktopCommand::SyncUi]
            } else {
                Vec::new()
            },
        ),
        Err(err) => (
            rpc_err(
                "platform_error",
                format!("failed to open {label} System Settings: {err}"),
            ),
            Vec::new(),
        ),
    }
}

/// Executes one Service RPC action in-process against `coordinator` and `perms`.
pub(super) fn handle_service_rpc_request(
    coordinator: &mut LiveDesktopCoordinator,
    request: ServiceRpcRequest,
    now_ns: u64,
    perms: &dyn PermissionBackend,
) -> (ControlResponse<ServiceRpcResponse>, Vec<DesktopCommand>) {
    match request {
        ServiceRpcRequest::DictationStart { command_mode } => {
            let cmds = coordinator.start_dictation_with_mode(command_mode, now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::DictationStop => {
            let cmds = coordinator.stop_dictation(now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::DictationCancel => {
            let cmds = coordinator.cancel_dictation(now_ns);
            let dictation = coordinator.daemon_status().dictation;
            (
                rpc_ok(ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: dictation.is_active(),
                    state: dictation_state_slug(dictation),
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingStart => {
            let cmds = coordinator.start_meeting(now_ns);
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingStop => {
            let cmds = coordinator.stop_meeting();
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::MeetingDismissPrompt => {
            let cmds = coordinator.dismiss_meeting_prompt(Instant::now());
            let meeting = coordinator.daemon_status().meeting;
            (
                rpc_ok(ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: meeting.active,
                    elapsed_secs: meeting.elapsed_secs,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::TranscriptCopyLast => {
            if !coordinator.daemon_status().has_last_transcript
                && coordinator.feed.latest_text().is_none()
            {
                return (
                    rpc_err("not_found", "no transcript available to copy"),
                    Vec::new(),
                );
            }
            let record_id = coordinator.last_transcript_id().map(ToOwned::to_owned);
            let cmds = coordinator.copy_last_transcript();
            (
                rpc_ok(ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                    copied: true,
                    record_id,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::TranscriptFlagLast => {
            if !coordinator.daemon_status().feedback_enabled {
                return (
                    rpc_err("disabled", "feedback vault is disabled in speak.toml"),
                    Vec::new(),
                );
            }
            if !coordinator.daemon_status().has_last_transcript {
                return (
                    rpc_err("not_found", "no dictation available to flag"),
                    Vec::new(),
                );
            }
            let trace_id = coordinator.last_transcript_id().map(ToOwned::to_owned);
            let cmds = coordinator.flag_last_dictation();
            (
                rpc_ok(ServiceRpcResponse::TranscriptFlag(TranscriptFlagResponse {
                    flagged: true,
                    trace_id,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::PermissionsStatus => {
            let mic = perms.microphone_status();
            let ax = resolve_ax_status(coordinator, perms);
            coordinator.daemon_status.permissions.microphone = mic;
            coordinator.daemon_status.permissions.accessibility = ax;
            let audio_capture = coordinator.daemon_status.permissions.audio_capture;
            (
                rpc_ok(ServiceRpcResponse::PermissionsStatus(
                    PermissionsStatusResponse {
                        microphone: microphone_status_slug(mic),
                        accessibility: accessibility_status_slug(ax),
                        audio_capture: audio_capture_status_slug(audio_capture),
                    },
                )),
                vec![DesktopCommand::SyncUi],
            )
        }
        ServiceRpcRequest::PermissionsRequest { permission } => match permission {
            ServicePermissionKind::Microphone => {
                let current = perms.microphone_status();
                coordinator.daemon_status.permissions.microphone = current;
                match current {
                    MicrophoneTccStatus::Granted => (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: microphone_status_slug(current),
                            },
                        )),
                        vec![DesktopCommand::SyncUi],
                    ),
                    MicrophoneTccStatus::NotDetermined => {
                        let after = perms.request_microphone();
                        coordinator.daemon_status.permissions.microphone = after;
                        (
                            rpc_ok(ServiceRpcResponse::PermissionRequest(
                                PermissionRequestResponse {
                                    permission,
                                    action: PermissionRequestAction::Prompted,
                                    status: microphone_status_slug(after),
                                },
                            )),
                            vec![DesktopCommand::SyncUi],
                        )
                    }
                    MicrophoneTccStatus::Denied => open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::Microphone,
                        "Microphone",
                        microphone_status_slug(current),
                        true,
                    ),
                }
            }
            ServicePermissionKind::Accessibility => {
                let current = resolve_ax_status(coordinator, perms);
                coordinator.daemon_status.permissions.accessibility = current;
                match current {
                    AccessibilityStatus::Trusted => (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: accessibility_status_slug(current),
                            },
                        )),
                        vec![DesktopCommand::SyncUi],
                    ),
                    AccessibilityStatus::NotTrusted => {
                        let after = perms.request_accessibility();
                        coordinator.daemon_status.permissions.accessibility = after;
                        (
                            rpc_ok(ServiceRpcResponse::PermissionRequest(
                                PermissionRequestResponse {
                                    permission,
                                    action: PermissionRequestAction::Prompted,
                                    status: accessibility_status_slug(after),
                                },
                            )),
                            vec![DesktopCommand::SyncUi],
                        )
                    }
                    AccessibilityStatus::TapUnavailable => open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::Accessibility,
                        "Accessibility",
                        accessibility_status_slug(current),
                        true,
                    ),
                }
            }
            ServicePermissionKind::AudioCapture => {
                let current = coordinator.daemon_status.permissions.audio_capture;
                if current == AudioCaptureTccStatus::ActiveAudioDetected {
                    (
                        rpc_ok(ServiceRpcResponse::PermissionRequest(
                            PermissionRequestResponse {
                                permission,
                                action: PermissionRequestAction::AlreadyGranted,
                                status: audio_capture_status_slug(current),
                            },
                        )),
                        Vec::new(),
                    )
                } else {
                    open_settings_fallback(
                        perms,
                        permission,
                        SystemSettingsPane::AudioCapture,
                        "System Audio",
                        audio_capture_status_slug(current),
                        false,
                    )
                }
            }
        },
        ServiceRpcRequest::PermissionsOpenSettings { permission } => {
            let pane = to_system_settings_pane(permission);
            match perms.open_system_settings(pane) {
                Ok(()) => (
                    rpc_ok(ServiceRpcResponse::PermissionOpenSettings(
                        PermissionOpenSettingsResponse {
                            permission,
                            opened: true,
                        },
                    )),
                    Vec::new(),
                ),
                Err(err) => (
                    rpc_err(
                        "platform_error",
                        format!("failed to open System Settings pane: {err}"),
                    ),
                    Vec::new(),
                ),
            }
        }
        ServiceRpcRequest::ThemeSet { preset } => {
            let trimmed = preset.trim();
            match UnifiedTheme::builtin_preset(trimmed) {
                Some(resolved) => {
                    let canonical = resolved.preset_id;
                    (
                        rpc_ok(ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                            preset: canonical.clone(),
                            applied: true,
                        })),
                        vec![DesktopCommand::ApplyTheme { preset: canonical }],
                    )
                }
                None => (
                    rpc_err(
                        "invalid_preset",
                        format!("unknown theme preset `{trimmed}`"),
                    ),
                    Vec::new(),
                ),
            }
        }
        ServiceRpcRequest::ConfigReload { file, blake3: _ } => {
            let canonical = file.trim().to_owned();
            if canonical == "speak.toml" || canonical == "owo.toml" {
                (
                    rpc_ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                        file: canonical.clone(),
                        reloaded: true,
                    })),
                    vec![DesktopCommand::ReloadConfig { file: canonical }],
                )
            } else {
                (
                    rpc_ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                        file: canonical,
                        reloaded: false,
                    })),
                    Vec::new(),
                )
            }
        }
        ServiceRpcRequest::UpdateDrain {
            target_version: _,
            deadline_ms: _,
            force,
        } => {
            let busy_reason = if coordinator.daemon_status().meeting.active {
                Some("active_meeting".to_owned())
            } else if coordinator.daemon_status().dictation.is_active() {
                Some("active_dictation".to_owned())
            } else {
                None
            };
            if busy_reason.is_some() && !force {
                return (
                    rpc_ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                        ready: false,
                        flushed: false,
                        exiting: false,
                        busy_reason,
                    })),
                    Vec::new(),
                );
            }
            let mut cmds = Vec::new();
            if coordinator.daemon_status().dictation.is_active() {
                cmds.extend(coordinator.stop_dictation(now_ns));
            }
            if coordinator.daemon_status().meeting.active {
                cmds.extend(coordinator.stop_meeting());
            }
            cmds.push(DesktopCommand::DrainAndExit);
            (
                rpc_ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                    ready: true,
                    flushed: true,
                    exiting: true,
                    busy_reason: None,
                })),
                cmds,
            )
        }
        ServiceRpcRequest::OwodStatus { connected } => (
            rpc_ok(ServiceRpcResponse::OwodStatus(OwodStatusResponse {
                connected,
            })),
            vec![DesktopCommand::SetOwodConnected(connected)],
        ),
        ServiceRpcRequest::LifecycleCloseWindows { surface, all } => {
            let targets_speak =
                all == Some(true) || surface.as_deref() == Some(crate::abilities::SPEAK_SERVICE_ID);
            let (closed_count, cmds) = if targets_speak {
                coordinator.dismiss_hud()
            } else {
                (0, Vec::new())
            };
            (
                rpc_ok(ServiceRpcResponse::LifecycleCloseWindows(
                    LifecycleCloseWindowsRpcResponse {
                        closed_count,
                        hidden: targets_speak.then_some(true),
                    },
                )),
                cmds,
            )
        }
        ServiceRpcRequest::LifecycleQuit {
            reason: _,
            deadline_ms: _,
        } => {
            let mut cmds = Vec::new();
            if coordinator.daemon_status().dictation.is_active() {
                cmds.extend(coordinator.stop_dictation(now_ns));
            }
            if coordinator.daemon_status().meeting.active {
                cmds.extend(coordinator.stop_meeting());
            }
            cmds.push(DesktopCommand::DrainAndExit);
            (
                rpc_ok(ServiceRpcResponse::LifecycleQuit(
                    LifecycleQuitRpcResponse {
                        accepted: true,
                        exiting: true,
                    },
                )),
                cmds,
            )
        }
    }
}

/// Manages the isolated sibling `owo-speak control-socket serve` helper process so `owo-ui`
/// itself retains zero `_socket`/`_connect` symbols (`audit-zero-net.sh`) while serving the
/// `0600` `control.sock` Service RPC & query socket whenever enabled in `~/.config/owo/speak.toml`.
pub(super) struct ControlSocketHelper {
    /// The running helper process; `None` when not started.
    pub(super) child: Option<Child>,
    /// Last state sent, to skip duplicate updates.
    pub(super) last_sent_state: Option<ControlLiveState>,
    /// Active dictation session currently owning the `control.sock` live transcript stream
    /// (`None` during Command Mode, Meeting Mode, or idle).
    pub(super) live_dictation_session_id: Option<u64>,
    /// Incoming Service RPC requests read from helper stdout.
    pub(super) rpc_rx: Option<mpsc::Receiver<ControlPipeRpcRequest>>,
    /// Background thread reading JSONL RPC requests from helper stdout.
    pub(super) stdout_reader: Option<JoinHandle<()>>,
}

impl ControlSocketHelper {
    /// Creates a helper with nothing running.
    pub(super) fn new() -> Self {
        Self {
            child: None,
            last_sent_state: None,
            live_dictation_session_id: None,
            rpc_rx: None,
            stdout_reader: None,
        }
    }

    /// Starts the helper unless it is already running. A failed launch is logged and leaves it stopped.
    pub(super) fn start(&mut self) {
        if let Some(child) = self.child.as_mut()
            && matches!(child.try_wait(), Ok(None))
        {
            return;
        }
        self.stop();

        let Some(helper_bin) = resolve_sibling_owo_speak_bin() else {
            crate::logging::log_warn(
                "speak::ipc_bridge",
                "control_socket.helper_missing",
                "sibling owo-speak helper missing next to executable; skipping control.sock helper launch",
            );
            return;
        };
        match Command::new(&helper_bin)
            .args(["control-socket", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    let (tx, rx) = mpsc::sync_channel::<ControlPipeRpcRequest>(32);
                    match thread::Builder::new()
                        .name("owo-ctrl-rpc-in".to_owned())
                        .spawn(move || {
                            let mut reader = BufReader::new(stdout);
                            let mut buf = Vec::new();
                            let max_line = MAX_CONTROL_REQUEST_BYTES.saturating_add(2);
                            loop {
                                buf.clear();
                                match reader.by_ref().take(max_line as u64).read_until(b'\n', &mut buf) {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {
                                        if buf.len() <= MAX_CONTROL_REQUEST_BYTES
                                            && let Ok(text) = std::str::from_utf8(&buf)
                                        {
                                            let trimmed = text.trim();
                                            if !trimmed.is_empty() {
                                                match serde_json::from_str::<ControlPipeRpcRequest>(trimmed) {
                                                    Ok(req) => {
                                                        if tx.try_send(req).is_err() {
                                                            crate::logging::log_warn(
                                                                "speak::ipc_bridge",
                                                                "control_socket.rpc_dropped",
                                                                "dropped incoming control.sock RPC request (queue full or closed)",
                                                            );
                                                        }
                                                    }
                                                    Err(err) => {
                                                        crate::logging::log_warn(
                                                            "speak::ipc_bridge",
                                                            "control_socket.rpc_malformed",
                                                            format!("malformed control.sock RPC pipe line dropped: {err}"),
                                                        );
                                                    }
                                                }
                                            }
                                        } else {
                                            while buf.last() != Some(&b'\n') {
                                                buf.clear();
                                                match reader.by_ref().take(4096).read_until(b'\n', &mut buf) {
                                                    Ok(0) | Err(_) => break,
                                                    Ok(_) => {}
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }) {
                        Ok(handle) => {
                            self.rpc_rx = Some(rx);
                            self.stdout_reader = Some(handle);
                        }
                        Err(err) => {
                            crate::logging::log_warn(
                                "speak::ipc_bridge",
                                "control_socket.reader_spawn_failed",
                                format!("failed to spawn control.sock RPC reader thread: {err}"),
                            );
                        }
                    }
                }
                self.child = Some(child);
                self.last_sent_state = None;
            }
            Err(err) => {
                crate::logging::log_error(
                    "speak::ipc_bridge",
                    "control_socket.helper_launch_failed",
                    format!("failed to launch control-socket helper: {err}"),
                );
            }
        }
    }

    /// Drains any pending Service RPC requests received from `owo-speak control-socket serve`,
    /// returning `(requests, pipe_disconnected)`.
    pub(super) fn drain_rpc_requests(&mut self) -> (Vec<ControlPipeRpcRequest>, bool) {
        let mut out = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = self.rpc_rx.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(req) => out.push(req),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        if disconnected {
            self.rpc_rx = None;
        }
        (out, disconnected)
    }

    /// Sends a Service RPC response back to `owo-speak control-socket serve` over stdin.
    pub(super) fn send_rpc_response(
        &mut self,
        id: u64,
        response: ControlResponse<ServiceRpcResponse>,
    ) {
        if !self.send_pipe_message(&ControlPipeMessage::RpcResponse { id, response }) {
            crate::logging::log_warn(
                "speak::ipc_bridge",
                "control_socket.rpc_response_failed",
                format!("failed to deliver control-socket RPC response id={id}"),
            );
        }
    }

    /// Sends `state` to the helper unless it equals the last one sent.
    pub(super) fn sync_state(&mut self, state: ControlLiveState) {
        if self.last_sent_state.as_ref() == Some(&state) {
            return;
        }
        let msg = ControlPipeMessage::StateUpdate {
            timestamp_unix_ms: now_unix_ms(),
            state: state.clone(),
        };
        if self.send_pipe_message(&msg) {
            self.last_sent_state = Some(state);
        }
    }

    /// Sends `event` to the helper; a missing or broken pipe drops it.
    pub(super) fn send_event(&mut self, event: ControlEvent) {
        if !self.send_pipe_message(&ControlPipeMessage::Event { event }) {
            crate::logging::log_warn(
                "speak::ipc_bridge",
                "control_socket.event_delivery_failed",
                "failed to deliver control-socket event",
            );
        }
    }

    /// Updates the in-memory live transcript session metadata on `control.sock`.
    pub(super) fn set_live_session(
        &mut self,
        mode: LiveSessionMode,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        if mode == LiveSessionMode::Meeting {
            self.live_dictation_session_id = None;
        }
        if !self.send_pipe_message(&ControlPipeMessage::LiveSession {
            mode,
            record_id,
            clear_entries,
        }) {
            crate::logging::log_warn(
                "speak::ipc_bridge",
                "control_socket.live_session_delivery_failed",
                "failed to deliver control-socket live session update",
            );
        }
    }

    /// Marks `session_id` as the active non-command-mode dictation owner of the live stream.
    pub(super) fn begin_live_dictation(&mut self, session_id: u64) {
        self.live_dictation_session_id = Some(session_id);
        self.set_live_session(LiveSessionMode::Dictation, None, true);
    }

    /// Releases live dictation ownership for `session_id` if it is still the active owner.
    pub(super) fn end_live_dictation(
        &mut self,
        session_id: u64,
        record_id: Option<String>,
        clear_entries: bool,
    ) {
        if self.live_dictation_session_id == Some(session_id) {
            self.live_dictation_session_id = None;
            self.set_live_session(LiveSessionMode::Idle, record_id, clear_entries);
        }
    }

    /// Appends a live dictation turn only when `session_id` owns the live dictation stream.
    pub(super) fn push_live_dictation_turn(
        &mut self,
        session_id: u64,
        timestamp_ms: u64,
        text: &str,
        is_final: bool,
    ) {
        if self.live_dictation_session_id == Some(session_id) && !text.trim().is_empty() {
            self.push_live_transcript(timestamp_ms, SpeakerLabel::Me, text, is_final);
        }
    }

    /// Appends one bounded live partial or finalized transcript turn to `control.sock`.
    pub(super) fn push_live_transcript(
        &mut self,
        timestamp_ms: u64,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
    ) {
        let bounded = truncate_live_text(text, MAX_LIVE_ENTRY_TEXT_BYTES);
        if !self.send_pipe_message(&ControlPipeMessage::LiveTranscript {
            timestamp_ms,
            speaker,
            text: bounded,
            is_final,
        }) {
            crate::logging::log_warn(
                "speak::ipc_bridge",
                "control_socket.live_transcript_delivery_failed",
                "failed to deliver control-socket live transcript turn",
            );
        }
    }

    /// Writes `msg` as one JSON line to the helper's stdin. Returns `false` when there is no
    /// helper or the write fails.
    pub(super) fn send_pipe_message(&mut self, msg: &ControlPipeMessage) -> bool {
        let Some(child) = self.child.as_mut() else {
            return false;
        };
        let Some(stdin) = child.stdin.as_mut() else {
            return false;
        };
        let Ok(encoded) = serde_json::to_string(msg) else {
            return false;
        };
        let mut line = Zeroizing::new(encoded);
        line.push('\n');
        stdin.write_all(line.as_bytes()).is_ok() && stdin.flush().is_ok()
    }

    /// Stops the helper: closes its stdin so it exits, waits up to 500 ms, then kills it.
    pub(super) fn stop(&mut self) {
        self.live_dictation_session_id = None;
        self.last_sent_state = None;
        self.rpc_rx = None;
        if let Some(mut child) = self.child.take() {
            // Closing stdin is the EOF `owo-speak control-socket serve` waits for to drop its
            // `ControlSocketHandle`, which unlinks `control.sock`.
            drop(child.stdin.take());
            let mut exited = false;
            let deadline = Instant::now() + Duration::from_millis(500);
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    exited = true;
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            if !exited {
                if let Err(err) = child.kill() {
                    crate::logging::log_warn(
                        "speak::ipc_bridge",
                        "control_socket.helper_kill_failed",
                        format!("killing the control.sock helper failed: {err}"),
                    );
                }
                if let Err(err) = child.wait() {
                    crate::logging::log_warn(
                        "speak::ipc_bridge",
                        "control_socket.helper_reap_failed",
                        format!("reaping the control.sock helper failed: {err}"),
                    );
                }
            }
        }
        if let Some(handle) = self.stdout_reader.take()
            && handle.join().is_err()
        {
            crate::logging::log_error(
                "speak::ipc_bridge",
                "control_socket.rpc_reader_panicked",
                "control.sock RPC reader thread panicked",
            );
        }
    }
}

impl Drop for ControlSocketHelper {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Resolves the internal `owo-speak` helper strictly as a regular non-symlink sibling of `exe_path` (no `$PATH` fallback).
pub(super) fn resolve_sibling_owo_speak_bin_for_exe(exe_path: &Path) -> Option<PathBuf> {
    let sibling = exe_path.parent()?.join("owo-speak");
    let is_regular = std::fs::symlink_metadata(&sibling)
        .ok()
        .is_some_and(|m| m.file_type().is_file());
    is_regular.then_some(sibling)
}

/// Resolves the internal `owo-speak` helper strictly as a sibling of the current executable.
pub(super) fn resolve_sibling_owo_speak_bin() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    resolve_sibling_owo_speak_bin_for_exe(&exe)
}

/// Maximum time (`5 s`) to wait for an in-flight dictation or meeting session to finish draining
/// before forcing teardown on Quit/Restart (avoids blocking the main RunLoop while the worker runs
/// `DispatchQueue::main().exec_sync`).
pub(super) const EXIT_DRAIN_TIMEOUT_NS: u64 = 5_000_000_000;

/// Pending graceful exit state tracked across main-thread ticks while an active session drains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PendingExit {
    pub(super) restart: bool,
    pub(super) deadline_ns: u64,
}

impl PendingExit {
    /// Records a quit or restart request; an explicit quit (`restart == false`, e.g. `UpdateDrain`)
    /// always takes precedence over a pending restart.
    pub(super) fn merge(current: Option<Self>, restart: bool, now_ns: u64) -> Self {
        let deadline_ns = current
            .map(|p| p.deadline_ns)
            .unwrap_or_else(|| now_ns.saturating_add(EXIT_DRAIN_TIMEOUT_NS));
        let effective_restart = match current {
            Some(p) if !p.restart => false,
            _ => restart,
        };
        Self {
            restart: effective_restart,
            deadline_ns,
        }
    }

    /// Returns `true` once all active sessions have finished draining or the drain deadline elapsed.
    pub(super) const fn ready_to_terminate(self, session_active: bool, now_ns: u64) -> bool {
        !session_active || now_ns >= self.deadline_ns
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    struct StaticPermissionBackend;

    impl PermissionBackend for StaticPermissionBackend {
        fn microphone_status(&self) -> MicrophoneTccStatus {
            MicrophoneTccStatus::Granted
        }
        fn request_microphone(&self) -> MicrophoneTccStatus {
            MicrophoneTccStatus::Granted
        }
        fn accessibility_status(&self) -> AccessibilityStatus {
            AccessibilityStatus::Trusted
        }
        fn request_accessibility(&self) -> AccessibilityStatus {
            AccessibilityStatus::Trusted
        }
        fn open_system_settings(&self, _pane: SystemSettingsPane) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn service_rpc_lifecycle_close_windows_and_quit_dispatch_expected_commands() -> AppResult<()> {
        let mut coord = LiveDesktopCoordinator::new(
            &UiHostConfig::default(),
            true,
            AccessibilityStatus::Trusted,
        )?;
        let perms = StaticPermissionBackend;
        assert_eq!(coord.hud_state(), HudState::Resting);

        let (other_resp, other_cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::LifecycleCloseWindows {
                surface: Some("mux".to_owned()),
                all: None,
            },
            1_000,
            &perms,
        );
        assert_eq!(
            other_resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::LifecycleCloseWindows(LifecycleCloseWindowsRpcResponse {
                    closed_count: 0,
                    hidden: None,
                }),
            }
        );
        assert!(other_cmds.is_empty());
        assert_eq!(coord.hud_state(), HudState::Resting);

        let (close_resp, close_cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::LifecycleCloseWindows {
                surface: None,
                all: Some(true),
            },
            2_000,
            &perms,
        );
        assert_eq!(
            close_resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::LifecycleCloseWindows(LifecycleCloseWindowsRpcResponse {
                    closed_count: 1,
                    hidden: Some(true),
                }),
            }
        );
        assert_eq!(close_cmds, vec![DesktopCommand::SyncUi]);
        assert_eq!(coord.hud_state(), HudState::Hidden);

        let (second_resp, second_cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::LifecycleCloseWindows {
                surface: Some("speak".to_owned()),
                all: Some(false),
            },
            3_000,
            &perms,
        );
        assert_eq!(
            second_resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::LifecycleCloseWindows(LifecycleCloseWindowsRpcResponse {
                    closed_count: 0,
                    hidden: Some(true),
                }),
            }
        );
        assert!(second_cmds.is_empty());

        let _ = coord.start_dictation(4_000);
        let (quit_resp, quit_cmds) = handle_service_rpc_request(
            &mut coord,
            ServiceRpcRequest::LifecycleQuit {
                reason: Some("fleet_quit".to_owned()),
                deadline_ms: Some(5_000),
            },
            5_000,
            &perms,
        );
        assert_eq!(
            quit_resp,
            ControlResponse::Ok {
                ok: true,
                data: ServiceRpcResponse::LifecycleQuit(LifecycleQuitRpcResponse {
                    accepted: true,
                    exiting: true,
                }),
            }
        );
        assert!(
            quit_cmds
                .iter()
                .any(|c| matches!(c, DesktopCommand::CommitDictation { .. }))
        );
        assert_eq!(quit_cmds.last(), Some(&DesktopCommand::DrainAndExit));
        Ok(())
    }
}
