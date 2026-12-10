//! Integration and unit tests for the outbound `owod.sock` (`owo-ctl/v1`) client inside
//! `owo-speak control-socket serve`.

use std::fs::{self, Permissions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use owo_app::owod_client::{
    ConfigHashTracker, OwodClientConfig, OwodClientHandle, OwodClientState, SPEAK_SERVICE_ID,
    SPEAK_STATE_KEY, build_metadata_event, build_speak_ability_manifest, build_state_publish,
    is_security_halt_error, readiness_from_live_state, summary_state_from_live_state,
};
use owo_ctl::{
    BackoffConfig, CAPABILITY_LIFECYCLE, ConfigChangedParams, CtlError, CtlServerSession,
    CtlUnixListener, Envelope, ErrorCode, EventEmitParams, HealthReportParams, HelloSnapshot,
    HubDrainingParams, HubDrainingReason, HubHandoffMode, LifecycleCloseWindowsParams,
    LifecycleCloseWindowsResult, LifecycleQuitParams, LifecycleQuitResult, MAX_FRAME_BYTES,
    MIN_PROTOCOL_VERSION, PROTOCOL_NAME, PROTOCOL_VERSION, PeerAuthPolicy, ProtocolVersion,
    ReadinessState, RegisterParams, RegisterResult, ServerConfig, ServiceHealthStatus,
    StatePublishParams, SummaryState, ThemePreset, ThemeSetParams, UpdateDrainParams,
    UpdateDrainResult, UpdatePrepareParams, UpdatePrepareResult, UpdateReadinessParams,
    darwin_user_temp_dir, read_frame, write_frame,
};
use owo_store::{
    ConfigReloadResponse, ControlEvent, ControlLiveState, ControlPipeMessage,
    LifecycleCloseWindowsRpcResponse, LifecycleQuitRpcResponse, LiveSessionMode, ServiceRpcHandler,
    ServiceRpcRequest, ServiceRpcResponse, ThemeSetResponse, UpdateDrainRpcResponse,
};
use serde_json::{Map, Value};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Creates a short `0700` directory under macOS's per-user temp dir so `sun_path` stays well
/// below `MAX_SUN_PATH_BYTES` (103 B) without touching `/tmp`.
struct ShortTempDir {
    path: PathBuf,
}

impl ShortTempDir {
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = darwin_user_temp_dir().ok_or("darwin user temp dir unavailable")?;
        let unique = format!("os-{tag}-{}", std::process::id());
        let path = base.join(unique);
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        fs::set_permissions(&path, Permissions::from_mode(0o700))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ShortTempDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path) {
            eprintln!("cleanup ShortTempDir failed: {err}");
        }
    }
}

fn to_map<T: serde::Serialize>(val: &T) -> Result<Map<String, Value>, Box<dyn std::error::Error>> {
    match serde_json::to_value(val)? {
        Value::Object(m) => Ok(m),
        _ => Err("expected JSON object".into()),
    }
}

fn accept_hello_and_register(
    listener: &CtlUnixListener,
) -> Result<
    (
        CtlServerSession<std::os::unix::net::UnixStream>,
        RegisterParams,
    ),
    Box<dyn std::error::Error>,
> {
    let (stream, peer) = listener.accept_verified()?;
    let mut session = CtlServerSession::new(stream, peer);
    let server_cfg = ServerConfig::default();
    let snapshot = HelloSnapshot {
        theme_preset: ThemePreset::OwoBrass,
        config_rev: 1,
    };
    let hello = session.accept_hello(&server_cfg, "ses_0123456789abcdef".to_owned(), snapshot)?;
    assert_eq!(hello.client.service_id.as_deref(), Some(SPEAK_SERVICE_ID));
    assert!(
        hello.capabilities.iter().any(|c| c == CAPABILITY_LIFECYCLE),
        "hello.capabilities must advertise '{CAPABILITY_LIFECYCLE}', got {:?}",
        hello.capabilities
    );

    let env = session.recv_envelope()?;
    let (reg_id, reg_params) = match env {
        Envelope::Req { id, method, params } => {
            assert_eq!(method, "register");
            let parsed: RegisterParams = serde_json::from_value(Value::Object(params))?;
            parsed.validate()?;
            (id, parsed)
        }
        other => return Err(format!("expected register req, got {other:?}").into()),
    };

    let reg_res = RegisterResult {
        registered: true,
        service_id: SPEAK_SERVICE_ID.to_owned(),
        registry_rev: 1,
    };
    session.send_response_ok(reg_id, to_map(&reg_res)?)?;
    Ok((session, reg_params))
}

fn recv_notify_matching(
    session: &mut CtlServerSession<std::os::unix::net::UnixStream>,
    expected_method: &str,
) -> Result<Map<String, Value>, Box<dyn std::error::Error>> {
    for _ in 0..16 {
        match session.recv_envelope()? {
            Envelope::Notify { method, params, .. } if method == expected_method => {
                return Ok(params);
            }
            Envelope::Notify { .. } | Envelope::Ping { .. } | Envelope::Pong { .. } => continue,
            other => {
                return Err(format!(
                    "unexpected envelope while awaiting notify '{expected_method}': {other:?}"
                )
                .into());
            }
        }
    }
    Err(format!("did not receive notify '{expected_method}' within 16 frames").into())
}

fn wait_for_state(handle: &OwodClientHandle, target: OwodClientState) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if handle.state() == target {
            return true;
        }
        thread::sleep(Duration::from_millis(10));
    }
    handle.state() == target
}

#[test]
fn hello_register_health_and_event_emit_round_trip() -> TestResult {
    let dir = ShortTempDir::new("rt")?;
    let sock_path = dir.path().join("owod.sock");
    let direct_sock = dir.path().join("control.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);
    let expected_direct = direct_sock.to_string_lossy().into_owned();

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, reg) = accept_hello_and_register(&listener)?;
            assert_eq!(reg.service_id, SPEAK_SERVICE_ID);
            assert_eq!(
                reg.direct_socket_path.as_deref(),
                Some(expected_direct.as_str())
            );
            assert!(!reg.abilities.commands.is_empty());
            assert!(!reg.abilities.events.is_empty());
            assert!(!reg.abilities.surfaces.is_empty());

            let health_params = recv_notify_matching(&mut session, "health.report")?;
            let health: HealthReportParams = serde_json::from_value(Value::Object(health_params))?;
            assert_eq!(health.service_id, SPEAK_SERVICE_ID);
            assert_eq!(health.status, ServiceHealthStatus::Healthy);

            let readiness_params = recv_notify_matching(&mut session, "update.readiness")?;
            let readiness: UpdateReadinessParams =
                serde_json::from_value(Value::Object(readiness_params))?;
            assert_eq!(readiness.readiness, ReadinessState::Ready);

            let event_params = recv_notify_matching(&mut session, "event.emit")?;
            let emit: EventEmitParams = serde_json::from_value(Value::Object(event_params))?;
            emit.validate()?;
            assert_eq!(emit.source_service, SPEAK_SERVICE_ID);
            assert_eq!(emit.topic, "speak.dictation.committed");
            assert_eq!(
                emit.payload.get("record_id").and_then(Value::as_str),
                Some("rec-42")
            );
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        direct_socket_path: Some(direct_sock),
        heartbeat_interval: Duration::from_secs(60),
        ..OwodClientConfig::default()
    })?;

    assert!(wait_for_state(&client, OwodClientState::Connected));

    client.on_pipe_message(&ControlPipeMessage::Event {
        event: ControlEvent::DictationCommitted {
            timestamp_unix_ms: 1_700_000_000_000,
            record_id: Some("rec-42".to_owned()),
            active_profile: Some("ide_code".to_owned()),
        },
    });

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    if let Err(msg) = server_res {
        return Err(msg.into());
    }
    client.shutdown();
    server_thread.join().map_err(|_| "server thread panicked")?;
    Ok(())
}

#[test]
fn theme_config_dedup_and_update_lifecycle() -> TestResult {
    let dir = ShortTempDir::new("lc")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let recorded_rpcs: Arc<Mutex<Vec<ServiceRpcRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let rpcs_for_cb = Arc::clone(&recorded_rpcs);
    let rpc_handler: ServiceRpcHandler = Arc::new(move |req| {
        if let Ok(mut list) = rpcs_for_cb.lock() {
            list.push(req.clone());
        }
        match req {
            ServiceRpcRequest::ThemeSet { preset } => {
                Ok(ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                    preset,
                    applied: true,
                }))
            }
            ServiceRpcRequest::ConfigReload { file, .. } => {
                Ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                    file,
                    reloaded: true,
                }))
            }
            ServiceRpcRequest::UpdateDrain { .. } => {
                Ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                    ready: true,
                    flushed: true,
                    exiting: true,
                    busy_reason: None,
                }))
            }
            _ => Err(owo_store::ControlErrorBody {
                code: "unsupported".to_owned(),
                message: "unexpected rpc in test".to_owned(),
            }),
        }
    });

    let (ready_busy_tx, ready_busy_rx) = mpsc::sync_channel::<()>(1);
    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, _reg) = accept_hello_and_register(&listener)?;
            let _ = recv_notify_matching(&mut session, "health.report")?;
            let _ = recv_notify_matching(&mut session, "update.readiness")?;

            let theme = ThemeSetParams {
                preset: ThemePreset::Nord,
                follow_system: None,
                accent_hex: None,
                generation: Some(2),
                blake3: None,
            };
            session.send_notify(
                "theme.set",
                Some(1),
                Some(1_700_000_000_001),
                to_map(&theme)?,
            )?;

            let digest = "a".repeat(64);
            let cfg_changed = ConfigChangedParams {
                file: "speak.toml".to_owned(),
                generation: 1,
                blake3: digest.clone(),
                changed_keys: vec!["trigger".to_owned()],
            };
            session.send_notify(
                "config.changed",
                Some(2),
                Some(1_700_000_000_002),
                to_map(&cfg_changed)?,
            )?;
            session.send_notify(
                "config.changed",
                Some(3),
                Some(1_700_000_000_003),
                to_map(&cfg_changed)?,
            )?;

            ready_busy_tx.send(())?;

            let busy_readiness = recv_notify_matching(&mut session, "update.readiness")?;
            let parsed_busy: UpdateReadinessParams =
                serde_json::from_value(Value::Object(busy_readiness))?;
            assert_eq!(parsed_busy.readiness, ReadinessState::Busy);
            assert_eq!(parsed_busy.busy_reason.as_deref(), Some("active_dictation"));

            let prep_id = session.send_request(
                "update.prepare",
                to_map(&UpdatePrepareParams {
                    target_version: "0.4.0".to_owned(),
                    force: Some(false),
                })?,
            )?;
            let prep_res: UpdatePrepareResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == prep_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("unexpected envelope: {other:?}").into()),
                }
            };
            assert!(!prep_res.ready);
            assert_eq!(prep_res.busy_reason.as_deref(), Some("active_dictation"));

            let force_prep_id = session.send_request(
                "update.prepare",
                to_map(&UpdatePrepareParams {
                    target_version: "0.4.0".to_owned(),
                    force: Some(true),
                })?,
            )?;
            let force_prep_res: UpdatePrepareResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == force_prep_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("unexpected envelope: {other:?}").into()),
                }
            };
            assert!(force_prep_res.ready);

            let drain_id = session.send_request(
                "update.drain",
                to_map(&UpdateDrainParams {
                    target_version: "0.4.0".to_owned(),
                    deadline_ms: Some(5_000),
                    timeout_ms: None,
                    force: Some(true),
                })?,
            )?;
            let drain_res: UpdateDrainResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == drain_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("unexpected envelope: {other:?}").into()),
                }
            };
            assert!(drain_res.ready);
            assert_eq!(drain_res.flushed, Some(true));
            assert_eq!(drain_res.exiting, Some(true));
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        heartbeat_interval: Duration::from_secs(60),
        rpc_handler: Some(rpc_handler),
        ..OwodClientConfig::default()
    })?;

    ready_busy_rx.recv_timeout(Duration::from_secs(5))?;
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_004,
        state: ControlLiveState {
            live_state: Some("listening".to_owned()),
            ..ControlLiveState::default()
        },
    });

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    if let Err(msg) = server_res {
        return Err(msg.into());
    }
    assert!(wait_for_state(&client, OwodClientState::Draining));

    let rpcs = recorded_rpcs.lock().map_err(|_| "lock poisoned")?;
    let theme_count = rpcs
        .iter()
        .filter(|r| matches!(r, ServiceRpcRequest::ThemeSet { preset } if preset == "nord"))
        .count();
    let config_count = rpcs
        .iter()
        .filter(
            |r| matches!(r, ServiceRpcRequest::ConfigReload { file, .. } if file == "speak.toml"),
        )
        .count();
    let drain_count = rpcs
        .iter()
        .filter(|r| matches!(r, ServiceRpcRequest::UpdateDrain { force: true, .. }))
        .count();
    assert_eq!(theme_count, 1);
    assert_eq!(config_count, 1);
    assert_eq!(drain_count, 1);

    client.shutdown();
    server_thread.join().map_err(|_| "server thread panicked")?;
    Ok(())
}

#[test]
fn hub_draining_triggers_fast_reconnect() -> TestResult {
    let dir = ShortTempDir::new("hd")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut s1, _reg1) = accept_hello_and_register(&listener)?;
            let _ = recv_notify_matching(&mut s1, "health.report")?;
            let _ = recv_notify_matching(&mut s1, "update.readiness")?;
            let _ = recv_notify_matching(&mut s1, "state.publish")?;

            let draining = HubDrainingParams {
                target_version: "0.2.0".to_owned(),
                reason: HubDrainingReason::SelfUpdate,
                deadline_ms: 5_000,
                reconnect_after_ms: 120,
                handoff_mode: HubHandoffMode::LaunchdFd,
            };
            s1.send_notify(
                "hub.draining",
                Some(1),
                Some(1_700_000_000_010),
                to_map(&draining)?,
            )?;
            drop(s1);

            let (mut s2, reg2) = accept_hello_and_register(&listener)?;
            assert_eq!(reg2.service_id, SPEAK_SERVICE_ID);
            let _ = recv_notify_matching(&mut s2, "health.report")?;
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        heartbeat_interval: Duration::from_secs(60),
        backoff: BackoffConfig {
            initial_ms: 10_000,
            max_ms: 10_000,
            jitter_pct: 0,
        },
        ..OwodClientConfig::default()
    })?;

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    if let Err(msg) = server_res {
        return Err(msg.into());
    }
    client.shutdown();
    server_thread.join().map_err(|_| "server thread panicked")?;
    Ok(())
}

#[test]
fn event_emit_enforces_zero_pii_and_4kib_cap() -> TestResult {
    let oversized = "x".repeat(5_000);
    let err = build_metadata_event(&ControlEvent::MeetingDetected {
        timestamp_unix_ms: 1_700_000_000_000,
        bundle_id: "us.zoom.xos".to_owned(),
        app_name: oversized,
        active: true,
    });
    assert!(matches!(err, Err(CtlError::FrameTooLarge { .. })));

    let fake_token = ["sk-", "ant-", "0123456789abcdef"].concat();
    let secret_err = build_metadata_event(&ControlEvent::MeetingDetected {
        timestamp_unix_ms: 1_700_000_000_000,
        bundle_id: "us.zoom.xos".to_owned(),
        app_name: fake_token,
        active: true,
    });
    assert!(secret_err.is_err());

    let clean = build_metadata_event(&ControlEvent::FeedbackFlagged {
        timestamp_unix_ms: 1_700_000_000_000,
        trace_id: Some("trace-77".to_owned()),
    })?;
    assert_eq!(clean.topic, "speak.feedback.flagged");
    assert_eq!(
        clean.payload.get("trace_id").and_then(Value::as_str),
        Some("trace-77")
    );
    Ok(())
}

#[test]
fn security_halt_classification_and_fail_closed_on_insecure_socket_and_symlink() -> TestResult {
    assert!(is_security_halt_error(&CtlError::PeerUidMismatch {
        peer_uid: 502,
        expected_uid: 501,
    }));
    assert!(is_security_halt_error(&CtlError::SymlinkRefused(
        PathBuf::from("owod.sock")
    )));
    assert!(is_security_halt_error(&CtlError::InsecurePermissions {
        path: PathBuf::from("owod.sock"),
        mode: 0o666,
        uid: 501,
        expected_uid: 501,
        reason: "world writable".to_owned(),
    }));
    assert!(!is_security_halt_error(&CtlError::Timeout(
        "timeout".into()
    )));

    let dir_perm = ShortTempDir::new("perm")?;
    let bad_sock = dir_perm.path().join("owod.sock");
    let _listener = UnixListener::bind(&bad_sock)?;
    fs::set_permissions(&bad_sock, Permissions::from_mode(0o666))?;

    let client_perm = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(bad_sock),
        auth_policy: PeerAuthPolicy::default(),
        ..OwodClientConfig::default()
    })?;
    assert!(wait_for_state(
        &client_perm,
        OwodClientState::SecurityHalted
    ));
    client_perm.shutdown();

    let dir_sym = ShortTempDir::new("sym")?;
    let real_sock = dir_sym.path().join("real.sock");
    let _real_listener = UnixListener::bind(&real_sock)?;
    fs::set_permissions(&real_sock, Permissions::from_mode(0o600))?;
    let sym_sock = dir_sym.path().join("owod.sock");
    symlink(&real_sock, &sym_sock)?;

    let client_sym = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sym_sock),
        auth_policy: PeerAuthPolicy::default(),
        ..OwodClientConfig::default()
    })?;
    assert!(wait_for_state(&client_sym, OwodClientState::SecurityHalted));
    client_sym.shutdown();

    Ok(())
}

#[test]
fn standalone_mode_stays_disconnected_when_owod_absent() -> TestResult {
    let dir = ShortTempDir::new("abs")?;
    let missing_sock = dir.path().join("owod.sock");
    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(missing_sock),
        ..OwodClientConfig::default()
    })?;
    assert_eq!(client.state(), OwodClientState::Disconnected);
    client.shutdown();
    Ok(())
}

#[test]
fn pure_helpers_manifest_readiness_and_config_hash_tracker() -> TestResult {
    let manifest = build_speak_ability_manifest();
    manifest.validate()?;
    const { assert!(MAX_FRAME_BYTES >= 262_144) };

    assert_eq!(
        readiness_from_live_state(&ControlLiveState::default()),
        (ReadinessState::Ready, None)
    );
    assert_eq!(
        readiness_from_live_state(&ControlLiveState {
            live_state: Some("listening".to_owned()),
            ..ControlLiveState::default()
        }),
        (ReadinessState::Busy, Some("active_dictation"))
    );
    assert_eq!(
        readiness_from_live_state(&ControlLiveState {
            live_state: Some("meeting".to_owned()),
            ..ControlLiveState::default()
        }),
        (ReadinessState::Busy, Some("active_meeting"))
    );

    let mut tracker = ConfigHashTracker::new();
    let h1 = "1".repeat(64);
    let h2 = "2".repeat(64);
    assert!(tracker.should_reload("speak.toml", &h1));
    assert!(!tracker.should_reload("speak.toml", &h1));
    assert!(tracker.should_reload("speak.toml", &h2));
    assert!(!tracker.should_reload("mux.toml", &h1));
    Ok(())
}

#[test]
fn update_drain_propagates_owo_ui_refusal_and_stays_connected() -> TestResult {
    let dir = ShortTempDir::new("dr")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let rpc_handler: ServiceRpcHandler = Arc::new(|req| match req {
        ServiceRpcRequest::UpdateDrain { .. } => {
            Ok(ServiceRpcResponse::UpdateDrain(UpdateDrainRpcResponse {
                ready: false,
                flushed: false,
                exiting: false,
                busy_reason: Some("active_dictation".to_owned()),
            }))
        }
        _ => Err(owo_store::ControlErrorBody {
            code: "unsupported".to_owned(),
            message: "unexpected rpc".to_owned(),
        }),
    });

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, _reg) = accept_hello_and_register(&listener)?;
            let _ = recv_notify_matching(&mut session, "health.report")?;
            let _ = recv_notify_matching(&mut session, "update.readiness")?;

            let drain_id = session.send_request(
                "update.drain",
                to_map(&UpdateDrainParams {
                    target_version: "0.4.0".to_owned(),
                    deadline_ms: Some(5_000),
                    timeout_ms: None,
                    force: Some(false),
                })?,
            )?;
            let drain_res: UpdateDrainResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == drain_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("unexpected envelope: {other:?}").into()),
                }
            };
            assert!(!drain_res.ready);
            assert_eq!(drain_res.busy_reason.as_deref(), Some("active_dictation"));

            session.send_ping(42_424)?;
            loop {
                match session.recv_envelope()? {
                    Envelope::Pong { ts_ms } => {
                        assert_eq!(ts_ms, 42_424);
                        break;
                    }
                    Envelope::Notify { .. } => continue,
                    other => {
                        return Err(
                            format!("expected Pong after drain refusal, got {other:?}").into()
                        );
                    }
                }
            }
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        heartbeat_interval: Duration::from_secs(60),
        rpc_handler: Some(rpc_handler),
        ..OwodClientConfig::default()
    })?;

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    if let Err(msg) = server_res {
        return Err(msg.into());
    }
    assert_ne!(client.state(), OwodClientState::Draining);
    client.shutdown();
    server_thread.join().map_err(|_| "server thread panicked")?;
    Ok(())
}

#[test]
fn state_publish_startup_transitions_zero_leak_and_config_speak_changed() -> TestResult {
    let dir = ShortTempDir::new("st")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let conn_events: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
    let conn_cb = Arc::clone(&conn_events);
    let recorded_rpcs: Arc<Mutex<Vec<ServiceRpcRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let rpcs_for_cb = Arc::clone(&recorded_rpcs);
    let rpc_handler: ServiceRpcHandler = Arc::new(move |req| {
        if let Ok(mut list) = rpcs_for_cb.lock() {
            list.push(req.clone());
        }
        match req {
            ServiceRpcRequest::ThemeSet { preset } => {
                Ok(ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                    preset,
                    applied: true,
                }))
            }
            ServiceRpcRequest::ConfigReload { file, .. } => {
                Ok(ServiceRpcResponse::ConfigReload(ConfigReloadResponse {
                    file,
                    reloaded: true,
                }))
            }
            _ => Err(owo_store::ControlErrorBody {
                code: "unsupported".to_owned(),
                message: "unexpected rpc".to_owned(),
            }),
        }
    });

    let (ready_tx, ready_rx) = mpsc::sync_channel::<()>(1);
    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, _reg) = accept_hello_and_register(&listener)?;

            let assert_no_forbidden_keys = |p: &StatePublishParams| {
                let serialized = serde_json::to_string(&p.payload).unwrap_or_default();
                assert!(!serialized.contains("top secret transcript"));
                for forbidden in [
                    "text",
                    "transcript",
                    "dictionary",
                    "snippets",
                    "audio",
                    "window_title",
                    "active_repo",
                ] {
                    assert!(
                        !p.payload.contains_key(forbidden),
                        "forbidden key `{forbidden}` leaked into state.publish: {serialized}"
                    );
                }
            };

            // 1. Startup state.publish (idle, model not yet loaded).
            let startup: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            startup.validate()?;
            assert_eq!(startup.service_id, SPEAK_SERVICE_ID);
            assert_eq!(startup.key, SPEAK_STATE_KEY);
            assert_eq!(startup.summary_state, Some(SummaryState::Idle));
            assert_eq!(startup.payload.get("dictating"), Some(&Value::Bool(false)));
            assert_eq!(
                startup.payload.get("meeting_active"),
                Some(&Value::Bool(false))
            );
            assert_eq!(
                startup.payload.get("model_loaded"),
                Some(&Value::Bool(false))
            );
            assert_no_forbidden_keys(&startup);

            // Signal main test thread to drive live state transitions + LiveTranscript noise.
            if ready_tx.send(()).is_err() {
                return Err("ready channel closed".into());
            }

            // 2. Model loaded -> Idle with model_loaded=true.
            let loaded: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            assert_eq!(loaded.summary_state, Some(SummaryState::Idle));
            assert_eq!(loaded.payload.get("model_loaded"), Some(&Value::Bool(true)));
            assert_no_forbidden_keys(&loaded);

            // 3. Dictation listening -> Working (dictating=true).
            let listening: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            assert_eq!(listening.summary_state, Some(SummaryState::Working));
            assert_eq!(listening.payload.get("dictating"), Some(&Value::Bool(true)));
            assert_no_forbidden_keys(&listening);

            // 4. Dictation committed flash -> Happy.
            let committed: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            assert_eq!(committed.summary_state, Some(SummaryState::Happy));
            assert_eq!(
                committed.payload.get("dictating"),
                Some(&Value::Bool(false))
            );
            assert_no_forbidden_keys(&committed);

            // 5. Meeting active -> Working (meeting_active=true).
            let meeting: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            assert_eq!(meeting.summary_state, Some(SummaryState::Working));
            assert_eq!(
                meeting.payload.get("meeting_active"),
                Some(&Value::Bool(true))
            );
            assert_no_forbidden_keys(&meeting);

            // 6. Permission alert -> Alert.
            let alert: StatePublishParams = serde_json::from_value(Value::Object(
                recv_notify_matching(&mut session, "state.publish")?,
            ))?;
            assert_eq!(alert.summary_state, Some(SummaryState::Alert));
            assert_eq!(
                alert.payload.get("permission_alert"),
                Some(&Value::Bool(true))
            );
            assert_no_forbidden_keys(&alert);

            // 7. Push theme.set and per-service config.speak.changed (twice with same hash).
            session.send_notify(
                "theme.set",
                Some(1),
                Some(1_700_000_000_100),
                to_map(&ThemeSetParams {
                    preset: ThemePreset::Nord,
                    follow_system: None,
                    accent_hex: None,
                    generation: Some(1),
                    blake3: None,
                })?,
            )?;
            let cfg_params = ConfigChangedParams {
                file: "speak.toml".to_owned(),
                generation: 2,
                blake3: "d".repeat(64),
                changed_keys: vec!["trigger.key".to_owned()],
            };
            session.send_notify(
                "config.speak.changed",
                Some(2),
                Some(1_700_000_000_101),
                to_map(&cfg_params)?,
            )?;
            session.send_notify(
                "config.speak.changed",
                Some(3),
                Some(1_700_000_000_102),
                to_map(&cfg_params)?,
            )?;

            // Round-trip ping guarantees inbound notifies were processed before exit.
            session.send_ping(9_001)?;
            loop {
                match session.recv_envelope()? {
                    Envelope::Pong { ts_ms } => {
                        assert_eq!(ts_ms, 9_001);
                        break;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("expected Pong, got {other:?}").into()),
                }
            }
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        heartbeat_interval: Duration::from_secs(60),
        rpc_handler: Some(rpc_handler),
        connection_sink: Some(Arc::new(move |connected| {
            if let Ok(mut list) = conn_cb.lock() {
                list.push(connected);
            }
        })),
        ..OwodClientConfig::default()
    })?;

    ready_rx.recv_timeout(Duration::from_secs(5))?;

    // Send LiveSession + LiveTranscript carrying sensitive text — must NEVER emit to owod.
    client.on_pipe_message(&ControlPipeMessage::LiveSession {
        mode: LiveSessionMode::Dictation,
        record_id: Some("rec-secret".to_owned()),
        clear_entries: true,
    });
    client.on_pipe_message(&ControlPipeMessage::LiveTranscript {
        timestamp_ms: 1_700_000_000_001,
        speaker: owo_core::SpeakerLabel::Me,
        text: "top secret transcript body".to_owned(),
        is_final: false,
    });

    // Drive StateUpdate transitions.
    let base = ControlLiveState {
        live_state: Some("idle".to_owned()),
        active_profile: Some("ide_code".to_owned()),
        asr_flavor: Some("coreml-parakeet-ane".to_owned()),
        cleanup_backend: Some("qwen3-metal".to_owned()),
        active_repo: Some("owo-speak".to_owned()),
        model_loaded: Some(true),
        permission_alert: Some(false),
        runtime_error: Some(false),
    };
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_010,
        state: base.clone(),
    });
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_020,
        state: ControlLiveState {
            live_state: Some("listening".to_owned()),
            ..base.clone()
        },
    });
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_030,
        state: ControlLiveState {
            live_state: Some("committed".to_owned()),
            ..base.clone()
        },
    });
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_040,
        state: ControlLiveState {
            live_state: Some("meeting".to_owned()),
            ..base.clone()
        },
    });
    client.on_pipe_message(&ControlPipeMessage::StateUpdate {
        timestamp_unix_ms: 1_700_000_000_050,
        state: ControlLiveState {
            live_state: Some("idle".to_owned()),
            permission_alert: Some(true),
            ..base
        },
    });

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    if let Err(msg) = server_res {
        return Err(msg.into());
    }

    client.shutdown();
    server_thread.join().map_err(|_| "server thread panicked")?;

    let rpcs = recorded_rpcs.lock().map_err(|_| "rpcs lock poisoned")?;
    assert_eq!(
        rpcs.as_slice(),
        &[
            ServiceRpcRequest::ThemeSet {
                preset: "nord".to_owned(),
            },
            ServiceRpcRequest::ConfigReload {
                file: "speak.toml".to_owned(),
                blake3: "d".repeat(64),
            },
        ]
    );

    let conns = conn_events.lock().map_err(|_| "conn lock poisoned")?;
    assert_eq!(conns.as_slice(), &[true, false]);
    Ok(())
}

#[test]
fn state_publish_summary_mapping_and_secret_pii_guard_fail_closed() -> TestResult {
    assert_eq!(
        summary_state_from_live_state(&ControlLiveState::default()),
        SummaryState::Idle
    );
    for active in [
        "listening",
        "processing",
        "transcribing",
        "command_mode",
        "meeting",
    ] {
        assert_eq!(
            summary_state_from_live_state(&ControlLiveState {
                live_state: Some(active.to_owned()),
                ..ControlLiveState::default()
            }),
            SummaryState::Working
        );
    }
    assert_eq!(
        summary_state_from_live_state(&ControlLiveState {
            live_state: Some("committed".to_owned()),
            ..ControlLiveState::default()
        }),
        SummaryState::Happy
    );
    assert_eq!(
        summary_state_from_live_state(&ControlLiveState {
            live_state: Some("sleeping".to_owned()),
            ..ControlLiveState::default()
        }),
        SummaryState::Sleeping
    );
    assert_eq!(
        summary_state_from_live_state(&ControlLiveState {
            permission_alert: Some(true),
            ..ControlLiveState::default()
        }),
        SummaryState::Alert
    );
    assert_eq!(
        summary_state_from_live_state(&ControlLiveState {
            runtime_error: Some(true),
            ..ControlLiveState::default()
        }),
        SummaryState::Alert
    );

    // Secret-tainted field must fail closed with SecretRejected.
    let secret_prefix = ["sk", "ant", "api03"].join("-");
    let secret_state = ControlLiveState {
        live_state: Some("idle".to_owned()),
        active_profile: Some(format!("{secret_prefix}-1234567890abcdef")),
        ..ControlLiveState::default()
    };
    let secret_err = build_state_publish(&secret_state);
    assert!(matches!(
        secret_err,
        Err(CtlError::Remote(ref obj)) if obj.code == ErrorCode::SecretRejected
    ));

    // Oversized payload (> 4_096 B) must fail closed.
    let oversized_state = ControlLiveState {
        live_state: Some("idle".to_owned()),
        active_profile: Some("x".repeat(5_000)),
        ..ControlLiveState::default()
    };
    assert!(build_state_publish(&oversized_state).is_err());

    Ok(())
}

#[test]
fn owod_client_negotiates_semver_2_0_0_and_minor_version_recording_session_state() -> TestResult {
    let dir = ShortTempDir::new("semver-ok")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let (ready_tx, ready_rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let server = thread::spawn(
        move || -> Result<(ProtocolVersion, ProtocolVersion), String> {
            let (stream, peer) = listener.accept_verified().map_err(|e| e.to_string())?;
            let mut session = CtlServerSession::new(stream, peer);
            let server_cfg = ServerConfig {
                protocol_version: ProtocolVersion::new(2, 1, 0),
                min_protocol_version: ProtocolVersion::new(2, 0, 0),
                capabilities: vec!["abilities".to_owned(), "state".to_owned()],
                ..ServerConfig::default()
            };
            let snapshot = HelloSnapshot {
                theme_preset: ThemePreset::OwoBrass,
                config_rev: 1,
            };
            let hello = session
                .accept_hello(&server_cfg, "ses_abcdef0123456789".to_owned(), snapshot)
                .map_err(|e| e.to_string())?;
            let env = session.recv_envelope().map_err(|e| e.to_string())?;
            let reg_id = match env {
                Envelope::Req { id, method, .. } if method == "register" => id,
                other => return Err(format!("expected register, got {other:?}")),
            };
            let reg_res = RegisterResult {
                registered: true,
                service_id: SPEAK_SERVICE_ID.to_owned(),
                registry_rev: 1,
            };
            let reg_map = to_map(&reg_res).map_err(|e| e.to_string())?;
            session
                .send_response_ok(reg_id, reg_map)
                .map_err(|e| e.to_string())?;
            ready_tx.send(()).map_err(|e| e.to_string())?;
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .map_err(|e| e.to_string())?;
            Ok((hello.protocol_version, hello.min_protocol_version))
        },
    );

    let cfg = OwodClientConfig {
        socket_path: Some(sock_path),
        direct_socket_path: None,
        service_version: "0.3.2".to_owned(),
        heartbeat_interval: Duration::from_secs(10),
        io_timeout: Duration::from_secs(2),
        backoff: BackoffConfig {
            initial_ms: 20,
            max_ms: 50,
            jitter_pct: 0,
        },
        auth_policy: PeerAuthPolicy::default(),
        rpc_handler: None,
        command_handler: None,
        connection_sink: None,
    };
    let handle = OwodClientHandle::start(cfg)?;
    ready_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|e| format!("server did not complete handshake: {e}"))?;

    assert!(wait_for_state(&handle, OwodClientState::Connected));
    assert_eq!(handle.negotiated_protocol_semver(), Some(PROTOCOL_VERSION));
    assert_eq!(
        handle.hub_capabilities(),
        vec!["abilities".to_owned(), "state".to_owned()]
    );

    done_tx.send(())?;
    let (client_ver, client_min) = server
        .join()
        .map_err(|_| "server panicked")?
        .map_err(|e| format!("server failed: {e}"))?;
    assert!(wait_for_state(&handle, OwodClientState::Disconnected));
    assert_eq!(handle.negotiated_protocol_semver(), None);
    assert!(handle.hub_capabilities().is_empty());

    handle.shutdown();
    assert_eq!(client_ver, PROTOCOL_VERSION);
    assert_eq!(client_min, MIN_PROTOCOL_VERSION);
    Ok(())
}

fn malformed_hello_payload(
    negotiated: Option<&str>,
    server: &str,
    server_min: &str,
) -> serde_json::Value {
    let mut map = serde_json::Map::from_iter([
        ("protocol".to_owned(), serde_json::json!(PROTOCOL_NAME)),
        (
            "server_protocol_version".to_owned(),
            serde_json::json!(server),
        ),
        (
            "server_min_protocol_version".to_owned(),
            serde_json::json!(server_min),
        ),
        ("daemon_version".to_owned(), serde_json::json!("0.3.2")),
        (
            "session_id".to_owned(),
            serde_json::json!("ses_0123456789abcdef"),
        ),
        (
            "max_frame_bytes".to_owned(),
            serde_json::json!(MAX_FRAME_BYTES),
        ),
        ("ping_interval_ms".to_owned(), serde_json::json!(15_000)),
        ("idle_timeout_ms".to_owned(), serde_json::json!(45_000)),
        ("capabilities".to_owned(), serde_json::json!([])),
        (
            "snapshot".to_owned(),
            serde_json::json!({ "theme_preset": "owo-brass", "config_rev": 1 }),
        ),
    ]);
    if let Some(neg) = negotiated {
        map.insert(
            "negotiated_protocol_version".to_owned(),
            serde_json::json!(neg),
        );
    }
    serde_json::Value::Object(map)
}

#[test]
fn owod_client_rejects_malformed_and_incompatible_hello_semver_fail_closed() -> TestResult {
    let cases = [
        (
            "major_1",
            malformed_hello_payload(Some("1.0.0"), "1.0.0", "1.0.0"),
        ),
        (
            "major_3",
            malformed_hello_payload(Some("3.0.0"), "3.0.0", "3.0.0"),
        ),
        (
            "short_2_0",
            malformed_hello_payload(Some("2.0"), "2.0.0", "2.0.0"),
        ),
        (
            "prerelease",
            malformed_hello_payload(Some("2.0.0-alpha"), "2.0.0", "2.0.0"),
        ),
        (
            "major_999",
            malformed_hello_payload(Some("999.0.0"), "999.0.0", "999.0.0"),
        ),
        (
            "missing_field",
            malformed_hello_payload(None, "2.0.0", "2.0.0"),
        ),
    ];

    let dir = ShortTempDir::new("semver-bad")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let (all_seen_tx, all_seen_rx) = mpsc::channel::<()>();
    let server = thread::spawn(move || -> Result<(), String> {
        for (label, payload) in cases {
            let (mut stream, _peer) = listener
                .accept_verified()
                .map_err(|e| format!("{label}: accept failed: {e}"))?;
            let env = read_frame(&mut stream, MAX_FRAME_BYTES)
                .map_err(|e| format!("{label}: read hello failed: {e}"))?;
            let id = match env {
                Envelope::Req { id, method, .. } if method == "hello" => id,
                other => return Err(format!("{label}: expected hello, got {other:?}")),
            };
            let result = payload
                .as_object()
                .cloned()
                .ok_or_else(|| format!("{label}: payload not object"))?;
            write_frame(
                &mut stream,
                &Envelope::ResOk { id, result },
                MAX_FRAME_BYTES,
            )
            .map_err(|e| format!("{label}: write hello res failed: {e}"))?;
            if let Ok(other) = read_frame(&mut stream, MAX_FRAME_BYTES) {
                return Err(format!(
                    "{label}: client unexpectedly sent {other:?} after invalid hello"
                ));
            }
        }
        all_seen_tx.send(()).map_err(|e| e.to_string())?;
        Ok(())
    });

    let cfg = OwodClientConfig {
        socket_path: Some(sock_path),
        direct_socket_path: None,
        service_version: "0.3.2".to_owned(),
        heartbeat_interval: Duration::from_secs(10),
        io_timeout: Duration::from_secs(2),
        backoff: BackoffConfig {
            initial_ms: 15,
            max_ms: 30,
            jitter_pct: 0,
        },
        auth_policy: PeerAuthPolicy::default(),
        rpc_handler: None,
        command_handler: None,
        connection_sink: None,
    };
    let handle = OwodClientHandle::start(cfg)?;
    all_seen_rx
        .recv_timeout(Duration::from_secs(10))
        .map_err(|e| format!("mock hub did not exercise all malformed cases: {e}"))?;

    assert_ne!(handle.state(), OwodClientState::Connected);
    assert_eq!(handle.negotiated_protocol_semver(), None);
    assert!(handle.hub_capabilities().is_empty());

    handle.shutdown();
    server
        .join()
        .map_err(|_| "mock hub panicked")?
        .map_err(|e| format!("mock hub failed: {e}"))?;
    Ok(())
}

#[test]
fn owod_logging_changed_and_state_delta_reload_live() -> TestResult {
    let dir = ShortTempDir::new("log-reload")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let logger = owo_ctl::OwoLogger::init_global(owo_ctl::LoggerConfig {
        service: "speak".to_owned(),
        level: owo_ctl::LogLevel::Info,
        log_dir: Some(dir.path().join("logs")),
        max_file_bytes: 1024 * 1024,
        max_rotated_files: 2,
        env_override: None,
    })?;
    logger.set_level(owo_ctl::LogLevel::Info);

    let (done_tx, done_rx) = mpsc::channel::<Result<(), String>>();
    let server = thread::spawn(move || {
        let res = (|| -> Result<(), String> {
            let (mut session, _reg) =
                accept_hello_and_register(&listener).map_err(|e| format!("{e}"))?;
            let _ =
                recv_notify_matching(&mut session, "health.report").map_err(|e| format!("{e}"))?;

            let mut ev_params = Map::new();
            ev_params.insert(
                "topic".to_owned(),
                Value::String("logging.changed".to_owned()),
            );
            ev_params.insert(
                "source_service".to_owned(),
                Value::String("control".to_owned()),
            );
            ev_params.insert(
                "payload".to_owned(),
                serde_json::json!({
                    "level": "warn",
                    "services": { "speak": "debug" },
                    "blake3": "a".repeat(64)
                }),
            );
            session
                .send_notify("event.emit", Some(1), None, ev_params)
                .map_err(|e| format!("send logging.changed: {e}"))?;

            let mut delta_params = Map::new();
            delta_params.insert("service_id".to_owned(), Value::String("control".to_owned()));
            delta_params.insert("key".to_owned(), Value::String("logging".to_owned()));
            delta_params.insert(
                "payload".to_owned(),
                serde_json::json!({
                    "level": "error",
                    "services": {}
                }),
            );
            session
                .send_notify("state.delta", Some(2), None, delta_params)
                .map_err(|e| format!("send state.delta: {e}"))?;

            thread::sleep(Duration::from_millis(150));
            Ok(())
        })();
        if done_tx.send(res).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let (rpc_tx, rpc_rx) = mpsc::channel::<(ServiceRpcRequest, owo_ctl::LogLevel)>();
    let rpc_handler: ServiceRpcHandler = Arc::new(move |req| {
        let observed = owo_ctl::OwoLogger::global()
            .map(owo_ctl::OwoLogger::level)
            .unwrap_or(owo_ctl::LogLevel::Info);
        if rpc_tx.send((req, observed)).is_err() {
            eprintln!("rpc_tx receiver dropped");
        }
        Ok(ServiceRpcResponse::ConfigReload(
            owo_store::ConfigReloadResponse {
                file: "owo.toml".to_owned(),
                reloaded: true,
            },
        ))
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        rpc_handler: Some(rpc_handler),
        backoff: BackoffConfig {
            initial_ms: 20,
            max_ms: 50,
            jitter_pct: 0,
        },
        ..OwodClientConfig::default()
    })?;

    let (first_rpc, first_lvl) = rpc_rx.recv_timeout(Duration::from_secs(5))?;
    assert!(matches!(
        first_rpc,
        ServiceRpcRequest::ConfigReload { ref file, .. } if file == "owo.toml"
    ));
    assert_eq!(first_lvl, owo_ctl::LogLevel::Debug);

    let (second_rpc, second_lvl) = rpc_rx.recv_timeout(Duration::from_secs(5))?;
    assert!(matches!(
        second_rpc,
        ServiceRpcRequest::ConfigReload { ref file, .. } if file == "owo.toml"
    ));
    assert_eq!(second_lvl, owo_ctl::LogLevel::Error);

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    client.shutdown();
    server.join().map_err(|_| "mock hub panicked")?;
    server_res.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    Ok(())
}

#[test]
fn lifecycle_close_windows_advertises_capability_hides_hud_and_keeps_session_alive() -> TestResult {
    let dir = ShortTempDir::new("lcw")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let recorded_rpcs: Arc<Mutex<Vec<ServiceRpcRequest>>> = Arc::new(Mutex::new(Vec::new()));
    let rpcs_for_handler = Arc::clone(&recorded_rpcs);
    let rpc_handler: ServiceRpcHandler = Arc::new(move |req| {
        if let Ok(mut guard) = rpcs_for_handler.lock() {
            guard.push(req.clone());
        }
        match req {
            ServiceRpcRequest::LifecycleCloseWindows { .. } => Ok(
                ServiceRpcResponse::LifecycleCloseWindows(LifecycleCloseWindowsRpcResponse {
                    closed_count: 1,
                    hidden: Some(true),
                }),
            ),
            _ => Err(owo_store::ControlErrorBody {
                code: "unsupported".to_owned(),
                message: "unexpected rpc".to_owned(),
            }),
        }
    });

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, reg) = accept_hello_and_register(&listener)?;
            assert!(
                reg.capabilities.iter().any(|c| c == CAPABILITY_LIFECYCLE),
                "register.capabilities must advertise '{CAPABILITY_LIFECYCLE}', got {:?}",
                reg.capabilities
            );
            let _ = recv_notify_matching(&mut session, "health.report")?;
            let _ = recv_notify_matching(&mut session, "update.readiness")?;

            let close_id = session.send_request(
                "lifecycle.close_windows",
                to_map(&LifecycleCloseWindowsParams {
                    surface: None,
                    all: Some(true),
                })?,
            )?;
            let close_res: LifecycleCloseWindowsResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == close_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => {
                        return Err(
                            format!("expected ResOk for close_windows, got {other:?}").into()
                        );
                    }
                }
            };
            close_res.validate()?;
            assert_eq!(close_res.closed_count, 1);
            assert_eq!(close_res.hidden, Some(true));

            let bad_id = session.send_request("lifecycle.close_windows", Map::new())?;
            loop {
                match session.recv_envelope()? {
                    Envelope::ResErr { id, error } if id == bad_id => {
                        assert_eq!(error.code, ErrorCode::InvalidParams);
                        break;
                    }
                    Envelope::Notify { .. } => continue,
                    other => {
                        return Err(
                            format!("expected ResErr for invalid params, got {other:?}").into()
                        );
                    }
                }
            }

            session.send_ping(42)?;
            loop {
                match session.recv_envelope()? {
                    Envelope::Pong { ts_ms } => {
                        assert_eq!(ts_ms, 42);
                        break;
                    }
                    Envelope::Notify { .. } => continue,
                    other => return Err(format!("expected Pong, got {other:?}").into()),
                }
            }
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        rpc_handler: Some(rpc_handler),
        ..OwodClientConfig::default()
    })?;

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    assert_ne!(
        client.state(),
        OwodClientState::Draining,
        "lifecycle.close_windows must not drain or exit the owod.sock session"
    );
    client.shutdown();
    server_thread.join().map_err(|_| "mock hub panicked")?;
    server_res.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let seen = recorded_rpcs.lock().map_err(|_| "lock poisoned")?;
    assert_eq!(
        *seen,
        vec![ServiceRpcRequest::LifecycleCloseWindows {
            surface: None,
            all: Some(true),
        }]
    );
    Ok(())
}

#[test]
fn lifecycle_quit_flushes_ack_before_teardown_and_exit() -> TestResult {
    let dir = ShortTempDir::new("lq")?;
    let sock_path = dir.path().join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let (ack_seen_tx, ack_seen_rx) = mpsc::sync_channel::<()>(1);
    let ack_seen_rx = Mutex::new(ack_seen_rx);
    let (quit_rpc_tx, quit_rpc_rx) = mpsc::sync_channel::<ServiceRpcRequest>(1);
    let rpc_handler: ServiceRpcHandler = Arc::new(move |req| match req {
        ServiceRpcRequest::LifecycleQuit { .. } => {
            ack_seen_rx
                .lock()
                .map_err(|_| owo_store::ControlErrorBody {
                    code: "lock_poisoned".to_owned(),
                    message: "ack barrier lock poisoned".to_owned(),
                })?
                .recv_timeout(Duration::from_secs(5))
                .map_err(|_| owo_store::ControlErrorBody {
                    code: "ack_order_violation".to_owned(),
                    message: "lifecycle.quit triggered teardown before flushing ACK".to_owned(),
                })?;
            if quit_rpc_tx.send(req).is_err() {
                eprintln!("quit_rpc_tx receiver dropped");
            }
            Ok(ServiceRpcResponse::LifecycleQuit(
                LifecycleQuitRpcResponse {
                    accepted: true,
                    exiting: true,
                },
            ))
        }
        _ => Err(owo_store::ControlErrorBody {
            code: "unsupported".to_owned(),
            message: "unexpected rpc".to_owned(),
        }),
    });

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), Box<dyn std::error::Error>> {
            let (mut session, _reg) = accept_hello_and_register(&listener)?;
            let _ = recv_notify_matching(&mut session, "health.report")?;
            let _ = recv_notify_matching(&mut session, "update.readiness")?;

            let quit_id = session.send_request(
                "lifecycle.quit",
                to_map(&LifecycleQuitParams {
                    reason: Some("fleet_quit".to_owned()),
                    deadline_ms: Some(5_000),
                })?,
            )?;
            let quit_res: LifecycleQuitResult = loop {
                match session.recv_envelope()? {
                    Envelope::ResOk { id, result } if id == quit_id => {
                        break serde_json::from_value(Value::Object(result))?;
                    }
                    Envelope::Notify { .. } => continue,
                    other => {
                        return Err(
                            format!("expected ResOk for lifecycle.quit, got {other:?}").into()
                        );
                    }
                }
            };
            quit_res.validate()?;
            assert!(quit_res.accepted);
            assert!(quit_res.exiting);

            ack_seen_tx
                .send(())
                .map_err(|_| "failed to release ack barrier")?;
            Ok(())
        })();
        if done_tx.send(res.map_err(|e| e.to_string())).is_err() {
            eprintln!("test receiver dropped before server finished");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        rpc_handler: Some(rpc_handler),
        ..OwodClientConfig::default()
    })?;

    let server_res = done_rx.recv_timeout(Duration::from_secs(5))?;
    let relayed = quit_rpc_rx.recv_timeout(Duration::from_secs(5))?;
    assert_eq!(
        relayed,
        ServiceRpcRequest::LifecycleQuit {
            reason: Some("fleet_quit".to_owned()),
            deadline_ms: Some(5_000),
        }
    );
    assert!(wait_for_state(&client, OwodClientState::Draining));

    client.shutdown();
    server_thread.join().map_err(|_| "mock hub panicked")?;
    server_res.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
    Ok(())
}
