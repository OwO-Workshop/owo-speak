//! Comprehensive TDD unit & integration tests for OwO Speak's full `AbilityManifest`,
//! `command.invoke` dispatch over `owod.sock` and standalone `control.sock`, `RULE-036`
//! secret scanning, `16 KiB` transcript cap, and Pillar 5 single-use `approvals/apr_*.json`
//! approval token verification (`OwO-Workshop/owo-speak#245`).

use std::collections::HashSet;
use std::fs::{self, Permissions};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use owo_app::abilities::{
    DiskApprovalToken, DispatchContext, SPEAK_COMMAND_NAMES, SPEAK_SERVICE_ID,
    TRUST_BOUNDARY_COMMAND_NAMES, build_speak_ability_manifest,
    build_speak_ability_manifest_for_policy, canonical_arguments_sha256_hex,
    dispatch_speak_command, find_command_spec, find_command_spec_for_policy, mcp_wire_name,
    verify_and_consume_disk_approval, write_disk_approval_token,
};
use owo_app::commands::{AppEnv, AppPaths, ClipboardCopier, MacOsClipboardCopier};
use owo_app::error::AppResult;
use owo_app::mcp::{
    MAX_TRANSCRIPT_WINDOW_BYTES, MCP_TOOL_NAMES, PolicyTier, load_speak_mcp_policy,
};
use owo_app::owod_client::{CommandInvokeHandler, OwodClientConfig, OwodClientHandle};
use owo_core::{
    InMemoryKeyProvider, KeyProvider, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, SessionMode,
    SpeakConfig, SpeakerLabel, TranscriptRecord, TranscriptSegment,
};
use owo_ctl::{
    BackoffConfig, CommandInvokeParams, CtlServerSession, CtlUnixListener, Envelope, ErrorCode,
    HelloSnapshot, PeerAuthPolicy, RegisterParams, RegisterResult, RiskTier, ServerConfig,
    ThemePreset, darwin_user_temp_dir,
};
use owo_store::{
    ControlCommandInvokeHandler, ControlErrorBody, ControlLiveState, ControlSocketClient,
    ControlSocketServer, DictationActionResponse, MeetingActionResponse,
    PermissionOpenSettingsResponse, PermissionRequestAction, PermissionRequestResponse,
    PermissionsStatusResponse, ServicePermissionKind, ServiceRpcHandler, ServiceRpcRequest,
    ServiceRpcResponse, ServiceSettingsPane, StoredTranscript, ThemeSetResponse,
    TranscriptCopyResponse, TranscriptFlagResponse, TranscriptStore,
};
use serde_json::{Map, Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Default)]
struct SharedKey(Arc<InMemoryKeyProvider>);

impl KeyProvider for SharedKey {
    fn get_or_create_key(&self) -> owo_core::OwoResult<owo_core::MasterKey> {
        self.0.get_or_create_key()
    }

    fn load_key(&self) -> owo_core::OwoResult<Option<owo_core::MasterKey>> {
        self.0.load_key()
    }

    fn delete_key(&self) -> owo_core::OwoResult<()> {
        self.0.delete_key()
    }
}

#[derive(Default)]
struct DummyClipboard;

impl ClipboardCopier for DummyClipboard {
    fn copy_text(&self, _text: &str) -> AppResult<()> {
        Ok(())
    }
}

struct TestFixture {
    root: PathBuf,
    approvals_dir: PathBuf,
    env: AppEnv<SharedKey, DummyClipboard>,
}

impl TestFixture {
    fn new(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = darwin_user_temp_dir().ok_or("darwin user temp dir unavailable")?;
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let raw_root = base.join(format!("oa-{tag}-{}-{seq}", std::process::id()));
        if raw_root.exists() {
            fs::remove_dir_all(&raw_root)?;
        }
        fs::create_dir_all(&raw_root)?;
        fs::set_permissions(&raw_root, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        let root = fs::canonicalize(&raw_root)?;

        let cfg_dir = root.join("cfg");
        let support_dir = root.join("support");
        let approvals_dir = root.join("approvals");
        let models_dir = root.join("models");
        for dir in [&cfg_dir, &support_dir, &approvals_dir, &models_dir] {
            fs::create_dir_all(dir)?;
            fs::set_permissions(dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        }

        let paths = AppPaths {
            store_dir: support_dir.join("transcripts"),
            vocab_dir: cfg_dir.join("speak"),
            config_path: cfg_dir.join("speak.toml"),
            control_socket_path: support_dir.join("control.sock"),
            app_support_dir: support_dir,
            models_dir,
        };
        let env = AppEnv {
            paths,
            key_provider: SharedKey::default(),
            feedback_key_provider: SharedKey::default(),
            clipboard: DummyClipboard,
            fixture_asr: None,
        };
        Ok(Self {
            root,
            approvals_dir,
            env,
        })
    }

    fn write_policy(&self, mode: &str) -> TestResult {
        let policy_path = self.root.join("cfg").join("mcp-policy.toml");
        fs::write(
            &policy_path,
            format!(
                "schema_version = 1\ndefault_action = \"off\"\n\n[services.speak]\nmode = \"{mode}\"\n"
            ),
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        Ok(())
    }

    fn seed_long_transcript(&self, id: &str) -> TestResult {
        let store =
            TranscriptStore::open(&self.env.paths.store_dir, self.env.key_provider.clone())?;
        let long_text = "alpha beta gamma delta ".repeat(1_500);
        let record = TranscriptRecord {
            record_id: id.to_owned(),
            mode: SessionMode::Dictation,
            created_at_unix_ms: 10_000,
            host_time_ns: 10_000_000,
            segments: vec![TranscriptSegment {
                speaker: SpeakerLabel::Me,
                start_ms: 0,
                end_ms: 2_000,
                host_time_ns: 10_000_000,
                text: long_text.clone(),
            }],
        };
        store.save(&StoredTranscript::new(
            record,
            10_000,
            Some("Long Record".to_owned()),
            None,
            long_text,
        )?)?;
        Ok(())
    }
}

impl Drop for TestFixture {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.root) {
            eprintln!("cleanup TestFixture failed: {err}");
        }
    }
}

fn to_map<T: serde::Serialize>(val: &T) -> Result<Map<String, Value>, Box<dyn std::error::Error>> {
    match serde_json::to_value(val)? {
        Value::Object(m) => Ok(m),
        _ => Err("expected JSON object".into()),
    }
}

fn mock_live_rpc(recorded: Arc<Mutex<Vec<ServiceRpcRequest>>>) -> ServiceRpcHandler {
    Arc::new(move |req: ServiceRpcRequest| {
        if let Ok(mut g) = recorded.lock() {
            g.push(req.clone());
        }
        let resp = match req {
            ServiceRpcRequest::DictationStart { command_mode } => {
                ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: true,
                    state: if command_mode {
                        "command_mode".to_owned()
                    } else {
                        "listening".to_owned()
                    },
                })
            }
            ServiceRpcRequest::DictationStop | ServiceRpcRequest::DictationCancel => {
                ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: false,
                    state: "idle".to_owned(),
                })
            }
            ServiceRpcRequest::MeetingStart => ServiceRpcResponse::Meeting(MeetingActionResponse {
                active: true,
                elapsed_secs: 0,
            }),
            ServiceRpcRequest::MeetingStop => ServiceRpcResponse::Meeting(MeetingActionResponse {
                active: false,
                elapsed_secs: 42,
            }),
            ServiceRpcRequest::MeetingDismissPrompt => {
                ServiceRpcResponse::Meeting(MeetingActionResponse {
                    active: false,
                    elapsed_secs: 0,
                })
            }
            ServiceRpcRequest::TranscriptCopyLast => {
                ServiceRpcResponse::TranscriptCopy(TranscriptCopyResponse {
                    copied: true,
                    record_id: Some("rec-last".to_owned()),
                })
            }
            ServiceRpcRequest::TranscriptFlagLast => {
                ServiceRpcResponse::TranscriptFlag(TranscriptFlagResponse {
                    flagged: true,
                    trace_id: Some("trace-last".to_owned()),
                })
            }
            ServiceRpcRequest::PermissionsStatus => {
                ServiceRpcResponse::PermissionsStatus(PermissionsStatusResponse {
                    microphone: "granted".to_owned(),
                    accessibility: "trusted".to_owned(),
                    audio_capture: "active_audio_detected".to_owned(),
                })
            }
            ServiceRpcRequest::PermissionsRequest { permission } => {
                ServiceRpcResponse::PermissionRequest(PermissionRequestResponse {
                    permission,
                    action: PermissionRequestAction::Prompted,
                    status: "granted".to_owned(),
                })
            }
            ServiceRpcRequest::PermissionsOpenSettings { permission } => {
                ServiceRpcResponse::PermissionOpenSettings(PermissionOpenSettingsResponse {
                    permission,
                    opened: true,
                })
            }
            ServiceRpcRequest::ThemeSet { preset } => {
                ServiceRpcResponse::ThemeSet(ThemeSetResponse {
                    preset,
                    applied: true,
                })
            }
            _ => {
                return Err(ControlErrorBody {
                    code: "unsupported".to_owned(),
                    message: "unexpected rpc in test".to_owned(),
                });
            }
        };
        Ok(resp)
    })
}

#[test]
fn ability_manifest_validates_against_owo_ctl_schemas_and_matches_mcp_catalog() -> TestResult {
    let manifest = build_speak_ability_manifest();
    manifest.validate()?;

    // Validate full RegisterParams against hello.schema.json + abilities.schema.json constraints.
    let reg = RegisterParams {
        service_id: SPEAK_SERVICE_ID.to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        pid: std::process::id(),
        direct_socket_path: Some("/tmp/speak.sock".to_owned()),
        capabilities: vec![
            "abilities".to_owned(),
            "command.invoke".to_owned(),
            "health".to_owned(),
            "events".to_owned(),
            "theme".to_owned(),
            "config".to_owned(),
            "update".to_owned(),
        ],
        abilities: manifest.clone(),
    };
    reg.validate()?;

    // Verify zero duplicate names and 1:1 parity with SPEAK_COMMAND_NAMES & MCP_TOOL_NAMES.
    assert_eq!(manifest.commands.len(), SPEAK_COMMAND_NAMES.len());
    assert_eq!(MCP_TOOL_NAMES.len(), SPEAK_COMMAND_NAMES.len());
    let mut seen = HashSet::new();
    for spec in &manifest.commands {
        assert!(
            seen.insert(spec.name.clone()),
            "duplicate command {}",
            spec.name
        );
        assert!(spec.name.starts_with("speak."));
        assert_eq!(spec.input_schema.get("type"), Some(&json!("object")));
        assert_eq!(spec.output_schema.get("type"), Some(&json!("object")));
        let wire = mcp_wire_name(&spec.name).ok_or("missing wire name")?;
        assert!(
            MCP_TOOL_NAMES.contains(&wire.as_str()),
            "missing {wire} in MCP_TOOL_NAMES"
        );
    }

    // Under default-open Allow, zero commands hardcode requires_approval: true; trust-boundary
    // commands retain Write/Privileged risk tiers for opt-in prompt-user/read-only enforcement.
    for spec in &manifest.commands {
        assert!(
            !spec.requires_approval,
            "{} must advertise requires_approval == false under default-open Allow",
            spec.name
        );
    }
    for trust_boundary_cmd in TRUST_BOUNDARY_COMMAND_NAMES {
        let spec = find_command_spec(trust_boundary_cmd)
            .ok_or_else(|| format!("missing {trust_boundary_cmd}"))?;
        assert!(
            matches!(spec.risk_tier, RiskTier::Privileged | RiskTier::Write),
            "{trust_boundary_cmd} has unexpected risk_tier {:?}",
            spec.risk_tier
        );
    }

    // Verify events[] and surfaces[] match #245.
    let topics: HashSet<&str> = manifest.events.iter().map(|e| e.topic.as_str()).collect();
    for required_topic in [
        "speak.dictation.state",
        "speak.meeting.state",
        "speak.meeting.detected",
        "speak.feedback.flagged",
    ] {
        assert!(
            topics.contains(required_topic),
            "missing event {required_topic}"
        );
    }
    assert_eq!(manifest.surfaces.len(), 2);
    assert_eq!(manifest.surfaces[0].surface, "speak");
    assert_eq!(manifest.surfaces[0].path, None);
    assert_eq!(manifest.surfaces[1].surface, "speak");
    assert_eq!(manifest.surfaces[1].path.as_deref(), Some("meeting"));

    for ((cmd, manifest_spec), wire) in SPEAK_COMMAND_NAMES
        .iter()
        .zip(manifest.commands.iter())
        .zip(MCP_TOOL_NAMES.iter())
    {
        assert_eq!(manifest_spec.name.as_str(), *cmd);
        assert_eq!(mcp_wire_name(cmd).as_deref(), Some(*wire));
    }

    Ok(())
}

#[test]
fn owod_command_invoke_dispatches_live_rpc_and_local_store_actions_and_blocks_secrets() -> TestResult
{
    let fx = TestFixture::new("owod-cmd")?;
    fx.seed_long_transcript("rec-1")?;
    fs::create_dir_all(fx.env.paths.models_dir.join("parakeet-tdt-0.6b-v2"))?;

    let sock_path = fx.root.join("owod.sock");
    let listener = CtlUnixListener::bind(&sock_path)?;

    let recorded_rpcs = Arc::new(Mutex::new(Vec::<ServiceRpcRequest>::new()));
    let rpc_handler = mock_live_rpc(Arc::clone(&recorded_rpcs));

    let cmd_handler: CommandInvokeHandler = {
        let paths = fx.env.paths.clone();
        let kp = fx.env.key_provider.clone();
        let fb_kp = fx.env.feedback_key_provider.clone();
        let rpc = rpc_handler.clone();
        Arc::new(
            move |params: &CommandInvokeParams, live_state: &ControlLiveState| {
                let local_env = AppEnv {
                    paths: paths.clone(),
                    key_provider: kp.clone(),
                    feedback_key_provider: fb_kp.clone(),
                    clipboard: MacOsClipboardCopier,
                    fixture_asr: None,
                };
                let ctx = DispatchContext::for_owod(
                    Some(&rpc),
                    Some(live_state),
                    MAX_TRANSCRIPT_WINDOW_BYTES,
                );
                dispatch_speak_command(
                    &params.command,
                    &params.arguments,
                    params.approval_token.as_deref(),
                    &local_env,
                    &ctx,
                )
            },
        )
    };

    let (done_tx, done_rx) = mpsc::sync_channel::<Result<(), String>>(1);
    let server_thread = thread::spawn(move || {
        let res = (|| -> Result<(), String> {
            let (stream, peer) = listener.accept_verified().map_err(|e| e.to_string())?;
            let mut session = CtlServerSession::new(stream, peer);
            let snapshot = HelloSnapshot {
                theme_preset: ThemePreset::OwoBrass,
                config_rev: 1,
            };
            let _hello = session
                .accept_hello(
                    &ServerConfig::default(),
                    "ses_0123456789abcdef".to_owned(),
                    snapshot,
                )
                .map_err(|e| e.to_string())?;

            let env = session.recv_envelope().map_err(|e| e.to_string())?;
            let reg_id = match env {
                Envelope::Req { id, method, params } => {
                    if method != "register" {
                        return Err(format!("expected register, got {method}"));
                    }
                    let parsed: RegisterParams =
                        serde_json::from_value(Value::Object(params)).map_err(|e| e.to_string())?;
                    parsed.validate().map_err(|e| e.to_string())?;
                    if parsed.abilities.commands.len() != SPEAK_COMMAND_NAMES.len() {
                        return Err(format!(
                            "expected {} commands, got {}",
                            SPEAK_COMMAND_NAMES.len(),
                            parsed.abilities.commands.len()
                        ));
                    }
                    id
                }
                other => return Err(format!("unexpected envelope: {other:?}")),
            };
            let reg_res = RegisterResult {
                registered: true,
                service_id: SPEAK_SERVICE_ID.to_owned(),
                registry_rev: 1,
            };
            session
                .send_response_ok(reg_id, to_map(&reg_res).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;

            // Helper to send a daemon-initiated command.invoke (even req ID) and await its Res.
            let mut invoke = |cmd: &str, args: Value| -> Result<Envelope, String> {
                let mut params = Map::new();
                params.insert("command".to_owned(), Value::String(cmd.to_owned()));
                params.insert("arguments".to_owned(), args);
                let id = session
                    .send_request("command.invoke", params)
                    .map_err(|e| e.to_string())?;
                for _ in 0..16 {
                    let frame = session.recv_envelope().map_err(|e| e.to_string())?;
                    match &frame {
                        Envelope::ResOk { id: rid, .. } | Envelope::ResErr { id: rid, .. }
                            if *rid == id =>
                        {
                            return Ok(frame);
                        }
                        Envelope::Notify { .. } | Envelope::Ping { .. } | Envelope::Pong { .. } => {
                            continue;
                        }
                        other => return Err(format!("unexpected frame: {other:?}")),
                    }
                }
                Err(format!("no response for command.invoke id={id}"))
            };

            // 1. Live RPC command: speak.start_dictation
            match invoke("speak.start_dictation", json!({}))? {
                Envelope::ResOk { result, .. } => {
                    if result.get("active") != Some(&json!(true)) {
                        return Err(format!("unexpected start_dictation result: {result:?}"));
                    }
                }
                other => return Err(format!("expected ResOk for start_dictation, got {other:?}")),
            }

            // 2. Live RPC with typed params: speak.permissions_request
            match invoke(
                "speak.permissions_request",
                json!({ "permission": "microphone" }),
            )? {
                Envelope::ResOk { result, .. } => {
                    if result.get("action") != Some(&json!("prompted")) {
                        return Err(format!("unexpected permissions_request result: {result:?}"));
                    }
                }
                other => {
                    return Err(format!(
                        "expected ResOk for permissions_request, got {other:?}"
                    ));
                }
            }

            // 3. Local diagnostics: speak.status, speak.health, speak.version, speak.models_status
            match invoke("speak.status", json!({}))? {
                Envelope::ResOk { result, .. } => {
                    if result.get("transcript_count") != Some(&json!(1)) {
                        return Err(format!("unexpected status result: {result:?}"));
                    }
                }
                other => return Err(format!("expected ResOk for status, got {other:?}")),
            }
            match invoke("speak.version", json!({}))? {
                Envelope::ResOk { result, .. } => {
                    if result.get("protocol") != Some(&json!(owo_ctl::PROTOCOL_NAME))
                        || result.get("protocol_version")
                            != Some(&json!(owo_ctl::PROTOCOL_VERSION.major))
                        || result.get("protocol_semver")
                            != Some(&json!(owo_ctl::PROTOCOL_VERSION_STR))
                    {
                        return Err(format!("unexpected speak.version result: {result:?}"));
                    }
                }
                other => return Err(format!("expected ResOk for speak.version, got {other:?}")),
            }
            match invoke("speak.models_status", json!({}))? {
                Envelope::ResOk { result, .. } => {
                    if result.get("count") != Some(&json!(1))
                        || result.get("downloader") != Some(&json!("owo-fetch"))
                    {
                        return Err(format!("unexpected models_status result: {result:?}"));
                    }
                }
                other => return Err(format!("expected ResOk for models_status, got {other:?}")),
            }

            // 4. Bounded 16 KiB transcript export inline
            match invoke(
                "speak.transcripts_export",
                json!({ "id": "rec-1", "format": "markdown" }),
            )? {
                Envelope::ResOk { result, .. } => {
                    let content = result
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or("missing exported content")?;
                    if result.get("truncated") != Some(&json!(true))
                        || content.len() > MAX_TRANSCRIPT_WINDOW_BYTES
                    {
                        return Err("transcript export did not enforce 16 KiB cap".to_owned());
                    }
                }
                other => {
                    return Err(format!(
                        "expected ResOk for transcripts_export, got {other:?}"
                    ));
                }
            }

            // 5. RULE-036 secret rejection (never echoes secret)
            let leaked_secret = "sk-ant-api03-1234567890abcdef1234567890abcdef";
            match invoke(
                "speak.snippets_add",
                json!({ "trigger": "key", "payload": leaked_secret }),
            )? {
                Envelope::ResErr { error, .. } => {
                    if error.code != ErrorCode::SecretRejected {
                        return Err(format!("expected SECRET_REJECTED, got {:?}", error.code));
                    }
                    if error.message.contains(leaked_secret) {
                        return Err("SECRET_REJECTED echoed secret!".to_owned());
                    }
                }
                other => return Err(format!("expected ResErr SECRET_REJECTED, got {other:?}")),
            }

            // 6. Unknown command -> METHOD_NOT_FOUND
            match invoke("speak.nonexistent_action", json!({}))? {
                Envelope::ResErr { error, .. } => {
                    if error.code != ErrorCode::MethodNotFound {
                        return Err(format!("expected METHOD_NOT_FOUND, got {:?}", error.code));
                    }
                }
                other => return Err(format!("expected ResErr METHOD_NOT_FOUND, got {other:?}")),
            }

            Ok(())
        })();
        if let Err(err) = done_tx.send(res) {
            eprintln!("test server send failed: {err}");
        }
    });

    let client = OwodClientHandle::start(OwodClientConfig {
        socket_path: Some(sock_path),
        rpc_handler: Some(rpc_handler),
        command_handler: Some(cmd_handler),
        backoff: BackoffConfig {
            initial_ms: 50,
            max_ms: 200,
            ..BackoffConfig::default()
        },
        auth_policy: PeerAuthPolicy::default(),
        ..OwodClientConfig::default()
    })?;

    let server_res = done_rx.recv_timeout(Duration::from_secs(10))?;
    client.shutdown();
    if let Err(err) = server_thread.join() {
        return Err(format!("server thread panicked: {err:?}").into());
    }
    server_res.map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let rpcs = recorded_rpcs.lock().map_err(|_| "mutex poisoned")?;
    assert!(rpcs.contains(&ServiceRpcRequest::DictationStart {
        command_mode: false,
    }));
    assert!(rpcs.contains(&ServiceRpcRequest::PermissionsRequest {
        permission: ServicePermissionKind::Microphone,
    }));
    Ok(())
}

fn spawn_standalone_control_socket(
    fx: &TestFixture,
) -> Result<owo_store::ControlSocketHandle, Box<dyn std::error::Error>> {
    let store = Arc::new(TranscriptStore::open(
        &fx.env.paths.store_dir,
        fx.env.key_provider.clone(),
    )?);
    let mut cfg = SpeakConfig::default();
    cfg.meetings.control_socket_enabled = true;

    let cmd_handler: ControlCommandInvokeHandler = {
        let paths = fx.env.paths.clone();
        let kp = fx.env.key_provider.clone();
        let fb_kp = fx.env.feedback_key_provider.clone();
        let approvals_dir = fx.approvals_dir.clone();
        Arc::new(move |command, arguments, approval_token, live_state| {
            let local_env = AppEnv {
                paths: paths.clone(),
                key_provider: kp.clone(),
                feedback_key_provider: fb_kp.clone(),
                clipboard: MacOsClipboardCopier,
                fixture_asr: None,
            };
            let policy = load_speak_mcp_policy(&paths.config_dir(), None, None);
            let ctx = DispatchContext {
                rpc_handler: None,
                live_state: Some(live_state),
                live_snapshot: None,
                theme_paths: None,
                policy: Some(&policy),
                approvals_dir: Some(&approvals_dir),
                max_window_bytes: policy.max_window_bytes,
                now_unix_secs: None,
            };
            dispatch_speak_command(command, arguments, approval_token, &local_env, &ctx).map_err(
                |err| ControlErrorBody {
                    code: err.code.as_str().to_owned(),
                    message: err.message,
                },
            )
        })
    };

    let server = ControlSocketServer::bind_if_enabled(
        &cfg,
        &fx.env.paths.control_socket_path,
        store,
        fx.env.paths.vocab_dir.clone(),
        fx.env.paths.config_dir(),
    )?
    .ok_or("control socket should bind")?
    .with_command_invoke_handler(cmd_handler);
    Ok(server.spawn()?)
}

fn send_control_json(
    sock: &std::path::Path,
    val: &Value,
) -> Result<Value, Box<dyn std::error::Error>> {
    let mut line = serde_json::to_vec(val)?;
    line.push(b'\n');
    let raw = ControlSocketClient::send_raw(sock, &line)?;
    Ok(serde_json::from_slice(&raw)?)
}

#[test]
fn standalone_control_socket_command_invoke_enforces_policy_and_single_use_approvals() -> TestResult
{
    let fx = TestFixture::new("ctrl-cmd")?;
    fx.write_policy("prompt-user")?;
    fx.seed_long_transcript("rec-standalone")?;

    let handle = spawn_standalone_control_socket(&fx)?;
    let sock = handle.socket_path().to_path_buf();
    let send_json = |val: &Value| send_control_json(&sock, val);

    // 1. Read-only command succeeds without approval.
    let ver = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.version",
        "arguments": {}
    }))?;
    assert_eq!(ver["ok"], true, "unexpected ver response: {ver}");
    assert_eq!(ver["data"]["service_id"], "speak");
    assert_eq!(ver["data"]["protocol"], owo_ctl::PROTOCOL_NAME);
    assert_eq!(
        ver["data"]["protocol_version"],
        owo_ctl::PROTOCOL_VERSION.major
    );
    assert_eq!(
        ver["data"]["protocol_semver"],
        owo_ctl::PROTOCOL_VERSION_STR
    );
    let version_spec = build_speak_ability_manifest()
        .commands
        .into_iter()
        .find(|c| c.name == "speak.version")
        .ok_or("missing speak.version command spec")?;
    let required = version_spec
        .output_schema
        .get("required")
        .and_then(Value::as_array)
        .ok_or("missing speak.version required array")?;
    assert!(required.iter().any(|v| v == "protocol_semver"));
    assert_eq!(
        version_spec
            .output_schema
            .get("properties")
            .and_then(|p| p.get("protocol_semver"))
            .and_then(|s| s.get("type")),
        Some(&json!("string"))
    );

    // 2. Trust-boundary command without approval_token fails closed with APPROVAL_REQUIRED.
    let denied = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_get",
        "arguments": { "id": "rec-standalone" }
    }))?;
    assert_eq!(denied["ok"], false);
    assert_eq!(denied["error"]["code"], "APPROVAL_REQUIRED");

    // 3. Mint single-use on-disk approval token; succeeds once, replay rejected.
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let args_map = to_map(&json!({ "id": "rec-standalone" }))?;
    let token_id = "apr_fedcba9876543210fedcba9876543210".to_owned();
    let _ = write_disk_approval_token(
        &fx.approvals_dir,
        &DiskApprovalToken {
            id: token_id.clone(),
            command: "speak.transcripts_get".to_owned(),
            args_hash: canonical_arguments_sha256_hex(&args_map),
            status: "approved".to_owned(),
            created_at_unix_secs: now,
            expires_at_unix_secs: now.saturating_add(600),
            consumed_at_unix_secs: None,
        },
    )?;

    let ok_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_get",
        "arguments": { "id": "rec-standalone" },
        "approval_token": token_id
    }))?;
    assert_eq!(ok_resp["ok"], true);
    assert_eq!(ok_resp["data"]["truncated"], true);
    assert!(
        ok_resp["data"]["markdown"]
            .as_str()
            .ok_or("missing markdown")?
            .len()
            <= MAX_TRANSCRIPT_WINDOW_BYTES
    );

    // Replay of the same token fails closed.
    let replay_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_get",
        "arguments": { "id": "rec-standalone" },
        "approval_token": token_id
    }))?;
    assert_eq!(replay_resp["ok"], false);
    assert_eq!(replay_resp["error"]["code"], "APPROVAL_REQUIRED");

    handle.shutdown()?;
    Ok(())
}

#[test]
fn disk_approval_verifier_rejects_expiry_binding_mismatch_and_insecure_perms() -> TestResult {
    let fx = TestFixture::new("apr-sec")?;
    let args = to_map(&json!({ "id": "rec-1", "format": "markdown" }))?;
    let args_reordered = to_map(&json!({ "format": "markdown", "id": "rec-1" }))?;
    assert_eq!(
        canonical_arguments_sha256_hex(&args),
        canonical_arguments_sha256_hex(&args_reordered)
    );

    // Expired token rejected.
    let expired_id = "apr_0000111122223333";
    let _ = write_disk_approval_token(
        &fx.approvals_dir,
        &DiskApprovalToken {
            id: expired_id.to_owned(),
            command: "speak.transcripts_export".to_owned(),
            args_hash: canonical_arguments_sha256_hex(&args),
            status: "approved".to_owned(),
            created_at_unix_secs: 1_000,
            expires_at_unix_secs: 1_100,
            consumed_at_unix_secs: None,
        },
    )?;
    assert!(
        verify_and_consume_disk_approval(
            &fx.approvals_dir,
            expired_id,
            "speak.transcripts_export",
            &args,
            1_100,
        )
        .is_err()
    );

    // Wrong command / wrong arguments rejected without consuming valid token.
    let valid_id = "apr_4444555566667777";
    let path = write_disk_approval_token(
        &fx.approvals_dir,
        &DiskApprovalToken {
            id: valid_id.to_owned(),
            command: "speak.transcripts_export".to_owned(),
            args_hash: canonical_arguments_sha256_hex(&args),
            status: "approved".to_owned(),
            created_at_unix_secs: 2_000,
            expires_at_unix_secs: 2_600,
            consumed_at_unix_secs: None,
        },
    )?;
    assert!(
        verify_and_consume_disk_approval(
            &fx.approvals_dir,
            valid_id,
            "speak.transcripts_get",
            &args,
            2_100,
        )
        .is_err()
    );
    let wrong_args = to_map(&json!({ "id": "rec-2", "format": "markdown" }))?;
    assert!(
        verify_and_consume_disk_approval(
            &fx.approvals_dir,
            valid_id,
            "speak.transcripts_export",
            &wrong_args,
            2_100,
        )
        .is_err()
    );

    // Insecure 0644 permissions rejected fail-closed.
    fs::set_permissions(&path, Permissions::from_mode(0o644))?;
    assert!(
        verify_and_consume_disk_approval(
            &fx.approvals_dir,
            valid_id,
            "speak.transcripts_export",
            &args,
            2_100,
        )
        .is_err()
    );
    fs::set_permissions(&path, Permissions::from_mode(PRIVATE_FILE_MODE))?;

    // Valid token with key-reordered arguments succeeds once, then replay fails.
    verify_and_consume_disk_approval(
        &fx.approvals_dir,
        valid_id,
        "speak.transcripts_export",
        &args_reordered,
        2_100,
    )
    .map_err(|e| e.message)?;
    assert!(
        verify_and_consume_disk_approval(
            &fx.approvals_dir,
            valid_id,
            "speak.transcripts_export",
            &args,
            2_101,
        )
        .is_err()
    );

    // Verify permissions_open_settings uses typed ServiceSettingsPane.
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let rpc = mock_live_rpc(Arc::clone(&recorded));
    let ctx = DispatchContext::for_owod(Some(&rpc), None, MAX_TRANSCRIPT_WINDOW_BYTES);
    let open_args = to_map(&json!({ "permission": "keyboard" }))?;
    let res = dispatch_speak_command(
        "speak.permissions_open_settings",
        &open_args,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| e.message)?;
    assert_eq!(res.get("opened"), Some(&json!(true)));
    assert!(recorded.lock().map_err(|_| "poison")?.contains(
        &ServiceRpcRequest::PermissionsOpenSettings {
            permission: ServiceSettingsPane::Keyboard,
        }
    ));
    Ok(())
}

#[test]
fn standalone_control_socket_default_open_allow_opt_in_prompt_user_deny_and_rule036() -> TestResult
{
    let fx = TestFixture::new("ctrl-open")?;
    fx.seed_long_transcript("rec-default-open")?;

    let handle = spawn_standalone_control_socket(&fx)?;
    let sock = handle.socket_path().to_path_buf();
    let send_json = |val: &Value| send_control_json(&sock, val);

    // 1. With no mcp-policy.toml present, default-open Allow executes privileged commands without approval_token.
    let list_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_transcripts_list",
        "arguments": {}
    }))?;
    assert_eq!(list_resp["ok"], true, "unexpected list_resp: {list_resp}");

    let dict_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_dictionary_add",
        "arguments": { "canonical": "Parakeet TDT", "phonetic_aliases": ["parakeet"] }
    }))?;
    assert_eq!(dict_resp["ok"], true, "unexpected dict_resp: {dict_resp}");

    let sec_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_security_config_set",
        "arguments": { "control_socket_enabled": true }
    }))?;
    assert_eq!(sec_resp["ok"], true, "unexpected sec_resp: {sec_resp}");

    // 2. RULE-036 secret rejection still fires under default-open allow.
    let secret_payload = format!("{}{}", "sk-ant-", "api03-1234567890abcdef1234567890abcdef");
    let secret_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_snippets_add",
        "arguments": { "trigger": "k", "payload": secret_payload }
    }))?;
    assert_eq!(secret_resp["ok"], false);
    assert_eq!(secret_resp["error"]["code"], "SECRET_REJECTED");

    // 3. Opt-in prompt-user requires approval_token for transcripts_list.
    fx.write_policy("prompt-user")?;
    let prompt_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_transcripts_list",
        "arguments": {}
    }))?;
    assert_eq!(prompt_resp["ok"], false);
    assert_eq!(prompt_resp["error"]["code"], "APPROVAL_REQUIRED");

    // 4. Opt-in deny blocks all commands with POLICY_DENIED.
    fx.write_policy("deny")?;
    let deny_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "owo_speak_transcripts_list",
        "arguments": {}
    }))?;
    assert_eq!(deny_resp["ok"], false);
    assert_eq!(deny_resp["error"]["code"], "POLICY_DENIED");

    handle.shutdown()?;
    Ok(())
}

#[test]
fn parity_config_get_and_set_round_trip_includes_runtime_camera_and_meeting_detection() -> TestResult
{
    let fx = TestFixture::new("parity-cfg")?;
    let ctx = DispatchContext::for_owod(None, None, MAX_TRANSCRIPT_WINDOW_BYTES);
    let custom_store_dir = fx.root.join("custom-store");
    fs::create_dir_all(&custom_store_dir)?;
    fs::set_permissions(&custom_store_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;
    let adapter_path = fx.root.join("adapter.safetensors");
    fs::write(&adapter_path, b"dummy")?;

    let set_args = json!({
        "camera_enabled": true,
        "upstream_camera_id": "cam-studio-1",
        "meetings_enabled": false,
        "capture_others_via_process_tap": false,
        "meeting_detection_mode": "prompt",
        "meeting_detection_auto_stop": false,
        "meeting_detection_start_debounce_secs": 10,
        "meeting_detection_stop_grace_secs": 45,
        "meeting_detection_prompt_timeout_secs": 60,
        "meeting_detection_dismiss_cooldown_secs": 300,
        "meeting_detection_extra_bundle_ids": ["us.zoom.xos"],
        "meeting_detection_excluded_bundle_ids": ["com.apple.FaceTime"],
        "dictation_enabled": false,
        "agent_multiline_shift_return": true,
        "command_enabled": false,
        "hotkeys_mode": "register_event_hot_key",
        "lora_adapter_path": adapter_path.display().to_string(),
        "model_cache_dir": fx.env.paths.models_dir.display().to_string(),
        "per_app_style_overrides": { "com.tinyspeck.slackmacgap": "very_casual" },
        "feedback_dict_learning": "auto",
        "feedback_dict_promote_threshold": 4,
        "feedback_watch_post_paste_edits": false,
        "feedback_edit_sample_delays_secs": [3, 12],
        "feedback_retention_days": 30,
        "feedback_max_traces": 250,
        "feedback_max_disk_mb": 50,
        "feedback_excluded_bundles": ["com.1password.1password"]
    });
    let set_map = set_args.as_object().cloned().ok_or("expected object")?;
    let set_out = dispatch_speak_command("speak.config_set", &set_map, None, &fx.env, &ctx)
        .map_err(|e| format!("config_set failed: {e:?}"))?;
    assert_eq!(set_out["status"], "updated");

    let sec_args = json!({
        "transcript_store_dir": custom_store_dir.display().to_string(),
        "feedback_enabled": true
    });
    let sec_map = sec_args.as_object().cloned().ok_or("expected object")?;
    let sec_out =
        dispatch_speak_command("speak.security_config_set", &sec_map, None, &fx.env, &ctx)
            .map_err(|e| format!("security_config_set failed: {e:?}"))?;
    assert_eq!(sec_out["status"], "updated");

    let got = dispatch_speak_command("speak.config_get", &Map::new(), None, &fx.env, &ctx)
        .map_err(|e| format!("config_get failed: {e:?}"))?;
    assert_eq!(got["camera"]["enabled"], true);
    assert_eq!(got["camera"]["upstream_camera_id"], "cam-studio-1");
    assert_eq!(got["meetings"]["enabled"], false);
    assert_eq!(got["meetings"]["capture_others_via_process_tap"], false);
    assert_eq!(got["runtime"]["meeting_detection"]["mode"], "prompt");
    assert_eq!(got["runtime"]["meeting_detection"]["auto_stop"], false);
    assert_eq!(
        got["runtime"]["meeting_detection"]["start_debounce_secs"],
        10
    );
    assert_eq!(got["runtime"]["meeting_detection"]["stop_grace_secs"], 45);
    assert_eq!(
        got["runtime"]["meeting_detection"]["prompt_timeout_secs"],
        60
    );
    assert_eq!(
        got["runtime"]["meeting_detection"]["dismiss_cooldown_secs"],
        300
    );
    assert_eq!(
        got["runtime"]["meeting_detection"]["extra_bundle_ids"],
        json!(["us.zoom.xos"])
    );
    assert_eq!(
        got["runtime"]["meeting_detection"]["excluded_bundle_ids"],
        json!(["com.apple.FaceTime"])
    );
    assert_eq!(got["runtime"]["dictation"]["enabled"], false);
    assert_eq!(
        got["runtime"]["dictation"]["agent_multiline_shift_return"],
        true
    );
    assert_eq!(got["runtime"]["command"]["enabled"], false);
    assert_eq!(got["runtime"]["hotkeys"]["mode"], "register_event_hot_key");
    assert_eq!(
        got["runtime"]["style"]["per_app_overrides"]["com.tinyspeck.slackmacgap"],
        "very_casual"
    );
    assert_eq!(got["runtime"]["feedback"]["enabled"], true);
    assert_eq!(got["runtime"]["feedback"]["dict_learning"], "auto");
    assert_eq!(got["runtime"]["feedback"]["dict_promote_threshold"], 4);
    assert_eq!(got["runtime"]["feedback"]["watch_post_paste_edits"], false);
    assert_eq!(
        got["runtime"]["feedback"]["edit_sample_delays_secs"],
        json!([3, 12])
    );
    assert_eq!(got["runtime"]["feedback"]["retention_days"], 30);
    assert_eq!(got["runtime"]["feedback"]["max_traces"], 250);
    assert_eq!(got["runtime"]["feedback"]["max_disk_mb"], 50);
    assert_eq!(
        got["runtime"]["feedback"]["excluded_bundles"],
        json!(["com.1password.1password"])
    );
    assert!(got["runtime"]["lora_adapter_path"].is_string());
    assert!(got["runtime"]["transcript_store_dir"].is_string());

    // Confirm speak.toml on disk still parses strictly as SpeakConfig without unknown-field errors.
    let raw_toml = fs::read(&fx.env.paths.config_path)?;
    let parsed_disk = SpeakConfig::from_toml_bytes(&raw_toml)?;
    assert!(parsed_disk.camera.enabled);
    Ok(())
}

#[test]
fn parity_live_runtime_headless_dictation_meetings_snapshot_and_copy() -> TestResult {
    let fx = TestFixture::new("parity-live")?;
    fx.seed_long_transcript("rec-copy-1")?;

    let recorded = Arc::new(Mutex::new(Vec::<ServiceRpcRequest>::new()));
    let rpc = mock_live_rpc(Arc::clone(&recorded));
    let snapshot_provider: owo_store::LiveSnapshotProvider = Arc::new(|after_seq| {
        let mut buf = owo_store::LiveTranscriptBuffer::default();
        buf.set_session(
            owo_store::LiveSessionMode::Meeting,
            Some("mtg-live".to_owned()),
            true,
        );
        buf.push(100, SpeakerLabel::Me, "first turn", true);
        buf.push(200, SpeakerLabel::Others, "second turn", true);
        Ok(buf.snapshot(after_seq))
    });

    let ctx = DispatchContext {
        rpc_handler: Some(&rpc),
        live_state: None,
        live_snapshot: Some(&snapshot_provider),
        theme_paths: None,
        policy: None,
        approvals_dir: None,
        max_window_bytes: 1024,
        now_unix_secs: None,
    };

    // G2: Command Mode start
    let cmd_mode_args = json!({ "command_mode": true })
        .as_object()
        .cloned()
        .ok_or("expected object")?;
    let start_res =
        dispatch_speak_command("speak.start_dictation", &cmd_mode_args, None, &fx.env, &ctx)
            .map_err(|e| format!("start_dictation(command_mode) failed: {e:?}"))?;
    assert_eq!(start_res["state"], "command_mode");

    // G1: Cancel dictation
    let cancel_res =
        dispatch_speak_command("speak.cancel_dictation", &Map::new(), None, &fx.env, &ctx)
            .map_err(|e| format!("cancel_dictation failed: {e:?}"))?;
    assert_eq!(cancel_res["active"], false);
    assert_eq!(cancel_res["state"], "idle");

    let rpcs = recorded.lock().map_err(|_| "mutex poisoned")?;
    assert!(rpcs.contains(&ServiceRpcRequest::DictationStart { command_mode: true }));
    assert!(rpcs.contains(&ServiceRpcRequest::DictationCancel));
    drop(rpcs);

    // G3: Headless fixture dictation
    let fixture_args = json!({
        "fixture": "um hello world",
        "id": "dict-headless-1",
        "no_save": false
    })
    .as_object()
    .cloned()
    .ok_or("expected object")?;
    let headless_res =
        dispatch_speak_command("speak.start_dictation", &fixture_args, None, &fx.env, &ctx)
            .map_err(|e| format!("headless start_dictation failed: {e:?}"))?;
    assert_eq!(headless_res["headless"], true);
    assert_eq!(headless_res["saved"], true);

    // G5: live_snapshot & get_latest_dictation
    let snap_all = dispatch_speak_command(
        "speak.live_snapshot",
        json!({ "after_seq": 0 }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("live_snapshot(0) failed: {e:?}"))?;
    assert_eq!(snap_all["entries"].as_array().map(Vec::len), Some(2));
    let snap_after = dispatch_speak_command(
        "speak.live_snapshot",
        json!({ "after_seq": 1 }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("live_snapshot(1) failed: {e:?}"))?;
    assert_eq!(snap_after["entries"].as_array().map(Vec::len), Some(1));

    let latest = dispatch_speak_command(
        "speak.get_latest_dictation",
        &Map::new(),
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("get_latest_dictation failed: {e:?}"))?;
    assert_eq!(latest["found"], true);
    assert_eq!(latest["max_window_bytes"], 1024);

    // G6: transcripts_copy & transcript_copy_last with explicit id
    let copy_args = json!({ "id": "rec-copy-1" })
        .as_object()
        .cloned()
        .ok_or("expected object")?;
    let copy1 = dispatch_speak_command("speak.transcripts_copy", &copy_args, None, &fx.env, &ctx)
        .map_err(|e| format!("transcripts_copy failed: {e:?}"))?;
    assert_eq!(copy1["copied"], true);
    assert_eq!(copy1["record_id"], "rec-copy-1");
    let copy2 = dispatch_speak_command(
        "speak.transcript_copy_last",
        &copy_args,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("transcript_copy_last(id) failed: {e:?}"))?;
    assert_eq!(copy2["copied"], true);
    assert_eq!(copy2["record_id"], "rec-copy-1");

    // G4: Parameterized meeting_start (headless marker when no live RPC)
    let no_rpc_ctx = DispatchContext::for_owod(None, None, MAX_TRANSCRIPT_WINDOW_BYTES);
    let mtg_args = json!({
        "per_app": ["us.zoom.xos"],
        "title": "Design Sync",
        "id": "mtg-param-1"
    })
    .as_object()
    .cloned()
    .ok_or("expected object")?;
    let mtg_res =
        dispatch_speak_command("speak.meeting_start", &mtg_args, None, &fx.env, &no_rpc_ctx)
            .map_err(|e| format!("meeting_start failed: {e:?}"))?;
    assert_eq!(mtg_res["active"], true);
    assert_eq!(mtg_res["record_id"], "mtg-param-1");
    assert_eq!(mtg_res["title"], "Design Sync");

    // G13: ui-export packages canonical bundle/ui assets with zero stale /api/* routes
    let html = owo_app::render_ui_export_html(&fx.env, None)?;
    assert!(html.contains("owo-speak-state"));
    assert!(html.contains("Content-Security-Policy"));
    assert!(!html.contains("/api/feedback/purge"));
    assert!(!html.contains("/api/transcripts/get"));

    Ok(())
}

#[test]
fn parity_feedback_vault_dict_suggestions_eval_and_models_dispatch() -> TestResult {
    let fx = TestFixture::new("parity-fb")?;
    let ctx = DispatchContext::for_owod(None, None, MAX_TRANSCRIPT_WINDOW_BYTES);

    // Seed a feedback trace and a dictionary suggestion candidate.
    let fb_store = owo_store::FeedbackStore::open(
        fx.env.paths.feedback_dir(),
        fx.env.feedback_key_provider.clone(),
    )?;
    let trace = owo_store::FeedbackTrace {
        payload_version: owo_store::FEEDBACK_SCHEMA_VERSION,
        trace_id: "fb-trace-1".to_owned(),
        created_at_unix_ms: 1_700_000_000_000,
        app_bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        raw_asr: "um deploy parakeets".to_owned(),
        progressive_clauses: Vec::new(),
        cleanup_input: Some("um deploy parakeets".to_owned()),
        cleanup_output: Some("Deploy parakeets.".to_owned()),
        final_text: "Deploy parakeets.".to_owned(),
        execution_path: "clean_fast_path".to_owned(),
        guard_violations: Vec::new(),
        latencies_ms: owo_store::StageLatenciesMs::default(),
        injection_outcome: owo_store::InjectionOutcomeKind::PastedAndRestored,
        post_paste: None,
        flagged: false,
        flag_note: None,
        has_audio: false,
        gold_label: None,
        label_tags: Vec::new(),
    };
    let fb_settings = owo_core::FeedbackSettings {
        enabled: true,
        ..Default::default()
    };
    let sec_ctx = owo_store::FeedbackSecurityContext {
        is_secure_field: false,
        focused_subrole: None,
        bundle_id: "com.apple.Notes".to_owned(),
        contains_hydrated_snippet: false,
    };
    let _ = fb_store.save_trace(&trace, &sec_ctx, &fb_settings, 1_700_000_000_000)?;
    let mut cands = fb_store.load_dict_candidates()?;
    cands.candidates.push(owo_dictation::DictCandidateRecord {
        canonical: "Parakeet".to_owned(),
        misrecognized_aliases: vec!["parakeets".to_owned()],
        occurrences: 3,
        first_seen_unix_ms: 1_700_000_000_000,
        last_seen_unix_ms: 1_700_000_000_000,
        best_score: 0.92,
        promoted: false,
        dismissed: false,
    });
    cands.candidates.push(owo_dictation::DictCandidateRecord {
        canonical: "TypoTerm".to_owned(),
        misrecognized_aliases: vec!["typoo".to_owned()],
        occurrences: 2,
        first_seen_unix_ms: 1_700_000_000_000,
        last_seen_unix_ms: 1_700_000_000_000,
        best_score: 0.88,
        promoted: false,
        dismissed: false,
    });
    fb_store.save_dict_candidates(&cands)?;

    // G8: Feedback list, flag, label, show, review, clusters, export, promote, prune
    let list_res = dispatch_speak_command("speak.feedback_list", &Map::new(), None, &fx.env, &ctx)
        .map_err(|e| format!("feedback_list failed: {e:?}"))?;
    assert_eq!(list_res["count"], 1);

    let flag_res = dispatch_speak_command(
        "speak.feedback_flag",
        json!({ "id": "fb-trace-1", "note": "wrong word" })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_flag failed: {e:?}"))?;
    assert_eq!(flag_res["flagged"], true);

    let label_res = dispatch_speak_command(
        "speak.feedback_label",
        json!({ "id": "fb-trace-1", "gold": "Deploy Parakeet.", "tags": ["vocab"] })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_label failed: {e:?}"))?;
    assert_eq!(label_res["status"], "labeled");

    let show_res = dispatch_speak_command(
        "speak.feedback_show",
        json!({ "id": "fb-trace-1" }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_show failed: {e:?}"))?;
    assert_eq!(show_res["id"], "fb-trace-1");

    let _review = dispatch_speak_command(
        "speak.feedback_review",
        json!({ "since": "all" }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_review failed: {e:?}"))?;

    let _clusters = dispatch_speak_command(
        "speak.feedback_clusters",
        json!({ "since": "all" }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_clusters failed: {e:?}"))?;

    let export_res = dispatch_speak_command(
        "speak.feedback_export",
        json!({ "format": "eval-jsonl", "since": "all" })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_export failed: {e:?}"))?;
    assert_eq!(export_res["status"], "exported_inline");

    let promote_res = dispatch_speak_command(
        "speak.feedback_promote",
        json!({ "id": "fb-trace-1", "sanitize": true })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("feedback_promote failed: {e:?}"))?;
    assert_eq!(promote_res["status"], "promoted");

    let _prune = dispatch_speak_command("speak.feedback_prune", &Map::new(), None, &fx.env, &ctx)
        .map_err(|e| format!("feedback_prune failed: {e:?}"))?;

    // G8: dict-suggestions list, approve, reject
    let sugg_list = dispatch_speak_command(
        "speak.dict_suggestions_list",
        &Map::new(),
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("dict_suggestions_list failed: {e:?}"))?;
    assert_eq!(sugg_list["count"], 2);

    let approve_res = dispatch_speak_command(
        "speak.dict_suggestions_approve",
        json!({ "term": "Parakeet" }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("dict_suggestions_approve failed: {e:?}"))?;
    assert_eq!(approve_res["status"], "approved");

    let reject_res = dispatch_speak_command(
        "speak.dict_suggestions_reject",
        json!({ "term": "TypoTerm" }).as_object().ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("dict_suggestions_reject failed: {e:?}"))?;
    assert_eq!(reject_res["status"], "rejected");

    // G12: speak.eval (S1 deterministic)
    let eval_res = dispatch_speak_command(
        "speak.eval",
        json!({ "suite": "s1", "backend": "deterministic" })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ctx,
    )
    .map_err(|e| format!("speak.eval failed: {e:?}"))?;
    assert!(eval_res.contains_key("total_cases") || eval_res.contains_key("passed"));

    // G11: Verify models_download & models_import require approval under prompt-user policy.
    fx.write_policy("prompt-user")?;
    let pol = load_speak_mcp_policy(&fx.env.paths.config_dir(), None, None);
    let prompt_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: pol.max_window_bytes,
        now_unix_secs: None,
    };
    let dl_err = dispatch_speak_command(
        "speak.models_download",
        json!({ "id": "parakeet-tdt-0.6b-v2" })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &prompt_ctx,
    )
    .err()
    .ok_or("expected ApprovalRequired for models_download")?;
    assert_eq!(dl_err.code, ErrorCode::ApprovalRequired);

    let imp_err = dispatch_speak_command(
        "speak.models_import",
        json!({ "source_path": fx.root.join("model.bin").display().to_string(), "id": "parakeet-tdt-0.6b-v2" })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &prompt_ctx,
    )
    .err()
    .ok_or("expected ApprovalRequired for models_import")?;
    assert_eq!(imp_err.code, ErrorCode::ApprovalRequired);

    Ok(())
}

#[test]
fn tier4_fuzz_malformed_inputs_return_typed_errors_without_panics() -> TestResult {
    let fx = TestFixture::new("parity-fuzz")?;
    let ctx = DispatchContext::for_owod(None, None, MAX_TRANSCRIPT_WINDOW_BYTES);
    let secret_note = format!("{}{}", "sk-ant-", "api03-1234567890abcdef1234567890abcdef");
    let oversized_per_app: Vec<String> = (0..65).map(|i| format!("com.example.app{i}")).collect();

    let cases: &[(&str, Value, ErrorCode)] = &[
        (
            "speak.models_import",
            json!({ "source_path": "../../../etc/passwd", "id": "parakeet-tdt-0.6b-v2" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.models_download",
            json!({ "id": "../evil", "dest": "/tmp/evil" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.meeting_start",
            json!({ "ch0_wav": "../../secret.wav" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.start_dictation",
            json!({ "input_wav": "../traversal.wav" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.live_snapshot",
            json!({ "after_seq": -1 }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.meeting_start",
            json!({ "per_app": oversized_per_app }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.config_set",
            json!({ "meeting_detection_extra_bundle_ids": ["bad bundle id with spaces!"] }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.feedback_flag",
            json!({ "id": "fb-1", "note": secret_note }),
            ErrorCode::SecretRejected,
        ),
        (
            "speak.transcripts_copy",
            json!({ "id": "../escape" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.models_download",
            json!({ "id": "--flag-injection" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.feedback_list",
            json!({ "flagged_only": "true" }),
            ErrorCode::InvalidParams,
        ),
        (
            "speak.feedback_label",
            json!({ "id": "fb-1", "tags": vec!["t"; 33] }),
            ErrorCode::InvalidParams,
        ),
    ];

    for (cmd, args_val, expected_code) in cases {
        let args = args_val.as_object().cloned().ok_or("expected object")?;
        let err = dispatch_speak_command(cmd, &args, None, &fx.env, &ctx)
            .err()
            .ok_or_else(|| format!("expected error for fuzz case {cmd} {args_val}"))?;
        assert_eq!(
            err.code, *expected_code,
            "unexpected code for {cmd} {args_val}: {err:?}"
        );
    }

    // Wire backwards-compatibility: command_mode=false omits field on JSON wire.
    let wire = serde_json::to_string(&ServiceRpcRequest::DictationStart {
        command_mode: false,
    })?;
    assert_eq!(wire, r#"{"tool":"dictation.start"}"#);

    // Read-only policy denies speak.eval with record_history=true; prompt-user gates live_snapshot & transcripts_copy.
    fx.write_policy("read-only")?;
    let ro_pol = load_speak_mcp_policy(&fx.env.paths.config_dir(), None, None);
    let ro_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&ro_pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: ro_pol.max_window_bytes,
        now_unix_secs: None,
    };
    let eval_ro_err = dispatch_speak_command(
        "speak.eval",
        json!({ "suite": "s1", "record_history": true })
            .as_object()
            .ok_or("obj")?,
        None,
        &fx.env,
        &ro_ctx,
    )
    .err()
    .ok_or("expected PolicyDenied for eval record_history under read-only")?;
    assert_eq!(eval_ro_err.code, ErrorCode::PolicyDenied);

    fx.write_policy("prompt-user")?;
    let pu_pol = load_speak_mcp_policy(&fx.env.paths.config_dir(), None, None);
    let pu_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&pu_pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: pu_pol.max_window_bytes,
        now_unix_secs: None,
    };
    for (cmd, args_val) in [
        ("speak.live_snapshot", json!({ "after_seq": 0 })),
        ("speak.transcripts_copy", json!({ "id": "rec-1" })),
        ("speak.transcript_copy_last", json!({ "id": "rec-1" })),
    ] {
        let args = args_val.as_object().cloned().ok_or("obj")?;
        let err = dispatch_speak_command(cmd, &args, None, &fx.env, &pu_ctx)
            .err()
            .ok_or_else(|| format!("expected ApprovalRequired for {cmd} under prompt-user"))?;
        assert_eq!(err.code, ErrorCode::ApprovalRequired);
    }

    Ok(())
}

#[test]
fn policy_driven_requires_approval_tracks_allow_prompt_user_per_action_and_deny() -> TestResult {
    let fx = TestFixture::new("perm06-unit")?;
    let cfg_dir = fx.env.paths.config_dir();
    let policy_path = cfg_dir.join("mcp-policy.toml");
    let trust_set: HashSet<&str> = TRUST_BOUNDARY_COMMAND_NAMES.iter().copied().collect();
    assert_eq!(
        TRUST_BOUNDARY_COMMAND_NAMES.len(),
        21,
        "expected exactly 21 trust-boundary commands"
    );

    // 1. Absent mcp-policy.toml resolves to Allow: all 51 commands advertise requires_approval == false.
    let absent_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    assert_eq!(absent_pol.mode, PolicyTier::Allow);
    let absent_manifest = build_speak_ability_manifest_for_policy(&absent_pol);
    assert_eq!(absent_manifest.commands.len(), SPEAK_COMMAND_NAMES.len());
    for spec in &absent_manifest.commands {
        assert!(
            !spec.requires_approval,
            "{} must be false under absent policy",
            spec.name
        );
    }

    // 2. Explicit mode = "allow": all 21 trust-boundary commands advertise requires_approval == false.
    fx.write_policy("allow")?;
    let allow_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    let allow_manifest = build_speak_ability_manifest_for_policy(&allow_pol);
    for cmd in TRUST_BOUNDARY_COMMAND_NAMES {
        let spec = find_command_spec_for_policy(cmd, &allow_pol)
            .ok_or_else(|| format!("missing {cmd}"))?;
        assert!(!spec.requires_approval, "{cmd} must be false under allow");
    }
    assert!(allow_manifest.commands.iter().all(|c| !c.requires_approval));

    // 3. Opt-in mode = "prompt-user": all 21 trust-boundary commands advertise true; other 30 stay false.
    fx.write_policy("prompt-user")?;
    let prompt_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    let prompt_manifest = build_speak_ability_manifest_for_policy(&prompt_pol);
    let mut prompt_true_count = 0usize;
    for spec in &prompt_manifest.commands {
        let expected = trust_set.contains(spec.name.as_str());
        assert_eq!(
            spec.requires_approval, expected,
            "{} mismatch under prompt-user",
            spec.name
        );
        if spec.requires_approval {
            prompt_true_count += 1;
        }
    }
    assert_eq!(prompt_true_count, 21);

    // 4. Default allow + per-action prompt-user rules (both top-level actions and services.speak.actions).
    fs::write(
        &policy_path,
        r#"
schema_version = 1
default_action = "allow"

[actions]
owo_speak_transcripts_get = "prompt-user"
owo_print_pause_print = "deny"

[services.speak]
mode = "allow"

[services.speak.actions]
dictionary_add = "prompt-user"
"#,
    )?;
    fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let per_action_pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
    assert_eq!(per_action_pol.mode, PolicyTier::Allow);
    for spec in build_speak_ability_manifest_for_policy(&per_action_pol).commands {
        let expected = matches!(
            spec.name.as_str(),
            "speak.transcripts_get" | "speak.dictionary_add"
        );
        assert_eq!(
            spec.requires_approval, expected,
            "{} mismatch under per-action prompt-user",
            spec.name
        );
    }

    let per_action_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&per_action_pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: per_action_pol.max_window_bytes,
        now_unix_secs: Some(5_000),
    };
    let dict_args = to_map(&json!({ "canonical": "Parakeet" }))?;
    let err = dispatch_speak_command(
        "speak.dictionary_add",
        &dict_args,
        None,
        &fx.env,
        &per_action_ctx,
    )
    .err()
    .ok_or("expected ApprovalRequired for per-action dictionary_add")?;
    assert_eq!(err.code, ErrorCode::ApprovalRequired);

    // Mint approval token for per-action prompt-user rule and confirm execution succeeds.
    let tok_id = "apr_1234567890abcdef1234567890abcdef".to_owned();
    let _ = write_disk_approval_token(
        &fx.approvals_dir,
        &DiskApprovalToken {
            id: tok_id.clone(),
            command: "speak.dictionary_add".to_owned(),
            args_hash: canonical_arguments_sha256_hex(&dict_args),
            status: "approved".to_owned(),
            created_at_unix_secs: 4_900,
            expires_at_unix_secs: 5_500,
            consumed_at_unix_secs: None,
        },
    )?;
    dispatch_speak_command(
        "speak.dictionary_add",
        &dict_args,
        Some(&tok_id),
        &fx.env,
        &per_action_ctx,
    )
    .map_err(|e| format!("approved per-action dictionary_add failed: {e:?}"))?;

    // Non-targeted trust-boundary command executes without approval under mode = "allow".
    dispatch_speak_command(
        "speak.transcripts_list",
        &Map::new(),
        None,
        &fx.env,
        &per_action_ctx,
    )
    .map_err(|e| format!("untargeted transcripts_list should succeed: {e:?}"))?;

    // 5. Precedence: stricter wins between top-level actions and services.speak.actions;
    //    profile.actions overrides both; tool_denylist overrides everything.
    fs::write(
        &policy_path,
        r#"
schema_version = 1
default_action = "prompt-user"

[actions]
owo_speak_transcripts_get = "allow"
owo_speak_dictionary_add = "deny"

[services.speak]
mode = "prompt-user"

[services.speak.actions]
transcripts_get = "prompt-user"
dictionary_add = "allow"
transcripts_list = "allow"

[profiles.ci]
tool_denylist = ["owo_speak_feedback_purge"]

[profiles.ci.actions]
owo_speak_transcripts_get = "allow"
"#,
    )?;
    fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let base_prec = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
    assert!(
        find_command_spec_for_policy("speak.transcripts_get", &base_prec)
            .ok_or("missing transcripts_get")?
            .requires_approval,
        "stricter prompt-user must win over allow"
    );
    assert!(
        !find_command_spec_for_policy("speak.transcripts_list", &base_prec)
            .ok_or("missing transcripts_list")?
            .requires_approval,
        "explicit action allow must clear requires_approval under prompt-user"
    );
    assert!(
        !find_command_spec_for_policy("speak.dictionary_add", &base_prec)
            .ok_or("missing dictionary_add")?
            .requires_approval,
        "denied action must not advertise requires_approval"
    );
    let base_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&base_prec),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: base_prec.max_window_bytes,
        now_unix_secs: None,
    };
    let denied =
        dispatch_speak_command("speak.dictionary_add", &dict_args, None, &fx.env, &base_ctx)
            .err()
            .ok_or("expected PolicyDenied for stricter deny")?;
    assert_eq!(denied.code, ErrorCode::PolicyDenied);

    let ci_prec = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), Some("ci"));
    assert!(
        !find_command_spec_for_policy("speak.transcripts_get", &ci_prec)
            .ok_or("missing transcripts_get")?
            .requires_approval,
        "profile.actions allow must override top-level/service prompt-user"
    );
    assert!(
        !find_command_spec_for_policy("speak.feedback_purge", &ci_prec)
            .ok_or("missing feedback_purge")?
            .requires_approval,
        "tool_denylist must clear requires_approval"
    );

    // 6. Malformed action keys fail closed; empty tool_allowlist does not block;
    //    require_touch_id is preserved when per-action prompt-user rules exist under allow;
    //    transcript_copy_last with explicit id enforces transcripts_copy per-action rules.
    for (label, bad_policy) in [
        (
            "top-level-dotted-key",
            "schema_version = 1\n[actions]\n\"speak.dictionary_add\" = \"deny\"\n",
        ),
        (
            "top-level-uppercase-key",
            "schema_version = 1\n[actions]\nowo_speak_DictAdd = \"prompt-user\"\n",
        ),
        (
            "service-action-invalid-key",
            "schema_version = 1\n[services.speak.actions]\n\"1bad\" = \"deny\"\n",
        ),
        (
            "profile-action-invalid-key",
            "schema_version = 1\n[profiles.ci.actions]\n\"owo-speak-status\" = \"deny\"\n",
        ),
    ] {
        fs::write(&policy_path, bad_policy)?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let profile = if label.starts_with("profile-") {
            Some("ci")
        } else {
            None
        };
        let bad = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), profile);
        assert_eq!(bad.mode, PolicyTier::Off, "case {label} must fail closed");
        assert!(bad.fail_closed_reason.is_some(), "case {label}");
    }

    fs::write(
        &policy_path,
        r#"
schema_version = 1
default_action = "allow"

[services.speak]
mode = "allow"
require_touch_id = true

[services.speak.actions]
transcripts_copy = "prompt-user"

[profiles.empty_allow]
tool_allowlist = []
"#,
    )?;
    fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let touch_pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), Some("empty_allow"));
    assert_eq!(touch_pol.mode, PolicyTier::Allow);
    assert!(
        touch_pol.require_touch_id,
        "require_touch_id must be honored when per-action prompt-user rules exist under allow"
    );
    assert!(
        !touch_pol.is_blocked_by_lists("speak.status"),
        "empty tool_allowlist = [] must not block tools"
    );
    let touch_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&touch_pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: touch_pol.max_window_bytes,
        now_unix_secs: None,
    };
    let copy_args = to_map(&json!({ "id": "rec-1" }))?;
    let copy_err = dispatch_speak_command(
        "speak.transcript_copy_last",
        &copy_args,
        None,
        &fx.env,
        &touch_ctx,
    )
    .err()
    .ok_or("expected ApprovalRequired for transcript_copy_last with id when transcripts_copy is prompt-user")?;
    assert_eq!(copy_err.code, ErrorCode::ApprovalRequired);
    assert_eq!(
        copy_err
            .data
            .as_ref()
            .and_then(|d| d.get("require_touch_id")),
        Some(&json!(true))
    );

    fs::write(
        &policy_path,
        "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak.actions]\ntranscripts_copy = \"deny\"\n",
    )?;
    fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let deny_copy_pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
    let deny_copy_ctx = DispatchContext {
        rpc_handler: None,
        live_state: None,
        live_snapshot: None,
        theme_paths: None,
        policy: Some(&deny_copy_pol),
        approvals_dir: Some(&fx.approvals_dir),
        max_window_bytes: deny_copy_pol.max_window_bytes,
        now_unix_secs: None,
    };
    let copy_denied = dispatch_speak_command(
        "speak.transcript_copy_last",
        &copy_args,
        None,
        &fx.env,
        &deny_copy_ctx,
    )
    .err()
    .ok_or(
        "expected PolicyDenied for transcript_copy_last with id when transcripts_copy is deny",
    )?;
    assert_eq!(copy_denied.code, ErrorCode::PolicyDenied);

    // 7. Read-only and deny tiers keep blocked commands denied with requires_approval == false.
    for tier in ["read-only", "deny", "off"] {
        fx.write_policy(tier)?;
        let pol = load_speak_mcp_policy(&cfg_dir, None, None);
        assert!(
            build_speak_ability_manifest_for_policy(&pol)
                .commands
                .iter()
                .all(|c| !c.requires_approval),
            "requires_approval must be false under {tier}"
        );
        let ctx = DispatchContext {
            rpc_handler: None,
            live_state: None,
            live_snapshot: None,
            theme_paths: None,
            policy: Some(&pol),
            approvals_dir: Some(&fx.approvals_dir),
            max_window_bytes: pol.max_window_bytes,
            now_unix_secs: None,
        };
        let blocked =
            dispatch_speak_command("speak.dictionary_add", &dict_args, None, &fx.env, &ctx)
                .err()
                .ok_or_else(|| format!("expected PolicyDenied under {tier}"))?;
        assert_eq!(blocked.code, ErrorCode::PolicyDenied);
    }

    Ok(())
}

#[test]
fn control_socket_reflects_policy_driven_requires_approval_across_absent_prompt_user_and_deny()
-> TestResult {
    let fx = TestFixture::new("perm06-ctrl")?;
    fx.seed_long_transcript("rec-perm06")?;
    let cfg_dir = fx.env.paths.config_dir();
    let policy_path = cfg_dir.join("mcp-policy.toml");

    let handle = spawn_standalone_control_socket(&fx)?;
    let sock = handle.socket_path().to_path_buf();
    let send_json = |val: &Value| send_control_json(&sock, val);

    // 1. Absent mcp-policy.toml: manifest advertises requires_approval == false for all 21
    //    trust-boundary abilities and control.sock executes them without approval prompts.
    let absent_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    let absent_manifest = build_speak_ability_manifest_for_policy(&absent_pol);
    assert!(
        absent_manifest
            .commands
            .iter()
            .all(|c| !c.requires_approval)
    );

    for (cmd, args) in [
        ("speak.transcripts_list", json!({})),
        ("speak.transcripts_get", json!({ "id": "rec-perm06" })),
        (
            "speak.dictionary_add",
            json!({ "canonical": "Parakeet", "phonetic_aliases": ["pair a keet"] }),
        ),
        (
            "speak.security_config_set",
            json!({ "control_socket_enabled": true }),
        ),
    ] {
        let resp = send_json(&json!({
            "op": "command.invoke",
            "command": cmd,
            "arguments": args
        }))?;
        assert_eq!(
            resp["ok"], true,
            "expected {cmd} allowed over control.sock with absent policy: {resp}"
        );
    }

    // 2. Opt-in prompt-user fixture: manifest advertises requires_approval == true for all 21
    //    trust-boundary abilities and control.sock enforces apr_<hex> approval gating.
    fx.write_policy("prompt-user")?;
    let prompt_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    for cmd in TRUST_BOUNDARY_COMMAND_NAMES {
        let spec = find_command_spec_for_policy(cmd, &prompt_pol)
            .ok_or_else(|| format!("missing {cmd}"))?;
        assert!(
            spec.requires_approval,
            "{cmd} must be true under prompt-user"
        );
    }

    let denied = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_get",
        "arguments": { "id": "rec-perm06" }
    }))?;
    assert_eq!(denied["ok"], false);
    assert_eq!(denied["error"]["code"], "APPROVAL_REQUIRED");

    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let args_map = to_map(&json!({ "id": "rec-perm06" }))?;
    let token_id = "apr_0123456789abcdef0123456789abcdef".to_owned();
    let _ = write_disk_approval_token(
        &fx.approvals_dir,
        &DiskApprovalToken {
            id: token_id.clone(),
            command: "speak.transcripts_get".to_owned(),
            args_hash: canonical_arguments_sha256_hex(&args_map),
            status: "approved".to_owned(),
            created_at_unix_secs: now,
            expires_at_unix_secs: now.saturating_add(600),
            consumed_at_unix_secs: None,
        },
    )?;
    let approved = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_get",
        "arguments": { "id": "rec-perm06" },
        "approval_token": token_id
    }))?;
    assert_eq!(
        approved["ok"], true,
        "approved transcripts_get failed: {approved}"
    );

    // 3. Opt-in per-action prompt-user rule under default allow.
    fs::write(
        &policy_path,
        "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"allow\"\n\n[services.speak.actions]\ndictionary_add = \"prompt-user\"\n",
    )?;
    fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let pa_pol = load_speak_mcp_policy(&cfg_dir, None, None);
    assert!(
        find_command_spec_for_policy("speak.dictionary_add", &pa_pol)
            .ok_or("missing dictionary_add")?
            .requires_approval
    );
    assert!(
        !find_command_spec_for_policy("speak.transcripts_list", &pa_pol)
            .ok_or("missing transcripts_list")?
            .requires_approval
    );
    let pa_gated = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.dictionary_add",
        "arguments": { "canonical": "Qwen" }
    }))?;
    assert_eq!(pa_gated["ok"], false);
    assert_eq!(pa_gated["error"]["code"], "APPROVAL_REQUIRED");
    let pa_open = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.transcripts_list",
        "arguments": {}
    }))?;
    assert_eq!(pa_open["ok"], true);

    // 4. Opt-in read-only and deny tiers keep blocked commands denied over control.sock.
    fx.write_policy("read-only")?;
    let ro_ok = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.version",
        "arguments": {}
    }))?;
    assert_eq!(ro_ok["ok"], true);
    let ro_denied = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.dictionary_add",
        "arguments": { "canonical": "Blocked" }
    }))?;
    assert_eq!(ro_denied["ok"], false);
    assert_eq!(ro_denied["error"]["code"], "POLICY_DENIED");

    fx.write_policy("deny")?;
    let deny_resp = send_json(&json!({
        "op": "command.invoke",
        "command": "speak.version",
        "arguments": {}
    }))?;
    assert_eq!(deny_resp["ok"], false);
    assert_eq!(deny_resp["error"]["code"], "POLICY_DENIED");

    handle.shutdown()?;
    Ok(())
}
