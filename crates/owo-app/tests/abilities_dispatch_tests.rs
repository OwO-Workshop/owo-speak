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
    build_speak_ability_manifest, canonical_arguments_sha256_hex, dispatch_speak_command,
    find_command_spec, mcp_wire_name, verify_and_consume_disk_approval, write_disk_approval_token,
};
use owo_app::commands::{AppEnv, AppPaths, ClipboardCopier, MacOsClipboardCopier};
use owo_app::error::AppResult;
use owo_app::mcp::{MAX_TRANSCRIPT_WINDOW_BYTES, MCP_TOOL_NAMES, load_speak_mcp_policy};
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
            ServiceRpcRequest::DictationStart => {
                ServiceRpcResponse::Dictation(DictationActionResponse {
                    active: true,
                    state: "listening".to_owned(),
                })
            }
            ServiceRpcRequest::DictationStop => {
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

    // Verify all trust-boundary commands require approval and declare write/privileged risk tier.
    for required_approval_cmd in [
        "speak.transcripts_list",
        "speak.transcripts_get",
        "speak.transcripts_export",
        "speak.dictionary_add",
        "speak.dictionary_remove",
        "speak.snippets_add",
        "speak.snippets_remove",
        "speak.feedback_purge",
        "speak.security_config_set",
        "speak.permissions_request",
    ] {
        let spec = find_command_spec(required_approval_cmd)
            .ok_or_else(|| format!("missing {required_approval_cmd}"))?;
        assert!(
            spec.requires_approval,
            "{required_approval_cmd} must require approval"
        );
        assert!(
            matches!(spec.risk_tier, RiskTier::Privileged | RiskTier::Write),
            "{required_approval_cmd} has unexpected risk_tier {:?}",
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
    assert_eq!(manifest.surfaces.len(), 1);
    assert_eq!(manifest.surfaces[0].surface, "speak");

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
    assert!(rpcs.contains(&ServiceRpcRequest::DictationStart));
    assert!(rpcs.contains(&ServiceRpcRequest::PermissionsRequest {
        permission: ServicePermissionKind::Microphone,
    }));
    Ok(())
}

#[test]
fn standalone_control_socket_command_invoke_enforces_policy_and_single_use_approvals() -> TestResult
{
    let fx = TestFixture::new("ctrl-cmd")?;
    fx.write_policy("prompt-user")?;
    fx.seed_long_transcript("rec-standalone")?;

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
    let handle = server.spawn()?;

    let sock = handle.socket_path().to_path_buf();
    let send_json = |val: &Value| -> Result<Value, Box<dyn std::error::Error>> {
        let mut line = serde_json::to_vec(val)?;
        line.push(b'\n');
        let raw = ControlSocketClient::send_raw(&sock, &line)?;
        Ok(serde_json::from_slice(&raw)?)
    };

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
    let handle = server.spawn()?;

    let sock = handle.socket_path().to_path_buf();
    let send_json = |val: &Value| -> Result<Value, Box<dyn std::error::Error>> {
        let mut line = serde_json::to_vec(val)?;
        line.push(b'\n');
        let raw = ControlSocketClient::send_raw(&sock, &line)?;
        Ok(serde_json::from_slice(&raw)?)
    };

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
