//! Outbound `owo-ctl/v1` client connecting the isolated `owo-speak control-socket serve`
//! helper to the optional `owod` hub daemon (`owod.sock`).
//!
//! Strictly isolated inside `owo-speak` so `owo-ui` and `owo-core-xpc` retain zero
//! `_socket`/`_connect` symbols (`./scripts/audit-zero-net.sh`).

use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use owo_ctl::{
    BackoffConfig, CAPABILITY_LIFECYCLE, ClientIdentity, CommandInvokeParams, ConfigChangedParams,
    CtlClient, CtlError, DirWatcher, Envelope, ErrorCode, ErrorObject, EventEmitParams,
    HealthReportParams, HelloParams, HubDrainingParams, LifecycleCloseWindowsParams,
    LifecycleCloseWindowsResult, LifecycleQuitParams, LifecycleQuitResult, MAX_FRAME_BYTES,
    MAX_SUN_PATH_BYTES, MIN_PROTOCOL_VERSION, PING_INTERVAL_MS, PROTOCOL_NAME, PROTOCOL_VERSION,
    PeerAuthPolicy, PollInterest, ProtocolVersion, ReadinessState, ReconnectMachine,
    RegisterParams, ServiceHealthStatus, StatePublishParams, SubsystemHealth, SummaryState,
    ThemeSetParams, UpdateDrainParams, UpdateDrainResult, UpdatePrepareParams, UpdatePrepareResult,
    UpdateReadinessParams, WRITE_TIMEOUT_MS, read_frame, resolve_socket_path, wait_ready,
    write_frame,
};
use owo_store::{
    ControlEvent, ControlLiveState, ControlPipeMessage, ServiceRpcHandler, ServiceRpcRequest,
    ServiceRpcResponse,
};
use serde::Serialize;
use serde_json::{Map, Value};

pub use crate::abilities::{SPEAK_SERVICE_ID, build_speak_ability_manifest};
use crate::abilities::{dispatch_live_only_command, map_has_secret};
use crate::error::{AppError, AppResult};
use crate::feedback_cli::scan_adr0002_leaks;
use crate::logging::{
    apply_speak_log_level, log_debug, log_error, log_warn, reload_speak_logging_from_default_path,
    resolve_level_from_logging_payload,
};

/// Capabilities advertised by Speak in both `hello` and `register`.
const SPEAK_CAPABILITIES: [&str; 9] = [
    "abilities",
    "command.invoke",
    "health",
    "events",
    "state",
    "theme",
    "config",
    "update",
    CAPABILITY_LIFECYCLE,
];

/// Retained `StateTable` key published by OwO Speak (`state.schema.json#/$defs/stateKey`).
pub const SPEAK_STATE_KEY: &str = "runtime";

/// Callback notified whenever `owod.sock` connection state transitions (`true` = connected,
/// `false` = disconnected/halted/draining) so `owo-ui` suspends or resumes standalone `mtime`
/// polling.
pub type OwodConnectionSink = Arc<dyn Fn(bool) + Send + Sync>;

/// Compile-time metadata-only DTO published to `owod`'s `StateTable` via `state.publish`.
///
/// Hard privacy invariant (`RULE-036` + Pillar 2 `.owoe` isolation): intentionally omits
/// transcript plaintext, live partials, personal dictionary entries, snippet bodies, audio
/// PCM/file metadata, window titles, local filesystem paths, and Keychain/vault keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeakStatePayload {
    /// Current live runtime state (`idle`, `listening`, `processing`, `transcribing`, `command_mode`, `meeting`, `committed`, `sleeping`).
    pub live_state: String,
    /// Whether active dictation capture or processing is in flight.
    pub dictating: bool,
    /// Whether dual-channel Meeting Mode recording is active.
    pub meeting_active: bool,
    /// Whether local ASR/cleanup backends have finished initializing.
    pub model_loaded: bool,
    /// Whether a required TCC permission (Microphone/Accessibility) or runtime error needs attention.
    pub permission_alert: bool,
    /// Active local ASR runtime flavor (`coreml-parakeet-ane` or `apple-on-device-speech`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_flavor: Option<String>,
    /// Active local cleanup backend (`qwen3-metal` or `deterministic`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cleanup_backend: Option<String>,
    /// Classified application profile label (`chat`, `ide_code`, `email`, `terminal`, etc.).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_profile: Option<String>,
}

/// Callback executing inbound `command.invoke` requests forwarded by `owod`.
pub type CommandInvokeHandler = Arc<
    dyn Fn(&CommandInvokeParams, &ControlLiveState) -> Result<Map<String, Value>, ErrorObject>
        + Send
        + Sync,
>;

/// Bounded local queue depth for `owo-ui` pipe events forwarded to the `owod.sock` worker.
const PIPE_EVENT_QUEUE_CAP: usize = 64;

/// Maximum `kqueue` poll slice while connected so shutdown and local pipe events stay responsive.
const CONNECTED_POLL_SLICE: Duration = Duration::from_millis(50);

/// Maximum `EVFILT_VNODE` wait slice while disconnected so shutdown stays within `ControlSocketHelper::stop`'s 500 ms window.
const DISCONNECTED_WAIT_SLICE: Duration = Duration::from_millis(150);

/// Minimum fast-reconnect delay after `hub.draining` or `ctl.evicted` (`100 ms`).
const FAST_RECONNECT_MIN_MS: u64 = 100;

/// Maximum fast-reconnect delay after `hub.draining` or `ctl.evicted` (`250 ms`).
const FAST_RECONNECT_MAX_MS: u64 = 250;

/// Retry hint returned in `update.prepare` when Speak is busy (`2 s`).
const BUSY_RETRY_AFTER_MS: u64 = 2_000;

/// Observable lifecycle state of the outbound `owod.sock` client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OwodClientState {
    /// Not currently connected to `owod.sock` (standalone fallback active).
    Disconnected = 0,
    /// Handshaken and registered with `owod.sock`.
    Connected = 1,
    /// Accepted an `update.drain` request and exiting cleanly.
    Draining = 2,
    /// Halted fail-closed after a peer authentication, permission, or symlink violation.
    SecurityHalted = 3,
}

impl OwodClientState {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Connected,
            2 => Self::Draining,
            3 => Self::SecurityHalted,
            _ => Self::Disconnected,
        }
    }
}

/// Configuration for [`OwodClientHandle::start`].
pub struct OwodClientConfig {
    /// Explicit `owod.sock` path override; when `None`, resolves via [`owo_ctl::resolve_socket_path`].
    pub socket_path: Option<PathBuf>,
    /// Standalone Speak `control.sock` path advertised in `register.direct_socket_path`.
    pub direct_socket_path: Option<PathBuf>,
    /// OwO Speak semantic version advertised in `hello`, `register`, and `health.report`.
    pub service_version: String,
    /// Periodic `health.report` heartbeat interval (defaults to `15 s`).
    pub heartbeat_interval: Duration,
    /// Socket connect/read/write timeout (defaults to `2 s`).
    pub io_timeout: Duration,
    /// Jittered exponential backoff parameters (`250 ms..10 s`).
    pub backoff: BackoffConfig,
    /// Peer authentication policy for verifying `owod` (defaults to fail-closed).
    pub auth_policy: PeerAuthPolicy,
    /// Optional bridge relaying `theme.set`, `config.reload`, and `update.drain` to `owo-ui`.
    pub rpc_handler: Option<ServiceRpcHandler>,
    /// Optional unified dispatcher for inbound `command.invoke` requests from `owod`.
    pub command_handler: Option<CommandInvokeHandler>,
    /// Optional callback notified on `owod.sock` connect (`true`) and disconnect (`false`).
    pub connection_sink: Option<OwodConnectionSink>,
}

impl Default for OwodClientConfig {
    fn default() -> Self {
        Self {
            socket_path: None,
            direct_socket_path: None,
            service_version: env!("CARGO_PKG_VERSION").to_owned(),
            heartbeat_interval: Duration::from_millis(PING_INTERVAL_MS),
            io_timeout: Duration::from_millis(WRITE_TIMEOUT_MS),
            backoff: BackoffConfig::default(),
            auth_policy: PeerAuthPolicy::default(),
            rpc_handler: None,
            command_handler: None,
            connection_sink: None,
        }
    }
}

type SharedNegotiatedSession = Arc<Mutex<Option<(ProtocolVersion, Vec<String>)>>>;

/// Handle to the background `QOS_CLASS_UTILITY` `owod.sock` connector thread.
///
/// Dropping the handle signals clean shutdown and joins the worker thread.
pub struct OwodClientHandle {
    stop_flag: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
    negotiated: SharedNegotiatedSession,
    tx: Option<mpsc::SyncSender<LocalSignal>>,
    worker: Option<JoinHandle<()>>,
}

enum LocalSignal {
    StateUpdate(ControlLiveState),
    Event(ControlEvent),
}

impl OwodClientHandle {
    /// Spawns the background `QOS_CLASS_UTILITY` thread connecting to `owod.sock`.
    pub fn start(config: OwodClientConfig) -> AppResult<Self> {
        let socket_path = match config.socket_path {
            Some(path) => path,
            None => resolve_socket_path().map_err(|err| AppError::Config {
                context: "owod.sock",
                message: format!("failed to resolve owod.sock path: {err}"),
            })?,
        };
        let stop_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new(AtomicU8::new(OwodClientState::Disconnected as u8));
        let negotiated: SharedNegotiatedSession = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::sync_channel::<LocalSignal>(PIPE_EVENT_QUEUE_CAP);

        let worker_stop = Arc::clone(&stop_flag);
        let worker_state = Arc::clone(&state);
        let worker_negotiated = Arc::clone(&negotiated);
        let worker_cfg = WorkerConfig {
            socket_path,
            direct_socket_path: config.direct_socket_path,
            service_version: config.service_version,
            heartbeat_interval: config.heartbeat_interval,
            io_timeout: config.io_timeout,
            backoff: config.backoff,
            auth_policy: config.auth_policy,
            rpc_handler: config.rpc_handler,
            command_handler: config.command_handler,
            connection_sink: config.connection_sink,
        };

        let worker = thread::Builder::new()
            .name("owo-speak-owod-ctl".to_owned())
            .spawn(move || {
                set_utility_qos();
                run_worker(worker_cfg, rx, worker_stop, worker_state, worker_negotiated);
            })
            .map_err(|source| AppError::Io {
                context: "spawn owod.sock connector thread",
                source,
            })?;

        Ok(Self {
            stop_flag,
            state,
            negotiated,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    /// Forwards a parsed [`ControlPipeMessage`] from `owo-ui` into the `owod.sock` connector.
    ///
    /// Never blocks the stdin pipe loop; drops overflow frames if the bounded queue is full.
    pub fn on_pipe_message(&self, msg: &ControlPipeMessage) {
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        let signal = match msg {
            ControlPipeMessage::StateUpdate { state, .. } => {
                LocalSignal::StateUpdate(state.clone())
            }
            ControlPipeMessage::Event { event } => LocalSignal::Event(event.clone()),
            ControlPipeMessage::RpcResponse { .. }
            | ControlPipeMessage::LiveSession { .. }
            | ControlPipeMessage::LiveTranscript { .. } => return,
        };
        if let Err(mpsc::TrySendError::Full(_)) = tx.try_send(signal) {
            log_warn(
                "speak::owod_client",
                "owod.outbound_signal_dropped",
                "dropped owod.sock outbound signal (bounded queue full)",
            );
        }
    }

    /// Returns the current lifecycle state of the `owod.sock` connector.
    #[must_use]
    pub fn state(&self) -> OwodClientState {
        OwodClientState::from_u8(self.state.load(Ordering::Acquire))
    }

    /// Returns the negotiated `owo-ctl` SemVer 2.0.0 protocol version of the active session.
    #[must_use]
    pub fn negotiated_protocol_semver(&self) -> Option<ProtocolVersion> {
        self.negotiated
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|(ver, _)| *ver))
    }

    /// Returns the hub capabilities advertised in `HelloResult` for the active session.
    #[must_use]
    pub fn hub_capabilities(&self) -> Vec<String> {
        self.negotiated
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|(_, caps)| caps.clone()))
            .unwrap_or_default()
    }

    /// Signals the background connector thread to disconnect cleanly and joins it.
    pub fn shutdown(mut self) {
        self.stop_inner();
    }

    fn stop_inner(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.tx.take();
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            log_error(
                "speak::owod_client",
                "owod.connector_panicked",
                "owod.sock connector thread panicked",
            );
        }
    }
}

impl Drop for OwodClientHandle {
    fn drop(&mut self) {
        self.stop_inner();
    }
}

struct WorkerConfig {
    socket_path: PathBuf,
    direct_socket_path: Option<PathBuf>,
    service_version: String,
    heartbeat_interval: Duration,
    io_timeout: Duration,
    backoff: BackoffConfig,
    auth_policy: PeerAuthPolicy,
    rpc_handler: Option<ServiceRpcHandler>,
    command_handler: Option<CommandInvokeHandler>,
    connection_sink: Option<OwodConnectionSink>,
}

/// Returns `true` when `err` indicates a security boundary violation that must halt reconnects
/// fail-closed (`PeerUidMismatch`, `InsecurePermissions`, `SymlinkRefused`, `PeerAuth`,
/// `PtyAncestryDenied`).
#[must_use]
pub fn is_security_halt_error(err: &CtlError) -> bool {
    matches!(
        err,
        CtlError::PeerUidMismatch { .. }
            | CtlError::InsecurePermissions { .. }
            | CtlError::SymlinkRefused(_)
            | CtlError::PeerAuth(_)
            | CtlError::PtyAncestryDenied(_)
    )
}

/// Maps Speak's [`ControlLiveState`] to its canonical 6-state `owo-ctl/v1` [`SummaryState`].
#[must_use]
pub fn summary_state_from_live_state(state: &ControlLiveState) -> SummaryState {
    match state.live_state.as_deref() {
        Some("listening" | "processing" | "transcribing" | "command_mode" | "meeting") => {
            SummaryState::Working
        }
        Some("committed" | "happy") => SummaryState::Happy,
        Some("sleeping") => SummaryState::Sleeping,
        _ if state.permission_alert == Some(true) || state.runtime_error == Some(true) => {
            SummaryState::Alert
        }
        _ => SummaryState::Idle,
    }
}

/// Converts a [`ControlLiveState`] into a metadata-only, `<= 4_096` B, ADR-0002/RULE-036-verified
/// [`StatePublishParams`] for `owod`'s retained `StateTable`.
///
/// Fails closed (returns `Err`) if the serialized payload exceeds `4_096` B or matches any
/// secret/PII leak pattern.
pub fn build_state_publish(state: &ControlLiveState) -> Result<StatePublishParams, CtlError> {
    let live_state = state.live_state.as_deref().unwrap_or("idle");
    let dictating = matches!(
        live_state,
        "listening" | "processing" | "transcribing" | "command_mode"
    );
    let meeting_active = live_state == "meeting";
    let dto = SpeakStatePayload {
        live_state: live_state.to_owned(),
        dictating,
        meeting_active,
        model_loaded: state.model_loaded.unwrap_or(false),
        permission_alert: state.permission_alert == Some(true) || state.runtime_error == Some(true),
        asr_flavor: state.asr_flavor.clone(),
        cleanup_backend: state.cleanup_backend.clone(),
        active_profile: state.active_profile.clone(),
    };
    let payload = serialize_object(&dto)?;
    let params = StatePublishParams {
        service_id: SPEAK_SERVICE_ID.to_owned(),
        key: SPEAK_STATE_KEY.to_owned(),
        summary_state: Some(summary_state_from_live_state(state)),
        payload,
    };
    params.validate()?;
    if payload_has_secret_or_pii(&params.payload) || map_has_secret(&params.payload) {
        return Err(CtlError::Remote(ErrorObject::new(
            ErrorCode::SecretRejected,
            "state.publish payload failed zero-secret/PII gate",
        )));
    }
    Ok(params)
}

/// Maps Speak's [`ControlLiveState`] to its `owo-ctl/v1` update readiness state and optional
/// `busy_reason` (`"active_dictation"` or `"active_meeting"`).
#[must_use]
pub fn readiness_from_live_state(
    state: &ControlLiveState,
) -> (ReadinessState, Option<&'static str>) {
    match state.live_state.as_deref() {
        Some("meeting") => (ReadinessState::Busy, Some("active_meeting")),
        Some("listening" | "processing" | "transcribing" | "command_mode") => {
            (ReadinessState::Busy, Some("active_dictation"))
        }
        _ => (ReadinessState::Ready, None),
    }
}

/// Tracks `(config_file, blake3)` hashes to suppress redundant `config.changed` reloads.
#[derive(Debug, Default, Clone)]
pub struct ConfigHashTracker {
    seen: HashMap<String, String>,
}

impl ConfigHashTracker {
    /// Creates an empty tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `file` is relevant to Speak (`"speak.toml"` or `"owo.toml"`) and its
    /// `blake3` digest differs from the last applied digest for `file`.
    #[must_use]
    pub fn is_new(&self, file: &str, blake3: &str) -> bool {
        matches!(file, "speak.toml" | "owo.toml")
            && self.seen.get(file).map(String::as_str) != Some(blake3)
    }

    /// Records `blake3` as the last successfully applied digest for `file`.
    pub fn record(&mut self, file: &str, blake3: &str) {
        if matches!(file, "speak.toml" | "owo.toml") {
            self.seen.insert(file.to_owned(), blake3.to_owned());
        }
    }

    /// Returns `true` when `file` is relevant to Speak (`"speak.toml"` or `"owo.toml"`) and its
    /// `blake3` digest differs from the last applied digest for `file`, recording it immediately.
    pub fn should_reload(&mut self, file: &str, blake3: &str) -> bool {
        if !self.is_new(file, blake3) {
            return false;
        }
        self.record(file, blake3);
        true
    }
}

/// Converts a [`ControlEvent`] into a metadata-only, `<= 4_096` B, ADR-0002/RULE-036-verified
/// [`EventEmitParams`].
///
/// Fails closed (returns `Err`) if the serialized payload exceeds `4_096` B or matches any
/// ADR-0002 secret/path leak pattern.
pub fn build_metadata_event(event: &ControlEvent) -> Result<EventEmitParams, CtlError> {
    let (topic, payload) = match event {
        ControlEvent::StateChanged {
            timestamp_unix_ms,
            state,
        } => {
            let mut m = Map::new();
            m.insert(
                "timestamp_unix_ms".to_owned(),
                Value::from(*timestamp_unix_ms),
            );
            if let Some(ref s) = state.live_state {
                m.insert("live_state".to_owned(), Value::String(s.clone()));
            }
            if let Some(ref p) = state.active_profile {
                m.insert("active_profile".to_owned(), Value::String(p.clone()));
            }
            if let Some(ref a) = state.asr_flavor {
                m.insert("asr_flavor".to_owned(), Value::String(a.clone()));
            }
            if let Some(ref c) = state.cleanup_backend {
                m.insert("cleanup_backend".to_owned(), Value::String(c.clone()));
            }
            if let Some(ref r) = state.active_repo {
                m.insert("active_repo".to_owned(), Value::String(r.clone()));
            }
            ("speak.dictation.state", m)
        }
        ControlEvent::DictationCommitted {
            timestamp_unix_ms,
            record_id,
            active_profile,
        } => {
            let mut m = Map::new();
            m.insert(
                "timestamp_unix_ms".to_owned(),
                Value::from(*timestamp_unix_ms),
            );
            if let Some(id) = record_id {
                m.insert("record_id".to_owned(), Value::String(id.clone()));
            }
            if let Some(p) = active_profile {
                m.insert("active_profile".to_owned(), Value::String(p.clone()));
            }
            ("speak.dictation.committed", m)
        }
        ControlEvent::MeetingStateChanged {
            timestamp_unix_ms,
            active,
            record_id,
        } => {
            let mut m = Map::new();
            m.insert(
                "timestamp_unix_ms".to_owned(),
                Value::from(*timestamp_unix_ms),
            );
            m.insert("active".to_owned(), Value::Bool(*active));
            if let Some(id) = record_id {
                m.insert("record_id".to_owned(), Value::String(id.clone()));
            }
            ("speak.meeting.state", m)
        }
        ControlEvent::MeetingDetected {
            timestamp_unix_ms,
            bundle_id,
            app_name,
            active,
        } => {
            let mut m = Map::new();
            m.insert(
                "timestamp_unix_ms".to_owned(),
                Value::from(*timestamp_unix_ms),
            );
            m.insert("bundle_id".to_owned(), Value::String(bundle_id.clone()));
            m.insert("app_name".to_owned(), Value::String(app_name.clone()));
            m.insert("active".to_owned(), Value::Bool(*active));
            ("speak.meeting.detected", m)
        }
        ControlEvent::FeedbackFlagged {
            timestamp_unix_ms,
            trace_id,
        } => {
            let mut m = Map::new();
            m.insert(
                "timestamp_unix_ms".to_owned(),
                Value::from(*timestamp_unix_ms),
            );
            if let Some(id) = trace_id {
                m.insert("trace_id".to_owned(), Value::String(id.clone()));
            }
            ("speak.feedback.flagged", m)
        }
    };

    let params = EventEmitParams {
        topic: topic.to_owned(),
        source_service: SPEAK_SERVICE_ID.to_owned(),
        payload,
    };
    params.validate()?;

    if payload_has_secret_or_pii(&params.payload) {
        return Err(CtlError::Remote(ErrorObject::new(
            ErrorCode::SecretRejected,
            "event.emit payload failed zero-secret/PII gate",
        )));
    }
    Ok(params)
}

fn payload_has_secret_or_pii(map: &Map<String, Value>) -> bool {
    map.values().any(value_has_secret_or_pii)
}

fn value_has_secret_or_pii(val: &Value) -> bool {
    match val {
        Value::String(s) => !scan_adr0002_leaks(s).is_empty(),
        Value::Array(items) => items.iter().any(value_has_secret_or_pii),
        Value::Object(map) => payload_has_secret_or_pii(map),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

fn serde_slug<T: Serialize>(value: T) -> Option<String> {
    match serde_json::to_value(value) {
        Ok(Value::String(slug)) => Some(slug),
        _ => None,
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn set_utility_qos() {
    // SAFETY: `pthread_set_qos_class_self_np` operates solely on the calling thread's QoS class
    // with a valid `QOS_CLASS_UTILITY` enum value and relative priority `0`.
    let rc =
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0) };
    if rc != 0 {
        log_debug(
            "speak::owod_client",
            "owod.qos_failed",
            format!("pthread_set_qos_class_self_np(QOS_CLASS_UTILITY) returned {rc}"),
        );
    }
}

fn serialize_object<T: Serialize>(value: &T) -> Result<Map<String, Value>, CtlError> {
    match serde_json::to_value(value) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(CtlError::InvalidFrame(
            "expected JSON object payload".to_owned(),
        )),
        Err(err) => Err(CtlError::InvalidFrame(format!(
            "failed to serialize payload: {err}"
        ))),
    }
}

struct SessionState {
    started_at: Instant,
    live_state: ControlLiveState,
    config_hashes: ConfigHashTracker,
    seq: u64,
    last_readiness: (ReadinessState, Option<&'static str>),
    last_published_state: Option<StatePublishParams>,
    negotiated_protocol_semver: Option<ProtocolVersion>,
    hub_capabilities: Vec<String>,
}

impl SessionState {
    fn new() -> Self {
        Self {
            started_at: Instant::now(),
            live_state: ControlLiveState::default(),
            config_hashes: ConfigHashTracker::new(),
            seq: 0,
            last_readiness: (ReadinessState::Ready, None),
            last_published_state: None,
            negotiated_protocol_semver: None,
            hub_capabilities: Vec::new(),
        }
    }

    fn clear_negotiated(&mut self) {
        self.negotiated_protocol_semver = None;
        self.hub_capabilities.clear();
    }

    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.seq
    }

    fn build_health_report(
        &self,
        version: &str,
        status: ServiceHealthStatus,
    ) -> HealthReportParams {
        let live_label = self
            .live_state
            .live_state
            .clone()
            .unwrap_or_else(|| "idle".to_owned());
        HealthReportParams {
            service_id: SPEAK_SERVICE_ID.to_owned(),
            status,
            version: version.to_owned(),
            uptime_secs: self.started_at.elapsed().as_secs(),
            heartbeat_age_ms: Some(0),
            ui_hang_count: Some(0),
            subsystems: vec![SubsystemHealth {
                name: "dictation".to_owned(),
                status: ServiceHealthStatus::Healthy,
                detail: Some(live_label),
            }],
            last_error: None,
        }
    }
}

enum SessionOutcome {
    /// Clean local shutdown requested via `stop_flag`.
    Shutdown,
    /// Accepted `update.drain` and exiting cleanly.
    Draining,
    /// Hub sent `hub.draining` or `ctl.evicted`; reconnect after `delay` (`100..=250 ms`).
    FastReconnect(Duration),
    /// Normal disconnect/error; reconnect via `ReconnectMachine` backoff.
    Disconnected,
}

fn run_worker(
    cfg: WorkerConfig,
    rx: mpsc::Receiver<LocalSignal>,
    stop_flag: Arc<AtomicBool>,
    state: Arc<AtomicU8>,
    negotiated: SharedNegotiatedSession,
) {
    let seed = u64::from(std::process::id()).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ now_unix_ms();
    let mut reconnect = ReconnectMachine::new(cfg.backoff, seed);
    let mut session = SessionState::new();
    let mut dir_watcher: Option<DirWatcher> = None;

    while !stop_flag.load(Ordering::Acquire) {
        drain_pending_local_signals(&rx, &mut session);

        reconnect.on_connect_start();
        match connect_and_register(&cfg, &mut session) {
            Ok((mut stream, max_frame_bytes)) => {
                reconnect.on_handshake_complete();
                if let Ok(mut guard) = negotiated.lock() {
                    *guard = session
                        .negotiated_protocol_semver
                        .map(|ver| (ver, session.hub_capabilities.clone()));
                }
                state.store(OwodClientState::Connected as u8, Ordering::Release);
                if let Some(sink) = cfg.connection_sink.as_ref() {
                    sink(true);
                }

                let outcome = run_connected_session(
                    &cfg,
                    &mut stream,
                    max_frame_bytes,
                    &rx,
                    &stop_flag,
                    &mut session,
                );
                session.clear_negotiated();
                if let Ok(mut guard) = negotiated.lock() {
                    *guard = None;
                }
                if let Some(sink) = cfg.connection_sink.as_ref() {
                    sink(false);
                }
                match outcome {
                    SessionOutcome::Shutdown => {
                        state.store(OwodClientState::Disconnected as u8, Ordering::Release);
                        return;
                    }
                    SessionOutcome::Draining => {
                        stop_flag.store(true, Ordering::Release);
                        state.store(OwodClientState::Draining as u8, Ordering::Release);
                        return;
                    }
                    SessionOutcome::FastReconnect(delay) => {
                        state.store(OwodClientState::Disconnected as u8, Ordering::Release);
                        let mut no_watcher: Option<DirWatcher> = None;
                        wait_interruptible(delay, &stop_flag, &mut no_watcher);
                    }
                    SessionOutcome::Disconnected => {
                        state.store(OwodClientState::Disconnected as u8, Ordering::Release);
                        let delay = reconnect.on_failure();
                        wait_disconnected(
                            &cfg.socket_path,
                            delay,
                            &stop_flag,
                            &mut reconnect,
                            &mut dir_watcher,
                        );
                    }
                }
            }
            Err(err) => {
                session.clear_negotiated();
                if is_security_halt_error(&err) {
                    log_error(
                        "speak::owod_client",
                        "owod.security_halt",
                        format!(
                            "halting owod.sock connection fail-closed due to security error: {err}"
                        ),
                    );
                    state.store(OwodClientState::SecurityHalted as u8, Ordering::Release);
                    return;
                }
                state.store(OwodClientState::Disconnected as u8, Ordering::Release);
                let delay = reconnect.on_failure();
                wait_disconnected(
                    &cfg.socket_path,
                    delay,
                    &stop_flag,
                    &mut reconnect,
                    &mut dir_watcher,
                );
            }
        }
    }
}

fn drain_pending_local_signals(rx: &mpsc::Receiver<LocalSignal>, session: &mut SessionState) {
    while let Ok(sig) = rx.try_recv() {
        if let LocalSignal::StateUpdate(new_state) = sig {
            session.live_state = new_state;
        } else if let LocalSignal::Event(ControlEvent::StateChanged { state, .. }) = sig {
            session.live_state = state;
        }
    }
}

fn wait_disconnected(
    socket_path: &Path,
    delay: Duration,
    stop_flag: &Arc<AtomicBool>,
    reconnect: &mut ReconnectMachine,
    dir_watcher: &mut Option<DirWatcher>,
) {
    if dir_watcher.is_none()
        && let Some(parent) = socket_path.parent()
        && let Ok(watcher) = DirWatcher::new(parent)
    {
        *dir_watcher = Some(watcher);
    }
    if wait_interruptible(delay, stop_flag, dir_watcher) {
        reconnect.on_dir_event();
    }
}

/// Sleeps up to `delay` using `DirWatcher::wait_change` (`EVFILT_VNODE`) when available,
/// waking early on a directory event (`true`) or `stop_flag` (`false`). Clears `*watcher` on
/// error so the caller recreates it on the next reconnect cycle.
fn wait_interruptible(
    delay: Duration,
    stop_flag: &Arc<AtomicBool>,
    watcher: &mut Option<DirWatcher>,
) -> bool {
    let deadline = Instant::now() + delay;
    while !stop_flag.load(Ordering::Acquire) {
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let slice = deadline
            .saturating_duration_since(now)
            .min(DISCONNECTED_WAIT_SLICE);
        if let Some(w) = watcher.as_mut() {
            match w.wait_change(slice) {
                Ok(true) => return true,
                Ok(false) => continue,
                Err(_) => {
                    *watcher = None;
                }
            }
        } else {
            thread::sleep(slice);
        }
    }
    false
}

fn connect_and_register(
    cfg: &WorkerConfig,
    session: &mut SessionState,
) -> Result<(UnixStream, usize), CtlError> {
    let mut client =
        CtlClient::connect_with_policy(&cfg.socket_path, cfg.io_timeout, &cfg.auth_policy)?;

    let pid = std::process::id();
    let capabilities: Vec<String> = SPEAK_CAPABILITIES.iter().map(|s| (*s).to_owned()).collect();
    let hello = HelloParams {
        protocol: PROTOCOL_NAME.to_owned(),
        protocol_version: PROTOCOL_VERSION,
        min_protocol_version: MIN_PROTOCOL_VERSION,
        spec_version: None,
        max_frame_bytes: MAX_FRAME_BYTES as u32,
        role: owo_ctl::PeerRole::Product,
        client: ClientIdentity {
            service_id: Some(SPEAK_SERVICE_ID.to_owned()),
            version: cfg.service_version.clone(),
            pid,
            instance_id: format!("speak-{pid}"),
        },
        capabilities: capabilities.clone(),
    };
    let hello_res = client.handshake(&hello)?;
    session.negotiated_protocol_semver = Some(hello_res.negotiated_protocol_version);
    session.hub_capabilities = hello_res.capabilities;

    let direct_socket_path = cfg.direct_socket_path.as_ref().and_then(|p| {
        let s = p.to_string_lossy().into_owned();
        if !s.is_empty() && s.len() <= MAX_SUN_PATH_BYTES {
            Some(s)
        } else {
            None
        }
    });
    let register = RegisterParams {
        service_id: SPEAK_SERVICE_ID.to_owned(),
        version: cfg.service_version.clone(),
        pid,
        direct_socket_path,
        capabilities,
        abilities: build_speak_ability_manifest(),
    };
    register.validate()?;
    let reg_params = serialize_object(&register)?;
    let _reg_res = client.call("register", reg_params)?;

    let max_frame_bytes = client.max_frame_bytes();
    let mut stream = client.into_inner();

    let health = session.build_health_report(&cfg.service_version, ServiceHealthStatus::Healthy);
    send_notify(
        &mut stream,
        max_frame_bytes,
        session,
        "health.report",
        &health,
    )?;

    let readiness = readiness_from_live_state(&session.live_state);
    session.last_readiness = readiness;
    send_readiness(&mut stream, max_frame_bytes, session, readiness)?;

    session.last_published_state = None;
    publish_state_if_changed(&mut stream, max_frame_bytes, session)?;

    Ok((stream, max_frame_bytes))
}

fn publish_state_if_changed(
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
) -> Result<(), CtlError> {
    let params = match build_state_publish(&session.live_state) {
        Ok(p) => p,
        Err(err) => {
            log_warn(
                "speak::owod_client",
                "owod.state_publish_blocked",
                format!("blocked outbound state.publish fail-closed: {err}"),
            );
            return Ok(());
        }
    };
    if session.last_published_state.as_ref() == Some(&params) {
        return Ok(());
    }
    send_notify(stream, max_frame_bytes, session, "state.publish", &params)?;
    session.last_published_state = Some(params);
    Ok(())
}

fn send_readiness(
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
    readiness: (ReadinessState, Option<&'static str>),
) -> Result<(), CtlError> {
    let params = UpdateReadinessParams {
        service_id: SPEAK_SERVICE_ID.to_owned(),
        readiness: readiness.0,
        busy_reason: readiness.1.map(ToOwned::to_owned),
    };
    send_notify(
        stream,
        max_frame_bytes,
        session,
        "update.readiness",
        &params,
    )
}

fn send_notify<T: Serialize>(
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
    method: &str,
    payload: &T,
) -> Result<(), CtlError> {
    let params = serialize_object(payload)?;
    let env = Envelope::Notify {
        method: method.to_owned(),
        seq: Some(session.next_seq()),
        ts_ms: Some(now_unix_ms()),
        params,
    };
    write_frame(stream, &env, max_frame_bytes)
}

fn send_res_ok<T: Serialize>(
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    id: u64,
    payload: &T,
) -> Result<(), CtlError> {
    let result = serialize_object(payload)?;
    write_frame(stream, &Envelope::ResOk { id, result }, max_frame_bytes)
}

fn send_res_err(
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    id: u64,
    error: ErrorObject,
) -> Result<(), CtlError> {
    write_frame(stream, &Envelope::ResErr { id, error }, max_frame_bytes)
}

fn run_connected_session(
    cfg: &WorkerConfig,
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    rx: &mpsc::Receiver<LocalSignal>,
    stop_flag: &Arc<AtomicBool>,
    session: &mut SessionState,
) -> SessionOutcome {
    let mut last_heartbeat = Instant::now();

    loop {
        if stop_flag.load(Ordering::Acquire) {
            let stopping =
                session.build_health_report(&cfg.service_version, ServiceHealthStatus::Stopping);
            if let Err(err) =
                send_notify(stream, max_frame_bytes, session, "health.report", &stopping)
            {
                log_debug(
                    "speak::owod_client",
                    "owod.stopping_health_failed",
                    format!("best-effort stopping health.report failed: {err}"),
                );
            }
            return SessionOutcome::Shutdown;
        }

        while let Ok(sig) = rx.try_recv() {
            if handle_local_signal(cfg, stream, max_frame_bytes, session, sig).is_err() {
                return SessionOutcome::Disconnected;
            }
        }

        if last_heartbeat.elapsed() >= cfg.heartbeat_interval {
            let health =
                session.build_health_report(&cfg.service_version, ServiceHealthStatus::Healthy);
            if send_notify(stream, max_frame_bytes, session, "health.report", &health).is_err() {
                return SessionOutcome::Disconnected;
            }
            last_heartbeat = Instant::now();
        }

        let until_heartbeat = cfg
            .heartbeat_interval
            .saturating_sub(last_heartbeat.elapsed());
        let slice = until_heartbeat.min(CONNECTED_POLL_SLICE);

        let ready = match wait_ready(stream.as_raw_fd(), PollInterest::Readable, slice) {
            Ok(r) => r,
            Err(_) => return SessionOutcome::Disconnected,
        };

        if ready.readable || ready.hangup {
            let env = match read_frame(stream, max_frame_bytes) {
                Ok(env) => env,
                Err(_) => return SessionOutcome::Disconnected,
            };
            if let Some(outcome) =
                handle_inbound_envelope(cfg, stream, max_frame_bytes, session, env)
            {
                return outcome;
            }
        }
    }
}

fn handle_local_signal(
    cfg: &WorkerConfig,
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
    sig: LocalSignal,
) -> Result<(), CtlError> {
    match sig {
        LocalSignal::StateUpdate(new_state) => {
            let changed = session.live_state != new_state;
            session.live_state = new_state;
            if changed {
                let health =
                    session.build_health_report(&cfg.service_version, ServiceHealthStatus::Healthy);
                send_notify(stream, max_frame_bytes, session, "health.report", &health)?;

                let readiness = readiness_from_live_state(&session.live_state);
                if readiness != session.last_readiness {
                    session.last_readiness = readiness;
                    send_readiness(stream, max_frame_bytes, session, readiness)?;
                }

                publish_state_if_changed(stream, max_frame_bytes, session)?;

                let state_event = ControlEvent::StateChanged {
                    timestamp_unix_ms: now_unix_ms(),
                    state: session.live_state.clone(),
                };
                if let Ok(emit) = build_metadata_event(&state_event) {
                    send_notify(stream, max_frame_bytes, session, "event.emit", &emit)?;
                }
            }
        }
        LocalSignal::Event(event) => {
            if let ControlEvent::StateChanged { ref state, .. } = event {
                session.live_state = state.clone();
                let readiness = readiness_from_live_state(&session.live_state);
                if readiness != session.last_readiness {
                    session.last_readiness = readiness;
                    send_readiness(stream, max_frame_bytes, session, readiness)?;
                }
                publish_state_if_changed(stream, max_frame_bytes, session)?;
            }
            match build_metadata_event(&event) {
                Ok(emit) => {
                    send_notify(stream, max_frame_bytes, session, "event.emit", &emit)?;
                }
                Err(err) => {
                    log_warn(
                        "speak::owod_client",
                        "owod.event_emit_blocked",
                        format!("blocked outbound event.emit fail-closed: {err}"),
                    );
                }
            }
        }
    }
    Ok(())
}

fn handle_inbound_envelope(
    cfg: &WorkerConfig,
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
    env: Envelope,
) -> Option<SessionOutcome> {
    match env {
        Envelope::Ping { ts_ms } => {
            if write_frame(stream, &Envelope::Pong { ts_ms }, max_frame_bytes).is_err() {
                return Some(SessionOutcome::Disconnected);
            }
        }
        Envelope::Pong { .. } | Envelope::ResOk { .. } | Envelope::ResErr { .. } => {}
        Envelope::Notify { method, params, .. } => {
            return handle_inbound_notify(cfg, session, &method, params);
        }
        Envelope::Req { id, method, params } => {
            return handle_inbound_req(cfg, stream, max_frame_bytes, session, id, &method, params);
        }
        _ => {}
    }
    None
}

fn handle_inbound_notify(
    cfg: &WorkerConfig,
    session: &mut SessionState,
    method: &str,
    params: Map<String, Value>,
) -> Option<SessionOutcome> {
    match method {
        "theme.set" => {
            let parsed = match serde_json::from_value::<ThemeSetParams>(Value::Object(params)) {
                Ok(p) => p,
                Err(err) => {
                    log_warn(
                        "speak::owod_client",
                        "owod.theme_set_malformed",
                        format!("ignored malformed owod theme.set notification: {err}"),
                    );
                    return None;
                }
            };
            if let Err(err) = parsed.validate() {
                log_warn(
                    "speak::owod_client",
                    "owod.theme_set_invalid",
                    format!("ignored invalid owod theme.set notification: {err}"),
                );
                return None;
            }
            if let Some(preset) = serde_slug(parsed.preset)
                && let Some(handler) = cfg.rpc_handler.as_ref()
                && let Err(err) = handler(ServiceRpcRequest::ThemeSet { preset })
            {
                log_warn(
                    "speak::owod_client",
                    "owod.theme_set_relay_failed",
                    format!(
                        "failed to relay owod theme.set to owo-ui: {} ({})",
                        err.message, err.code
                    ),
                );
            }
        }
        "config.changed" | "config.speak.changed" | "config.owo.changed" => {
            let parsed = match serde_json::from_value::<ConfigChangedParams>(Value::Object(params))
            {
                Ok(p) => p,
                Err(err) => {
                    log_warn(
                        "speak::owod_client",
                        "owod.config_changed_malformed",
                        format!("ignored malformed owod config.changed notification: {err}"),
                    );
                    return None;
                }
            };
            if let Err(err) = parsed.validate() {
                log_warn(
                    "speak::owod_client",
                    "owod.config_changed_invalid",
                    format!("ignored invalid owod config.changed notification: {err}"),
                );
                return None;
            }
            if !session.config_hashes.is_new(&parsed.file, &parsed.blake3) {
                return None;
            }
            if parsed.file == "owo.toml" {
                let _ = reload_speak_logging_from_default_path();
            }
            if let Some(handler) = cfg.rpc_handler.as_ref() {
                match handler(ServiceRpcRequest::ConfigReload {
                    file: parsed.file.clone(),
                    blake3: parsed.blake3.clone(),
                }) {
                    Ok(_) => session.config_hashes.record(&parsed.file, &parsed.blake3),
                    Err(err) => {
                        log_warn(
                            "speak::owod_client",
                            "owod.config_changed_relay_failed",
                            format!(
                                "failed to relay owod config.changed to owo-ui: {} ({})",
                                err.message, err.code
                            ),
                        );
                    }
                }
            } else {
                session.config_hashes.record(&parsed.file, &parsed.blake3);
            }
        }
        "event.emit" => {
            if params.get("topic").and_then(Value::as_str) == Some("logging.changed")
                && let Some(payload) = params.get("payload").and_then(Value::as_object)
            {
                let blake3 = payload
                    .get("blake3")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                apply_and_relay_logging_payload(
                    cfg,
                    payload,
                    blake3,
                    "owod.logging_changed_relay_failed",
                );
            }
        }
        "state.delta" => {
            if params.get("service_id").and_then(Value::as_str) == Some("control")
                && params.get("key").and_then(Value::as_str) == Some("logging")
                && let Some(payload) = params.get("payload").and_then(Value::as_object)
            {
                apply_and_relay_logging_payload(
                    cfg,
                    payload,
                    String::new(),
                    "owod.logging_delta_relay_failed",
                );
            }
        }
        "hub.draining" => {
            let delay_ms = serde_json::from_value::<HubDrainingParams>(Value::Object(params))
                .ok()
                .filter(|p| p.validate().is_ok())
                .map(|p| {
                    p.reconnect_after_ms
                        .clamp(FAST_RECONNECT_MIN_MS, FAST_RECONNECT_MAX_MS)
                })
                .unwrap_or(FAST_RECONNECT_MIN_MS);
            return Some(SessionOutcome::FastReconnect(Duration::from_millis(
                delay_ms,
            )));
        }
        "ctl.evicted" => {
            return Some(SessionOutcome::FastReconnect(Duration::from_millis(
                FAST_RECONNECT_MIN_MS,
            )));
        }
        _ => {}
    }
    None
}

fn apply_and_relay_logging_payload(
    cfg: &WorkerConfig,
    payload: &Map<String, Value>,
    blake3: String,
    relay_err_event: &str,
) {
    let Some(level) = resolve_level_from_logging_payload(payload) else {
        return;
    };
    apply_speak_log_level(level);
    if let Some(handler) = cfg.rpc_handler.as_ref()
        && let Err(err) = handler(ServiceRpcRequest::ConfigReload {
            file: "owo.toml".to_owned(),
            blake3,
        })
    {
        log_warn(
            "speak::owod_client",
            relay_err_event,
            format!(
                "failed to relay owod logging update to owo-ui: {} ({})",
                err.message, err.code
            ),
        );
    }
}

fn handle_inbound_req(
    cfg: &WorkerConfig,
    stream: &mut UnixStream,
    max_frame_bytes: usize,
    session: &mut SessionState,
    id: u64,
    method: &str,
    params: Map<String, Value>,
) -> Option<SessionOutcome> {
    match method {
        "command.invoke" => {
            let parsed = match serde_json::from_value::<CommandInvokeParams>(Value::Object(params))
            {
                Ok(p) => match p.validate() {
                    Ok(()) => p,
                    Err(err) => {
                        if send_res_err(stream, max_frame_bytes, id, err.to_error_object()).is_err()
                        {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                },
                Err(err) => {
                    let obj = ErrorObject::new(
                        ErrorCode::InvalidParams,
                        format!("invalid command.invoke params: {err}"),
                    );
                    if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                    return None;
                }
            };
            if map_has_secret(&parsed.arguments) {
                let err = ErrorObject::new(
                    ErrorCode::SecretRejected,
                    "command.invoke arguments failed zero-secret gate (RULE-036).",
                );
                if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                    return Some(SessionOutcome::Disconnected);
                }
                return None;
            }
            let outcome = if let Some(handler) = cfg.command_handler.as_ref() {
                handler(&parsed, &session.live_state)
            } else {
                dispatch_live_only_command(
                    &parsed.command,
                    &parsed.arguments,
                    cfg.rpc_handler.as_ref(),
                )
            };
            match outcome {
                Ok(output) => {
                    if map_has_secret(&output) {
                        let err = ErrorObject::new(
                            ErrorCode::SecretRejected,
                            "command.invoke output failed zero-secret gate (RULE-036).",
                        );
                        if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                    let env = Envelope::ResOk { id, result: output };
                    let encoded_len = serde_json::to_vec(&env)
                        .map(|v| v.len())
                        .unwrap_or(usize::MAX);
                    if encoded_len > max_frame_bytes {
                        let err = ErrorObject::new(
                            ErrorCode::FrameTooLarge,
                            format!(
                                "command.invoke response ({encoded_len} bytes) exceeds {max_frame_bytes}-byte frame cap."
                            ),
                        );
                        if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                    if write_frame(stream, &env, max_frame_bytes).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                }
                Err(err) => {
                    if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                }
            }
        }
        "update.prepare" => {
            let parsed = match serde_json::from_value::<UpdatePrepareParams>(Value::Object(params))
            {
                Ok(p) => match p.validate() {
                    Ok(()) => p,
                    Err(err) => {
                        if send_res_err(stream, max_frame_bytes, id, err.to_error_object()).is_err()
                        {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                },
                Err(err) => {
                    let obj = ErrorObject::new(
                        ErrorCode::InvalidParams,
                        format!("invalid update.prepare params: {err}"),
                    );
                    if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                    return None;
                }
            };
            let force = parsed.force.unwrap_or(false);
            let (readiness, busy_reason) = readiness_from_live_state(&session.live_state);
            let result = if readiness == ReadinessState::Busy && !force {
                UpdatePrepareResult {
                    ready: false,
                    busy_reason: busy_reason.map(ToOwned::to_owned),
                    retry_after_ms: Some(BUSY_RETRY_AFTER_MS),
                }
            } else {
                UpdatePrepareResult {
                    ready: true,
                    busy_reason: None,
                    retry_after_ms: None,
                }
            };
            if send_res_ok(stream, max_frame_bytes, id, &result).is_err() {
                return Some(SessionOutcome::Disconnected);
            }
        }
        "update.drain" => {
            let parsed = match serde_json::from_value::<UpdateDrainParams>(Value::Object(params)) {
                Ok(p) => match p.validate() {
                    Ok(()) => p,
                    Err(err) => {
                        if send_res_err(stream, max_frame_bytes, id, err.to_error_object()).is_err()
                        {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                },
                Err(err) => {
                    let obj = ErrorObject::new(
                        ErrorCode::InvalidParams,
                        format!("invalid update.drain params: {err}"),
                    );
                    if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                    return None;
                }
            };
            let force = parsed.force.unwrap_or(false);
            let deadline_ms = parsed.effective_deadline_ms().unwrap_or(5_000);
            let (readiness, busy_reason) = readiness_from_live_state(&session.live_state);
            if readiness == ReadinessState::Busy && !force {
                let result = UpdateDrainResult {
                    ready: false,
                    flushed: Some(false),
                    exiting: Some(false),
                    busy_reason: busy_reason.map(ToOwned::to_owned),
                };
                if send_res_ok(stream, max_frame_bytes, id, &result).is_err() {
                    return Some(SessionOutcome::Disconnected);
                }
                return None;
            }

            let drain_result = if let Some(handler) = cfg.rpc_handler.as_ref() {
                match handler(ServiceRpcRequest::UpdateDrain {
                    target_version: parsed.target_version,
                    deadline_ms,
                    force,
                }) {
                    Ok(ServiceRpcResponse::UpdateDrain(resp)) => UpdateDrainResult {
                        ready: resp.ready,
                        flushed: Some(resp.flushed),
                        exiting: Some(resp.exiting),
                        busy_reason: resp.busy_reason,
                    },
                    Ok(_) => {
                        let err = ErrorObject::new(
                            ErrorCode::InternalError,
                            "unexpected ServiceRpcResponse variant for update.drain",
                        );
                        if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                    Err(err) => {
                        let obj = ErrorObject::new(
                            ErrorCode::Unavailable,
                            format!(
                                "failed to relay update.drain to owo-ui: {} ({})",
                                err.message, err.code
                            ),
                        )
                        .with_retryable(true);
                        if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                }
            } else {
                UpdateDrainResult {
                    ready: true,
                    flushed: Some(true),
                    exiting: Some(true),
                    busy_reason: None,
                }
            };

            if !drain_result.ready {
                if send_res_ok(stream, max_frame_bytes, id, &drain_result).is_err() {
                    return Some(SessionOutcome::Disconnected);
                }
                return None;
            }

            if let Err(err) = send_readiness(
                stream,
                max_frame_bytes,
                session,
                (ReadinessState::Draining, None),
            ) {
                log_debug(
                    "speak::owod_client",
                    "owod.draining_readiness_failed",
                    format!("best-effort draining update.readiness failed: {err}"),
                );
            }
            if let Err(err) = send_res_ok(stream, max_frame_bytes, id, &drain_result) {
                log_debug(
                    "speak::owod_client",
                    "owod.drain_reply_failed",
                    format!("best-effort update.drain reply failed: {err}"),
                );
            }
            return Some(SessionOutcome::Draining);
        }
        "lifecycle.close_windows" => {
            let parsed = match serde_json::from_value::<LifecycleCloseWindowsParams>(Value::Object(
                params,
            )) {
                Ok(p) => match p.validate() {
                    Ok(()) => p,
                    Err(err) => {
                        if send_res_err(stream, max_frame_bytes, id, err.to_error_object()).is_err()
                        {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                },
                Err(err) => {
                    let obj = ErrorObject::new(
                        ErrorCode::InvalidParams,
                        format!("invalid lifecycle.close_windows params: {err}"),
                    );
                    if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                    return None;
                }
            };
            let result = if let Some(handler) = cfg.rpc_handler.as_ref() {
                match handler(ServiceRpcRequest::LifecycleCloseWindows {
                    surface: parsed.surface,
                    all: parsed.all,
                }) {
                    Ok(ServiceRpcResponse::LifecycleCloseWindows(resp)) => {
                        LifecycleCloseWindowsResult {
                            closed_count: resp.closed_count,
                            hidden: resp.hidden,
                        }
                    }
                    Ok(_) => {
                        let err = ErrorObject::new(
                            ErrorCode::InternalError,
                            "unexpected ServiceRpcResponse variant for lifecycle.close_windows",
                        );
                        if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                    Err(err) => {
                        let obj = ErrorObject::new(
                            ErrorCode::Unavailable,
                            format!(
                                "failed to relay lifecycle.close_windows to owo-ui: {} ({})",
                                err.message, err.code
                            ),
                        )
                        .with_retryable(true);
                        if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                }
            } else {
                LifecycleCloseWindowsResult {
                    closed_count: 0,
                    hidden: Some(true),
                }
            };
            if send_res_ok(stream, max_frame_bytes, id, &result).is_err() {
                return Some(SessionOutcome::Disconnected);
            }
        }
        "lifecycle.quit" => {
            let parsed = match serde_json::from_value::<LifecycleQuitParams>(Value::Object(params))
            {
                Ok(p) => match p.validate() {
                    Ok(()) => p,
                    Err(err) => {
                        if send_res_err(stream, max_frame_bytes, id, err.to_error_object()).is_err()
                        {
                            return Some(SessionOutcome::Disconnected);
                        }
                        return None;
                    }
                },
                Err(err) => {
                    let obj = ErrorObject::new(
                        ErrorCode::InvalidParams,
                        format!("invalid lifecycle.quit params: {err}"),
                    );
                    if send_res_err(stream, max_frame_bytes, id, obj).is_err() {
                        return Some(SessionOutcome::Disconnected);
                    }
                    return None;
                }
            };
            let ack = LifecycleQuitResult::ack();
            if let Err(err) = send_res_ok(stream, max_frame_bytes, id, &ack) {
                log_warn(
                    "speak::owod_client",
                    "owod.lifecycle_quit_ack_failed",
                    format!("failed to flush lifecycle.quit ACK before teardown: {err}"),
                );
            }
            if let Some(handler) = cfg.rpc_handler.as_ref()
                && let Err(err) = handler(ServiceRpcRequest::LifecycleQuit {
                    reason: parsed.reason,
                    deadline_ms: parsed.deadline_ms,
                })
            {
                log_warn(
                    "speak::owod_client",
                    "owod.lifecycle_quit_relay_failed",
                    format!(
                        "failed to relay lifecycle.quit to owo-ui: {} ({})",
                        err.message, err.code
                    ),
                );
            }
            return Some(SessionOutcome::Draining);
        }
        other => {
            let err = ErrorObject::new(
                ErrorCode::MethodNotFound,
                format!("method '{other}' not supported by speak helper"),
            );
            if send_res_err(stream, max_frame_bytes, id, err).is_err() {
                return Some(SessionOutcome::Disconnected);
            }
        }
    }
    None
}
