//! Zero-network local MCP server (`owo-speak mcp`, JSON-RPC 2.0 over stdio) — Pillar 5
//! 100% Agent-User Action Parity with fail-closed `mcp-policy.toml` trust-boundary gates
//! and single-use on-disk `approvals/apr_*.json` Pillar 5 approval verification.
//!
//! Derives its entire tool catalog and dispatch logic from [`crate::abilities`] (single source
//! of truth shared with `owod.sock` `command.invoke` and standalone `control.sock`).

use std::fs::{self, File};
use std::io::{BufRead, ErrorKind, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use owo_core::{KeyProvider, MAX_CONFIG_BYTES};
use owo_ctl::ErrorCode;
use owo_macos::ThemePaths;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::abilities::{
    DispatchContext, build_speak_ability_manifest, default_approvals_dir, dispatch_speak_command,
    mcp_wire_name,
};
use crate::commands::{AppEnv, ClipboardCopier};
use crate::error::{AppError, AppResult};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
/// Maximum accepted JSON-RPC 2.0 line frame size (`256 KiB`).
pub const MAX_MCP_FRAME_BYTES: usize = 256 * 1024;
/// Minimum allowed `max_window_bytes` per `.owo-spec/schemas/v1/mcp-policy.schema.json`.
pub const MIN_TRANSCRIPT_WINDOW_BYTES: usize = 1024;
/// Hard ceiling (`16 KiB`) on decrypted transcript text returned per MCP read window.
pub const MAX_TRANSCRIPT_WINDOW_BYTES: usize = 16_384;
/// Minimum allowed RAM-only transcript lease TTL in seconds.
pub const MIN_LEASE_TTL_SECS: u64 = 60;
/// Maximum allowed RAM-only transcript lease TTL in seconds (`10 minutes`).
pub const MAX_LEASE_TTL_SECS: u64 = 600;
/// Minimum byte length required for a verified human approval token.
pub const MIN_APPROVAL_TOKEN_BYTES: usize = 16;

/// All 30 canonical `owo_speak_*` MCP wire tool names (1:1 parity with [`crate::abilities::SPEAK_COMMAND_NAMES`]).
pub const MCP_TOOL_NAMES: &[&str] = &[
    "owo_speak_start_dictation",
    "owo_speak_stop_dictation",
    "owo_speak_meeting_start",
    "owo_speak_meeting_stop",
    "owo_speak_meeting_dismiss_prompt",
    "owo_speak_transcript_copy_last",
    "owo_speak_transcript_flag_last",
    "owo_speak_permissions_status",
    "owo_speak_permissions_request",
    "owo_speak_permissions_open_settings",
    "owo_speak_theme_set",
    "owo_speak_status",
    "owo_speak_health",
    "owo_speak_version",
    "owo_speak_doctor",
    "owo_speak_models_status",
    "owo_speak_config_get",
    "owo_speak_config_set",
    "owo_speak_security_config_set",
    "owo_speak_dictionary_list",
    "owo_speak_dictionary_add",
    "owo_speak_dictionary_remove",
    "owo_speak_snippets_list",
    "owo_speak_snippets_add",
    "owo_speak_snippets_remove",
    "owo_speak_feedback_summary",
    "owo_speak_feedback_purge",
    "owo_speak_transcripts_list",
    "owo_speak_transcripts_get",
    "owo_speak_transcripts_export",
];

/// Fail-closed capability tier matching `.owo-spec/schemas/v1/mcp-policy.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyTier {
    /// Service disabled; every tool call fails closed.
    Off,
    /// Read-only non-sensitive queries only.
    ReadOnly,
    /// Everyday safe tools execute directly; trust-boundary tools require explicit human approval.
    PromptUser,
    /// Everyday safe tools execute directly; trust-boundary tools still escalate to `prompt-user`.
    Allow,
}

impl PolicyTier {
    /// Canonical schema string label for this tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::ReadOnly => "read-only",
            Self::PromptUser => "prompt-user",
            Self::Allow => "allow",
        }
    }
}

/// Resolved fail-closed MCP policy for `OwO Speak`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakMcpPolicy {
    /// Effective capability tier for `owo_speak_*`.
    pub mode: PolicyTier,
    /// Whether Touch ID / Micro-Approval Card confirmation is required on trust-boundary tools.
    pub require_touch_id: bool,
    /// Hard ceiling (`1024..=16384`) on decrypted transcript bytes per MCP read window.
    pub max_window_bytes: usize,
    /// Maximum lifetime (`60..=600` s) of a PID-scoped RAM-only transcript lease.
    pub lease_ttl_secs: u64,
    /// Optional explicit allowlist of wire tool names from an active profile.
    pub tool_allowlist: Option<Vec<String>>,
    /// Explicit denylist of wire tool names (always wins over allowlist).
    pub tool_denylist: Vec<String>,
    /// Optional fail-closed diagnostic reason when a policy file is absent or failed validation
    /// or permissions.
    pub fail_closed_reason: Option<String>,
}

impl SpeakMcpPolicy {
    /// Standalone default when `~/.config/owo/mcp-policy.toml` is not present:
    /// fails closed to [`PolicyTier::Off`] until the user explicitly opts in via
    /// `~/.config/owo/mcp-policy.toml` (mode `0600`).
    #[must_use]
    pub fn standalone_default() -> Self {
        Self::fail_closed(
            "mcp-policy.toml not found; create ~/.config/owo/mcp-policy.toml (mode 0600) with \
             [services.speak] mode = \"prompt-user\" or \"read-only\" to opt in",
        )
    }

    /// Fail-closed `off` policy produced whenever `mcp-policy.toml` is absent, malformed,
    /// invalid, or exposes group/world permissions.
    #[must_use]
    pub fn fail_closed(reason: impl Into<String>) -> Self {
        Self {
            mode: PolicyTier::Off,
            require_touch_id: true,
            max_window_bytes: MAX_TRANSCRIPT_WINDOW_BYTES,
            lease_ttl_secs: MAX_LEASE_TTL_SECS,
            tool_allowlist: None,
            tool_denylist: Vec::new(),
            fail_closed_reason: Some(reason.into()),
        }
    }
}

/// On-disk shape of `mcp-policy.toml`; unknown keys are rejected.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMcpPolicyFile {
    schema_version: u16,
    default_action: PolicyTier,
    #[serde(default = "default_true")]
    fail_closed_on_invalid: bool,
    #[serde(default = "default_true")]
    immutable_via_mcp: bool,
    #[serde(default)]
    services: Option<RawPolicyServices>,
    #[serde(default)]
    profiles: Option<std::collections::BTreeMap<String, RawPolicyProfile>>,
    #[serde(default)]
    audit: Option<toml::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct RawPolicyServices {
    #[serde(default)]
    speak: Option<RawSpeakPolicy>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpeakPolicy {
    mode: PolicyTier,
    #[serde(default = "default_true")]
    require_touch_id: bool,
    #[serde(default = "default_max_window_bytes")]
    max_window_bytes: usize,
    #[serde(default = "default_lease_ttl_secs")]
    lease_ttl_secs: u64,
    #[serde(default)]
    expose_raw_audio: bool,
    #[serde(default)]
    expose_vault_keys: bool,
}

#[derive(Debug, Default, Deserialize)]
struct RawPolicyProfile {
    #[serde(default)]
    services: Option<RawProfileServices>,
    #[serde(default)]
    tool_allowlist: Option<Vec<String>>,
    #[serde(default)]
    tool_denylist: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawProfileServices {
    #[serde(default)]
    speak: Option<PolicyTier>,
}

const fn default_true() -> bool {
    true
}

const fn default_max_window_bytes() -> usize {
    MAX_TRANSCRIPT_WINDOW_BYTES
}

const fn default_lease_ttl_secs() -> u64 {
    MAX_LEASE_TTL_SECS
}

/// Loads and validates `mcp-policy.toml` (mode `0600`, non-symlink, `<= 64 KiB`).
///
/// - When `explicit_path` is `None` and the default `~/.config/owo/mcp-policy.toml` does not
///   exist yet, returns [`SpeakMcpPolicy::standalone_default`] (fail-closed [`PolicyTier::Off`]
///   with an opt-in diagnostic).
/// - Any missing explicit file, symlink, group/world permission bit (`mode & 0o077 != 0`),
///   parse error, unknown profile, or violated schema invariant immediately fails closed to
///   [`PolicyTier::Off`].
pub fn load_speak_mcp_policy(
    default_config_dir: &Path,
    explicit_path: Option<&Path>,
    profile: Option<&str>,
) -> SpeakMcpPolicy {
    let (policy_path, required_to_exist) = match explicit_path {
        Some(path) => (path.to_path_buf(), true),
        None => (default_config_dir.join("mcp-policy.toml"), false),
    };

    let meta = match fs::symlink_metadata(&policy_path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound && !required_to_exist => {
            return SpeakMcpPolicy::standalone_default();
        }
        Err(err) => {
            return SpeakMcpPolicy::fail_closed(format!("cannot inspect mcp-policy.toml: {err}"));
        }
    };

    if meta.file_type().is_symlink() || !meta.is_file() {
        return SpeakMcpPolicy::fail_closed("mcp-policy.toml must be a regular non-symlink file");
    }
    let mode = meta.mode() & 0o7777;
    if (mode & 0o077) != 0 {
        return SpeakMcpPolicy::fail_closed(format!(
            "mcp-policy.toml has insecure mode {mode:04o} (must have zero group/world bits)"
        ));
    }
    if meta.len() > MAX_CONFIG_BYTES as u64 {
        return SpeakMcpPolicy::fail_closed(format!(
            "mcp-policy.toml exceeds maximum {} bytes",
            MAX_CONFIG_BYTES
        ));
    }

    let mut file = match File::open(&policy_path) {
        Ok(f) => f,
        Err(err) => {
            return SpeakMcpPolicy::fail_closed(format!("failed to open mcp-policy.toml: {err}"));
        }
    };
    let mut raw = Vec::new();
    if let Err(err) = Read::by_ref(&mut file)
        .take((MAX_CONFIG_BYTES as u64).saturating_add(1))
        .read_to_end(&mut raw)
    {
        return SpeakMcpPolicy::fail_closed(format!("failed to read mcp-policy.toml: {err}"));
    }
    if raw.len() > MAX_CONFIG_BYTES {
        return SpeakMcpPolicy::fail_closed(format!(
            "mcp-policy.toml exceeds maximum {} bytes",
            MAX_CONFIG_BYTES
        ));
    }
    let text = match std::str::from_utf8(&raw) {
        Ok(s) => s,
        Err(err) => {
            return SpeakMcpPolicy::fail_closed(format!(
                "mcp-policy.toml is not valid UTF-8: {err}"
            ));
        }
    };
    let parsed: RawMcpPolicyFile = match toml::from_str(text) {
        Ok(p) => p,
        Err(err) => {
            return SpeakMcpPolicy::fail_closed(format!("invalid mcp-policy.toml syntax: {err}"));
        }
    };
    let _ = parsed.audit;

    if parsed.schema_version != 1 {
        return SpeakMcpPolicy::fail_closed(format!(
            "unsupported mcp-policy.toml schema_version {} (expected 1)",
            parsed.schema_version
        ));
    }
    if !parsed.fail_closed_on_invalid || !parsed.immutable_via_mcp {
        return SpeakMcpPolicy::fail_closed(
            "fail_closed_on_invalid and immutable_via_mcp must remain true",
        );
    }

    let speak_cfg = parsed.services.and_then(|s| s.speak);
    let mut mode = speak_cfg.as_ref().map_or(parsed.default_action, |s| s.mode);
    let mut require_touch_id = true;
    let mut max_window_bytes = MAX_TRANSCRIPT_WINDOW_BYTES;
    let mut lease_ttl_secs = MAX_LEASE_TTL_SECS;

    if let Some(s) = speak_cfg {
        if s.expose_raw_audio || s.expose_vault_keys {
            return SpeakMcpPolicy::fail_closed(
                "expose_raw_audio and expose_vault_keys must remain false",
            );
        }
        if !(MIN_TRANSCRIPT_WINDOW_BYTES..=MAX_TRANSCRIPT_WINDOW_BYTES)
            .contains(&s.max_window_bytes)
        {
            return SpeakMcpPolicy::fail_closed(format!(
                "services.speak.max_window_bytes {} outside {}..={}",
                s.max_window_bytes, MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES
            ));
        }
        if !(MIN_LEASE_TTL_SECS..=MAX_LEASE_TTL_SECS).contains(&s.lease_ttl_secs) {
            return SpeakMcpPolicy::fail_closed(format!(
                "services.speak.lease_ttl_secs {} outside {}..={}",
                s.lease_ttl_secs, MIN_LEASE_TTL_SECS, MAX_LEASE_TTL_SECS
            ));
        }
        require_touch_id = s.require_touch_id;
        max_window_bytes = s.max_window_bytes;
        lease_ttl_secs = s.lease_ttl_secs;
    }

    let mut tool_allowlist = None;
    let mut tool_denylist = Vec::new();
    if let Some(profile_name) = profile {
        let Some(prof) = parsed
            .profiles
            .as_ref()
            .and_then(|map| map.get(profile_name))
        else {
            return SpeakMcpPolicy::fail_closed(format!(
                "unknown mcp-policy.toml profile `{profile_name}`"
            ));
        };
        if let Some(tier) = prof.services.as_ref().and_then(|s| s.speak) {
            mode = tier;
        }
        tool_allowlist = prof.tool_allowlist.clone();
        tool_denylist = prof.tool_denylist.clone();
    }

    SpeakMcpPolicy {
        mode,
        require_touch_id,
        max_window_bytes,
        lease_ttl_secs,
        tool_allowlist,
        tool_denylist,
        fail_closed_reason: None,
    }
}

/// Runtime options for [`McpServer`].
#[derive(Debug, Clone)]
pub struct McpServerConfig {
    /// Resolved fail-closed policy governing tool execution.
    pub policy: SpeakMcpPolicy,
    /// Directory storing single-use Pillar 5 `apr_*.json` approval tokens
    /// (defaults to `~/Library/Application Support/owo/approvals`).
    pub approvals_dir: Option<PathBuf>,
    /// Optional theme paths override for deterministic testing.
    pub theme_paths: Option<ThemePaths>,
}

impl McpServerConfig {
    /// Loads policy from `policy_path` (or `~/.config/owo/mcp-policy.toml`) and configures
    /// Pillar 5 on-disk `approvals/apr_*.json` verification.
    pub fn from_env(config_path: &Path, policy_path: Option<&Path>, profile: Option<&str>) -> Self {
        let config_dir = config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let policy = load_speak_mcp_policy(&config_dir, policy_path, profile);
        Self {
            policy,
            approvals_dir: default_approvals_dir(),
            theme_paths: ThemePaths::default_paths(),
        }
    }
}

/// Zero-network JSON-RPC 2.0 MCP server dispatching all Speak abilities via [`crate::abilities`].
pub struct McpServer {
    config: McpServerConfig,
}

impl McpServer {
    /// Constructs a new [`McpServer`] with the given policy and approval configuration.
    #[must_use]
    pub const fn new(config: McpServerConfig) -> Self {
        Self { config }
    }

    /// Returns the resolved [`SpeakMcpPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &SpeakMcpPolicy {
        &self.config.policy
    }

    /// Serves newline-delimited JSON-RPC 2.0 MCP requests from `reader` to `writer` until EOF.
    pub fn serve_stdio<R, W, K, C>(
        &self,
        mut reader: R,
        mut writer: W,
        env: &mut AppEnv<K, C>,
    ) -> AppResult<()>
    where
        R: BufRead,
        W: Write,
        K: KeyProvider + Clone + Send + Sync + 'static,
        C: ClipboardCopier,
    {
        let mut line = Vec::new();
        loop {
            line.clear();
            let mut bounded = (&mut reader).take((MAX_MCP_FRAME_BYTES as u64).saturating_add(1));
            let n = bounded
                .read_until(b'\n', &mut line)
                .map_err(|source| AppError::Io {
                    context: "read MCP stdin frame",
                    source,
                })?;
            if n == 0 {
                break;
            }
            if line.len() > MAX_MCP_FRAME_BYTES {
                let mut discard = Vec::new();
                while !line.ends_with(b"\n") {
                    discard.clear();
                    match reader.read_until(b'\n', &mut discard) {
                        Ok(0) => break,
                        Ok(_) if discard.ends_with(b"\n") => break,
                        Ok(_) => {}
                        Err(_) => break,
                    }
                }
                let err_resp = jsonrpc_error(
                    Value::Null,
                    -32600,
                    format!("MCP frame exceeds maximum {MAX_MCP_FRAME_BYTES} bytes"),
                );
                write_json_line(&mut writer, &err_resp)?;
                continue;
            }

            let trimmed = trim_line_endings(&line);
            if trimmed.is_empty() {
                continue;
            }
            if let Some(response) = self.handle_raw_frame(trimmed, env) {
                write_json_line(&mut writer, &response)?;
            }
        }
        Ok(())
    }

    /// Parses and dispatches a single JSON-RPC 2.0 byte frame.
    ///
    /// Returns `None` for JSON-RPC notifications (messages without an `"id"` field).
    pub fn handle_raw_frame<K, C>(&self, frame: &[u8], env: &mut AppEnv<K, C>) -> Option<Value>
    where
        K: KeyProvider + Clone + Send + Sync + 'static,
        C: ClipboardCopier,
    {
        if frame.len() > MAX_MCP_FRAME_BYTES {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                format!("MCP frame exceeds maximum {MAX_MCP_FRAME_BYTES} bytes"),
            ));
        }
        let parsed: Value = match serde_json::from_slice(frame) {
            Ok(v) => v,
            Err(err) => {
                return Some(jsonrpc_error(
                    Value::Null,
                    -32700,
                    format!("parse error: {err}"),
                ));
            }
        };
        self.handle_value(&parsed, env)
    }

    /// Dispatches a parsed JSON-RPC 2.0 request object.
    pub fn handle_value<K, C>(&self, req: &Value, env: &mut AppEnv<K, C>) -> Option<Value>
    where
        K: KeyProvider + Clone + Send + Sync + 'static,
        C: ClipboardCopier,
    {
        let Some(obj) = req.as_object() else {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "invalid JSON-RPC request object".to_owned(),
            ));
        };

        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return id.map(|req_id| {
                jsonrpc_error(req_id, -32600, "missing JSON-RPC `method`".to_owned())
            });
        };

        if method.starts_with("notifications/") || id.is_none() {
            return None;
        }
        let req_id = id.unwrap_or(Value::Null);
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "initialize" => Some(jsonrpc_ok(
                req_id,
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "owo-speak",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )),
            "ping" => Some(jsonrpc_ok(req_id, json!({}))),
            "tools/list" => Some(jsonrpc_ok(req_id, json!({ "tools": mcp_tool_catalog() }))),
            "tools/call" => {
                let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "tools/call requires string `params.name`".to_owned(),
                    ));
                };
                let args_val = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let Some(args_map) = args_val.as_object() else {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "`params.arguments` must be a JSON object".to_owned(),
                    ));
                };
                let result = self.call_tool(tool_name, args_map, env);
                Some(jsonrpc_ok(req_id, result))
            }
            other => Some(jsonrpc_error(
                req_id,
                -32601,
                format!("method not found: `{other}`"),
            )),
        }
    }

    fn call_tool<K, C>(
        &self,
        name: &str,
        args: &Map<String, Value>,
        env: &mut AppEnv<K, C>,
    ) -> Value
    where
        K: KeyProvider + Clone + Send + Sync + 'static,
        C: ClipboardCopier,
    {
        let ctx = DispatchContext {
            rpc_handler: None,
            live_state: None,
            theme_paths: self.config.theme_paths.as_ref(),
            policy: Some(&self.config.policy),
            approvals_dir: self.config.approvals_dir.as_deref(),
            max_window_bytes: self.config.policy.max_window_bytes,
            now_unix_secs: None,
        };

        match dispatch_speak_command(name, args, None, env, &ctx) {
            Ok(output) => mcp_tool_ok(Value::Object(output)),
            Err(err) => match err.code {
                ErrorCode::ApprovalRequired => {
                    let payload = err.data.map(Value::Object).unwrap_or_else(|| {
                        json!({
                            "status": "approval_required",
                            "policy_tier": "prompt-user",
                            "tool": name,
                            "message": err.message
                        })
                    });
                    mcp_tool_ok(payload)
                }
                ErrorCode::PolicyDenied => mcp_tool_error(json!({
                    "status": "policy_denied",
                    "tool": name,
                    "policy_tier": self.config.policy.mode.as_str(),
                    "reason": err.message
                })),
                ErrorCode::MethodNotFound => mcp_tool_error(json!({
                    "status": "unknown_tool",
                    "tool": name,
                    "message": err.message
                })),
                ErrorCode::SecretRejected => mcp_tool_error(json!({
                    "status": "secret_rejected",
                    "tool": name,
                    "message": err.message
                })),
                _ => mcp_tool_error(json!({
                    "status": "error",
                    "tool": name,
                    "message": err.message
                })),
            },
        }
    }
}

/// Constant-time byte equality, so a token check does not leak how much of it matched.
pub(crate) fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn trim_line_endings(mut raw: &[u8]) -> &[u8] {
    while let Some(&last) = raw.last() {
        if last == b'\n' || last == b'\r' {
            raw = &raw[..raw.len() - 1];
        } else {
            break;
        }
    }
    raw
}

fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> AppResult<()> {
    let serialized = serde_json::to_string(value).map_err(|err| AppError::Config {
        context: "MCP JSON-RPC response",
        message: err.to_string(),
    })?;
    writer
        .write_all(serialized.as_bytes())
        .and_then(|()| writer.write_all(b"\n"))
        .and_then(|()| writer.flush())
        .map_err(|source| AppError::Io {
            context: "write MCP stdout frame",
            source,
        })
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn mcp_tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    })
}

fn mcp_tool_error(payload: Value) -> Value {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}

/// Returns the complete MCP `tools/list` schema catalog derived directly from
/// [`build_speak_ability_manifest`] (zero duplicated tool definitions or schemas).
#[must_use]
pub fn mcp_tool_catalog() -> Vec<Value> {
    build_speak_ability_manifest()
        .commands
        .into_iter()
        .filter_map(|spec| {
            let wire_name = mcp_wire_name(&spec.name)?;
            let mut input_schema = spec.input_schema;
            if spec.requires_approval {
                let props = input_schema
                    .entry("properties".to_owned())
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Value::Object(props_map) = props {
                    props_map.insert(
                        "approval_token".to_owned(),
                        json!({
                            "type": "string",
                            "pattern": "^apr_[0-9a-f]{16,64}$",
                            "description": "Single-use Pillar 5 approval token minted after human confirmation."
                        }),
                    );
                }
            }
            let description = if spec.requires_approval {
                format!("[Trust-boundary: prompt-user approval required] {}", spec.description)
            } else {
                spec.description
            };
            Some(json!({
                "name": wire_name,
                "description": description,
                "inputSchema": Value::Object(input_schema)
            }))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fs::{self, Permissions};
    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    use owo_core::{
        InMemoryKeyProvider, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, SessionMode, SpeakerLabel,
        TranscriptRecord, TranscriptSegment,
    };
    use owo_store::{
        FeedbackSecurityContext, FeedbackStore, FeedbackTrace, InjectionOutcomeKind,
        StoredTranscript, TranscriptStore,
    };

    use super::*;
    use crate::abilities::{
        DiskApprovalToken, canonical_arguments_sha256_hex, write_disk_approval_token,
    };
    use crate::commands::AppPaths;

    static MCP_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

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
    struct DummyClipboard(Mutex<Vec<String>>);

    impl ClipboardCopier for DummyClipboard {
        fn copy_text(&self, text: &str) -> AppResult<()> {
            if let Ok(mut g) = self.0.lock() {
                g.push(text.to_owned());
            }
            Ok(())
        }
    }

    struct McpFixture {
        root: PathBuf,
        approvals_dir: PathBuf,
        env: AppEnv<SharedKey, DummyClipboard>,
    }

    impl McpFixture {
        fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
            let base = std::env::var_os("CARGO_TARGET_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .parent()
                        .and_then(Path::parent)
                        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")))
                        .join("target")
                });
            let seq = MCP_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let raw_root = base.join(format!("owo-mcp-test-{label}-{}-{seq}", std::process::id()));
            match fs::remove_dir_all(&raw_root) {
                Err(err) if err.kind() != std::io::ErrorKind::NotFound => return Err(err.into()),
                _ => {}
            }
            fs::create_dir_all(&raw_root)?;
            fs::set_permissions(&raw_root, Permissions::from_mode(PRIVATE_DIR_MODE))?;
            let root = fs::canonicalize(&raw_root)?;

            let cfg_root = root.join("cfg");
            fs::create_dir_all(&cfg_root)?;
            fs::set_permissions(&cfg_root, Permissions::from_mode(PRIVATE_DIR_MODE))?;

            let app_support_dir = root.join("support");
            fs::create_dir_all(&app_support_dir)?;
            fs::set_permissions(&app_support_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;

            let approvals_dir = root.join("approvals");
            fs::create_dir_all(&approvals_dir)?;
            fs::set_permissions(&approvals_dir, Permissions::from_mode(PRIVATE_DIR_MODE))?;

            let paths = AppPaths {
                store_dir: app_support_dir.join("transcripts"),
                vocab_dir: cfg_root.join("speak"),
                config_path: cfg_root.join("speak.toml"),
                control_socket_path: app_support_dir.join("control.sock"),
                app_support_dir,
                models_dir: root.join("models"),
            };

            let env = AppEnv {
                paths,
                key_provider: SharedKey::default(),
                feedback_key_provider: SharedKey::default(),
                clipboard: DummyClipboard::default(),
                fixture_asr: None,
            };
            Ok(Self {
                root,
                approvals_dir,
                env,
            })
        }

        fn mint_approval(
            &self,
            token_hex: &str,
            command: &str,
            args: &Value,
        ) -> Result<String, Box<dyn std::error::Error>> {
            let token_id = format!("apr_{token_hex}");
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
            let args_map = args.as_object().cloned().unwrap_or_default();
            let record = DiskApprovalToken {
                id: token_id.clone(),
                command: command.to_owned(),
                args_hash: canonical_arguments_sha256_hex(&args_map),
                status: "approved".to_owned(),
                created_at_unix_secs: now,
                expires_at_unix_secs: now.saturating_add(600),
                consumed_at_unix_secs: None,
            };
            let _ = write_disk_approval_token(&self.approvals_dir, &record)?;
            Ok(token_id)
        }
    }

    impl Drop for McpFixture {
        fn drop(&mut self) {
            if let Err(err) = fs::remove_dir_all(&self.root) {
                eprintln!("mcp test: removing {} failed: {err}", self.root.display());
            }
        }
    }

    fn call_tool_json(
        server: &McpServer,
        env: &mut AppEnv<SharedKey, DummyClipboard>,
        name: &str,
        args: Value,
    ) -> Result<(bool, Value), Box<dyn std::error::Error>> {
        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        });
        let resp = server
            .handle_value(&req, env)
            .ok_or("expected JSON-RPC response")?;
        let result = resp.get("result").ok_or("expected result object")?;
        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .ok_or("missing isError")?;
        let text = result["content"][0]["text"]
            .as_str()
            .ok_or("missing text content")?;
        let body: Value = serde_json::from_str(text)?;
        Ok((is_error, body))
    }

    fn load_explicit_policy(
        fx: &McpFixture,
        mode: &str,
    ) -> Result<SpeakMcpPolicy, Box<dyn std::error::Error>> {
        let cfg_dir = fx.root.join("cfg");
        let policy_path = cfg_dir.join("mcp-policy.toml");
        fs::write(
            &policy_path,
            format!(
                "schema_version = 1\ndefault_action = \"off\"\n\n[services.speak]\nmode = \"{mode}\"\n"
            ),
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        Ok(load_speak_mcp_policy(&cfg_dir, None, None))
    }

    #[test]
    fn mcp_stdio_initialize_tools_list_and_notifications() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut fx = McpFixture::new("init")?;
        let server = McpServer::new(McpServerConfig {
            policy: SpeakMcpPolicy::standalone_default(),
            approvals_dir: Some(fx.approvals_dir.clone()),
            theme_paths: None,
        });

        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"unknown/method\"}\n",
            "{broken json\n"
        );
        let mut out = Vec::new();
        server.serve_stdio(Cursor::new(input.as_bytes()), &mut out, &mut fx.env)?;

        let lines: Vec<&str> = std::str::from_utf8(&out)?.lines().collect();
        assert_eq!(lines.len(), 5);

        let init: Value = serde_json::from_str(lines[0])?;
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(init["result"]["serverInfo"]["name"], "owo-speak");

        let ping: Value = serde_json::from_str(lines[1])?;
        assert_eq!(ping["id"], 2);
        assert_eq!(ping["result"], json!({}));

        let list: Value = serde_json::from_str(lines[2])?;
        let tools = list["result"]["tools"]
            .as_array()
            .ok_or("tools must be array")?;
        assert_eq!(tools.len(), MCP_TOOL_NAMES.len());
        for expected_name in MCP_TOOL_NAMES {
            assert!(
                tools.iter().any(|t| t["name"] == *expected_name),
                "missing tool `{expected_name}` from tools/list"
            );
        }

        let unknown: Value = serde_json::from_str(lines[3])?;
        assert_eq!(unknown["error"]["code"], -32601);

        let parse_err: Value = serde_json::from_str(lines[4])?;
        assert_eq!(parse_err["error"]["code"], -32700);
        Ok(())
    }

    #[test]
    fn mcp_safe_everyday_tools_roundtrip_and_reject_security_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("safe")?;
        let policy = load_explicit_policy(&fx, "prompt-user")?;
        assert_eq!(policy.mode, PolicyTier::PromptUser);
        let server = McpServer::new(McpServerConfig {
            policy,
            approvals_dir: Some(fx.approvals_dir.clone()),
            theme_paths: None,
        });

        let (err, status) = call_tool_json(&server, &mut fx.env, "owo_speak_status", json!({}))?;
        assert!(!err, "unexpected status error: {status}");
        assert_eq!(status["standalone"], true);
        assert_eq!(status["zero_network_core"], true);

        let (err, doctor) = call_tool_json(&server, &mut fx.env, "owo_speak_doctor", json!({}))?;
        assert!(!err);
        assert!(doctor["checks"].is_array());

        let (err, _) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_config_set",
            json!({
                "cleanup_level": "light",
                "default_style": "formal",
                "resting_pill_enabled": false,
                "dictation_shortcut": "RightOption",
                "language": "en-US",
                "public_glossary": ["CoreAudio", "Parakeet"]
            }),
        )?;
        assert!(!err);

        let (err, cfg) = call_tool_json(&server, &mut fx.env, "owo_speak_config_get", json!({}))?;
        assert!(!err);
        assert_eq!(cfg["schema_version"], 1);
        assert_eq!(cfg["pill"]["enabled"], false);
        assert_eq!(cfg["asr"]["language"], "en-US");
        assert_eq!(cfg["public_glossary"], json!(["CoreAudio", "Parakeet"]));

        let (err, sec_rej) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_config_set",
            json!({ "mux_control_socket_enabled": true }),
        )?;
        assert!(err);
        assert!(
            sec_rej["message"]
                .as_str()
                .unwrap_or("")
                .contains("owo_speak_security_config_set")
        );

        // Dictionary & snippet writes now require Pillar 5 single-use approval tokens.
        let dict_add_args = json!({ "canonical": "Parakeet", "phonetic_aliases": ["pair a keet"], "case_sensitive": true });
        let tok1 = fx.mint_approval(
            "0123456789abcdef0123456789abcdef",
            "speak.dictionary_add",
            &dict_add_args,
        )?;
        let mut dict_add_approved = dict_add_args;
        dict_add_approved["approval_token"] = json!(tok1);
        let (err, _) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_dictionary_add",
            dict_add_approved,
        )?;
        assert!(!err);

        let (err, dlist) =
            call_tool_json(&server, &mut fx.env, "owo_speak_dictionary_list", json!({}))?;
        assert!(!err);
        assert_eq!(dlist["count"], 1);

        let dict_rem_args = json!({ "canonical": "parakeet" });
        let tok2 = fx.mint_approval(
            "1123456789abcdef0123456789abcdef",
            "speak.dictionary_remove",
            &dict_rem_args,
        )?;
        let mut dict_rem_approved = dict_rem_args;
        dict_rem_approved["approval_token"] = json!(tok2);
        let (err, drem) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_dictionary_remove",
            dict_rem_approved,
        )?;
        assert!(!err);
        assert_eq!(drem["removed"], true);
        assert_eq!(drem["count"], 0);

        let snip_add_args =
            json!({ "trigger": "my repo", "payload": "https://github.com/OwO-Workshop/owo-speak" });
        let tok3 = fx.mint_approval(
            "2123456789abcdef0123456789abcdef",
            "speak.snippets_add",
            &snip_add_args,
        )?;
        let mut snip_add_approved = snip_add_args;
        snip_add_approved["approval_token"] = json!(tok3);
        let (err, _) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_snippets_add",
            snip_add_approved,
        )?;
        assert!(!err);

        let (err, slist) =
            call_tool_json(&server, &mut fx.env, "owo_speak_snippets_list", json!({}))?;
        assert!(!err);
        assert_eq!(slist["count"], 1);

        let snip_rem_args = json!({ "trigger": "my repo" });
        let tok4 = fx.mint_approval(
            "3123456789abcdef0123456789abcdef",
            "speak.snippets_remove",
            &snip_rem_args,
        )?;
        let mut snip_rem_approved = snip_rem_args;
        snip_rem_approved["approval_token"] = json!(tok4);
        let (err, srem) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_snippets_remove",
            snip_rem_approved,
        )?;
        assert!(!err);
        assert_eq!(srem["removed"], true);
        assert_eq!(srem["count"], 0);

        let (err, fb) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_feedback_summary",
            json!({}),
        )?;
        assert!(!err);
        assert_eq!(fb["enabled"], false);
        assert_eq!(fb["trace_count"], 0);
        Ok(())
    }

    #[test]
    fn mcp_trust_boundary_tools_enforce_single_use_disk_approvals_and_reject_replay()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("trust")?;

        let store = TranscriptStore::open(&fx.env.paths.store_dir, fx.env.key_provider.clone())?;
        let long_text = "alpha beta gamma ".repeat(1_500);
        let record = TranscriptRecord {
            record_id: "rec-long".to_owned(),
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

        let fb_store = FeedbackStore::open(
            fx.env.paths.feedback_dir(),
            fx.env.feedback_key_provider.clone(),
        )?;
        let fb_settings = owo_core::FeedbackSettings {
            enabled: true,
            ..owo_core::FeedbackSettings::default()
        };
        let trace = FeedbackTrace {
            payload_version: owo_store::FEEDBACK_SCHEMA_VERSION,
            trace_id: "fb-1".to_owned(),
            created_at_unix_ms: 10_000,
            app_bundle_id: "com.apple.Notes".to_owned(),
            app_name: "Notes".to_owned(),
            raw_asr: "hello world".to_owned(),
            progressive_clauses: Vec::new(),
            cleanup_input: Some("hello world".to_owned()),
            cleanup_output: Some("Hello world.".to_owned()),
            final_text: "Hello world.".to_owned(),
            execution_path: "clean_fast_path".to_owned(),
            guard_violations: Vec::new(),
            latencies_ms: Default::default(),
            injection_outcome: InjectionOutcomeKind::InsertedDirectAx,
            post_paste: None,
            flagged: false,
            flag_note: None,
            has_audio: false,
            gold_label: None,
            label_tags: Vec::new(),
        };
        let _ = fb_store.save_trace(
            &trace,
            &FeedbackSecurityContext {
                bundle_id: "com.apple.Notes".to_owned(),
                ..Default::default()
            },
            &fb_settings,
            10_000,
        )?;

        let policy = load_explicit_policy(&fx, "prompt-user")?;
        let server = McpServer::new(McpServerConfig {
            policy,
            approvals_dir: Some(fx.approvals_dir.clone()),
            theme_paths: None,
        });

        for (tool, args) in [
            ("owo_speak_transcripts_list", json!({})),
            ("owo_speak_transcripts_get", json!({ "id": "rec-long" })),
            ("owo_speak_feedback_purge", json!({})),
            (
                "owo_speak_security_config_set",
                json!({ "mux_control_socket_enabled": false }),
            ),
        ] {
            let (err, resp) = call_tool_json(&server, &mut fx.env, tool, args.clone())?;
            assert!(!err);
            assert_eq!(resp["status"], "approval_required", "tool {tool}");
            assert_eq!(resp["policy_tier"], "prompt-user");

            let mut wrong_args = args;
            wrong_args["approval_token"] = json!("apr_0000000000000000");
            let (_, resp_wrong) = call_tool_json(&server, &mut fx.env, tool, wrong_args)?;
            assert_eq!(
                resp_wrong["status"], "approval_required",
                "unknown token on {tool}"
            );
        }

        // Single-use token succeeds once, then replay is rejected!
        let list_tok =
            fx.mint_approval("aaaa1111bbbb2222", "speak.transcripts_list", &json!({}))?;
        let (err, listed) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_list",
            json!({ "approval_token": list_tok }),
        )?;
        assert!(!err);
        assert_eq!(listed["total"], 1);

        let (_, replay) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_list",
            json!({ "approval_token": list_tok }),
        )?;
        assert_eq!(
            replay["status"], "approval_required",
            "replayed token must be rejected"
        );

        let get_args = json!({ "id": "rec-long" });
        let get_tok = fx.mint_approval("bbbb1111cccc2222", "speak.transcripts_get", &get_args)?;
        let (err, got) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_get",
            json!({ "id": "rec-long", "approval_token": get_tok }),
        )?;
        assert!(!err);
        assert_eq!(got["truncated"], true);
        let md = got["markdown"].as_str().ok_or("missing markdown")?;
        assert!(md.len() <= MAX_TRANSCRIPT_WINDOW_BYTES);

        let sec_args = json!({ "mux_control_socket_enabled": false });
        let sec_tok =
            fx.mint_approval("cccc1111dddd2222", "speak.security_config_set", &sec_args)?;
        let (err, sec_ok) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_security_config_set",
            json!({
                "mux_control_socket_enabled": false,
                "approval_token": sec_tok
            }),
        )?;
        assert!(!err);
        assert_eq!(sec_ok["security"]["control_socket_enabled"], false);

        let purge_tok = fx.mint_approval("dddd1111eeee2222", "speak.feedback_purge", &json!({}))?;
        let (err, purged) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_feedback_purge",
            json!({ "approval_token": purge_tok }),
        )?;
        assert!(!err);
        assert_eq!(purged["status"], "purged");
        assert_eq!(fb_store.list_traces()?.len(), 0);
        assert!(store.load("rec-long")?.is_some());
        Ok(())
    }

    #[test]
    fn mcp_policy_toml_enforces_tiers_profiles_and_fails_closed_on_invalid()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("policy")?;
        let policy_path = fx.root.join("cfg").join("mcp-policy.toml");

        fs::write(
            &policy_path,
            "schema_version = 1\ndefault_action = \"allow\"\n",
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(0o644))?;
        let pol = load_speak_mcp_policy(&fx.root.join("cfg"), Some(&policy_path), None);
        assert_eq!(pol.mode, PolicyTier::Off);
        assert!(pol.fail_closed_reason.is_some());

        fs::write(
            &policy_path,
            r#"
schema_version = 1
default_action = "off"

[services.speak]
mode = "read-only"
require_touch_id = true
max_window_bytes = 4096
lease_ttl_secs = 300
expose_raw_audio = false
expose_vault_keys = false

[profiles.restricted]
tool_denylist = ["owo_speak_doctor"]
"#,
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let pol =
            load_speak_mcp_policy(&fx.root.join("cfg"), Some(&policy_path), Some("restricted"));
        assert_eq!(pol.mode, PolicyTier::ReadOnly);
        assert_eq!(pol.max_window_bytes, 4096);
        assert_eq!(pol.lease_ttl_secs, 300);

        let server = McpServer::new(McpServerConfig {
            policy: pol,
            approvals_dir: Some(fx.approvals_dir.clone()),
            theme_paths: None,
        });
        let (err, _) = call_tool_json(&server, &mut fx.env, "owo_speak_status", json!({}))?;
        assert!(!err);
        let (err, denied) = call_tool_json(&server, &mut fx.env, "owo_speak_doctor", json!({}))?;
        assert!(err);
        assert_eq!(denied["status"], "policy_denied");
        let (err, ro_denied) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_config_set",
            json!({ "resting_pill_enabled": false }),
        )?;
        assert!(err);
        assert_eq!(ro_denied["status"], "policy_denied");
        let (err, ro_tb_denied) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_list",
            json!({}),
        )?;
        assert!(err);
        assert_eq!(ro_tb_denied["status"], "policy_denied");

        fs::write(
            &policy_path,
            r#"
schema_version = 1
default_action = "allow"

[services.speak]
mode = "allow"
expose_raw_audio = true
"#,
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let bad_pol = load_speak_mcp_policy(&fx.root.join("cfg"), Some(&policy_path), None);
        assert_eq!(bad_pol.mode, PolicyTier::Off);
        Ok(())
    }

    #[test]
    fn mcp_absent_policy_file_fails_closed_to_off() -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("absent-policy")?;
        let policy = load_speak_mcp_policy(&fx.root.join("cfg"), None, None);

        assert_eq!(policy.mode, PolicyTier::Off);
        let reason = policy
            .fail_closed_reason
            .as_deref()
            .ok_or("absent mcp-policy.toml must populate fail_closed_reason")?;
        assert!(reason.contains("mcp-policy.toml"));
        assert!(reason.contains("prompt-user") && reason.contains("read-only"));

        let server = McpServer::new(McpServerConfig {
            policy,
            approvals_dir: Some(fx.approvals_dir.clone()),
            theme_paths: None,
        });

        for (tool, args) in [
            ("owo_speak_status", json!({})),
            (
                "owo_speak_config_set",
                json!({ "resting_pill_enabled": false }),
            ),
            (
                "owo_speak_transcripts_list",
                json!({ "approval_token": "apr_0123456789abcdef" }),
            ),
        ] {
            let (is_error, body) = call_tool_json(&server, &mut fx.env, tool, args)?;
            assert!(is_error);
            assert_eq!(body["status"], "policy_denied", "tool {tool}");
            assert_eq!(body["policy_tier"], "off", "tool {tool}");
        }
        Ok(())
    }
}
