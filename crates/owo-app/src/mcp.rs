//! Zero-network local MCP server (`owo-speak mcp`, JSON-RPC 2.0 over stdio) — Pillar 5
//! 100% Agent-User Action Parity with fail-closed `mcp-policy.toml` trust-boundary gates.
//!
//! Runs strictly inside the `owo-speak` CLI binary over stdin/stdout (zero sockets, zero
//! HTTP/TLS linkage, zero network symbols in `owo-ui` or `owo-core.xpc`).

use std::fs::{self, File};
use std::io::{BufRead, ErrorKind, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use owo_core::{
    CleanupLevel, CleanupProvider, DictionaryEntry, KeyProvider, MAX_CONFIG_BYTES, SnippetEntry,
    StylePreset,
};
use owo_macos::{ThemePaths, load_unified_theme};
use owo_store::{
    DEFAULT_PAGE_LIMIT, FeedbackStore, MAX_DICTIONARY_ENTRIES, MAX_SNIPPET_ENTRIES,
    TranscriptStore, load_dictionary, load_snippets, render_transcript_markdown,
    save_dictionary_encrypted, save_snippets_encrypted, validate_transcript_id,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::commands::{
    AppEnv, ClipboardCopier, build_doctor_report, load_speak_config, save_speak_config,
};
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
/// Environment variable carrying an active human-issued approval token for sensitive MCP tools.
pub const MCP_APPROVAL_TOKEN_ENV: &str = "OWO_SPEAK_MCP_APPROVAL_TOKEN";

/// All 15 canonical `owo_speak_*` MCP wire tool names.
pub const MCP_TOOL_NAMES: &[&str] = &[
    "owo_speak_status",
    "owo_speak_doctor",
    "owo_speak_config_get",
    "owo_speak_config_set",
    "owo_speak_dictionary_list",
    "owo_speak_dictionary_add",
    "owo_speak_dictionary_remove",
    "owo_speak_snippets_list",
    "owo_speak_snippets_add",
    "owo_speak_snippets_remove",
    "owo_speak_feedback_summary",
    "owo_speak_transcripts_list",
    "owo_speak_transcripts_get",
    "owo_speak_feedback_purge",
    "owo_speak_security_config_set",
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
    /// Policy schema version; only `1` loads.
    schema_version: u16,
    /// Tier applied to a service the file does not name.
    default_action: PolicyTier,
    /// Whether an invalid policy file collapses to `off`; on unless the file says otherwise.
    #[serde(default = "default_true")]
    fail_closed_on_invalid: bool,
    /// Whether MCP tools are barred from editing the policy; on unless the file says otherwise.
    #[serde(default = "default_true")]
    immutable_via_mcp: bool,
    /// Per-service tiers.
    #[serde(default)]
    services: Option<RawPolicyServices>,
    /// Named profiles with their own tier overrides and tool allow/deny lists.
    #[serde(default)]
    profiles: Option<std::collections::BTreeMap<String, RawPolicyProfile>>,
    /// Audit settings; accepted for forward compatibility and not read here.
    #[serde(default)]
    audit: Option<toml::Value>,
}

/// The `[services]` table of `mcp-policy.toml`.
#[derive(Debug, Default, Deserialize)]
struct RawPolicyServices {
    /// Policy for the OwO Speak service.
    #[serde(default)]
    speak: Option<RawSpeakPolicy>,
}

/// The `[services.speak]` table of `mcp-policy.toml`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSpeakPolicy {
    /// Capability tier for OwO Speak tools.
    mode: PolicyTier,
    /// Whether trust-boundary approvals need Touch ID; on by default.
    #[serde(default = "default_true")]
    require_touch_id: bool,
    /// Byte cap on a transcript window returned by `owo_speak_transcripts_get`; must lie within the
    /// policy window limits or the file fails closed.
    #[serde(default = "default_max_window_bytes")]
    max_window_bytes: usize,
    /// Approval lease lifetime in seconds; must lie within the policy lease limits.
    #[serde(default = "default_lease_ttl_secs")]
    lease_ttl_secs: u64,
    /// Raw-audio exposure; must stay `false`, or the policy fails the schema invariant.
    #[serde(default)]
    expose_raw_audio: bool,
    /// Vault-key exposure; must stay `false`, or the policy fails the schema invariant.
    #[serde(default)]
    expose_vault_keys: bool,
}

/// One `[profiles.<name>]` table of `mcp-policy.toml`.
#[derive(Debug, Default, Deserialize)]
struct RawPolicyProfile {
    /// Per-profile service tier overrides.
    #[serde(default)]
    services: Option<RawProfileServices>,
    /// When set, only these tools may run under the profile.
    #[serde(default)]
    tool_allowlist: Option<Vec<String>>,
    /// Tools barred under the profile; wins over the allowlist.
    #[serde(default)]
    tool_denylist: Vec<String>,
}

/// Per-profile service overrides.
#[derive(Debug, Default, Deserialize)]
struct RawProfileServices {
    /// Tier overriding the OwO Speak tier for this profile.
    #[serde(default)]
    speak: Option<PolicyTier>,
}

/// Serde default for flags that are on unless the file turns them off.
const fn default_true() -> bool {
    true
}

/// Serde default for `max_window_bytes`: the hard transcript window ceiling.
const fn default_max_window_bytes() -> usize {
    MAX_TRANSCRIPT_WINDOW_BYTES
}

/// Serde default for `lease_ttl_secs`: the hard lease ceiling.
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
    /// Optional active human-issued approval token enabling approved execution of trust-boundary
    /// tools when presented in `arguments.approval_token`.
    pub approval_token: Option<Zeroizing<String>>,
    /// Optional theme paths override for deterministic testing.
    pub theme_paths: Option<ThemePaths>,
}

impl McpServerConfig {
    /// Loads policy from `policy_path` (or `~/.config/owo/mcp-policy.toml`) and reads any
    /// externally issued approval token from [`MCP_APPROVAL_TOKEN_ENV`].
    pub fn from_env(config_path: &Path, policy_path: Option<&Path>, profile: Option<&str>) -> Self {
        let config_dir = config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let policy = load_speak_mcp_policy(&config_dir, policy_path, profile);
        let approval_token = std::env::var(MCP_APPROVAL_TOKEN_ENV)
            .ok()
            .map(|s| Zeroizing::new(s.trim().to_owned()))
            .filter(|s| is_valid_approval_token(s));
        Self {
            policy,
            approval_token,
            theme_paths: ThemePaths::default_paths(),
        }
    }
}

/// Zero-network JSON-RPC 2.0 MCP server dispatching all 15 `owo_speak_*` tools.
pub struct McpServer {
    /// Policy, approval token and theme paths this server runs with.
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
                // Skip the rest of the oversized line so the next read starts on a new line.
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

        // Notifications carry no `id` and must not emit a response.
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
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if !args.is_object() {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "`params.arguments` must be a JSON object".to_owned(),
                    ));
                }
                let result = self.call_tool(tool_name, &args, env);
                Some(jsonrpc_ok(req_id, result))
            }
            other => Some(jsonrpc_error(
                req_id,
                -32601,
                format!("method not found: `{other}`"),
            )),
        }
    }

    /// Runs one `tools/call`: classifies the tool, then enforces in order the profile
    /// denylist/allowlist, the service tier, and the approval gate for trust-boundary tools, before
    /// dispatching.
    ///
    /// Every refusal and tool failure comes back as an `isError` tool result, never a transport error.
    fn call_tool<K, C>(&self, name: &str, args: &Value, env: &mut AppEnv<K, C>) -> Value
    where
        K: KeyProvider + Clone + Send + Sync + 'static,
        C: ClipboardCopier,
    {
        let Some(kind) = classify_tool(name) else {
            return mcp_tool_error(json!({
                "status": "unknown_tool",
                "tool": name,
                "message": format!("unknown OwO Speak MCP tool `{name}`")
            }));
        };

        // The denylist wins: it runs before the allowlist, the tier, and any approval.
        if self.config.policy.tool_denylist.iter().any(|t| t == name) {
            return mcp_tool_error(json!({
                "status": "policy_denied",
                "tool": name,
                "policy_tier": self.config.policy.mode.as_str(),
                "reason": "tool explicitly blocked by mcp-policy.toml tool_denylist"
            }));
        }
        if let Some(allowlist) = &self.config.policy.tool_allowlist
            && !allowlist.iter().any(|t| t == name)
        {
            return mcp_tool_error(json!({
                "status": "policy_denied",
                "tool": name,
                "policy_tier": self.config.policy.mode.as_str(),
                "reason": "tool not present in active mcp-policy.toml tool_allowlist"
            }));
        }

        match self.config.policy.mode {
            PolicyTier::Off => {
                return mcp_tool_error(json!({
                    "status": "policy_denied",
                    "tool": name,
                    "policy_tier": "off",
                    "reason": self
                        .config
                        .policy
                        .fail_closed_reason
                        .as_deref()
                        .unwrap_or("services.speak.mode is off in mcp-policy.toml")
                }));
            }
            PolicyTier::ReadOnly if kind != ToolKind::SafeRead => {
                return mcp_tool_error(json!({
                    "status": "policy_denied",
                    "tool": name,
                    "policy_tier": "read-only",
                    "reason": "services.speak.mode is read-only; mutations and sensitive vault access are denied"
                }));
            }
            PolicyTier::ReadOnly | PolicyTier::PromptUser | PolicyTier::Allow => {}
        }

        // Trust-boundary tools need an approval token under every tier, `allow` included.
        if kind == ToolKind::TrustBoundary {
            let presented = args.get("approval_token").and_then(Value::as_str);
            if !self.is_approved(presented) {
                return mcp_tool_ok(build_approval_required_payload(
                    name,
                    args,
                    &self.config.policy,
                ));
            }
        }

        let outcome = match name {
            "owo_speak_status" => self.tool_status(env),
            "owo_speak_doctor" => tool_doctor(args, env),
            "owo_speak_config_get" => tool_config_get(env),
            "owo_speak_config_set" => tool_config_set(args, env),
            "owo_speak_dictionary_list" => tool_dictionary_list(env),
            "owo_speak_dictionary_add" => tool_dictionary_add(args, env),
            "owo_speak_dictionary_remove" => tool_dictionary_remove(args, env),
            "owo_speak_snippets_list" => tool_snippets_list(env),
            "owo_speak_snippets_add" => tool_snippets_add(args, env),
            "owo_speak_snippets_remove" => tool_snippets_remove(args, env),
            "owo_speak_feedback_summary" => tool_feedback_summary(env),
            "owo_speak_transcripts_list" => tool_transcripts_list(args, env),
            "owo_speak_transcripts_get" => {
                tool_transcripts_get(args, env, self.config.policy.max_window_bytes)
            }
            "owo_speak_feedback_purge" => tool_feedback_purge(env),
            "owo_speak_security_config_set" => tool_security_config_set(args, env),
            _ => Err(format!("unknown tool `{name}`")),
        };

        match outcome {
            Ok(payload) => mcp_tool_ok(payload),
            Err(message) => mcp_tool_error(json!({
                "status": "error",
                "tool": name,
                "message": message
            })),
        }
    }

    /// Constant-time check of `presented` against the configured approval token.
    ///
    /// False when either is missing or malformed (printable ASCII, bounded length).
    fn is_approved(&self, presented: Option<&str>) -> bool {
        let Some(expected) = self.config.approval_token.as_deref() else {
            return false;
        };
        let Some(candidate) = presented.map(str::trim) else {
            return false;
        };
        if !is_valid_approval_token(expected) || !is_valid_approval_token(candidate) {
            return false;
        }
        ct_eq_bytes(expected.as_bytes(), candidate.as_bytes())
    }

    /// `owo_speak_status`: product, version, store and vocabulary counts, control-socket state,
    /// feedback flag and active theme and policy tier. Fails when a config, store or vocabulary file
    /// cannot be read.
    fn tool_status<K, C>(&self, env: &AppEnv<K, C>) -> Result<Value, String>
    where
        K: KeyProvider + Clone,
        C: ClipboardCopier,
    {
        let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
        let (transcript_count, latest_updated_at_unix_ms) = if env.paths.store_dir.exists() {
            let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
                .map_err(|e| e.to_string())?;
            store.status_stats().map_err(|e| e.to_string())?
        } else {
            (0, 0)
        };
        let dictionary_count = load_dictionary(&env.paths.vocab_dir, &env.key_provider)
            .map_err(|e| e.to_string())?
            .len();
        let snippet_count = load_snippets(&env.paths.vocab_dir, &env.key_provider)
            .map_err(|e| e.to_string())?
            .len();
        let active_theme = self
            .config
            .theme_paths
            .as_ref()
            .map(load_unified_theme)
            .unwrap_or_default();

        Ok(json!({
            "product": "OwO Speak",
            "version": env!("CARGO_PKG_VERSION"),
            "standalone": true,
            "zero_network_core": true,
            "encrypted_at_rest": true,
            "theme_preset": active_theme.preset_id,
            "transcript_count": transcript_count,
            "latest_updated_at_unix_ms": latest_updated_at_unix_ms,
            "dictionary_count": dictionary_count,
            "snippet_count": snippet_count,
            "control_socket_enabled": cfg.meetings.control_socket_enabled,
            "control_socket_present": env.paths.control_socket_path.exists(),
            "feedback_enabled": cfg.runtime.feedback.enabled,
            "mcp_policy_tier": self.config.policy.mode.as_str()
        }))
    }
}

/// How much trust a tool needs; decides which gates `call_tool` applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolKind {
    /// Read-only and non-sensitive.
    SafeRead,
    /// Mutates non-security state.
    SafeWrite,
    /// Reads vault contents or changes security settings; needs `prompt_user` approval.
    TrustBoundary,
}

/// Maps a tool name to its [`ToolKind`]; `None` for an unknown tool.
fn classify_tool(name: &str) -> Option<ToolKind> {
    match name {
        "owo_speak_status"
        | "owo_speak_doctor"
        | "owo_speak_config_get"
        | "owo_speak_dictionary_list"
        | "owo_speak_snippets_list"
        | "owo_speak_feedback_summary" => Some(ToolKind::SafeRead),
        "owo_speak_config_set"
        | "owo_speak_dictionary_add"
        | "owo_speak_dictionary_remove"
        | "owo_speak_snippets_add"
        | "owo_speak_snippets_remove" => Some(ToolKind::SafeWrite),
        "owo_speak_transcripts_list"
        | "owo_speak_transcripts_get"
        | "owo_speak_feedback_purge"
        | "owo_speak_security_config_set" => Some(ToolKind::TrustBoundary),
        _ => None,
    }
}

/// Builds the structured `approval_required` payload for a trust-boundary tool: summary, scope
/// and a diff preview of what approval would do, with no secret values.
fn build_approval_required_payload(name: &str, args: &Value, policy: &SpeakMcpPolicy) -> Value {
    let (summary, scope, diff_preview) = match name {
        "owo_speak_transcripts_list" => (
            "List encrypted transcript metadata from index.enc".to_owned(),
            "vault:transcripts:list",
            vec![format!(
                "Read bounded transcript index (offset={}, limit={})",
                args.get("offset").and_then(Value::as_u64).unwrap_or(0),
                args.get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(DEFAULT_PAGE_LIMIT as u64)
            )],
        ),
        "owo_speak_transcripts_get" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("<missing>");
            (
                format!("Decrypt bounded transcript window for `{id}`"),
                "vault:transcripts:read",
                vec![format!(
                    "Decrypt transcript `{id}` capped at {} bytes (zero raw audio, zero vault keys)",
                    policy.max_window_bytes
                )],
            )
        }
        "owo_speak_feedback_purge" => (
            "Execute Tier-2 crypto-shredding of the isolated Feedback Vault".to_owned(),
            "vault:feedback:purge",
            vec![
                "Delete isolated feedback-master-key-v1 Keychain key".to_owned(),
                "Remove all encrypted feedback traces, audio, telemetry, and candidate files"
                    .to_owned(),
            ],
        ),
        "owo_speak_security_config_set" => {
            let mut lines = Vec::new();
            if let Some(map) = args.as_object() {
                for (k, v) in map {
                    if k != "approval_token" {
                        lines.push(format!("set {k} = {v}"));
                    }
                }
            }
            if lines.is_empty() {
                lines
                    .push("Update security-boundary fields in ~/.config/owo/speak.toml".to_owned());
            }
            (
                "Modify security-boundary settings in speak.toml".to_owned(),
                "config:speak:security",
                lines,
            )
        }
        _ => (
            format!("Execute trust-boundary tool `{name}`"),
            "vault:restricted",
            vec![],
        ),
    };

    json!({
        "status": "approval_required",
        "policy_tier": "prompt-user",
        "tool": name,
        "require_touch_id": policy.require_touch_id,
        "lease_ttl_secs": policy.lease_ttl_secs,
        "max_window_bytes": policy.max_window_bytes,
        "action_summary": summary,
        "scope": scope,
        "diff_preview": diff_preview,
        "approval_hint": "Approve this action via the OwO UI Micro-Approval Card (owo ui speak) or supply a verified approval_token."
    })
}

/// `owo_speak_doctor`: runs the doctor checks, optionally against `bundle_path`.
fn tool_doctor<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let bundle_path = args
        .get("bundle_path")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let report =
        build_doctor_report(env, bundle_path.as_deref(), None).map_err(|e| e.to_string())?;
    serde_json::to_value(&report).map_err(|e| e.to_string())
}

/// `owo_speak_config_get`: returns the current `speak.toml` as JSON.
fn tool_config_get<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    serde_json::to_value(&cfg).map_err(|e| e.to_string())
}

/// `owo_speak_config_set`: updates non-security fields of `speak.toml`.
///
/// Fails on a non-object or empty argument, a bad value, or a security-boundary field (those
/// go through `owo_speak_security_config_set`).
fn tool_config_set<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let Some(map) = args.as_object() else {
        return Err("arguments must be a JSON object".to_owned());
    };
    if map.is_empty() {
        return Err("at least one non-security config field is required".to_owned());
    }

    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in map {
        match key.as_str() {
            "control_socket_enabled"
            | "mux_control_socket_enabled"
            | "emit_mux_readonly_feed"
            | "allow_accessibility_context"
            | "retain_raw_audio"
            | "audio_retention_days"
            | "feedback_enabled"
            | "feedback_capture_audio"
            | "feedback"
            | "vault"
            | "anti_chatbot_guard"
            | "transcript_store_dir" => {
                return Err(format!(
                    "`{key}` is a security-boundary setting; use `owo_speak_security_config_set` (requires prompt-user approval)"
                ));
            }
            "input_device" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`input_device` must be a string".to_owned())?;
                cfg.audio.input_device = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "sample_rate_hz" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`sample_rate_hz` must be an integer".to_owned())?;
                cfg.audio.sample_rate_hz =
                    u32::try_from(raw).map_err(|_| "`sample_rate_hz` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "vad_aggressiveness" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`vad_aggressiveness` must be an integer".to_owned())?;
                cfg.audio.vad_aggressiveness = u8::try_from(raw)
                    .map_err(|_| "`vad_aggressiveness` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "realtime_workgroup" => {
                cfg.audio.realtime_workgroup = val
                    .as_bool()
                    .ok_or_else(|| "`realtime_workgroup` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "asr_model" => {
                cfg.asr.model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `asr_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "spotter_model" => {
                cfg.asr.spotter_model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `spotter_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "compute_units" => {
                cfg.asr.compute_units = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `compute_units`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "language" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`language` must be a string".to_owned())?;
                cfg.asr.language = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "cleanup_backend" => {
                cfg.cleanup.backend = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `cleanup_backend`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "cleanup_model" => {
                cfg.cleanup.model = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `cleanup_model`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "prompt_lookup_decoding" => {
                cfg.cleanup.prompt_lookup_decoding = val
                    .as_bool()
                    .ok_or_else(|| "`prompt_lookup_decoding` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "max_output_ratio" => {
                cfg.cleanup.max_output_ratio = val
                    .as_f64()
                    .ok_or_else(|| "`max_output_ratio` must be a number".to_owned())?;
                updated_fields.push(key.clone());
            }
            "pill_position" => {
                cfg.pill.position = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `pill_position`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "waveform_fps" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`waveform_fps` must be an integer".to_owned())?;
                cfg.pill.waveform_fps =
                    u16::try_from(raw).map_err(|_| "`waveform_fps` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "trigger_mode" => {
                cfg.pill.trigger_mode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `trigger_mode`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "public_glossary" => {
                cfg.public_glossary = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `public_glossary`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "cleanup_level" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`cleanup_level` must be a string".to_owned())?;
                cfg.runtime.dictation.cleanup_level = parse_cleanup_level(s)?;
                updated_fields.push(key.clone());
            }
            "cleanup_provider" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`cleanup_provider` must be a string".to_owned())?;
                cfg.runtime.dictation.cleanup_provider = parse_cleanup_provider(s)?;
                updated_fields.push(key.clone());
            }
            "enable_llm_cleanup" | "cleanup_enabled" => {
                let enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                cfg.cleanup.enabled = enabled;
                cfg.runtime.dictation.enable_llm_cleanup = enabled;
                updated_fields.push(key.clone());
            }
            "progressive_pause_cleanup" => {
                cfg.runtime.dictation.progressive_pause_cleanup = val
                    .as_bool()
                    .ok_or_else(|| "`progressive_pause_cleanup` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "pre_roll_ms" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`pre_roll_ms` must be an integer".to_owned())?;
                cfg.runtime.dictation.pre_roll_ms =
                    u32::try_from(raw).map_err(|_| "`pre_roll_ms` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "vad_pause_ms" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`vad_pause_ms` must be an integer".to_owned())?;
                cfg.runtime.dictation.vad_pause_ms =
                    u32::try_from(raw).map_err(|_| "`vad_pause_ms` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "default_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`default_style` must be a string".to_owned())?;
                cfg.runtime.style.default_preset = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "personal_chat_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`personal_chat_style` must be a string".to_owned())?;
                cfg.runtime.style.personal_chat = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "work_chat_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`work_chat_style` must be a string".to_owned())?;
                cfg.runtime.style.work_chat = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "email_style" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`email_style` must be a string".to_owned())?;
                cfg.runtime.style.email = parse_style_preset(s)?;
                updated_fields.push(key.clone());
            }
            "dictation_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`dictation_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.dictation_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "command_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`command_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.command_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "meeting_shortcut" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`meeting_shortcut` must be a string".to_owned())?;
                cfg.runtime.hotkeys.meeting_shortcut = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "resting_pill_enabled" | "pill_enabled" => {
                cfg.pill.enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                updated_fields.push(key.clone());
            }
            other => {
                return Err(format!("unknown or unsupported config field `{other}`"));
            }
        }
    }

    save_speak_config(&env.paths.config_path, &cfg).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "updated",
        "updated_fields": updated_fields,
        "config": cfg
    }))
}

/// `owo_speak_security_config_set`: updates the security-boundary fields of `speak.toml`.
///
/// Fails on a non-object argument, a non-boolean value, an unknown field, or when no field is
/// supplied. Approval is enforced by `call_tool` before this runs.
fn tool_security_config_set<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let Some(map) = args.as_object() else {
        return Err("arguments must be a JSON object".to_owned());
    };
    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in map {
        match key.as_str() {
            "approval_token" => {}
            "control_socket_enabled" | "mux_control_socket_enabled" => {
                cfg.meetings.control_socket_enabled = val
                    .as_bool()
                    .ok_or_else(|| format!("`{key}` must be a boolean"))?;
                updated_fields.push(key.clone());
            }
            "emit_mux_readonly_feed" => {
                cfg.meetings.emit_mux_readonly_feed = val
                    .as_bool()
                    .ok_or_else(|| "`emit_mux_readonly_feed` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "allow_accessibility_context" => {
                cfg.runtime.command.allow_accessibility_context = val
                    .as_bool()
                    .ok_or_else(|| "`allow_accessibility_context` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "retain_raw_audio" => {
                cfg.meetings.retain_raw_audio = val
                    .as_bool()
                    .ok_or_else(|| "`retain_raw_audio` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "audio_retention_days" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`audio_retention_days` must be an integer".to_owned())?;
                cfg.meetings.audio_retention_days = u16::try_from(raw)
                    .map_err(|_| "`audio_retention_days` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_enabled" => {
                cfg.runtime.feedback.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`feedback_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_capture_audio" => {
                cfg.runtime.feedback.capture_audio = val
                    .as_bool()
                    .ok_or_else(|| "`feedback_capture_audio` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            other => {
                return Err(format!("unknown security config field `{other}`"));
            }
        }
    }

    if updated_fields.is_empty() {
        return Err("at least one security config field must be supplied".to_owned());
    }

    save_speak_config(&env.paths.config_path, &cfg).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "updated",
        "updated_fields": updated_fields,
        "security": {
            "control_socket_enabled": cfg.meetings.control_socket_enabled,
            "mux_control_socket_enabled": cfg.meetings.control_socket_enabled,
            "emit_mux_readonly_feed": cfg.meetings.emit_mux_readonly_feed,
            "allow_accessibility_context": cfg.runtime.command.allow_accessibility_context,
            "retain_raw_audio": cfg.meetings.retain_raw_audio,
            "audio_retention_days": cfg.meetings.audio_retention_days,
            "feedback_enabled": cfg.runtime.feedback.enabled,
            "feedback_capture_audio": cfg.runtime.feedback.capture_audio
        }
    }))
}

/// `owo_speak_dictionary_list`: returns every dictionary entry and the count.
fn tool_dictionary_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;
    Ok(json!({
        "count": entries.len(),
        "entries": entries
    }))
}

/// `owo_speak_dictionary_add`: adds a term with optional phonetic aliases, or replaces the term
/// with the same canonical form, and persists the dictionary.
///
/// Fails on a missing or invalid argument or a persist error.
fn tool_dictionary_add<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let canonical = args
        .get("canonical")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or_else(|| "`canonical` string is required".to_owned())?;
    let aliases = match args.get("phonetic_aliases") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(|s| s.trim().to_owned())
                    .ok_or_else(|| "`phonetic_aliases` items must be strings".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("`phonetic_aliases` must be an array of strings".to_owned()),
    };
    let case_sensitive = args
        .get("case_sensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let entry =
        DictionaryEntry::new(canonical, aliases, case_sensitive).map_err(|e| e.to_string())?;
    let mut entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.canonical.eq_ignore_ascii_case(&entry.canonical))
    {
        *existing = entry.clone();
    } else {
        if entries.len() >= MAX_DICTIONARY_ENTRIES {
            return Err(format!(
                "dictionary entry limit ({MAX_DICTIONARY_ENTRIES}) reached"
            ));
        }
        entries.push(entry.clone());
    }

    let _ = save_dictionary_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "saved",
        "entry": entry,
        "count": entries.len()
    }))
}

/// `owo_speak_dictionary_remove`: removes the term matching `canonical` (ASCII case-insensitive).
/// Reports `not_found` and writes nothing when none matches.
fn tool_dictionary_remove<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let canonical = args
        .get("canonical")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "`canonical` string is required".to_owned())?;
    let mut entries =
        load_dictionary(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    let before = entries.len();
    entries.retain(|e| !e.canonical.eq_ignore_ascii_case(canonical));
    let removed = entries.len() < before;
    if removed {
        let _ = save_dictionary_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
            .map_err(|e| e.to_string())?;
    }

    Ok(json!({
        "status": if removed { "removed" } else { "not_found" },
        "canonical": canonical,
        "removed": removed,
        "count": entries.len()
    }))
}

/// `owo_speak_snippets_list`: returns every snippet and the count.
fn tool_snippets_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let snippets =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;
    Ok(json!({
        "count": snippets.len(),
        "snippets": snippets
    }))
}

/// `owo_speak_snippets_add`: adds a snippet, or replaces the payload of the one with the same
/// trigger (ASCII case-insensitive), and persists the snippets.
///
/// Fails on a missing or invalid argument, when full at `MAX_SNIPPET_ENTRIES`, or on a persist
/// error.
fn tool_snippets_add<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let trigger = args
        .get("trigger")
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or_else(|| "`trigger` string is required".to_owned())?;
    let payload = args
        .get("payload")
        .or_else(|| args.get("expansion"))
        .and_then(Value::as_str)
        .ok_or_else(|| "`payload` (or `expansion`) string is required".to_owned())?;

    let entry = SnippetEntry::new(trigger, payload).map_err(|e| e.to_string())?;
    let mut entries =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    if let Some(existing) = entries
        .iter_mut()
        .find(|s| s.trigger.eq_ignore_ascii_case(&entry.trigger))
    {
        existing.payload.clone_from(&entry.payload);
    } else {
        if entries.len() >= MAX_SNIPPET_ENTRIES {
            return Err(format!("snippet limit ({MAX_SNIPPET_ENTRIES}) reached"));
        }
        entries.push(entry.clone());
    }

    let _ = save_snippets_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "saved",
        "trigger": entry.trigger,
        "count": entries.len()
    }))
}

/// `owo_speak_snippets_remove`: removes the snippet matching `trigger` (ASCII case-insensitive).
/// Reports `not_found` and writes nothing when none matches.
fn tool_snippets_remove<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let trigger = args
        .get("trigger")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "`trigger` string is required".to_owned())?;
    let mut entries =
        load_snippets(&env.paths.vocab_dir, &env.key_provider).map_err(|e| e.to_string())?;

    let before = entries.len();
    entries.retain(|s| !s.trigger.eq_ignore_ascii_case(trigger));
    let removed = entries.len() < before;
    if removed {
        let _ = save_snippets_encrypted(&env.paths.vocab_dir, &env.key_provider, &entries)
            .map_err(|e| e.to_string())?;
    }

    Ok(json!({
        "status": if removed { "removed" } else { "not_found" },
        "trigger": trigger,
        "removed": removed,
        "count": entries.len()
    }))
}

/// `owo_speak_feedback_summary`: feedback settings, trace and candidate counts and telemetry,
/// with zero raw text. Counts are zero when the feedback dir does not exist.
fn tool_feedback_summary<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let feedback_dir = env.paths.feedback_dir();
    let (trace_count, telemetry, candidate_count) = if feedback_dir.exists() {
        let store = FeedbackStore::open(&feedback_dir, env.feedback_key_provider.clone())
            .map_err(|e| e.to_string())?;
        let traces = store.list_traces().map_err(|e| e.to_string())?;
        let telemetry = store.load_telemetry().map_err(|e| e.to_string())?;
        let candidates = store.load_dict_candidates().map_err(|e| e.to_string())?;
        (traces.len(), telemetry, candidates.candidates.len())
    } else {
        (0, owo_store::FeedbackTelemetry::default(), 0)
    };

    Ok(json!({
        "enabled": cfg.runtime.feedback.enabled,
        "capture_audio": cfg.runtime.feedback.capture_audio,
        "dict_learning": cfg.runtime.feedback.dict_learning,
        "retention_days": cfg.runtime.feedback.retention_days,
        "trace_count": trace_count,
        "dict_candidate_count": candidate_count,
        "auto_paste_success_rate": telemetry.auto_paste_success_rate(),
        "telemetry": telemetry
    }))
}

/// `owo_speak_transcripts_list`: one page of transcript metadata (`offset`, `limit` default 0 and
/// `DEFAULT_PAGE_LIMIT`). An absent store gives an empty page.
fn tool_transcripts_list<K, C>(args: &Value, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let offset = args
        .get("offset")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(DEFAULT_PAGE_LIMIT);

    if !env.paths.store_dir.exists() {
        return Ok(json!({
            "total": 0,
            "offset": offset,
            "limit": limit,
            "transcripts": []
        }));
    }
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let page = store.list(offset, limit).map_err(|e| e.to_string())?;
    serde_json::to_value(&page).map_err(|e| e.to_string())
}

/// `owo_speak_transcripts_get`: one transcript by `id` as bounded Markdown and clean text.
///
/// `max_window_bytes` is clamped into the policy window limits and cuts on a UTF-8 boundary,
/// flagging truncation. Fails on an invalid or unknown id or a store error.
fn tool_transcripts_get<K, C>(
    args: &Value,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(id).map_err(|e| e.to_string())?;

    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let transcript = store
        .load(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("transcript `{id}` not found"))?;

    let rendered = render_transcript_markdown(&transcript);
    let cap = max_window_bytes.clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES);
    let (bounded_markdown, truncated) = truncate_utf8_bytes(rendered.as_str(), cap);
    let (bounded_clean, _) = truncate_utf8_bytes(&transcript.clean_text, cap);

    Ok(json!({
        "id": transcript.record.record_id,
        "mode": transcript.record.mode,
        "title": transcript.title,
        "created_at_unix_ms": transcript.record.created_at_unix_ms,
        "updated_at_unix_ms": transcript.updated_at_unix_ms,
        "segment_count": transcript.record.segments.len(),
        "max_window_bytes": cap,
        "truncated": truncated,
        "clean_text": bounded_clean,
        "markdown": bounded_markdown
    }))
}

/// `owo_speak_feedback_purge`: crypto-shreds the feedback vault. Normal transcripts are untouched.
fn tool_feedback_purge<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let feedback_dir = env.paths.feedback_dir();
    let store = FeedbackStore::open(&feedback_dir, env.feedback_key_provider.clone())
        .map_err(|e| e.to_string())?;
    store.purge().map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "purged",
        "crypto_shredded": true,
        "normal_transcripts_untouched": true
    }))
}

/// Parses `verbatim|light|medium` (trimmed, case-insensitive).
fn parse_cleanup_level(raw: &str) -> Result<CleanupLevel, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "verbatim" => Ok(CleanupLevel::Verbatim),
        "light" => Ok(CleanupLevel::Light),
        "medium" => Ok(CleanupLevel::Medium),
        other => Err(format!(
            "invalid cleanup_level `{other}` (use verbatim|light|medium)"
        )),
    }
}

/// Parses `auto`, `local_qwen3` (aliases `qwen3`, `qwen3-metal`) or `deterministic`.
fn parse_cleanup_provider(raw: &str) -> Result<CleanupProvider, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(CleanupProvider::Auto),
        "local_qwen3" | "qwen3" | "qwen3-metal" => Ok(CleanupProvider::LocalQwen3),
        "deterministic" => Ok(CleanupProvider::Deterministic),
        other => Err(format!(
            "invalid cleanup_provider `{other}` (use auto|local_qwen3|deterministic)"
        )),
    }
}

/// Parses `formal|casual|very_casual|excited` (`very-casual` also accepted).
fn parse_style_preset(raw: &str) -> Result<StylePreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "formal" => Ok(StylePreset::Formal),
        "casual" => Ok(StylePreset::Casual),
        "very_casual" | "very-casual" => Ok(StylePreset::VeryCasual),
        "excited" => Ok(StylePreset::Excited),
        other => Err(format!(
            "invalid style preset `{other}` (use formal|casual|very_casual|excited)"
        )),
    }
}

/// Cuts `s` to at most `max_bytes` on a char boundary; the flag says whether it was cut.
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s[..end], true)
}

/// Whether `token` is printable ASCII and between `MIN_APPROVAL_TOKEN_BYTES` and 256 bytes.
fn is_valid_approval_token(token: &str) -> bool {
    token.len() >= MIN_APPROVAL_TOKEN_BYTES
        && token.len() <= 256
        && token.bytes().all(|b| (0x21..=0x7E).contains(&b))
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

/// Strips trailing `\
/// ` and `\\r` bytes.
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

/// Writes `value` as one JSON line and flushes; fails with an I/O or serialisation error.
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

/// Builds a JSON-RPC 2.0 success response.
fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

/// Builds a JSON-RPC 2.0 error response.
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

/// Wraps `payload` as a successful MCP text tool result.
fn mcp_tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    })
}

/// Wraps `payload` as an `isError` MCP text tool result.
fn mcp_tool_error(payload: Value) -> Value {
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned());
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true
    })
}

/// Returns the complete MCP `tools/list` schema catalog for all 15 `owo_speak_*` tools.
#[must_use]
pub fn mcp_tool_catalog() -> Vec<Value> {
    vec![
        json!({
            "name": "owo_speak_status",
            "description": "Return OwO Speak standalone status, active OwO Line theme preset, encrypted transcript/vocab counts, and control socket state.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
        json!({
            "name": "owo_speak_doctor",
            "description": "Run local Apple Silicon security, TCC, Keychain, XPC bundle, model digest, and active ASR/cleanup backend diagnostics.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "bundle_path": { "type": "string", "description": "Optional OwO Speak.app bundle path to inspect." }
                }
            }
        }),
        json!({
            "name": "owo_speak_config_get",
            "description": "Read validated non-secret OwO Speak configuration from ~/.config/owo/speak.toml.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
        json!({
            "name": "owo_speak_config_set",
            "description": "Update validated non-security OwO Speak settings (audio, asr, cleanup, pill, public_glossary, style presets, hotkey shortcuts) atomically.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "input_device": { "type": "string", "minLength": 1, "maxLength": 256 },
                    "sample_rate_hz": { "type": "integer", "enum": [16000, 48000] },
                    "vad_aggressiveness": { "type": "integer", "minimum": 0, "maximum": 3 },
                    "realtime_workgroup": { "type": "boolean" },
                    "asr_model": { "type": "string", "enum": ["parakeet-tdt-0.6b-ane", "whisper-large-v3-turbo-mlx"] },
                    "spotter_model": { "type": "string", "enum": ["parakeet-110m-ctc-ane", "none"] },
                    "compute_units": { "type": "string", "enum": ["cpuAndNeuralEngine", "cpuAndGPU"] },
                    "language": { "type": "string", "pattern": "^[a-z]{2}(-[A-Z]{2})?$|^auto$" },
                    "cleanup_enabled": { "type": "boolean" },
                    "cleanup_backend": { "type": "string", "enum": ["llama-cpp-2", "owo-qwen3-metal"] },
                    "cleanup_model": { "type": "string", "enum": ["qwen3-0.6b", "qwen3-1.7b"] },
                    "prompt_lookup_decoding": { "type": "boolean" },
                    "max_output_ratio": { "type": "number", "minimum": 1.0, "maximum": 2.5 },
                    "pill_enabled": { "type": "boolean" },
                    "pill_position": { "type": "string", "enum": ["top-center", "bottom-center", "cursor"] },
                    "waveform_fps": { "type": "integer", "enum": [60, 120] },
                    "trigger_mode": { "type": "string", "enum": ["fn-hold-or-double-tap", "pad-talk-key", "custom"] },
                    "public_glossary": { "type": "array", "maxItems": 500, "uniqueItems": true, "items": { "type": "string", "minLength": 1, "maxLength": 128 } },
                    "cleanup_level": { "type": "string", "enum": ["verbatim", "light", "medium"] },
                    "cleanup_provider": { "type": "string", "enum": ["auto", "local_qwen3", "deterministic"] },
                    "enable_llm_cleanup": { "type": "boolean" },
                    "progressive_pause_cleanup": { "type": "boolean" },
                    "pre_roll_ms": { "type": "integer", "minimum": 100, "maximum": 2000 },
                    "vad_pause_ms": { "type": "integer", "minimum": 100, "maximum": 5000 },
                    "default_style": { "type": "string", "enum": ["formal", "casual", "very_casual", "excited"] },
                    "personal_chat_style": { "type": "string", "enum": ["formal", "casual", "very_casual", "excited"] },
                    "work_chat_style": { "type": "string", "enum": ["formal", "casual", "very_casual", "excited"] },
                    "email_style": { "type": "string", "enum": ["formal", "casual", "very_casual", "excited"] },
                    "dictation_shortcut": { "type": "string" },
                    "command_shortcut": { "type": "string" },
                    "meeting_shortcut": { "type": "string" },
                    "resting_pill_enabled": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "owo_speak_dictionary_list",
            "description": "List personal Phonetic RAG dictionary entries.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
        json!({
            "name": "owo_speak_dictionary_add",
            "description": "Add or update a personal dictionary term and optional phonetic aliases.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["canonical"],
                "properties": {
                    "canonical": { "type": "string" },
                    "phonetic_aliases": { "type": "array", "items": { "type": "string" } },
                    "case_sensitive": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "owo_speak_dictionary_remove",
            "description": "Remove a personal dictionary term by canonical spelling.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["canonical"],
                "properties": {
                    "canonical": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "owo_speak_snippets_list",
            "description": "List configured Sentinel Snippet entries.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
        json!({
            "name": "owo_speak_snippets_add",
            "description": "Add or update a Sentinel Snippet mapping a spoken trigger to an exact replacement payload.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["trigger", "payload"],
                "properties": {
                    "trigger": { "type": "string" },
                    "payload": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "owo_speak_snippets_remove",
            "description": "Remove a Sentinel Snippet by trigger phrase.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["trigger"],
                "properties": {
                    "trigger": { "type": "string" }
                }
            }
        }),
        json!({
            "name": "owo_speak_feedback_summary",
            "description": "Return local aggregate feedback vault counters (Auto-Paste Success Rate, post-paste outcomes, trace/candidate counts; zero raw trace text).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
        json!({
            "name": "owo_speak_transcripts_list",
            "description": "[Trust-boundary: prompt-user approval required] List paginated encrypted transcript metadata from index.enc.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "offset": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 },
                    "approval_token": { "type": "string", "description": "Verified human approval token." }
                }
            }
        }),
        json!({
            "name": "owo_speak_transcripts_get",
            "description": "[Trust-boundary: prompt-user approval required] Decrypt and return a bounded (<= 16 KiB) transcript window by ID (zero raw audio, zero vault keys).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "approval_token": { "type": "string", "description": "Verified human approval token." }
                }
            }
        }),
        json!({
            "name": "owo_speak_feedback_purge",
            "description": "[Trust-boundary: prompt-user approval required] Tier-2 crypto-shred the isolated local Feedback Vault without touching normal transcripts.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "approval_token": { "type": "string", "description": "Verified human approval token." }
                }
            }
        }),
        json!({
            "name": "owo_speak_security_config_set",
            "description": "[Trust-boundary: prompt-user approval required] Update security-boundary toggles in speak.toml (control.sock, Mux readonly feed, AX context, raw audio retention, feedback capture).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "control_socket_enabled": { "type": "boolean" },
                    "mux_control_socket_enabled": { "type": "boolean" },
                    "emit_mux_readonly_feed": { "type": "boolean" },
                    "allow_accessibility_context": { "type": "boolean" },
                    "retain_raw_audio": { "type": "boolean" },
                    "audio_retention_days": { "type": "integer", "minimum": 0, "maximum": 365 },
                    "feedback_enabled": { "type": "boolean" },
                    "feedback_capture_audio": { "type": "boolean" },
                    "approval_token": { "type": "string", "description": "Verified human approval token." }
                }
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use std::fs::{self, Permissions};
    use std::io::Cursor;
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use owo_core::{
        InMemoryKeyProvider, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE, SessionMode, SpeakerLabel,
        TranscriptRecord, TranscriptSegment,
    };
    use owo_store::{
        FeedbackSecurityContext, FeedbackTrace, InjectionOutcomeKind, StoredTranscript,
    };

    use super::*;
    use crate::commands::AppPaths;

    /// Per-process counter that keeps every [`McpFixture`] root unique across parallel tests.
    static MCP_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    /// Cloneable in-memory key provider: clones share one key, as the Keychain would.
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

    /// Clipboard that records every copied string instead of touching the pasteboard.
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

    /// Private `0700` app layout (config, support, models dirs) under the target dir, with an
    /// [`AppEnv`] wired to it. Removed on drop.
    struct McpFixture {
        /// Canonical fixture root; `cfg/` and `support/` live under it.
        root: PathBuf,
        /// App environment whose paths all point inside `root`.
        env: AppEnv<SharedKey, DummyClipboard>,
    }

    impl McpFixture {
        /// Creates `owo-mcp-test-<label>-<pid>-<n>` under `CARGO_TARGET_DIR` (else the workspace
        /// `target/`), replacing any leftover. Fails with the underlying I/O error.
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
            Ok(Self { root, env })
        }
    }

    impl Drop for McpFixture {
        fn drop(&mut self) {
            if let Err(err) = fs::remove_dir_all(&self.root) {
                eprintln!("mcp test: removing {} failed: {err}", self.root.display());
            }
        }
    }

    /// Sends one `tools/call` for `name` with `args` and returns `(isError, parsed text body)`.
    ///
    /// Fails when there is no response, the result lacks `isError` or text content, or the text
    /// is not JSON.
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

    #[test]
    fn mcp_stdio_initialize_tools_list_and_notifications() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut fx = McpFixture::new("init")?;
        let server = McpServer::new(McpServerConfig {
            policy: SpeakMcpPolicy::standalone_default(),
            approval_token: None,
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
        // Notification produces no output -> 5 responses for 6 input lines.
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

    /// Writes a mode-`0600` `mcp-policy.toml` setting `[services.speak] mode = <mode>` and loads it.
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
    fn mcp_safe_everyday_tools_roundtrip_and_reject_security_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("safe")?;
        let policy = load_explicit_policy(&fx, "prompt-user")?;
        assert_eq!(policy.mode, PolicyTier::PromptUser);
        let server = McpServer::new(McpServerConfig {
            policy,
            approval_token: None,
            theme_paths: None,
        });

        let (err, status) = call_tool_json(&server, &mut fx.env, "owo_speak_status", json!({}))?;
        assert!(!err);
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
        let reloaded = load_speak_config(&fx.env.paths.config_path)?;
        assert_eq!(
            reloaded.runtime.dictation.cleanup_level,
            owo_core::CleanupLevel::Light
        );
        assert_eq!(
            reloaded.runtime.style.default_preset,
            owo_core::StylePreset::Formal
        );
        assert_eq!(reloaded.runtime.hotkeys.dictation_shortcut, "RightOption");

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

        let (err, _) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_dictionary_add",
            json!({ "canonical": "Parakeet", "phonetic_aliases": ["pair a keet"], "case_sensitive": true }),
        )?;
        assert!(!err);
        let (err, dlist) =
            call_tool_json(&server, &mut fx.env, "owo_speak_dictionary_list", json!({}))?;
        assert!(!err);
        assert_eq!(dlist["count"], 1);
        let (err, drem) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_dictionary_remove",
            json!({ "canonical": "parakeet" }),
        )?;
        assert!(!err);
        assert_eq!(drem["removed"], true);
        assert_eq!(drem["count"], 0);

        let (err, _) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_snippets_add",
            json!({ "trigger": "my repo", "payload": "https://github.com/OwO-Workshop/owo-speak" }),
        )?;
        assert!(!err);
        let (err, slist) =
            call_tool_json(&server, &mut fx.env, "owo_speak_snippets_list", json!({}))?;
        assert!(!err);
        assert_eq!(slist["count"], 1);
        let (err, srem) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_snippets_remove",
            json!({ "trigger": "my repo" }),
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
    fn mcp_trust_boundary_tools_fail_closed_without_approval_and_succeed_with_grant()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut fx = McpFixture::new("trust")?;

        // Over 16 KiB, so the read must stop at the `max_window_bytes` ceiling.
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

        let active_grant = "grant-9f8e7d6c5b4a3210";
        let policy = load_explicit_policy(&fx, "prompt-user")?;
        assert_eq!(policy.mode, PolicyTier::PromptUser);
        let server = McpServer::new(McpServerConfig {
            policy,
            approval_token: Some(Zeroizing::new(active_grant.to_owned())),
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
            assert!(
                !err,
                "approval_required should be structured non-crash JSON"
            );
            assert_eq!(resp["status"], "approval_required", "tool {tool}");
            assert_eq!(resp["policy_tier"], "prompt-user");

            let mut wrong_args = args;
            wrong_args["approval_token"] = json!("wrong-token-0000000000");
            let (_, resp_wrong) = call_tool_json(&server, &mut fx.env, tool, wrong_args)?;
            assert_eq!(
                resp_wrong["status"], "approval_required",
                "wrong token on {tool}"
            );
        }

        assert_eq!(fb_store.list_traces()?.len(), 1);
        assert!(
            load_speak_config(&fx.env.paths.config_path)?
                .meetings
                .control_socket_enabled
        );

        let (err, listed) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_list",
            json!({ "approval_token": active_grant }),
        )?;
        assert!(!err);
        assert_eq!(listed["total"], 1);

        let (err, got) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_transcripts_get",
            json!({ "id": "rec-long", "approval_token": active_grant }),
        )?;
        assert!(!err);
        assert_eq!(got["truncated"], true);
        let md = got["markdown"].as_str().ok_or("missing markdown")?;
        assert!(md.len() <= MAX_TRANSCRIPT_WINDOW_BYTES);

        let (err, sec_ok) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_security_config_set",
            json!({
                "mux_control_socket_enabled": false,
                "approval_token": active_grant
            }),
        )?;
        assert!(!err);
        assert_eq!(sec_ok["security"]["control_socket_enabled"], false);
        assert_eq!(sec_ok["security"]["mux_control_socket_enabled"], false);
        assert!(
            !load_speak_config(&fx.env.paths.config_path)?
                .meetings
                .control_socket_enabled
        );

        let (err, purged) = call_tool_json(
            &server,
            &mut fx.env,
            "owo_speak_feedback_purge",
            json!({ "approval_token": active_grant }),
        )?;
        assert!(!err);
        assert_eq!(purged["status"], "purged");
        assert_eq!(fb_store.list_traces()?.len(), 0);

        // The purge shreds only the feedback vault; transcripts must still decrypt.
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
            approval_token: None,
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
        assert!(
            reason.contains("mcp-policy.toml"),
            "diagnostic should mention mcp-policy.toml, got: {reason}"
        );
        assert!(
            reason.contains("prompt-user") && reason.contains("read-only"),
            "diagnostic should explain opt-in modes, got: {reason}"
        );

        let server = McpServer::new(McpServerConfig {
            policy,
            approval_token: Some(Zeroizing::new("grant-9f8e7d6c5b4a3210".to_owned())),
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
                json!({ "approval_token": "grant-9f8e7d6c5b4a3210" }),
            ),
        ] {
            let (is_error, body) = call_tool_json(&server, &mut fx.env, tool, args)?;
            assert!(
                is_error,
                "expected isError=true for {tool} when policy absent"
            );
            assert_eq!(body["status"], "policy_denied", "tool {tool}");
            assert_eq!(body["policy_tier"], "off", "tool {tool}");
            assert!(
                body["reason"]
                    .as_str()
                    .unwrap_or("")
                    .contains("mcp-policy.toml"),
                "tool {tool} denial should surface opt-in diagnostic"
            );
        }
        Ok(())
    }
}
