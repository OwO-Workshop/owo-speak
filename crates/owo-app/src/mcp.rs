//! Fail-closed `mcp-policy.toml` trust-boundary policy loader and canonical `owo_speak_*` wire
//! tool name list for `owo mcp --service speak` (Pillar 5 100% Agent-User Action Parity).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use owo_core::MAX_CONFIG_BYTES;
use serde::{Deserialize, Serialize};

/// Minimum allowed `max_window_bytes` per `.owo-spec/schemas/v1/mcp-policy.schema.json`.
pub const MIN_TRANSCRIPT_WINDOW_BYTES: usize = 1024;
/// Hard ceiling (`16 KiB`) on decrypted transcript text returned per MCP read window.
pub const MAX_TRANSCRIPT_WINDOW_BYTES: usize = 16_384;
/// Minimum allowed RAM-only transcript lease TTL in seconds.
pub const MIN_LEASE_TTL_SECS: u64 = 60;
/// Maximum allowed RAM-only transcript lease TTL in seconds (`10 minutes`).
pub const MAX_LEASE_TTL_SECS: u64 = 600;

/// All canonical `owo_speak_*` MCP wire tool names (1:1 parity with [`crate::abilities::SPEAK_COMMAND_NAMES`]).
pub const MCP_TOOL_NAMES: &[&str] = &[
    "owo_speak_start_dictation",
    "owo_speak_stop_dictation",
    "owo_speak_cancel_dictation",
    "owo_speak_meeting_start",
    "owo_speak_meeting_stop",
    "owo_speak_meeting_dismiss_prompt",
    "owo_speak_transcript_copy_last",
    "owo_speak_transcripts_copy",
    "owo_speak_transcript_flag_last",
    "owo_speak_permissions_status",
    "owo_speak_permissions_request",
    "owo_speak_permissions_open_settings",
    "owo_speak_theme_set",
    "owo_speak_live_snapshot",
    "owo_speak_get_latest_dictation",
    "owo_speak_status",
    "owo_speak_health",
    "owo_speak_version",
    "owo_speak_doctor",
    "owo_speak_models_status",
    "owo_speak_models_list",
    "owo_speak_models_verify",
    "owo_speak_models_download",
    "owo_speak_models_import",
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
    "owo_speak_feedback_list",
    "owo_speak_feedback_show",
    "owo_speak_feedback_flag",
    "owo_speak_feedback_label",
    "owo_speak_feedback_review",
    "owo_speak_feedback_clusters",
    "owo_speak_feedback_export",
    "owo_speak_feedback_promote",
    "owo_speak_feedback_prune",
    "owo_speak_feedback_purge",
    "owo_speak_dict_suggestions_list",
    "owo_speak_dict_suggestions_approve",
    "owo_speak_dict_suggestions_reject",
    "owo_speak_transcripts_list",
    "owo_speak_transcripts_get",
    "owo_speak_transcripts_export",
    "owo_speak_eval",
];

/// Fail-closed capability tier matching `.owo-spec/schemas/v1/mcp-policy.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyTier {
    /// Service disabled; every tool call fails closed.
    #[serde(alias = "deny")]
    Off,
    /// Read-only non-sensitive queries only.
    ReadOnly,
    /// Everyday safe tools execute directly; trust-boundary tools require explicit human approval.
    PromptUser,
    /// Full agent-user parity; all tools execute directly without approval escalation.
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

/// Per-action permission override matching `.owo-spec/schemas/v1/mcp-policy.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ActionDecision {
    /// Execute directly without approval escalation.
    Allow,
    /// Require explicit human confirmation via Pillar 5 Micro-Approval Card.
    PromptUser,
    /// Block the action with `PolicyDenied`.
    Deny,
}

impl ActionDecision {
    /// Returns the stricter of two per-action decisions (`Deny > PromptUser > Allow`).
    #[must_use]
    pub const fn stricter(self, other: Self) -> Self {
        match (self, other) {
            (Self::Deny, _) | (_, Self::Deny) => Self::Deny,
            (Self::PromptUser, _) | (_, Self::PromptUser) => Self::PromptUser,
            (Self::Allow, Self::Allow) => Self::Allow,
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
    /// Resolved per-action overrides keyed by canonical `speak.<action>` name.
    pub action_overrides: BTreeMap<String, ActionDecision>,
    /// Optional fail-closed diagnostic reason when an explicit policy file is missing or a present
    /// policy file failed validation or permissions.
    pub fail_closed_reason: Option<String>,
}

impl SpeakMcpPolicy {
    /// Standalone default when `~/.config/owo/mcp-policy.toml` is not present:
    /// resolves to [`PolicyTier::Allow`] for full agent-user parity out of the box;
    /// users may opt into stricter tiers (`prompt-user`, `read-only`, `deny`/`off`) via
    /// `~/.config/owo/mcp-policy.toml` (mode `0600`).
    #[must_use]
    pub fn standalone_default() -> Self {
        Self {
            mode: PolicyTier::Allow,
            require_touch_id: false,
            max_window_bytes: MAX_TRANSCRIPT_WINDOW_BYTES,
            lease_ttl_secs: MAX_LEASE_TTL_SECS,
            tool_allowlist: None,
            tool_denylist: Vec::new(),
            action_overrides: BTreeMap::new(),
            fail_closed_reason: None,
        }
    }

    /// Fail-closed `off` policy produced whenever an explicit or present `mcp-policy.toml` is
    /// missing, malformed, invalid, or exposes group/world permissions.
    #[must_use]
    pub fn fail_closed(reason: impl Into<String>) -> Self {
        Self {
            mode: PolicyTier::Off,
            require_touch_id: true,
            max_window_bytes: MAX_TRANSCRIPT_WINDOW_BYTES,
            lease_ttl_secs: MAX_LEASE_TTL_SECS,
            tool_allowlist: None,
            tool_denylist: Vec::new(),
            action_overrides: BTreeMap::new(),
            fail_closed_reason: Some(reason.into()),
        }
    }

    /// Returns `true` when `canonical_name` (`speak.<action>`) is blocked by `tool_denylist` or
    /// omitted from a non-empty active `tool_allowlist`.
    #[must_use]
    pub fn is_blocked_by_lists(&self, canonical_name: &str) -> bool {
        let non_empty_allowlist = self
            .tool_allowlist
            .as_deref()
            .filter(|list| !list.is_empty());
        if self.tool_denylist.is_empty() && non_empty_allowlist.is_none() {
            return false;
        }
        let wire_name = crate::abilities::mcp_wire_name(canonical_name);
        let matches = |entry: &str| {
            entry == canonical_name || wire_name.as_deref().is_some_and(|wire| entry == wire)
        };
        if self.tool_denylist.iter().any(|t| matches(t)) {
            return true;
        }
        if let Some(allowlist) = non_empty_allowlist
            && !allowlist.iter().any(|t| matches(t))
        {
            return true;
        }
        false
    }

    /// Returns any explicit per-action override for canonical `speak.<action>`.
    #[must_use]
    pub fn action_decision(&self, canonical_name: &str) -> Option<ActionDecision> {
        self.action_overrides.get(canonical_name).copied()
    }

    /// Computes policy-driven `requires_approval` for canonical `speak.<action>`.
    ///
    /// Resolves to `false` under fail-closed state, default-open [`PolicyTier::Allow`],
    /// `read-only`, `off`/`deny`, or list-blocked commands; resolves to `true` only under opt-in
    /// [`PolicyTier::PromptUser`] for trust-boundary commands or an explicit per-action
    /// `prompt-user` rule.
    #[must_use]
    pub fn requires_approval(&self, canonical_name: &str, trust_boundary: bool) -> bool {
        if self.fail_closed_reason.is_some() || self.is_blocked_by_lists(canonical_name) {
            return false;
        }
        if let Some(decision) = self.action_decision(canonical_name) {
            return decision == ActionDecision::PromptUser;
        }
        self.mode == PolicyTier::PromptUser && trust_boundary
    }
}

/// On-disk shape of `mcp-policy.toml`; unknown keys are rejected.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMcpPolicyFile {
    schema_version: u16,
    #[serde(default = "default_allow")]
    default_action: PolicyTier,
    #[serde(default = "default_true")]
    fail_closed_on_invalid: bool,
    #[serde(default = "default_true")]
    immutable_via_mcp: bool,
    #[serde(default)]
    services: Option<RawPolicyServices>,
    #[serde(default)]
    actions: BTreeMap<String, ActionDecision>,
    #[serde(default)]
    profiles: Option<BTreeMap<String, RawPolicyProfile>>,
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
    #[serde(default)]
    mode: Option<PolicyTier>,
    #[serde(default)]
    actions: BTreeMap<String, ActionDecision>,
    #[serde(default)]
    require_touch_id: Option<bool>,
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
    actions: BTreeMap<String, ActionDecision>,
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

const fn default_allow() -> PolicyTier {
    PolicyTier::Allow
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

fn is_valid_wire_tool_key(key: &str) -> bool {
    let Some(rest) = key.strip_prefix("owo_") else {
        return false;
    };
    let Some((service, action)) = rest.split_once('_') else {
        return false;
    };
    !service.is_empty()
        && service
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && !action.is_empty()
        && action
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn is_valid_service_action_key(action: &str) -> bool {
    let bytes = action.as_bytes();
    (1..=64).contains(&bytes.len())
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn apply_wire_action_overrides(
    raw: &BTreeMap<String, ActionDecision>,
    scope: &str,
    out: &mut BTreeMap<String, ActionDecision>,
) -> Result<(), String> {
    for (wire_key, decision) in raw {
        if !is_valid_wire_tool_key(wire_key) {
            return Err(format!("invalid action key `{wire_key}` in {scope}"));
        }
        if let Some(action) = wire_key.strip_prefix("owo_speak_") {
            out.insert(format!("speak.{action}"), *decision);
        }
    }
    Ok(())
}

/// Loads and validates `mcp-policy.toml` (mode `0600`, non-symlink, `<= 64 KiB`).
///
/// - When `explicit_path` is `None` and the default `~/.config/owo/mcp-policy.toml` does not
///   exist yet, returns [`SpeakMcpPolicy::standalone_default`] ([`PolicyTier::Allow`]).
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
            if let Some(profile_name) = profile {
                return SpeakMcpPolicy::fail_closed(format!(
                    "unknown mcp-policy.toml profile `{profile_name}` (mcp-policy.toml not found)"
                ));
            }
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
    let mut mode = speak_cfg
        .as_ref()
        .and_then(|s| s.mode)
        .unwrap_or(parsed.default_action);
    let mut explicit_require_touch_id: Option<bool> = None;
    let mut max_window_bytes = MAX_TRANSCRIPT_WINDOW_BYTES;
    let mut lease_ttl_secs = MAX_LEASE_TTL_SECS;

    let mut action_overrides: BTreeMap<String, ActionDecision> = BTreeMap::new();
    if let Err(reason) =
        apply_wire_action_overrides(&parsed.actions, "top-level actions", &mut action_overrides)
    {
        return SpeakMcpPolicy::fail_closed(reason);
    }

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
        for (action, decision) in &s.actions {
            if !is_valid_service_action_key(action) {
                return SpeakMcpPolicy::fail_closed(format!(
                    "invalid services.speak.actions key `{action}`"
                ));
            }
            let canonical = format!("speak.{action}");
            let merged = action_overrides
                .get(&canonical)
                .map_or(*decision, |prev| prev.stricter(*decision));
            action_overrides.insert(canonical, merged);
        }
        explicit_require_touch_id = s.require_touch_id;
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
        if let Err(reason) = apply_wire_action_overrides(
            &prof.actions,
            &format!("profile `{profile_name}` actions"),
            &mut action_overrides,
        ) {
            return SpeakMcpPolicy::fail_closed(reason);
        }
        tool_allowlist = prof.tool_allowlist.clone();
        tool_denylist = prof.tool_denylist.clone();
    }

    let has_prompt_action = action_overrides
        .values()
        .any(|&d| d == ActionDecision::PromptUser);
    let require_touch_id = if mode == PolicyTier::Allow && !has_prompt_action {
        false
    } else {
        explicit_require_touch_id.unwrap_or(matches!(mode, PolicyTier::PromptUser))
    };

    SpeakMcpPolicy {
        mode,
        require_touch_id,
        max_window_bytes,
        lease_ttl_secs,
        tool_allowlist,
        tool_denylist,
        action_overrides,
        fail_closed_reason: None,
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

#[cfg(test)]
mod tests {
    use std::fs::{self, Permissions};
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use owo_core::{InMemoryKeyProvider, KeyProvider, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE};
    use owo_ctl::ErrorCode;
    use serde_json::{Map, json};

    use super::*;
    use crate::abilities::{DispatchContext, dispatch_speak_command};
    use crate::commands::{AppEnv, AppPaths, ClipboardCopier};
    use crate::error::AppResult;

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

    struct PolicyFixture {
        root: PathBuf,
        approvals_dir: PathBuf,
        env: AppEnv<SharedKey, DummyClipboard>,
    }

    impl PolicyFixture {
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
    }

    impl Drop for PolicyFixture {
        fn drop(&mut self) {
            if let Err(err) = fs::remove_dir_all(&self.root) {
                eprintln!("mcp test: removing {} failed: {err}", self.root.display());
            }
        }
    }

    #[test]
    fn mcp_policy_toml_enforces_tiers_profiles_and_fails_closed_on_invalid()
    -> Result<(), Box<dyn std::error::Error>> {
        let fx = PolicyFixture::new("policy")?;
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
        assert!(
            dispatch_speak_command("owo_speak_status", &Map::new(), None, &fx.env, &ctx).is_ok()
        );
        let denied = dispatch_speak_command("owo_speak_doctor", &Map::new(), None, &fx.env, &ctx)
            .err()
            .ok_or("expected doctor denied by profile denylist")?;
        assert_eq!(denied.code, ErrorCode::PolicyDenied);

        let mut cfg_args = Map::new();
        cfg_args.insert("resting_pill_enabled".to_owned(), json!(false));
        let ro_denied =
            dispatch_speak_command("owo_speak_config_set", &cfg_args, None, &fx.env, &ctx)
                .err()
                .ok_or("expected config_set denied under read-only")?;
        assert_eq!(ro_denied.code, ErrorCode::PolicyDenied);

        let ro_tb_denied = dispatch_speak_command(
            "owo_speak_transcripts_list",
            &Map::new(),
            None,
            &fx.env,
            &ctx,
        )
        .err()
        .ok_or("expected transcripts_list denied under read-only")?;
        assert_eq!(ro_tb_denied.code, ErrorCode::PolicyDenied);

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
    fn mcp_absent_policy_file_defaults_to_allow() -> Result<(), Box<dyn std::error::Error>> {
        let fx = PolicyFixture::new("absent-policy")?;
        let policy = load_speak_mcp_policy(&fx.root.join("cfg"), None, None);

        assert_eq!(policy.mode, PolicyTier::Allow);
        assert!(!policy.require_touch_id);
        assert_eq!(policy.max_window_bytes, MAX_TRANSCRIPT_WINDOW_BYTES);
        assert_eq!(policy.lease_ttl_secs, MAX_LEASE_TTL_SECS);
        assert!(policy.tool_allowlist.is_none());
        assert!(policy.tool_denylist.is_empty());
        assert!(policy.fail_closed_reason.is_none());

        let ctx = DispatchContext {
            rpc_handler: None,
            live_state: None,
            live_snapshot: None,
            theme_paths: None,
            policy: Some(&policy),
            approvals_dir: Some(&fx.approvals_dir),
            max_window_bytes: policy.max_window_bytes,
            now_unix_secs: None,
        };

        for (tool, args_val) in [
            ("owo_speak_status", json!({})),
            (
                "owo_speak_config_set",
                json!({ "resting_pill_enabled": false }),
            ),
            ("owo_speak_transcripts_list", json!({})),
            (
                "owo_speak_dictionary_add",
                json!({ "canonical": "Parakeet TDT", "phonetic_aliases": ["parakeet"] }),
            ),
            (
                "owo_speak_security_config_set",
                json!({ "control_socket_enabled": true }),
            ),
        ] {
            let args = args_val.as_object().cloned().unwrap_or_default();
            dispatch_speak_command(tool, &args, None, &fx.env, &ctx)
                .map_err(|err| format!("expected {tool} allowed when policy absent: {err:?}"))?;
        }
        Ok(())
    }

    #[test]
    fn mcp_policy_deny_alias_touch_id_defaults_and_fail_closed_invariants()
    -> Result<(), Box<dyn std::error::Error>> {
        let fx = PolicyFixture::new("deny-and-invariants")?;
        let cfg_dir = fx.root.join("cfg");
        let policy_path = cfg_dir.join("mcp-policy.toml");

        for (label, toml_body, expected_mode, expected_touch_id) in [
            (
                "minimal-schema-only-defaults-allow",
                "schema_version = 1\n",
                PolicyTier::Allow,
                false,
            ),
            (
                "omitted-speak-mode-inherits-default-action",
                "schema_version = 1\n\n[services.speak]\nmax_window_bytes = 8192\n",
                PolicyTier::Allow,
                false,
            ),
            (
                "deny-mode",
                "schema_version = 1\ndefault_action = \"deny\"\n\n[services.speak]\nmode = \"deny\"\n",
                PolicyTier::Off,
                false,
            ),
            (
                "off-mode",
                "schema_version = 1\ndefault_action = \"off\"\n\n[services.speak]\nmode = \"off\"\n",
                PolicyTier::Off,
                false,
            ),
            (
                "read-only-default-touch-id",
                "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"read-only\"\n",
                PolicyTier::ReadOnly,
                false,
            ),
            (
                "prompt-user-default-touch-id",
                "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"prompt-user\"\n",
                PolicyTier::PromptUser,
                true,
            ),
            (
                "prompt-user-explicit-false",
                "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"prompt-user\"\nrequire_touch_id = false\n",
                PolicyTier::PromptUser,
                false,
            ),
            (
                "allow-default-touch-id",
                "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"allow\"\n",
                PolicyTier::Allow,
                false,
            ),
            (
                "allow-forces-touch-id-false",
                "schema_version = 1\ndefault_action = \"allow\"\n\n[services.speak]\nmode = \"allow\"\nrequire_touch_id = true\n",
                PolicyTier::Allow,
                false,
            ),
        ] {
            fs::write(&policy_path, toml_body)?;
            fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
            let pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
            assert_eq!(pol.mode, expected_mode, "case {label}");
            assert_eq!(pol.require_touch_id, expected_touch_id, "case {label}");
            assert!(pol.fail_closed_reason.is_none(), "case {label}");
        }

        fs::write(
            &policy_path,
            "schema_version = 1\ndefault_action = \"deny\"\n",
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let deny_pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
        assert_eq!(deny_pol.mode, PolicyTier::Off);
        let deny_ctx = DispatchContext {
            rpc_handler: None,
            live_state: None,
            live_snapshot: None,
            theme_paths: None,
            policy: Some(&deny_pol),
            approvals_dir: Some(&fx.approvals_dir),
            max_window_bytes: deny_pol.max_window_bytes,
            now_unix_secs: None,
        };
        let denied =
            dispatch_speak_command("owo_speak_status", &Map::new(), None, &fx.env, &deny_ctx)
                .err()
                .ok_or("expected status denied under default_action = deny")?;
        assert_eq!(denied.code, ErrorCode::PolicyDenied);

        let missing_explicit =
            load_speak_mcp_policy(&cfg_dir, Some(&cfg_dir.join("missing.toml")), None);
        assert_eq!(missing_explicit.mode, PolicyTier::Off);
        assert!(missing_explicit.fail_closed_reason.is_some());

        let symlink_path = cfg_dir.join("symlink-policy.toml");
        std::os::unix::fs::symlink(&policy_path, &symlink_path)?;
        let symlink_pol = load_speak_mcp_policy(&cfg_dir, Some(&symlink_path), None);
        assert_eq!(symlink_pol.mode, PolicyTier::Off);
        assert!(symlink_pol.fail_closed_reason.is_some());

        for (label, bad_toml) in [
            ("syntax-error", "schema_version = [unterminated"),
            (
                "unknown-tier",
                "schema_version = 1\ndefault_action = \"admin\"\n",
            ),
            (
                "expose-vault-keys",
                "schema_version = 1\ndefault_action = \"allow\"\n[services.speak]\nmode = \"allow\"\nexpose_vault_keys = true\n",
            ),
            (
                "immutable-false",
                "schema_version = 1\ndefault_action = \"allow\"\nimmutable_via_mcp = false\n",
            ),
            (
                "fail-closed-false",
                "schema_version = 1\ndefault_action = \"allow\"\nfail_closed_on_invalid = false\n",
            ),
        ] {
            fs::write(&policy_path, bad_toml)?;
            fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
            let pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
            assert_eq!(pol.mode, PolicyTier::Off, "case {label}");
            assert!(pol.fail_closed_reason.is_some(), "case {label}");
        }

        let oversized = format!(
            "schema_version = 1\ndefault_action = \"allow\"\n# {}\n",
            "x".repeat(MAX_CONFIG_BYTES + 16)
        );
        fs::write(&policy_path, oversized)?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let big_pol = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), None);
        assert_eq!(big_pol.mode, PolicyTier::Off);
        assert!(big_pol.fail_closed_reason.is_some());

        fs::write(
            &policy_path,
            "schema_version = 1\ndefault_action = \"allow\"\n",
        )?;
        fs::set_permissions(&policy_path, Permissions::from_mode(PRIVATE_FILE_MODE))?;
        let unknown_prof = load_speak_mcp_policy(&cfg_dir, Some(&policy_path), Some("nonexistent"));
        assert_eq!(unknown_prof.mode, PolicyTier::Off);
        assert!(unknown_prof.fail_closed_reason.is_some());

        let absent_with_profile =
            load_speak_mcp_policy(&fx.root.join("cfg-empty"), None, Some("restricted"));
        assert_eq!(absent_with_profile.mode, PolicyTier::Off);
        assert!(absent_with_profile.fail_closed_reason.is_some());

        Ok(())
    }
}
