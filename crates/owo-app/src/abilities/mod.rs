//! Single source of truth for OwO Speak's `owo-ctl/v1` [`AbilityManifest`], Draft 2020-12
//! command schemas, Pillar 5 on-disk `approvals/apr_*.json` single-use approval verification,
//! `RULE-036` secret scanning, and unified `command.invoke` / MCP dispatch.
//!
//! Strictly zero-network (no sockets or HTTP/TLS crates) so `owo-ui` and `owo-core-xpc`
//! retain zero network symbols (`./scripts/audit-zero-net.sh`).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use owo_core::{
    CleanupLevel, CleanupProvider, DictLearningMode, DictionaryEntry, HotkeyMode, KeyProvider,
    MAX_CONFIG_BYTES, SessionMode, SnippetEntry, SpeakConfig, StylePreset, atomic_write_private,
    ensure_private_dir,
};
use owo_ctl::{
    AbilityManifest, CommandSpec, ErrorCode, ErrorObject, EventSpec, MAX_FRAME_BYTES, RiskTier,
    SurfaceSpec, is_valid_approval_id,
};
use owo_macos::{ThemePaths, load_unified_theme};
use owo_meeting::{MeetingConfig, TapMode};
use owo_store::{
    ControlLiveState, DEFAULT_PAGE_LIMIT, FeedbackStore, LiveSessionMode, LiveSnapshotProvider,
    LiveSnapshotResponse, MAX_DICTIONARY_ENTRIES, MAX_PAGE_LIMIT, MAX_SNIPPET_ENTRIES,
    ServicePermissionKind, ServiceRpcHandler, ServiceRpcRequest, ServiceRpcResponse,
    ServiceSettingsPane, TranscriptStore, load_dictionary, load_snippets,
    render_transcript_markdown, save_dictionary_encrypted, save_snippets_encrypted,
    validate_non_tmp_dir, validate_transcript_id,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::cli::{
    CliCommand, DictSuggestionsCommand, EvalBackendChoice, EvalSuiteFilter, FeedbackCommand,
    FeedbackExportFormat,
};
use crate::commands::{
    AppEnv, ClipboardCopier, build_doctor_report, dispatch_command, load_speak_config,
    save_speak_config,
};
use crate::error::{AppError, AppResult};
use crate::feedback_cli::{
    LeakKind, dispatch_feedback_command, run_eval_in_env, scan_adr0002_leaks,
};
use crate::mcp::{
    ActionDecision, MAX_TRANSCRIPT_WINDOW_BYTES, MIN_TRANSCRIPT_WINDOW_BYTES, PolicyTier,
    SpeakMcpPolicy, ct_eq_bytes,
};

mod approvals;
mod handlers_config;
mod handlers_runtime;
mod manifest;

use approvals::*;
use handlers_config::*;
use handlers_runtime::*;
use manifest::*;

pub use approvals::{
    DiskApprovalToken, canonical_arguments_sha256_hex, default_approvals_dir, map_has_secret,
    value_has_secret, verify_and_consume_disk_approval, write_disk_approval_token,
};
pub use manifest::{
    SPEAK_COMMAND_NAMES, SPEAK_MCP_PREFIX, SPEAK_SERVICE_ID,
    build_speak_ability_manifest_for_policy, canonical_command_name, mcp_wire_name,
};

/// Canonical `speak.<action>` commands that cross a trust boundary (sensitive vault reads,
/// vault mutations, security-boundary config writes, TCC prompts, or model downloads/imports)
/// and require Pillar 5 human approval when `mcp-policy.toml` opts into `prompt-user`.
pub const TRUST_BOUNDARY_COMMAND_NAMES: &[&str] = &[
    "speak.transcripts_copy",
    "speak.permissions_request",
    "speak.live_snapshot",
    "speak.get_latest_dictation",
    "speak.models_download",
    "speak.models_import",
    "speak.security_config_set",
    "speak.dictionary_add",
    "speak.dictionary_remove",
    "speak.snippets_add",
    "speak.snippets_remove",
    "speak.feedback_show",
    "speak.feedback_review",
    "speak.feedback_clusters",
    "speak.feedback_export",
    "speak.feedback_promote",
    "speak.feedback_purge",
    "speak.dict_suggestions_approve",
    "speak.transcripts_list",
    "speak.transcripts_get",
    "speak.transcripts_export",
];

/// Builds OwO Speak's complete `owo-ctl/v1` [`AbilityManifest`] under default-open
/// [`SpeakMcpPolicy::standalone_default`] (`PolicyTier::Allow`, zero hardcoded approval prompts).
#[must_use]
pub fn build_speak_ability_manifest() -> AbilityManifest {
    build_speak_ability_manifest_for_policy(&SpeakMcpPolicy::standalone_default())
}

/// Looks up a [`CommandSpec`] by either `speak.<action>` or `owo_speak_<action>` using
/// default-open [`SpeakMcpPolicy::standalone_default`].
#[must_use]
pub fn find_command_spec(name: &str) -> Option<CommandSpec> {
    find_command_spec_for_policy(name, &SpeakMcpPolicy::standalone_default())
}

/// Looks up a [`CommandSpec`] by either `speak.<action>` or `owo_speak_<action>` with
/// `requires_approval` computed from `policy`.
#[must_use]
pub fn find_command_spec_for_policy(name: &str, policy: &SpeakMcpPolicy) -> Option<CommandSpec> {
    let canonical = canonical_command_name(name)?;
    build_speak_ability_manifest_for_policy(policy)
        .commands
        .into_iter()
        .find(|spec| spec.name == canonical)
}

/// Execution context for [`dispatch_speak_command`].
pub struct DispatchContext<'a> {
    /// Optional live `owo-ui` Service RPC bridge (`ControlPipeRpcRequest`).
    pub rpc_handler: Option<&'a ServiceRpcHandler>,
    /// Optional latest live dictation/meeting state pushed from `owo-ui`.
    pub live_state: Option<&'a ControlLiveState>,
    /// Optional bounded live transcript ring snapshot provider for `speak.live_snapshot`.
    pub live_snapshot: Option<&'a LiveSnapshotProvider>,
    /// Optional theme paths override for deterministic testing.
    pub theme_paths: Option<&'a ThemePaths>,
    /// Optional local `mcp-policy.toml` to enforce (set for standalone `control.sock`;
    /// `None` when `owod` already enforced policy + approvals).
    pub policy: Option<&'a SpeakMcpPolicy>,
    /// Directory storing on-disk Pillar 5 `apr_*.json` approval tokens for standalone verification.
    pub approvals_dir: Option<&'a Path>,
    /// Clamped transcript read window ceiling (`1024..=16384` B).
    pub max_window_bytes: usize,
    /// Optional wall-clock override (Unix seconds) for deterministic TTL tests.
    pub now_unix_secs: Option<u64>,
}

impl<'a> DispatchContext<'a> {
    /// Default trusted `owod`-forwarded dispatch context (policy already enforced by `owod`).
    #[must_use]
    pub fn for_owod(
        rpc_handler: Option<&'a ServiceRpcHandler>,
        live_state: Option<&'a ControlLiveState>,
        max_window_bytes: usize,
    ) -> Self {
        Self {
            rpc_handler,
            live_state,
            live_snapshot: None,
            theme_paths: None,
            policy: None,
            approvals_dir: None,
            max_window_bytes: max_window_bytes
                .clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES),
            now_unix_secs: None,
        }
    }
}

/// Unified command dispatcher shared by `owod.sock` (`command.invoke`) and standalone `control.sock`
/// (`command.invoke`).
///
/// Enforces:
/// 1. `RULE-036` secret scanning on input arguments (`ErrorCode::SecretRejected`, zero echo).
/// 2. Manifest lookup (`ErrorCode::MethodNotFound`).
/// 3. Optional standalone `mcp-policy.toml` + Pillar 5 on-disk `apr_*` single-use approval token
///    verification (`ErrorCode::PolicyDenied` / `ErrorCode::ApprovalRequired`).
/// 4. `16 KiB` decrypted transcript window cap and `262_144` B `SPEC.md` §7 frame bound.
/// 5. `RULE-036` secret scanning on output (`ErrorCode::SecretRejected`).
pub fn dispatch_speak_command<K, C>(
    command: &str,
    arguments: &Map<String, Value>,
    approval_token: Option<&str>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Map<String, Value>, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    if string_has_secret(command) || map_has_secret(arguments) {
        return Err(ErrorObject::new(
            ErrorCode::SecretRejected,
            "Command arguments failed zero-secret gate (RULE-036).",
        ));
    }

    let Some(spec) = (match ctx.policy {
        Some(policy) => find_command_spec_for_policy(command, policy),
        None => find_command_spec(command),
    }) else {
        return Err(ErrorObject::new(
            ErrorCode::MethodNotFound,
            format!("unknown OwO Speak command `{command}`"),
        ));
    };

    let wire_name = mcp_wire_name(&spec.name).unwrap_or_else(|| spec.name.clone());
    let effective_token = approval_token.or_else(|| {
        arguments
            .get("approval_token")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    });

    if let Some(policy) = ctx.policy {
        enforce_standalone_policy(&spec, &wire_name, arguments, effective_token, policy, ctx)?;
    }

    let max_window = ctx
        .max_window_bytes
        .clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES);

    let dispatch_res: Result<Value, ErrorObject> = match spec.name.as_str() {
        // Hybrid live/headless actions
        "speak.start_dictation" => cmd_start_dictation(arguments, env, ctx, max_window),
        "speak.meeting_start" => cmd_meeting_start(arguments, env, ctx),
        "speak.transcript_copy_last" => cmd_transcript_copy(arguments, env, ctx, false),
        "speak.transcripts_copy" => cmd_transcript_copy(arguments, env, ctx, true),
        "speak.transcript_flag_last" => cmd_transcript_flag(arguments, env, ctx),
        "speak.live_snapshot" => cmd_live_snapshot(arguments, ctx, max_window),
        "speak.get_latest_dictation" => {
            cmd_get_latest_dictation(env, max_window).map_err(internal_err)
        }
        other => {
            if let Some(res) = try_dispatch_live_command(other, arguments, ctx) {
                res
            } else {
                match other {
                    // --- Status, diagnostics & models ---
                    "speak.status" => cmd_status(env, ctx).map_err(internal_err),
                    "speak.health" => cmd_health(env, ctx).map_err(internal_err),
                    "speak.doctor" => cmd_doctor(arguments, env).map_err(internal_err),
                    "speak.models_status" => cmd_models_status(env).map_err(internal_err),
                    "speak.models_list" => cmd_models_list().map_err(internal_err),
                    "speak.models_verify" => {
                        cmd_models_verify(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.models_download" => {
                        cmd_models_download(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.models_import" => {
                        cmd_models_import(arguments, env).map_err(invalid_params_err)
                    }
                    // --- Config, vault, feedback & eval ---
                    "speak.config_get" => cmd_config_get(env).map_err(internal_err),
                    "speak.config_set" => {
                        cmd_config_set(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.security_config_set" => {
                        cmd_security_config_set(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.dictionary_list" => cmd_dictionary_list(env).map_err(internal_err),
                    "speak.dictionary_add" => {
                        cmd_dictionary_add(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.dictionary_remove" => {
                        cmd_dictionary_remove(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.snippets_list" => cmd_snippets_list(env).map_err(internal_err),
                    "speak.snippets_add" => {
                        cmd_snippets_add(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.snippets_remove" => {
                        cmd_snippets_remove(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.feedback_summary" => cmd_feedback_summary(env).map_err(internal_err),
                    "speak.feedback_list" => {
                        cmd_feedback_list(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.feedback_show" => {
                        cmd_feedback_show(arguments, env, max_window).map_err(invalid_params_err)
                    }
                    "speak.feedback_flag" => {
                        cmd_feedback_flag(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.feedback_label" => {
                        cmd_feedback_label(arguments, env).map_err(invalid_params_err)
                    }
                    "speak.feedback_review" => {
                        cmd_feedback_review(arguments, env, max_window).map_err(invalid_params_err)
                    }
                    "speak.feedback_clusters" => cmd_feedback_clusters(arguments, env, max_window)
                        .map_err(invalid_params_err),
                    "speak.feedback_export" => {
                        cmd_feedback_export(arguments, env, max_window).map_err(invalid_params_err)
                    }
                    "speak.feedback_promote" => {
                        cmd_feedback_promote(arguments, env, max_window).map_err(invalid_params_err)
                    }
                    "speak.feedback_prune" => cmd_feedback_prune(env).map_err(internal_err),
                    "speak.feedback_purge" => cmd_feedback_purge(env).map_err(internal_err),
                    "speak.dict_suggestions_list" => {
                        cmd_dict_suggestions_list(env).map_err(internal_err)
                    }
                    "speak.dict_suggestions_approve" => {
                        cmd_dict_suggestions_decision(arguments, env, true)
                            .map_err(invalid_params_err)
                    }
                    "speak.dict_suggestions_reject" => {
                        cmd_dict_suggestions_decision(arguments, env, false)
                            .map_err(invalid_params_err)
                    }
                    "speak.transcripts_list" => {
                        cmd_transcripts_list(arguments, env).map_err(internal_err)
                    }
                    "speak.transcripts_get" => {
                        cmd_transcripts_get(arguments, env, max_window).map_err(invalid_params_err)
                    }
                    "speak.transcripts_export" => {
                        cmd_transcripts_export(arguments, env, max_window)
                            .map_err(invalid_params_err)
                    }
                    "speak.eval" => cmd_eval(arguments, env, ctx),
                    unknown => Err(ErrorObject::new(
                        ErrorCode::MethodNotFound,
                        format!("command `{unknown}` not implemented"),
                    )),
                }
            }
        }
    };
    let output_value = dispatch_res.map_err(|err| {
        if string_has_secret(&err.message) {
            ErrorObject::new(
                ErrorCode::SecretRejected,
                "Command error output failed zero-secret gate (RULE-036).",
            )
        } else {
            err
        }
    })?;

    let output_map = match output_value {
        Value::Object(map) => map,
        other => {
            let mut m = Map::new();
            m.insert("value".to_owned(), other);
            m
        }
    };

    if map_has_secret(&output_map) {
        return Err(ErrorObject::new(
            ErrorCode::SecretRejected,
            "Command output failed zero-secret gate (RULE-036).",
        ));
    }

    let serialized_len = serde_json::to_vec(&output_map)
        .map(|v| v.len())
        .unwrap_or(usize::MAX);
    if serialized_len > MAX_FRAME_BYTES {
        return Err(ErrorObject::new(
            ErrorCode::FrameTooLarge,
            format!(
                "Command output ({serialized_len} bytes) exceeds {MAX_FRAME_BYTES}-byte control-plane cap."
            ),
        ));
    }

    Ok(output_map)
}

/// Shared dispatch for live `ServiceRpcRequest` actions and `speak.version` (used by both
/// [`dispatch_speak_command`] and [`dispatch_live_only_command`]).
fn try_dispatch_live_command(
    canonical_name: &str,
    arguments: &Map<String, Value>,
    ctx: &DispatchContext<'_>,
) -> Option<Result<Value, ErrorObject>> {
    match canonical_name {
        "speak.start_dictation" => Some(
            parse_optional_bool(arguments, "command_mode")
                .map_err(invalid_params_err)
                .and_then(|command_mode| {
                    relay_live_rpc(
                        ServiceRpcRequest::DictationStart {
                            command_mode: command_mode.unwrap_or(false),
                        },
                        ctx,
                    )
                }),
        ),
        "speak.stop_dictation" => Some(relay_live_rpc(ServiceRpcRequest::DictationStop, ctx)),
        "speak.cancel_dictation" => Some(relay_live_rpc(ServiceRpcRequest::DictationCancel, ctx)),
        "speak.meeting_start" => Some(relay_live_rpc(ServiceRpcRequest::MeetingStart, ctx)),
        "speak.meeting_stop" => Some(relay_live_rpc(ServiceRpcRequest::MeetingStop, ctx)),
        "speak.meeting_dismiss_prompt" => {
            Some(relay_live_rpc(ServiceRpcRequest::MeetingDismissPrompt, ctx))
        }
        "speak.transcript_copy_last" => {
            Some(relay_live_rpc(ServiceRpcRequest::TranscriptCopyLast, ctx))
        }
        "speak.transcript_flag_last" => {
            Some(relay_live_rpc(ServiceRpcRequest::TranscriptFlagLast, ctx))
        }
        "speak.permissions_status" => {
            Some(relay_live_rpc(ServiceRpcRequest::PermissionsStatus, ctx))
        }
        "speak.permissions_request" => {
            Some(parse_permission_kind(arguments).and_then(|permission| {
                relay_live_rpc(ServiceRpcRequest::PermissionsRequest { permission }, ctx)
            }))
        }
        "speak.permissions_open_settings" => {
            Some(parse_settings_pane(arguments).and_then(|permission| {
                relay_live_rpc(
                    ServiceRpcRequest::PermissionsOpenSettings { permission },
                    ctx,
                )
            }))
        }
        "speak.theme_set" => Some(
            arguments
                .get("preset")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ErrorObject::new(
                        ErrorCode::InvalidParams,
                        "`preset` string is required for speak.theme_set",
                    )
                })
                .and_then(|preset| {
                    relay_live_rpc(
                        ServiceRpcRequest::ThemeSet {
                            preset: preset.to_owned(),
                        },
                        ctx,
                    )
                }),
        ),
        "speak.version" => Some(Ok(cmd_version())),
        _ => None,
    }
}

/// Dispatches only live [`ServiceRpcRequest`] commands (used as a lightweight fallback inside
/// `owod_client` when no full `AppEnv` dispatcher is attached, e.g. in isolated transport tests).
pub fn dispatch_live_only_command(
    command: &str,
    arguments: &Map<String, Value>,
    rpc_handler: Option<&ServiceRpcHandler>,
) -> Result<Map<String, Value>, ErrorObject> {
    if string_has_secret(command) || map_has_secret(arguments) {
        return Err(ErrorObject::new(
            ErrorCode::SecretRejected,
            "Command arguments failed zero-secret gate (RULE-036).",
        ));
    }
    let Some(spec) = find_command_spec(command) else {
        return Err(ErrorObject::new(
            ErrorCode::MethodNotFound,
            format!("unknown OwO Speak command `{command}`"),
        ));
    };
    let ctx = DispatchContext::for_owod(rpc_handler, None, MAX_TRANSCRIPT_WINDOW_BYTES);
    let val = match try_dispatch_live_command(&spec.name, arguments, &ctx) {
        Some(res) => res?,
        None => {
            return Err(ErrorObject::new(
                ErrorCode::Unavailable,
                format!(
                    "command `{}` requires full OwO Speak app environment",
                    spec.name
                ),
            ));
        }
    };
    let map = json_object(val);
    if map_has_secret(&map) {
        return Err(ErrorObject::new(
            ErrorCode::SecretRejected,
            "Command output failed zero-secret gate (RULE-036).",
        ));
    }
    Ok(map)
}

fn enforce_standalone_policy(
    spec: &CommandSpec,
    wire_name: &str,
    arguments: &Map<String, Value>,
    approval_token: Option<&str>,
    policy: &SpeakMcpPolicy,
    ctx: &DispatchContext<'_>,
) -> Result<(), ErrorObject> {
    if let Some(reason) = &policy.fail_closed_reason {
        return Err(ErrorObject::new(ErrorCode::PolicyDenied, reason.clone()));
    }
    if policy
        .tool_denylist
        .iter()
        .any(|t| t == wire_name || t == &spec.name)
    {
        return Err(ErrorObject::new(
            ErrorCode::PolicyDenied,
            "tool explicitly blocked by mcp-policy.toml tool_denylist",
        ));
    }
    if let Some(allowlist) = &policy.tool_allowlist
        && !allowlist.is_empty()
        && !allowlist.iter().any(|t| t == wire_name || t == &spec.name)
    {
        return Err(ErrorObject::new(
            ErrorCode::PolicyDenied,
            "tool not present in active mcp-policy.toml tool_allowlist",
        ));
    }

    if spec.name == "speak.transcript_copy_last"
        && arguments
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    {
        if policy.is_blocked_by_lists("speak.transcripts_copy")
            || policy.action_decision("speak.transcripts_copy") == Some(ActionDecision::Deny)
        {
            return Err(ErrorObject::new(
                ErrorCode::PolicyDenied,
                "Copying a specific transcript by ID is denied by mcp-policy.toml rules on speak.transcripts_copy.",
            ));
        }
        if policy.requires_approval("speak.transcripts_copy", true) {
            let mut err = ErrorObject::new(
                ErrorCode::ApprovalRequired,
                "Copying a specific transcript by ID requires approval via speak.transcripts_copy.",
            );
            err.data = Some(json_object(build_approval_required_data(
                "speak.transcripts_copy",
                "owo_speak_transcripts_copy",
                arguments,
                policy,
            )));
            return Err(err);
        }
    }

    if let Some(decision) = policy.action_decision(&spec.name) {
        match decision {
            ActionDecision::Deny => {
                return Err(ErrorObject::new(
                    ErrorCode::PolicyDenied,
                    "tool explicitly denied by mcp-policy.toml action rule",
                ));
            }
            ActionDecision::Allow => return Ok(()),
            ActionDecision::PromptUser => {}
        }
    } else {
        match policy.mode {
            PolicyTier::Off => {
                return Err(ErrorObject::new(
                    ErrorCode::PolicyDenied,
                    policy
                        .fail_closed_reason
                        .as_deref()
                        .unwrap_or("services.speak.mode is off in mcp-policy.toml"),
                ));
            }
            PolicyTier::ReadOnly if spec.risk_tier != RiskTier::ReadOnly => {
                return Err(ErrorObject::new(
                    ErrorCode::PolicyDenied,
                    "services.speak.mode is read-only; mutations and sensitive vault access are denied",
                ));
            }
            PolicyTier::ReadOnly | PolicyTier::PromptUser | PolicyTier::Allow => {}
        }
    }

    if spec.requires_approval {
        let now_secs = ctx.now_unix_secs.unwrap_or_else(now_unix_secs);
        let default_dir = default_approvals_dir();
        let approvals_dir = ctx.approvals_dir.or(default_dir.as_deref());
        let approved = match (approval_token, approvals_dir) {
            (Some(tok), Some(dir)) => {
                verify_and_consume_disk_approval(dir, tok, &spec.name, arguments, now_secs).is_ok()
            }
            _ => false,
        };
        if !approved {
            let mut err = ErrorObject::new(
                ErrorCode::ApprovalRequired,
                "Action requires human confirmation via Pillar 5 Micro-Approval Card.",
            );
            err.data = Some(json_object(build_approval_required_data(
                &spec.name, wire_name, arguments, policy,
            )));
            return Err(err);
        }
    }

    Ok(())
}

/// Builds structured `APPROVAL_REQUIRED` metadata for trust-boundary commands (zero secret echo).
#[must_use]
pub fn build_approval_required_data(
    canonical_name: &str,
    wire_name: &str,
    arguments: &Map<String, Value>,
    policy: &SpeakMcpPolicy,
) -> Value {
    let (summary, scope, diff_preview) = match canonical_name {
        "speak.transcripts_list" => (
            "List encrypted transcript metadata from index.enc".to_owned(),
            "vault:transcripts:list",
            vec![format!(
                "Read bounded transcript index (offset={}, limit={})",
                arguments.get("offset").and_then(Value::as_u64).unwrap_or(0),
                arguments
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(DEFAULT_PAGE_LIMIT as u64)
            )],
        ),
        "speak.transcripts_get" => {
            let id = arguments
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
        "speak.transcripts_export" => {
            let id = arguments
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("<missing>");
            let detail = match arguments.get("out_path").and_then(Value::as_str) {
                Some(path) => format!(
                    "Export decrypted transcript `{id}` to atomic 0600 file `{path}` (zero raw audio, zero vault keys)"
                ),
                None => format!(
                    "Export decrypted transcript `{id}` inline capped at {} bytes (zero raw audio, zero vault keys)",
                    policy.max_window_bytes
                ),
            };
            (
                format!("Export encrypted transcript `{id}`"),
                "vault:transcripts:export",
                vec![detail],
            )
        }
        "speak.feedback_purge" => (
            "Execute Tier-2 crypto-shredding of the isolated Feedback Vault".to_owned(),
            "vault:feedback:purge",
            vec![
                "Delete isolated feedback-master-key-v1 Keychain key".to_owned(),
                "Remove all encrypted feedback traces, audio, telemetry, and candidate files"
                    .to_owned(),
            ],
        ),
        "speak.security_config_set" => {
            let mut lines = Vec::new();
            for (k, v) in arguments {
                if k != "approval_token" {
                    lines.push(format!("set {k} = {v}"));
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
        "speak.dictionary_add" | "speak.dictionary_remove" => (
            format!("Modify encrypted personal dictionary ({canonical_name})"),
            "vault:dictionary:write",
            vec![format!(
                "Mutate encrypted dictionary.owoe via {canonical_name}"
            )],
        ),
        "speak.snippets_add" | "speak.snippets_remove" => (
            format!("Modify encrypted Sentinel Snippets ({canonical_name})"),
            "vault:snippets:write",
            vec![format!(
                "Mutate encrypted snippets.owoe via {canonical_name}"
            )],
        ),
        "speak.permissions_request" => (
            "Raise native macOS TCC permission prompt".to_owned(),
            "system:tcc:request",
            vec![format!(
                "Request macOS TCC permission `{}`",
                arguments
                    .get("permission")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>")
            )],
        ),
        "speak.live_snapshot" => (
            "Poll bounded live transcript turns from active session".to_owned(),
            "vault:transcripts:read",
            vec![format!(
                "Read live transcript snapshot capped at {} bytes",
                policy.max_window_bytes
            )],
        ),
        "speak.transcripts_copy" => (
            format!(
                "Decrypt and copy transcript `{}` to transient pasteboard",
                arguments
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>")
            ),
            "vault:transcripts:read",
            vec!["Decrypt transcript by ID and write to transient pasteboard".to_owned()],
        ),
        "speak.get_latest_dictation" => (
            "Decrypt bounded view of the latest dictation transcript".to_owned(),
            "vault:transcripts:read",
            vec![format!(
                "Decrypt latest dictation capped at {} bytes (zero raw audio, zero vault keys)",
                policy.max_window_bytes
            )],
        ),
        "speak.models_download" => (
            format!(
                "Download pinned offline model `{}` via isolated owo-fetch",
                arguments
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>")
            ),
            "models:download",
            vec![
                "Invoke zero-TCC owo-fetch --download with pinned SHA-256 verification".to_owned(),
            ],
        ),
        "speak.models_import" => (
            format!(
                "Import local offline model `{}` via isolated owo-fetch",
                arguments
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>")
            ),
            "models:import",
            vec!["Invoke zero-TCC owo-fetch --import with SHA-256 verification".to_owned()],
        ),
        "speak.feedback_show"
        | "speak.feedback_review"
        | "speak.feedback_clusters"
        | "speak.feedback_export"
        | "speak.feedback_promote" => (
            format!("Read or export decrypted Feedback Vault records ({canonical_name})"),
            "vault:feedback:read",
            vec![format!(
                "Access encrypted Feedback Vault capped at {} bytes (redacted by default)",
                policy.max_window_bytes
            )],
        ),
        "speak.dict_suggestions_approve" => (
            format!(
                "Approve learned dictionary term `{}` into encrypted dictionary.owoe",
                arguments
                    .get("term")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>")
            ),
            "vault:dictionary:write",
            vec!["Merge approved candidate into encrypted dictionary.owoe".to_owned()],
        ),
        _ => (
            format!("Execute trust-boundary command `{canonical_name}`"),
            "vault:restricted",
            vec![],
        ),
    };

    json!({
        "status": "approval_required",
        "policy_tier": "prompt-user",
        "command": canonical_name,
        "tool": wire_name,
        "args_hash": canonical_arguments_sha256_hex(arguments),
        "require_touch_id": policy.require_touch_id,
        "lease_ttl_secs": policy.lease_ttl_secs,
        "max_window_bytes": policy.max_window_bytes,
        "action_summary": summary,
        "scope": scope,
        "diff_preview": diff_preview,
        "approval_hint": "Approve this action via the OwO UI Micro-Approval Card (owo ui approve) or supply a single-use apr_<hex> approval_token."
    })
}

fn relay_live_rpc(req: ServiceRpcRequest, ctx: &DispatchContext<'_>) -> Result<Value, ErrorObject> {
    let Some(handler) = ctx.rpc_handler else {
        return Err(ErrorObject::new(
            ErrorCode::Unavailable,
            "live OwO Speak desktop runtime is not attached",
        )
        .with_retryable(true));
    };
    let resp: ServiceRpcResponse = handler(req).map_err(|err| {
        ErrorObject::new(
            ErrorCode::Unavailable,
            format!("owo-ui live RPC failed ({}): {}", err.code, err.message),
        )
    })?;
    serde_json::to_value(resp).map_err(|err| {
        ErrorObject::new(
            ErrorCode::InternalError,
            format!("failed to serialize ServiceRpcResponse: {err}"),
        )
    })
}

fn parse_permission_kind(args: &Map<String, Value>) -> Result<ServicePermissionKind, ErrorObject> {
    let raw = args.get("permission").ok_or_else(|| {
        ErrorObject::new(
            ErrorCode::InvalidParams,
            "`permission` is required (microphone|accessibility|audio_capture)",
        )
    })?;
    serde_json::from_value(raw.clone()).map_err(|err| {
        ErrorObject::new(
            ErrorCode::InvalidParams,
            format!("invalid `permission`: {err}"),
        )
    })
}

fn parse_settings_pane(args: &Map<String, Value>) -> Result<ServiceSettingsPane, ErrorObject> {
    let raw = args.get("permission").ok_or_else(|| {
        ErrorObject::new(
            ErrorCode::InvalidParams,
            "`permission` is required (microphone|accessibility|audio_capture|keyboard)",
        )
    })?;
    serde_json::from_value(raw.clone()).map_err(|err| {
        ErrorObject::new(
            ErrorCode::InvalidParams,
            format!("invalid `permission`: {err}"),
        )
    })
}

fn internal_err(msg: String) -> ErrorObject {
    ErrorObject::new(ErrorCode::InternalError, msg)
}

fn invalid_params_err(msg: String) -> ErrorObject {
    ErrorObject::new(ErrorCode::InvalidParams, msg)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
