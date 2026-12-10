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
    MAX_TRANSCRIPT_WINDOW_BYTES, MIN_TRANSCRIPT_WINDOW_BYTES, PolicyTier, SpeakMcpPolicy,
    ct_eq_bytes,
};

/// Canonical `owo-ctl/v1` service identifier for OwO Speak.
pub const SPEAK_SERVICE_ID: &str = "speak";

/// Wire prefix used by `owo mcp` (`owo_speak_<action>`).
pub const SPEAK_MCP_PREFIX: &str = "owo_speak_";

/// Maximum accepted on-disk approval token JSON file size (`64 KiB`).
const MAX_APPROVAL_FILE_BYTES: usize = MAX_CONFIG_BYTES;

/// All canonical `speak.<action>` command names registered in OwO Speak's [`AbilityManifest`].
pub const SPEAK_COMMAND_NAMES: &[&str] = &[
    // Live runtime actions (relayed over ControlPipeRpcRequest to owo-ui)
    "speak.start_dictation",
    "speak.stop_dictation",
    "speak.cancel_dictation",
    "speak.meeting_start",
    "speak.meeting_stop",
    "speak.meeting_dismiss_prompt",
    "speak.transcript_copy_last",
    "speak.transcripts_copy",
    "speak.transcript_flag_last",
    "speak.permissions_status",
    "speak.permissions_request",
    "speak.permissions_open_settings",
    "speak.theme_set",
    "speak.live_snapshot",
    "speak.get_latest_dictation",
    // Status, diagnostics & models
    "speak.status",
    "speak.health",
    "speak.version",
    "speak.doctor",
    "speak.models_status",
    "speak.models_list",
    "speak.models_verify",
    "speak.models_download",
    "speak.models_import",
    // Config, vault, feedback & eval actions
    "speak.config_get",
    "speak.config_set",
    "speak.security_config_set",
    "speak.dictionary_list",
    "speak.dictionary_add",
    "speak.dictionary_remove",
    "speak.snippets_list",
    "speak.snippets_add",
    "speak.snippets_remove",
    "speak.feedback_summary",
    "speak.feedback_list",
    "speak.feedback_show",
    "speak.feedback_flag",
    "speak.feedback_label",
    "speak.feedback_review",
    "speak.feedback_clusters",
    "speak.feedback_export",
    "speak.feedback_promote",
    "speak.feedback_prune",
    "speak.feedback_purge",
    "speak.dict_suggestions_list",
    "speak.dict_suggestions_approve",
    "speak.dict_suggestions_reject",
    "speak.transcripts_list",
    "speak.transcripts_get",
    "speak.transcripts_export",
    "speak.eval",
];

/// Converts a `serde_json::Value` expected to be an object into a `Map`, falling back to an empty
/// object on unexpected shapes without panicking (`RULE-025`).
fn json_object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn empty_input_schema() -> Map<String, Value> {
    json_object(json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {}
    }))
}

fn config_set_input_schema() -> Map<String, Value> {
    let mut props = json_object(json!({
        "input_device": { "type": "string", "minLength": 1, "maxLength": 256 },
        "sample_rate_hz": { "type": "integer", "enum": [16000, 48000] },
        "vad_aggressiveness": { "type": "integer", "minimum": 0, "maximum": 3 },
        "realtime_workgroup": { "type": "boolean" },
        "asr_model": { "type": "string", "enum": ["parakeet-tdt-0.6b-ane", "whisper-large-v3-turbo-mlx"] },
        "spotter_model": { "type": "string", "enum": ["parakeet-110m-ctc-ane", "none"] },
        "compute_units": { "type": "string", "enum": ["cpuAndNeuralEngine", "cpuAndGPU"] },
        "language": { "type": "string", "pattern": "^[a-z]{2}(-[A-Z]{2})?$|^auto$" },
        "model_cache_dir": { "type": "string", "minLength": 1, "maxLength": 512 },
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
        "camera_enabled": { "type": "boolean" },
        "upstream_camera_id": { "type": ["string", "null"], "maxLength": 256 },
        "meetings_enabled": { "type": "boolean" },
        "capture_others_via_process_tap": { "type": "boolean" },
        "meeting_detection_mode": { "type": "string", "enum": ["off", "prompt", "auto_record"] },
        "meeting_detection_auto_stop": { "type": "boolean" },
        "meeting_detection_start_debounce_secs": { "type": "integer", "minimum": 1, "maximum": 60 },
        "meeting_detection_stop_grace_secs": { "type": "integer", "minimum": 5, "maximum": 300 },
        "meeting_detection_prompt_timeout_secs": { "type": "integer", "minimum": 5, "maximum": 300 },
        "meeting_detection_dismiss_cooldown_secs": { "type": "integer", "minimum": 15, "maximum": 3600 },
        "meeting_detection_extra_bundle_ids": { "type": "array", "maxItems": 64, "items": { "type": "string", "minLength": 1, "maxLength": 128 } }
    }));
    props.extend(json_object(json!({
        "meeting_detection_excluded_bundle_ids": { "type": "array", "maxItems": 64, "items": { "type": "string", "minLength": 1, "maxLength": 128 } },
        "dictation_enabled": { "type": "boolean" },
        "agent_multiline_shift_return": { "type": "boolean" },
        "command_enabled": { "type": "boolean" },
        "hotkeys_mode": { "type": "string", "enum": ["register_event_hot_key", "event_tap_opt_in"] },
        "lora_adapter_path": { "type": ["string", "null"], "maxLength": 1024 },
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
        "per_app_style_overrides": { "type": "object", "maxProperties": 64, "additionalProperties": { "type": "string", "enum": ["formal", "casual", "very_casual", "excited"] } },
        "dictation_shortcut": { "type": "string" },
        "command_shortcut": { "type": "string" },
        "meeting_shortcut": { "type": "string" },
        "resting_pill_enabled": { "type": "boolean" },
        "feedback_dict_learning": { "type": "string", "enum": ["off", "suggest", "auto"] },
        "feedback_dict_promote_threshold": { "type": "integer", "minimum": 1, "maximum": 20 },
        "feedback_watch_post_paste_edits": { "type": "boolean" },
        "feedback_edit_sample_delays_secs": { "type": "array", "maxItems": 4, "items": { "type": "integer", "minimum": 1, "maximum": 60 } },
        "feedback_retention_days": { "type": "integer", "minimum": 1, "maximum": 365 },
        "feedback_max_traces": { "type": "integer", "minimum": 1, "maximum": 10000 },
        "feedback_max_disk_mb": { "type": "integer", "minimum": 1, "maximum": 2048 },
        "feedback_excluded_bundles": { "type": "array", "maxItems": 64, "items": { "type": "string", "minLength": 1, "maxLength": 128 } }
    })));
    json_object(json!({
        "type": "object",
        "additionalProperties": false,
        "properties": Value::Object(props)
    }))
}

fn open_output_schema() -> Map<String, Value> {
    json_object(json!({
        "type": "object"
    }))
}

/// Builds OwO Speak's complete `owo-ctl/v1` [`AbilityManifest`] advertised during `register`
/// and used as the single source of truth for `owo speak <action>`, `owo mcp --service speak`,
/// and `control.sock`.
#[must_use]
pub fn build_speak_ability_manifest() -> AbilityManifest {
    AbilityManifest {
        commands: vec![
            // --- Live runtime actions ---
            CommandSpec {
                name: "speak.start_dictation".to_owned(),
                description: "Start hands-free dictation or Command Mode capture in the live OwO Speak runtime, or run headless WAV/fixture dictation."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "command_mode": { "type": "boolean", "description": "Start or upgrade directly into Command Mode." },
                        "input_wav": { "type": "string", "minLength": 1, "maxLength": 1024, "description": "Optional WAV file path for headless dictation." },
                        "fixture": { "type": "string", "minLength": 1, "maxLength": 16384, "description": "Optional raw ASR text fixture for headless dictation." },
                        "id": { "type": "string", "minLength": 1, "maxLength": 128, "description": "Optional explicit transcript record ID for headless dictation." },
                        "no_save": { "type": "boolean", "description": "Skip persisting headless dictation to the encrypted transcript store." }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["active", "state"],
                    "properties": {
                        "active": { "type": "boolean" },
                        "state": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.stop_dictation".to_owned(),
                description: "Stop and commit active dictation capture in the live OwO Speak runtime."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["active", "state"],
                    "properties": {
                        "active": { "type": "boolean" },
                        "state": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.cancel_dictation".to_owned(),
                description: "Cancel active dictation capture without pasting and zeroize audio/transcript buffers."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["active", "state"],
                    "properties": {
                        "active": { "type": "boolean" },
                        "state": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.meeting_start".to_owned(),
                description: "Start dual-channel Meeting Mode capture (live or headless WAV/parameterized)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "per_app": { "type": "array", "maxItems": 64, "items": { "type": "string", "minLength": 1, "maxLength": 128 } },
                        "title": { "type": "string", "minLength": 1, "maxLength": 256 },
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "ch0_wav": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "ch1_wav": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["active", "elapsed_secs"],
                    "properties": {
                        "active": { "type": "boolean" },
                        "elapsed_secs": { "type": "integer", "minimum": 0 }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.meeting_stop".to_owned(),
                description: "Stop active Meeting Mode capture.".to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["active", "elapsed_secs"],
                    "properties": {
                        "active": { "type": "boolean" },
                        "elapsed_secs": { "type": "integer", "minimum": 0 }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.meeting_dismiss_prompt".to_owned(),
                description: "Dismiss and snooze an active automatic meeting detection prompt."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcript_copy_last".to_owned(),
                description: "Copy the most recent transcript (or a specific transcript by ID) to the macOS pasteboard with transient markers."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["copied"],
                    "properties": {
                        "copied": { "type": "boolean" },
                        "record_id": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcripts_copy".to_owned(),
                description: "Copy a specific encrypted transcript by ID to the macOS pasteboard with transient markers."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["copied", "record_id"],
                    "properties": {
                        "copied": { "type": "boolean" },
                        "record_id": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcript_flag_last".to_owned(),
                description: "Flag the most recent (or specified) dictation in the encrypted local Feedback Vault."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "note": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["flagged"],
                    "properties": {
                        "flagged": { "type": "boolean" },
                        "trace_id": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.permissions_status".to_owned(),
                description: "Query Microphone, Accessibility, and System Audio TCC permission states."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["microphone", "accessibility", "audio_capture"],
                    "properties": {
                        "microphone": { "type": "string" },
                        "accessibility": { "type": "string" },
                        "audio_capture": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.permissions_request".to_owned(),
                description: "Request a native macOS TCC permission prompt (microphone, accessibility, or audio_capture)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["permission"],
                    "properties": {
                        "permission": {
                            "type": "string",
                            "enum": ["microphone", "accessibility", "audio_capture", "system_audio"],
                            "description": "TCC permission to request."
                        }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["permission", "action", "status"],
                    "properties": {
                        "permission": { "type": "string" },
                        "action": { "type": "string" },
                        "status": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.permissions_open_settings".to_owned(),
                description: "Open the matching macOS System Settings privacy or keyboard pane."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["permission"],
                    "properties": {
                        "permission": {
                            "type": "string",
                            "enum": ["microphone", "accessibility", "audio_capture", "system_audio", "keyboard"],
                            "description": "System Settings pane to open."
                        }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["permission", "opened"],
                    "properties": {
                        "permission": { "type": "string" },
                        "opened": { "type": "boolean" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.theme_set".to_owned(),
                description: "Switch the live OwO Speak HUD pill and waveform theme preset."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["preset"],
                    "properties": {
                        "preset": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 64,
                            "description": "Canonical OwO Line theme preset identifier."
                        }
                    }
                })),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["preset", "applied"],
                    "properties": {
                        "preset": { "type": "string" },
                        "applied": { "type": "boolean" }
                    }
                })),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.live_snapshot".to_owned(),
                description: "Poll the bounded (<= 16 KiB) in-memory live transcript snapshot after monotonic after_seq."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "after_seq": { "type": "integer", "minimum": 0 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.get_latest_dictation".to_owned(),
                description: "Decrypt and return the most recent dictation transcript bounded to <= 16 KiB (zero raw audio, zero vault keys)."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            // --- Status & diagnostics ---
            CommandSpec {
                name: "speak.status".to_owned(),
                description: "Return OwO Speak standalone status, active OwO Line theme preset, encrypted transcript/vocab counts, and control socket state."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.health".to_owned(),
                description: "Return OwO Speak live service health, live dictation/meeting state, and zero-network invariants."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["service_id", "status", "version", "zero_network_core", "encrypted_at_rest"],
                    "properties": {
                        "service_id": { "type": "string" },
                        "status": { "type": "string" },
                        "version": { "type": "string" },
                        "live_state": { "type": "string" },
                        "control_socket_enabled": { "type": "boolean" },
                        "control_socket_present": { "type": "boolean" },
                        "zero_network_core": { "type": "boolean" },
                        "encrypted_at_rest": { "type": "boolean" }
                    }
                })),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.version".to_owned(),
                description: "Return OwO Speak version and supported owo-ctl protocol version."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["product", "service_id", "version", "protocol", "protocol_version", "protocol_semver"],
                    "properties": {
                        "product": { "type": "string" },
                        "service_id": { "type": "string" },
                        "version": { "type": "string" },
                        "protocol": { "type": "string" },
                        "protocol_version": { "type": "integer" },
                        "protocol_semver": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.doctor".to_owned(),
                description: "Run local Apple Silicon security, TCC, Keychain, XPC bundle, model digest, and active ASR/cleanup backend diagnostics."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "bundle_path": {
                            "type": "string",
                            "description": "Optional OwO Speak.app bundle path to inspect."
                        }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.models_status".to_owned(),
                description: "Inspect locally installed offline ASR/LLM models and return Zone B2 owo-fetch delegation guidance (zero network)."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: json_object(json!({
                    "type": "object",
                    "required": ["count", "models_installed", "zero_network_core", "downloader"],
                    "properties": {
                        "count": { "type": "integer", "minimum": 0 },
                        "models_installed": { "type": "array", "items": { "type": "string" } },
                        "zero_network_core": { "type": "boolean" },
                        "downloader": { "type": "string" },
                        "guidance": { "type": "string" }
                    }
                })),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.models_list".to_owned(),
                description: "List pinned offline ASR/LLM models from the isolated zero-TCC owo-fetch manifest."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.models_verify".to_owned(),
                description: "Verify installed model permissions (0700/0600) and SHA-256 digests via isolated owo-fetch."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "dir": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.models_download".to_owned(),
                description: "Download and SHA-256 verify a pinned offline model by invoking the isolated zero-TCC owo-fetch helper."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "dest": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.models_import".to_owned(),
                description: "Air-gapped offline import of a local model file or .mlmodelc bundle via isolated owo-fetch."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["source_path", "id"],
                    "properties": {
                        "source_path": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "dest": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "allow_unpinned": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            // --- Config, vault & feedback actions ---
            CommandSpec {
                name: "speak.config_get".to_owned(),
                description: "Read validated non-secret OwO Speak configuration from ~/.config/owo/speak.toml merged with speak.local.toml runtime overrides."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.config_set".to_owned(),
                description: "Update validated non-security OwO Speak settings (audio, asr, cleanup, pill, camera, meetings, meeting_detection, feedback tuning, public_glossary, style presets, hotkey shortcuts) atomically."
                    .to_owned(),
                input_schema: config_set_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.security_config_set".to_owned(),
                description: "Update security-boundary toggles in speak.toml / speak.local.toml (control.sock, Mux readonly feed, AX context, raw audio retention, feedback capture, transcript store dir)."
                    .to_owned(),
                input_schema: json_object(json!({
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
                        "transcript_store_dir": { "type": ["string", "null"], "maxLength": 1024 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dictionary_list".to_owned(),
                description: "List personal Phonetic RAG dictionary entries from the encrypted vault."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dictionary_add".to_owned(),
                description: "Add or update a personal dictionary term and optional phonetic aliases in the encrypted vault."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["canonical"],
                    "properties": {
                        "canonical": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "phonetic_aliases": { "type": "array", "items": { "type": "string" } },
                        "case_sensitive": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dictionary_remove".to_owned(),
                description: "Remove a personal dictionary term by canonical spelling from the encrypted vault."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["canonical"],
                    "properties": {
                        "canonical": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.snippets_list".to_owned(),
                description: "List configured Sentinel Snippet entries from the encrypted vault."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.snippets_add".to_owned(),
                description: "Add or update a Sentinel Snippet mapping a spoken trigger to an exact replacement payload."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["trigger", "payload"],
                    "properties": {
                        "trigger": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "payload": { "type": "string", "minLength": 1, "maxLength": 4096 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.snippets_remove".to_owned(),
                description: "Remove a Sentinel Snippet by trigger phrase from the encrypted vault."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["trigger"],
                    "properties": {
                        "trigger": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_summary".to_owned(),
                description: "Return local aggregate feedback vault counters (Auto-Paste Success Rate, post-paste outcomes, trace/candidate counts; zero raw trace text)."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_list".to_owned(),
                description: "List feedback trace metadata summaries from the encrypted local Feedback Vault."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "limit": { "type": "integer", "minimum": 1, "maximum": 500 },
                        "flagged_only": { "type": "boolean" },
                        "edited_only": { "type": "boolean" },
                        "with_audio_only": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_show".to_owned(),
                description: "Show a single decrypted feedback trace by ID (ADR-0002/PII redacted by default, bounded <= 16 KiB)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "raw": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_flag".to_owned(),
                description: "Flag a specific feedback trace ID (or the latest recorded trace) for review with an optional note."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "note": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_label".to_owned(),
                description: "Assign a gold target label, tags, and/or note to a feedback trace."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "gold": { "type": "string", "minLength": 1, "maxLength": 8192 },
                        "tags": { "type": "array", "maxItems": 32, "items": { "type": "string", "minLength": 1, "maxLength": 64 } },
                        "note": { "type": "string", "minLength": 1, "maxLength": 1024 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_review".to_owned(),
                description: "Summarize feedback metrics and friction traces over a time window (redacted by default, bounded <= 16 KiB)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "since": { "type": "string", "minLength": 1, "maxLength": 32 },
                        "raw": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_clusters".to_owned(),
                description: "Cluster recurring friction traces by failure mode and edit pattern (redacted by default, bounded <= 16 KiB)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "since": { "type": "string", "minLength": 1, "maxLength": 32 },
                        "raw": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_export".to_owned(),
                description: "Export feedback traces as eval-jsonl or traces-jsonl (redacted by default, bounded <= 16 KiB inline or atomic 0600 file)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "format": { "type": "string", "enum": ["eval-jsonl", "traces-jsonl"] },
                        "since": { "type": "string", "minLength": 1, "maxLength": 32 },
                        "out_path": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "raw": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_promote".to_owned(),
                description: "Promote a feedback trace into a sanitized EvalCase JSONL record after ADR-0002 leak scanning."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "sanitize": { "type": "boolean" },
                        "out_path": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "category": { "type": "string", "minLength": 1, "maxLength": 64 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_prune".to_owned(),
                description: "Run deterministic age, count, and disk-quota pruning on the local Feedback Vault."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.feedback_purge".to_owned(),
                description: "Tier-2 crypto-shred the isolated local Feedback Vault without touching normal transcripts."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dict_suggestions_list".to_owned(),
                description: "List pending learned dictionary suggestions from encrypted dict-candidates.enc."
                    .to_owned(),
                input_schema: empty_input_schema(),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dict_suggestions_approve".to_owned(),
                description: "Approve a learned dictionary suggestion and merge it into encrypted dictionary.owoe."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["term"],
                    "properties": {
                        "term": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.dict_suggestions_reject".to_owned(),
                description: "Reject/dismiss a learned dictionary suggestion so it is never re-suggested."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["term"],
                    "properties": {
                        "term": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Write,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcripts_list".to_owned(),
                description: "List paginated encrypted transcript metadata from index.enc."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "offset": { "type": "integer", "minimum": 0 },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcripts_get".to_owned(),
                description: "Decrypt and return a bounded (<= 16 KiB) transcript window by ID (zero raw audio, zero vault keys)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.transcripts_export".to_owned(),
                description: "Export an encrypted transcript by ID as Markdown or JSON (bounded <= 16 KiB inline or atomic 0600 file write)."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id"],
                    "properties": {
                        "id": { "type": "string", "minLength": 1, "maxLength": 128 },
                        "format": { "type": "string", "enum": ["markdown", "md", "json"] },
                        "out_path": { "type": "string", "description": "Optional non-tmp destination file path for atomic 0600 export." }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::Privileged,
                requires_approval: true,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
            CommandSpec {
                name: "speak.eval".to_owned(),
                description: "Run the Wispr-parity, gold dogfood, and zero-tolerance safety evaluation suite."
                    .to_owned(),
                input_schema: json_object(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "suite": { "type": "string", "enum": ["all", "s1", "s2", "s3", "wispr", "dogfood", "dogfood-audio"] },
                        "dataset": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "backend": { "type": "string", "enum": ["auto", "qwen3", "deterministic"] },
                        "baseline": { "type": "string", "minLength": 1, "maxLength": 1024 },
                        "compare_last": { "type": "boolean" },
                        "record_history": { "type": "boolean" }
                    }
                })),
                output_schema: open_output_schema(),
                risk_tier: RiskTier::ReadOnly,
                requires_approval: false,
                async_job: false,
                idempotent: false,
                deprecated: false,
                since_version: None,
            },
        ],
        events: vec![
            EventSpec {
                topic: "speak.dictation.state".to_owned(),
                description: "Metadata-only OwO Speak dictation/runtime state transition"
                    .to_owned(),
                payload_schema: None,
            },
            EventSpec {
                topic: "speak.dictation.committed".to_owned(),
                description: "Metadata-only dictation completion notice (opaque record_id only)"
                    .to_owned(),
                payload_schema: None,
            },
            EventSpec {
                topic: "speak.meeting.state".to_owned(),
                description: "Metadata-only Meeting Mode start/stop state transition".to_owned(),
                payload_schema: None,
            },
            EventSpec {
                topic: "speak.meeting.detected".to_owned(),
                description: "Metadata-only automatic meeting detection prompt transition"
                    .to_owned(),
                payload_schema: None,
            },
            EventSpec {
                topic: "speak.feedback.flagged".to_owned(),
                description: "Metadata-only feedback flag notice (opaque trace_id only)".to_owned(),
                payload_schema: None,
            },
        ],
        surfaces: vec![
            SurfaceSpec {
                surface: SPEAK_SERVICE_ID.to_owned(),
                path: None,
                title: "OwO Speak".to_owned(),
                description: "Dictation, meeting mode, vault, and settings".to_owned(),
                route_params: Vec::new(),
            },
            SurfaceSpec {
                surface: SPEAK_SERVICE_ID.to_owned(),
                path: Some("meeting".to_owned()),
                title: "OwO Speak Meeting".to_owned(),
                description: "Live dual-channel Meeting Mode transcript and controls".to_owned(),
                route_params: Vec::new(),
            },
        ],
    }
}

/// Normalizes either `speak.<action>` or `owo_speak_<action>` into canonical `speak.<action>`.
#[must_use]
pub fn canonical_command_name(name: &str) -> Option<String> {
    if let Some(action) = name.strip_prefix("speak.") {
        if !action.is_empty() && !action.contains('.') {
            return Some(name.to_owned());
        }
        return None;
    }
    if let Some(action) = name.strip_prefix(SPEAK_MCP_PREFIX)
        && !action.is_empty()
        && !action.contains('.')
    {
        return Some(format!("speak.{action}"));
    }
    None
}

/// Maps canonical `speak.<action>` to its MCP wire tool name `owo_speak_<action>`.
#[must_use]
pub fn mcp_wire_name(command: &str) -> Option<String> {
    command
        .strip_prefix("speak.")
        .filter(|a| !a.is_empty() && !a.contains('.'))
        .map(|action| format!("{SPEAK_MCP_PREFIX}{action}"))
}

/// Looks up a [`CommandSpec`] by either `speak.<action>` or `owo_speak_<action>`.
#[must_use]
pub fn find_command_spec(name: &str) -> Option<CommandSpec> {
    let canonical = canonical_command_name(name)?;
    build_speak_ability_manifest()
        .commands
        .into_iter()
        .find(|spec| spec.name == canonical)
}

/// Returns `true` when `value` (or any nested string value or object key) matches a `RULE-036`
/// secret pattern (`LeakKind::PrivateKey` or `LeakKind::SecretToken`).
///
/// `LeakKind::HighEntropySecret` is intentionally excluded here because `dict_learn::looks_like_secret`
/// classifies pure numeric strings like semantic versions (`"0.3.2"`) as high-entropy.
/// Skips the `"approval_token"` object key's value when it is a validated `apr_<hex>` token.
#[must_use]
pub fn value_has_secret(value: &Value) -> bool {
    match value {
        Value::String(s) => string_has_secret(s),
        Value::Array(items) => items.iter().any(value_has_secret),
        Value::Object(map) => map_has_secret(map),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Returns `true` when any key or value in `map` matches a `RULE-036` secret pattern.
#[must_use]
pub fn map_has_secret(map: &Map<String, Value>) -> bool {
    map.iter().any(|(k, v)| {
        if string_has_secret(k) {
            return true;
        }
        if k == "approval_token" && v.as_str().is_some_and(is_valid_approval_id) {
            return false;
        }
        value_has_secret(v)
    })
}

fn string_has_secret(text: &str) -> bool {
    scan_adr0002_leaks(text)
        .iter()
        .any(|kind| matches!(kind, LeakKind::PrivateKey | LeakKind::SecretToken))
}

/// Produces a deterministic sorted-key canonical JSON representation hashed with SHA-256
/// (lowercase 64-character hex), stripping any top-level `"approval_token"` key so MCP and
/// `command.invoke` callers produce identical argument digests.
#[must_use]
pub fn canonical_arguments_sha256_hex(arguments: &Map<String, Value>) -> String {
    let mut filtered = Map::with_capacity(arguments.len());
    for (k, v) in arguments {
        if k != "approval_token" {
            filtered.insert(k.clone(), v.clone());
        }
    }
    let canonical = canonicalize_json(&Value::Object(filtered));
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(&encoded);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 0x0f) as usize] as char);
    }
    hex
}

fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = Map::with_capacity(map.len());
            for k in keys {
                if let Some(v) = map.get(k) {
                    out.insert(k.clone(), canonicalize_json(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

/// On-disk Pillar 5 single-use approval record stored at
/// `~/Library/Application Support/owo/approvals/apr_<hex>.json` (`0600`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskApprovalToken {
    /// Single-use approval token identifier (`apr_<16..64 lowercase hex>`).
    pub id: String,
    /// Bound command name (`speak.<action>` or `owo_speak_<action>`).
    pub command: String,
    /// Lowercase 64-char SHA-256 hex digest of canonical sorted-key arguments (excluding `approval_token`).
    pub args_hash: String,
    /// Lifecycle status (`"pending"`, `"approved"`, `"consumed"`, `"denied"`, `"expired"`).
    pub status: String,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_secs: u64,
    /// Expiration timestamp (Unix seconds).
    pub expires_at_unix_secs: u64,
    /// Consumption timestamp (Unix seconds) once consumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_at_unix_secs: Option<u64>,
}

/// Returns the default standalone Pillar 5 approvals directory
/// (`~/Library/Application Support/owo/approvals`).
#[must_use]
pub fn default_approvals_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("owo")
            .join("approvals")
    })
}

/// Atomically writes a `0600` [`DiskApprovalToken`] record inside a `0700` `approvals_dir`.
///
/// Fails closed if `record.id` is not a valid `apr_<16..64 hex>` identifier or on I/O errors.
pub fn write_disk_approval_token(
    approvals_dir: &Path,
    record: &DiskApprovalToken,
) -> AppResult<PathBuf> {
    if !is_valid_approval_id(&record.id) {
        return Err(AppError::Config {
            context: "approval_token",
            message: format!("invalid approval_token id `{}`", record.id),
        });
    }
    let dir = ensure_private_dir(approvals_dir)?;
    let bytes = serde_json::to_vec_pretty(record).map_err(|err| AppError::Config {
        context: "serialize DiskApprovalToken",
        message: err.to_string(),
    })?;
    let filename = format!("{}.json", record.id);
    let written = atomic_write_private(&dir, Path::new(&filename), &bytes)?;
    Ok(written)
}

struct ApprovalDirLock {
    file: File,
}

impl ApprovalDirLock {
    fn acquire(approvals_dir: &Path) -> Result<Self, ErrorObject> {
        let lock_path = approvals_dir.join(".approvals.lock");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&lock_path)
            .map_err(|_| {
                ErrorObject::new(
                    ErrorCode::Unauthorized,
                    "Failed to open approvals lock file.",
                )
            })?;
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the lifetime of `file`,
        // and `LOCK_EX` is a valid `flock(2)` operation flag.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(ErrorObject::new(
                ErrorCode::InternalError,
                "Failed to acquire exclusive approvals lock.",
            ));
        }
        Ok(Self { file })
    }
}

impl Drop for ApprovalDirLock {
    fn drop(&mut self) {
        // SAFETY: `self.file.as_raw_fd()` is open until `self.file` drops immediately after this.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

/// Verifies and atomically consumes a single-use Pillar 5 on-disk approval token
/// (`<approvals_dir>/<token>.json`) bound to `(command, sha256(canonical_arguments))` with TTL check.
///
/// Holds an exclusive `flock` on `<approvals_dir>/.approvals.lock` and opens the token with
/// `O_NOFOLLOW` + `fstat` so concurrent processes cannot replay a single-use token or exploit
/// symlink TOCTOU races.
pub fn verify_and_consume_disk_approval(
    approvals_dir: &Path,
    token: &str,
    command: &str,
    arguments: &Map<String, Value>,
    now_unix_secs: u64,
) -> Result<(), ErrorObject> {
    if !is_valid_approval_id(token) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Malformed approval_token (expected apr_<16..64 lowercase hex>).",
        ));
    }

    let dir_meta = fs::symlink_metadata(approvals_dir).map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory not available for standalone token verification.",
        )
    })?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory must be a non-symlink directory.",
        ));
    }
    if (dir_meta.mode() & 0o077) != 0 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approvals directory has insecure permissions (expected 0700).",
        ));
    }

    let _lock = ApprovalDirLock::acquire(approvals_dir)?;

    let filename = format!("{token}.json");
    let token_path = approvals_dir.join(&filename);
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&token_path)
        .map_err(|_| {
            ErrorObject::new(
                ErrorCode::Unauthorized,
                "Unknown, symlinked, or unreadable approval_token.",
            )
        })?;
    let file_meta = file.metadata().map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Failed to inspect approval token file metadata.",
        )
    })?;
    if !file_meta.is_file() {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file must be a regular file.",
        ));
    }
    if (file_meta.mode() & 0o077) != 0 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file has insecure permissions (expected 0600).",
        ));
    }
    if file_meta.len() > MAX_APPROVAL_FILE_BYTES as u64 {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file exceeds size bound.",
        ));
    }

    let mut raw = Vec::new();
    file.by_ref()
        .take((MAX_APPROVAL_FILE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|_| {
            ErrorObject::new(
                ErrorCode::Unauthorized,
                "Failed to read approval token file.",
            )
        })?;
    if raw.len() > MAX_APPROVAL_FILE_BYTES {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token file exceeds size bound.",
        ));
    }

    let mut record: DiskApprovalToken = serde_json::from_slice(&raw).map_err(|_| {
        ErrorObject::new(
            ErrorCode::Unauthorized,
            "Malformed approval token JSON record.",
        )
    })?;

    if !ct_eq_bytes(record.id.as_bytes(), token.as_bytes()) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token id mismatch.",
        ));
    }
    if record.status != "approved" {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token is not approved or has already been consumed.",
        ));
    }
    if record.expires_at_unix_secs <= now_unix_secs {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token has expired.",
        ));
    }

    let expected_cmd = canonical_command_name(command);
    let record_cmd = canonical_command_name(&record.command);
    if expected_cmd.is_none() || expected_cmd != record_cmd {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token command binding mismatch.",
        ));
    }

    let expected_hash = canonical_arguments_sha256_hex(arguments);
    if !ct_eq_bytes(record.args_hash.as_bytes(), expected_hash.as_bytes()) {
        return Err(ErrorObject::new(
            ErrorCode::Unauthorized,
            "Approval token arguments hash binding mismatch.",
        ));
    }

    // Consume single-use token atomically on disk BEFORE returning success.
    record.status = "consumed".to_owned();
    record.consumed_at_unix_secs = Some(now_unix_secs);
    let consumed_bytes = serde_json::to_vec_pretty(&record).map_err(|_| {
        ErrorObject::new(
            ErrorCode::InternalError,
            "Failed to serialize consumed approval token.",
        )
    })?;
    atomic_write_private(approvals_dir, Path::new(&filename), &consumed_bytes).map_err(|_| {
        ErrorObject::new(
            ErrorCode::InternalError,
            "Failed to atomically consume approval token on disk.",
        )
    })?;

    Ok(())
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

    let Some(spec) = find_command_spec(command) else {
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
        && !allowlist.iter().any(|t| t == wire_name || t == &spec.name)
    {
        return Err(ErrorObject::new(
            ErrorCode::PolicyDenied,
            "tool not present in active mcp-policy.toml tool_allowlist",
        ));
    }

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

    if policy.mode == PolicyTier::PromptUser && spec.requires_approval {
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

fn cmd_status<K, C>(env: &AppEnv<K, C>, ctx: &DispatchContext<'_>) -> Result<Value, String>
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
    let active_theme = ctx.theme_paths.map(load_unified_theme).unwrap_or_default();
    let policy_tier = ctx.policy.map_or("managed", |p| p.mode.as_str());

    Ok(json!({
        "product": "OwO Speak",
        "version": env!("CARGO_PKG_VERSION"),
        "standalone": true,
        "zero_network_core": true,
        "encrypted_at_rest": true,
        "theme_preset": active_theme.preset_id,
        "live_state": ctx.live_state.and_then(|s| s.live_state.clone()).unwrap_or_else(|| "idle".to_owned()),
        "transcript_count": transcript_count,
        "latest_updated_at_unix_ms": latest_updated_at_unix_ms,
        "dictionary_count": dictionary_count,
        "snippet_count": snippet_count,
        "control_socket_enabled": cfg.meetings.control_socket_enabled,
        "control_socket_present": env.paths.control_socket_path.exists(),
        "feedback_enabled": cfg.runtime.feedback.enabled,
        "mcp_policy_tier": policy_tier
    }))
}

fn cmd_health<K, C>(env: &AppEnv<K, C>, ctx: &DispatchContext<'_>) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let live_state = ctx
        .live_state
        .and_then(|s| s.live_state.clone())
        .unwrap_or_else(|| "idle".to_owned());
    Ok(json!({
        "service_id": SPEAK_SERVICE_ID,
        "status": "healthy",
        "version": env!("CARGO_PKG_VERSION"),
        "live_state": live_state,
        "control_socket_enabled": cfg.meetings.control_socket_enabled,
        "control_socket_present": env.paths.control_socket_path.exists(),
        "zero_network_core": true,
        "encrypted_at_rest": true
    }))
}

fn cmd_version() -> Value {
    json!({
        "product": "OwO Speak",
        "service_id": SPEAK_SERVICE_ID,
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": owo_ctl::PROTOCOL_NAME,
        "protocol_version": owo_ctl::PROTOCOL_VERSION.major,
        "protocol_semver": owo_ctl::PROTOCOL_VERSION_STR
    })
}

fn cmd_doctor<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_models_status<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let mut installed = Vec::new();
    match fs::read_dir(&env.paths.models_dir) {
        Ok(entries) => {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str()
                    && !name.starts_with('.')
                {
                    installed.push(name.to_owned());
                }
            }
            installed.sort();
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(format!("failed to read models directory: {err}")),
    }

    Ok(json!({
        "count": installed.len(),
        "models_installed": installed,
        "zero_network_core": true,
        "downloader": "owo-fetch",
        "guidance": "Use isolated zero-TCC `owo-fetch --list` / `owo-fetch --download <model-id>` for model downloads or air-gapped imports."
    }))
}

fn cmd_config_get<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    serialize_merged_config(&cfg)
}

fn serialize_merged_config(cfg: &SpeakConfig) -> Result<Value, String> {
    let mut map = match serde_json::to_value(cfg).map_err(|e| e.to_string())? {
        Value::Object(m) => m,
        _ => return Err("failed to serialize SpeakConfig as JSON object".to_owned()),
    };
    map.insert(
        "camera".to_owned(),
        serde_json::to_value(&cfg.camera).map_err(|e| e.to_string())?,
    );
    map.insert(
        "runtime".to_owned(),
        serde_json::to_value(&cfg.runtime).map_err(|e| e.to_string())?,
    );
    Ok(Value::Object(map))
}

fn cmd_config_set<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    if args.is_empty() {
        return Err("at least one non-security config field is required".to_owned());
    }

    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in args {
        match key.as_str() {
            "approval_token" => {}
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
                    "`{key}` is a security-boundary setting; use `owo_speak_security_config_set` / `speak.security_config_set` (requires prompt-user approval)"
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
            "model_cache_dir" => {
                let s = val
                    .as_str()
                    .ok_or_else(|| "`model_cache_dir` must be a string".to_owned())?;
                cfg.asr.model_cache_dir = s.trim().to_owned();
                updated_fields.push(key.clone());
            }
            "camera_enabled" => {
                cfg.camera.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`camera_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "upstream_camera_id" => {
                cfg.camera.upstream_camera_id = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        }
                    }
                    _ => return Err("`upstream_camera_id` must be a string or null".to_owned()),
                };
                updated_fields.push(key.clone());
            }
            "meetings_enabled" => {
                cfg.meetings.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`meetings_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "capture_others_via_process_tap" => {
                cfg.meetings.capture_others_via_process_tap = val.as_bool().ok_or_else(|| {
                    "`capture_others_via_process_tap` must be a boolean".to_owned()
                })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_mode" => {
                cfg.runtime.meeting_detection.mode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `meeting_detection_mode`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_auto_stop" => {
                cfg.runtime.meeting_detection.auto_stop = val
                    .as_bool()
                    .ok_or_else(|| "`meeting_detection_auto_stop` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_start_debounce_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_start_debounce_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.start_debounce_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_start_debounce_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_stop_grace_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_stop_grace_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.stop_grace_secs = u16::try_from(raw)
                    .map_err(|_| "`meeting_detection_stop_grace_secs` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_prompt_timeout_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_prompt_timeout_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.prompt_timeout_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_prompt_timeout_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_dismiss_cooldown_secs" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`meeting_detection_dismiss_cooldown_secs` must be an integer".to_owned()
                })?;
                cfg.runtime.meeting_detection.dismiss_cooldown_secs =
                    u16::try_from(raw).map_err(|_| {
                        "`meeting_detection_dismiss_cooldown_secs` out of range".to_owned()
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_extra_bundle_ids" => {
                cfg.runtime.meeting_detection.extra_bundle_ids =
                    serde_json::from_value(val.clone()).map_err(|err| {
                        format!("invalid `meeting_detection_extra_bundle_ids`: {err}")
                    })?;
                updated_fields.push(key.clone());
            }
            "meeting_detection_excluded_bundle_ids" => {
                cfg.runtime.meeting_detection.excluded_bundle_ids =
                    serde_json::from_value(val.clone()).map_err(|err| {
                        format!("invalid `meeting_detection_excluded_bundle_ids`: {err}")
                    })?;
                updated_fields.push(key.clone());
            }
            "dictation_enabled" => {
                cfg.runtime.dictation.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`dictation_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "agent_multiline_shift_return" => {
                cfg.runtime.dictation.agent_multiline_shift_return = val
                    .as_bool()
                    .ok_or_else(|| "`agent_multiline_shift_return` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "command_enabled" => {
                cfg.runtime.command.enabled = val
                    .as_bool()
                    .ok_or_else(|| "`command_enabled` must be a boolean".to_owned())?;
                updated_fields.push(key.clone());
            }
            "hotkeys_mode" => {
                let mode: HotkeyMode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `hotkeys_mode`: {err}"))?;
                cfg.runtime.hotkeys.mode = mode;
                updated_fields.push(key.clone());
            }
            "lora_adapter_path" => {
                cfg.runtime.lora_adapter_path = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(validate_safe_input_path(trimmed, "lora_adapter_path")?)
                        }
                    }
                    _ => return Err("`lora_adapter_path` must be a string or null".to_owned()),
                };
                updated_fields.push(key.clone());
            }
            "per_app_style_overrides" => {
                let map = val
                    .as_object()
                    .ok_or_else(|| "`per_app_style_overrides` must be an object".to_owned())?;
                let mut parsed = BTreeMap::new();
                for (bundle_id, preset_val) in map {
                    let s = preset_val.as_str().ok_or_else(|| {
                        format!("`per_app_style_overrides.{bundle_id}` must be a string")
                    })?;
                    parsed.insert(bundle_id.clone(), parse_style_preset(s)?);
                }
                cfg.runtime.style.per_app_overrides = parsed;
                updated_fields.push(key.clone());
            }
            "feedback_dict_learning" => {
                let mode: DictLearningMode = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_dict_learning`: {err}"))?;
                cfg.runtime.feedback.dict_learning = mode;
                updated_fields.push(key.clone());
            }
            "feedback_dict_promote_threshold" => {
                let raw = val.as_u64().ok_or_else(|| {
                    "`feedback_dict_promote_threshold` must be an integer".to_owned()
                })?;
                cfg.runtime.feedback.dict_promote_threshold = u8::try_from(raw)
                    .map_err(|_| "`feedback_dict_promote_threshold` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_watch_post_paste_edits" => {
                cfg.runtime.feedback.watch_post_paste_edits = val.as_bool().ok_or_else(|| {
                    "`feedback_watch_post_paste_edits` must be a boolean".to_owned()
                })?;
                updated_fields.push(key.clone());
            }
            "feedback_edit_sample_delays_secs" => {
                cfg.runtime.feedback.edit_sample_delays_secs = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_edit_sample_delays_secs`: {err}"))?;
                updated_fields.push(key.clone());
            }
            "feedback_retention_days" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_retention_days` must be an integer".to_owned())?;
                cfg.runtime.feedback.retention_days = u16::try_from(raw)
                    .map_err(|_| "`feedback_retention_days` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_max_traces" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_max_traces` must be an integer".to_owned())?;
                cfg.runtime.feedback.max_traces = usize::try_from(raw)
                    .map_err(|_| "`feedback_max_traces` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_max_disk_mb" => {
                let raw = val
                    .as_u64()
                    .ok_or_else(|| "`feedback_max_disk_mb` must be an integer".to_owned())?;
                cfg.runtime.feedback.max_disk_mb = u32::try_from(raw)
                    .map_err(|_| "`feedback_max_disk_mb` out of range".to_owned())?;
                updated_fields.push(key.clone());
            }
            "feedback_excluded_bundles" => {
                cfg.runtime.feedback.excluded_bundles = serde_json::from_value(val.clone())
                    .map_err(|err| format!("invalid `feedback_excluded_bundles`: {err}"))?;
                updated_fields.push(key.clone());
            }
            other => {
                return Err(format!("unknown or unsupported config field `{other}`"));
            }
        }
    }

    if updated_fields.is_empty() {
        return Err("at least one non-security config field is required".to_owned());
    }

    save_speak_config(&env.paths.config_path, &cfg).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "updated",
        "updated_fields": updated_fields,
        "config": serialize_merged_config(&cfg)?
    }))
}

fn cmd_security_config_set<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let mut cfg = load_speak_config(&env.paths.config_path).map_err(|e| e.to_string())?;
    let mut updated_fields = Vec::new();

    for (key, val) in args {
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
            "transcript_store_dir" => {
                cfg.runtime.transcript_store_dir = match val {
                    Value::Null => None,
                    Value::String(s) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(validate_safe_input_path(trimmed, "transcript_store_dir")?)
                        }
                    }
                    _ => return Err("`transcript_store_dir` must be a string or null".to_owned()),
                };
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
            "feedback_capture_audio": cfg.runtime.feedback.capture_audio,
            "transcript_store_dir": cfg.runtime.transcript_store_dir
        }
    }))
}

fn cmd_dictionary_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_dictionary_add<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_dictionary_remove<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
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

fn cmd_snippets_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_snippets_add<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_snippets_remove<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_feedback_summary<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_feedback_purge<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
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

fn cmd_transcripts_list<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<Value, String>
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

fn cmd_transcripts_get<K, C>(
    args: &Map<String, Value>,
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

fn cmd_transcripts_export<K, C>(
    args: &Map<String, Value>,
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

    let format = match args
        .get("format")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("markdown")
        .to_ascii_lowercase()
        .as_str()
    {
        "markdown" | "md" => "markdown",
        "json" => "json",
        other => {
            return Err(format!(
                "invalid export format `{other}` (use markdown|json)"
            ));
        }
    };

    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let transcript = store
        .load(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("transcript `{id}` not found"))?;

    let payload = if format == "json" {
        serde_json::to_string_pretty(&transcript).map_err(|e| e.to_string())?
    } else {
        render_transcript_markdown(&transcript).as_str().to_owned()
    };

    if let Some(out_str) = args.get("out_path").and_then(Value::as_str) {
        let dest = Path::new(out_str);
        let parent = dest
            .parent()
            .ok_or_else(|| format!("invalid export path `{out_str}`"))?;
        let filename = dest
            .file_name()
            .ok_or_else(|| format!("export path `{out_str}` must include a filename"))?;
        validate_non_tmp_dir(parent).map_err(|e| e.to_string())?;
        let canonical_dir = ensure_private_dir(parent).map_err(|e| e.to_string())?;
        let written = atomic_write_private(&canonical_dir, Path::new(filename), payload.as_bytes())
            .map_err(|e| e.to_string())?;
        return Ok(json!({
            "status": "exported",
            "id": id,
            "format": format,
            "bytes_written": payload.len(),
            "mode": "0600",
            "path": written.display().to_string()
        }));
    }

    let cap = max_window_bytes.clamp(MIN_TRANSCRIPT_WINDOW_BYTES, MAX_TRANSCRIPT_WINDOW_BYTES);
    let (bounded, truncated) = truncate_utf8_bytes(&payload, cap);
    Ok(json!({
        "status": "exported_inline",
        "id": id,
        "format": format,
        "max_window_bytes": cap,
        "truncated": truncated,
        "content": bounded
    }))
}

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

fn borrowed_mut_env<K, C>(env: &AppEnv<K, C>) -> AppEnv<K, &C>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    AppEnv {
        paths: env.paths.clone(),
        key_provider: env.key_provider.clone(),
        feedback_key_provider: env.feedback_key_provider.clone(),
        clipboard: &env.clipboard,
        fixture_asr: None,
    }
}

fn parse_optional_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

fn parse_optional_string(args: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(format!("`{key}` must not be empty"));
            }
            Ok(Some(trimmed.to_owned()))
        }
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

fn validate_safe_input_path(raw: &str, field: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("`{field}` path must not be empty"));
    }
    if trimmed.bytes().any(|b| b == 0) {
        return Err(format!("`{field}` path must not contain NUL bytes"));
    }
    let path = PathBuf::from(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "`{field}` path must not contain `..` traversal components"
        ));
    }
    Ok(path)
}

fn validate_model_id(raw: &str) -> Result<&str, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err("`id` must be 1..=128 characters".to_owned());
    }
    if trimmed.starts_with('-')
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(
            "`id` must start with an alphanumeric/dot/underscore and contain only ASCII alphanumeric, '-', '_', or '.' characters".to_owned(),
        );
    }
    Ok(trimmed)
}

fn cmd_start_dictation<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
    max_window_bytes: usize,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let input_wav = parse_optional_string(args, "input_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "input_wav"))
        .transpose()
        .map_err(invalid_params_err)?;
    let fixture_text = parse_optional_string(args, "fixture").map_err(invalid_params_err)?;
    let record_id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let no_save = parse_optional_bool(args, "no_save")
        .map_err(invalid_params_err)?
        .unwrap_or(false);
    let command_mode = parse_optional_bool(args, "command_mode")
        .map_err(invalid_params_err)?
        .unwrap_or(false);

    if input_wav.is_some() || fixture_text.is_some() {
        if let Some(id) = &record_id {
            validate_transcript_id(id).map_err(|e| invalid_params_err(e.to_string()))?;
        }
        let output = dispatch_command(
            CliCommand::Dictate {
                input_wav,
                fixture_text,
                record_id: record_id.clone(),
                no_save,
                daemon: false,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        let (bounded_out, truncated) = truncate_utf8_bytes(output.trim(), max_window_bytes);
        return Ok(json!({
            "active": false,
            "state": "completed",
            "headless": true,
            "saved": !no_save,
            "record_id": record_id,
            "truncated": truncated,
            "text": bounded_out
        }));
    }

    relay_live_rpc(ServiceRpcRequest::DictationStart { command_mode }, ctx)
}

fn cmd_meeting_start<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let per_app_bundle_ids: Vec<String> = match args.get("per_app") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            if items.len() > 64 {
                return Err(invalid_params_err(
                    "`per_app` cannot exceed 64 bundle IDs".to_owned(),
                ));
            }
            items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            invalid_params_err(
                                "`per_app` items must be non-empty bundle ID strings".to_owned(),
                            )
                        })
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        Some(_) => {
            return Err(invalid_params_err(
                "`per_app` must be an array of bundle ID strings".to_owned(),
            ));
        }
    };
    let title = parse_optional_string(args, "title").map_err(invalid_params_err)?;
    let record_id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let ch0_wav = parse_optional_string(args, "ch0_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "ch0_wav"))
        .transpose()
        .map_err(invalid_params_err)?;
    let ch1_wav = parse_optional_string(args, "ch1_wav")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "ch1_wav"))
        .transpose()
        .map_err(invalid_params_err)?;

    let has_params = !per_app_bundle_ids.is_empty()
        || title.is_some()
        || record_id.is_some()
        || ch0_wav.is_some()
        || ch1_wav.is_some();

    if has_params {
        let check_id = record_id
            .clone()
            .unwrap_or_else(|| "meeting-validate".to_owned());
        validate_transcript_id(&check_id).map_err(|e| invalid_params_err(e.to_string()))?;
        let mut cfg = MeetingConfig::new(check_id);
        if !per_app_bundle_ids.is_empty() {
            cfg.tap_mode = TapMode::PerApp {
                target_bundle_ids: per_app_bundle_ids.clone(),
                enable_macos26_process_restore: true,
            };
        }
        cfg.title = title.clone();
        cfg.validate()
            .map_err(|e| invalid_params_err(e.to_string()))?;
    }

    if ch0_wav.is_some() || ch1_wav.is_some() {
        let output = dispatch_command(
            CliCommand::MeetingStart {
                per_app_bundle_ids,
                title,
                record_id: record_id.clone(),
                ch0_wav,
                ch1_wav,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        return Ok(json!({
            "active": false,
            "elapsed_secs": 0,
            "headless": true,
            "record_id": record_id,
            "message": output.trim()
        }));
    }

    if has_params {
        let output = dispatch_command(
            CliCommand::MeetingStart {
                per_app_bundle_ids: per_app_bundle_ids.clone(),
                title: title.clone(),
                record_id: record_id.clone(),
                ch0_wav: None,
                ch1_wav: None,
            },
            &mut borrowed_mut_env(env),
        )
        .map_err(|e| invalid_params_err(e.to_string()))?;
        return Ok(json!({
            "active": true,
            "elapsed_secs": 0,
            "record_id": record_id,
            "title": title,
            "per_app": per_app_bundle_ids,
            "message": output.trim()
        }));
    }

    relay_live_rpc(ServiceRpcRequest::MeetingStart, ctx)
}

fn cmd_transcript_copy<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
    require_id: bool,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    if require_id && id.is_none() {
        return Err(invalid_params_err(
            "`id` string is required for speak.transcripts_copy".to_owned(),
        ));
    }
    if let Some(id) = id {
        if !require_id
            && let Some(policy) = ctx.policy
            && policy.mode == PolicyTier::PromptUser
        {
            let mut err = ErrorObject::new(
                ErrorCode::ApprovalRequired,
                "Copying a specific transcript by ID requires approval via speak.transcripts_copy.",
            );
            err.data = Some(json_object(build_approval_required_data(
                "speak.transcripts_copy",
                "owo_speak_transcripts_copy",
                args,
                policy,
            )));
            return Err(err);
        }
        validate_transcript_id(&id).map_err(|e| invalid_params_err(e.to_string()))?;
        let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
            .map_err(|e| internal_err(e.to_string()))?;
        let transcript = store
            .load(&id)
            .map_err(|e| internal_err(e.to_string()))?
            .ok_or_else(|| invalid_params_err(format!("transcript `{id}` not found")))?;
        let text = Zeroizing::new(if transcript.clean_text.is_empty() {
            render_transcript_markdown(&transcript).as_str().to_owned()
        } else {
            transcript.clean_text.clone()
        });
        env.clipboard
            .copy_text(text.as_str())
            .map_err(|e| internal_err(e.to_string()))?;
        return Ok(json!({
            "copied": true,
            "record_id": id
        }));
    }
    relay_live_rpc(ServiceRpcRequest::TranscriptCopyLast, ctx)
}

fn cmd_transcript_flag<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id").map_err(invalid_params_err)?;
    let note = parse_optional_string(args, "note").map_err(invalid_params_err)?;
    if id.is_none() && note.is_none() && ctx.rpc_handler.is_some() {
        return relay_live_rpc(ServiceRpcRequest::TranscriptFlagLast, ctx);
    }
    cmd_feedback_flag(args, env).map_err(invalid_params_err)
}

fn cmd_live_snapshot(
    args: &Map<String, Value>,
    ctx: &DispatchContext<'_>,
    max_window_bytes: usize,
) -> Result<Value, ErrorObject> {
    let after_seq = match args.get("after_seq") {
        None | Some(Value::Null) => 0_u64,
        Some(v) => v.as_u64().ok_or_else(|| {
            invalid_params_err("`after_seq` must be a non-negative integer".to_owned())
        })?,
    };
    let mut snapshot = match ctx.live_snapshot {
        Some(provider) => provider(after_seq).map_err(|e| internal_err(e.to_string()))?,
        None => LiveSnapshotResponse {
            mode: LiveSessionMode::Idle,
            record_id: None,
            latest_seq: 0,
            entries: Vec::new(),
        },
    };
    let cap = max_window_bytes;
    let mut used = 0_usize;
    let mut truncated = false;
    let mut kept = Vec::with_capacity(snapshot.entries.len());
    for mut entry in snapshot.entries.drain(..) {
        let len = entry.text.len();
        if used.saturating_add(len) > cap {
            truncated = true;
            if kept.is_empty() {
                let (head, _) = truncate_utf8_bytes(&entry.text, cap);
                entry.text = head.to_owned();
                kept.push(entry);
            }
            break;
        }
        used = used.saturating_add(len);
        kept.push(entry);
    }
    let effective_latest_seq = if truncated {
        kept.last().map_or(after_seq, |e| e.seq)
    } else {
        snapshot.latest_seq
    };
    Ok(json!({
        "mode": snapshot.mode,
        "record_id": snapshot.record_id,
        "latest_seq": effective_latest_seq,
        "max_window_bytes": cap,
        "truncated": truncated,
        "entries": kept
    }))
}

fn cmd_get_latest_dictation<K, C>(
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone,
    C: ClipboardCopier,
{
    let cap = max_window_bytes;
    if !env.paths.store_dir.exists() {
        return Ok(json!({
            "found": false,
            "max_window_bytes": cap,
            "dictation": Value::Null
        }));
    }
    let store = TranscriptStore::open(&env.paths.store_dir, env.key_provider.clone())
        .map_err(|e| e.to_string())?;
    let mut offset = 0_usize;
    loop {
        let page = store
            .list(offset, MAX_PAGE_LIMIT)
            .map_err(|e| e.to_string())?;
        for summary in &page.transcripts {
            if summary.mode == SessionMode::Dictation
                && let Some(transcript) = store.load(&summary.id).map_err(|e| e.to_string())?
            {
                let rendered = render_transcript_markdown(&transcript);
                let (bounded_markdown, truncated) = truncate_utf8_bytes(rendered.as_str(), cap);
                let (bounded_clean, _) = truncate_utf8_bytes(&transcript.clean_text, cap);
                return Ok(json!({
                    "found": true,
                    "max_window_bytes": cap,
                    "truncated": truncated,
                    "dictation": {
                        "id": transcript.record.record_id,
                        "mode": transcript.record.mode,
                        "title": transcript.title,
                        "created_at_unix_ms": transcript.record.created_at_unix_ms,
                        "updated_at_unix_ms": transcript.updated_at_unix_ms,
                        "segment_count": transcript.record.segments.len(),
                        "clean_text": bounded_clean,
                        "markdown": bounded_markdown
                    }
                }));
            }
        }
        offset = offset.saturating_add(page.transcripts.len());
        if page.transcripts.is_empty() || offset >= page.total {
            return Ok(json!({
                "found": false,
                "max_window_bytes": cap,
                "dictation": Value::Null
            }));
        }
    }
}

fn resolve_owo_fetch_bin() -> PathBuf {
    if let Some(explicit) = std::env::var_os("OWO_FETCH_BIN")
        && !explicit.is_empty()
    {
        return PathBuf::from(explicit);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("owo-fetch");
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from("owo-fetch")
}

fn run_owo_fetch_json(args: &[String]) -> Result<Value, String> {
    let bin = resolve_owo_fetch_bin();
    let output = Command::new(&bin)
        .args(args)
        .output()
        .map_err(|err| format!("failed to invoke isolated `{}`: {err}", bin.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        let (bounded, _) = truncate_utf8_bytes(detail, 512);
        return Err(if bounded.is_empty() {
            format!("owo-fetch exited with status {}", output.status)
        } else {
            format!("owo-fetch failed: {bounded}")
        });
    }
    if output.stdout.len() > MAX_FRAME_BYTES {
        return Err(format!(
            "owo-fetch output ({} bytes) exceeds {MAX_FRAME_BYTES}-byte cap",
            output.stdout.len()
        ));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|err| format!("failed to parse owo-fetch JSON output: {err}"))
}

fn resolve_models_dest<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
) -> Result<PathBuf, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    match parse_optional_string(args, "dest")? {
        Some(raw) => {
            let p = validate_safe_input_path(&raw, "dest")?;
            validate_non_tmp_dir(&p).map_err(|e| e.to_string())?;
            Ok(p)
        }
        None => Ok(env.paths.models_dir.clone()),
    }
}

fn cmd_models_list() -> Result<Value, String> {
    run_owo_fetch_json(&["--list".to_owned(), "--json".to_owned()])
}

fn cmd_models_verify<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let dir = match parse_optional_string(args, "dir")? {
        Some(raw) => validate_safe_input_path(&raw, "dir")?,
        None => env.paths.models_dir.clone(),
    };
    run_owo_fetch_json(&[
        "--verify".to_owned(),
        dir.display().to_string(),
        "--json".to_owned(),
    ])
}

fn cmd_models_download<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let id_raw = parse_optional_string(args, "id")?
        .ok_or_else(|| "`id` string is required for speak.models_download".to_owned())?;
    let id = validate_model_id(&id_raw)?;
    let dest = resolve_models_dest(args, env)?;
    run_owo_fetch_json(&[
        "--download".to_owned(),
        id.to_owned(),
        "--dest".to_owned(),
        dest.display().to_string(),
        "--json".to_owned(),
    ])
}

fn cmd_models_import<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let src_raw = parse_optional_string(args, "source_path")?
        .ok_or_else(|| "`source_path` string is required for speak.models_import".to_owned())?;
    let src = validate_safe_input_path(&src_raw, "source_path")?;
    let id_raw = parse_optional_string(args, "id")?
        .ok_or_else(|| "`id` string is required for speak.models_import".to_owned())?;
    let id = validate_model_id(&id_raw)?;
    let dest = resolve_models_dest(args, env)?;
    let allow_unpinned = parse_optional_bool(args, "allow_unpinned")?.unwrap_or(false);
    let mut cli_args = vec![
        "--import".to_owned(),
        src.display().to_string(),
        "--id".to_owned(),
        id.to_owned(),
        "--dest".to_owned(),
        dest.display().to_string(),
        "--json".to_owned(),
    ];
    if allow_unpinned {
        cli_args.push("--allow-unpinned".to_owned());
    }
    run_owo_fetch_json(&cli_args)
}

fn bounded_feedback_json(
    out: &str,
    field: &str,
    raw: bool,
    cap: usize,
    id: Option<&str>,
) -> Result<Value, String> {
    let mut map = Map::new();
    if let Some(id_val) = id {
        map.insert("id".to_owned(), json!(id_val));
    }
    map.insert("redacted".to_owned(), json!(!raw));
    map.insert("max_window_bytes".to_owned(), json!(cap));
    if out.len() <= cap {
        let parsed: Value = serde_json::from_str(out).map_err(|e| e.to_string())?;
        map.insert("truncated".to_owned(), json!(false));
        map.insert(field.to_owned(), parsed);
    } else {
        let (bounded, _) = truncate_utf8_bytes(out, cap);
        map.insert("truncated".to_owned(), json!(true));
        map.insert("content".to_owned(), json!(bounded));
    }
    Ok(Value::Object(map))
}

fn cmd_feedback_list<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let limit = match args.get("limit") {
        None | Some(Value::Null) => 50_usize,
        Some(v) => {
            let raw = v
                .as_u64()
                .ok_or_else(|| "`limit` must be an integer".to_owned())?;
            let n = usize::try_from(raw).map_err(|_| "`limit` out of range".to_owned())?;
            if !(1..=500).contains(&n) {
                return Err("`limit` must be in 1..=500".to_owned());
            }
            n
        }
    };
    let flagged_only = parse_optional_bool(args, "flagged_only")?.unwrap_or(false);
    let edited_only = parse_optional_bool(args, "edited_only")?.unwrap_or(false);
    let with_audio_only = parse_optional_bool(args, "with_audio_only")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::List {
            limit,
            flagged_only,
            edited_only,
            with_audio_only,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    let traces: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
    let count = traces.as_array().map_or(0, Vec::len);
    Ok(json!({
        "count": count,
        "traces": traces
    }))
}

fn cmd_feedback_show<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Show {
            id: id.clone(),
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "trace", raw, max_window_bytes, Some(&id))
}

fn cmd_feedback_flag<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id = parse_optional_string(args, "id")?;
    if let Some(ref id_str) = id {
        validate_transcript_id(id_str).map_err(|e| e.to_string())?;
    }
    let note = parse_optional_string(args, "note")?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Flag {
            id: id.clone(),
            note,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "flagged": true,
        "trace_id": id,
        "message": out.trim()
    }))
}

fn cmd_feedback_label<K, C>(args: &Map<String, Value>, env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let gold = parse_optional_string(args, "gold")?;
    let note = parse_optional_string(args, "note")?;
    let tags: Vec<String> = match args.get("tags") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            if items.len() > 32 {
                return Err("`tags` cannot exceed 32 items".to_owned());
            }
            items
                .iter()
                .map(|v| {
                    let s = v
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "`tags` items must be non-empty strings".to_owned())?;
                    if s.chars().count() > 64 {
                        return Err("`tags` items cannot exceed 64 characters".to_owned());
                    }
                    Ok(s.to_owned())
                })
                .collect::<Result<Vec<_>, String>>()?
        }
        Some(_) => return Err("`tags` must be an array of strings".to_owned()),
    };
    let out = dispatch_feedback_command(
        FeedbackCommand::Label {
            id: id.clone(),
            gold,
            tags,
            note,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "labeled",
        "id": id,
        "message": out.trim()
    }))
}

fn cmd_feedback_review<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let since = parse_optional_string(args, "since")?.unwrap_or_else(|| "7d".to_owned());
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Review {
            since,
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "review", raw, max_window_bytes, None)
}

fn cmd_feedback_clusters<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let since = parse_optional_string(args, "since")?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out = dispatch_feedback_command(
        FeedbackCommand::Clusters {
            since,
            raw,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    bounded_feedback_json(&out, "clusters", raw, max_window_bytes, None)
}

fn cmd_feedback_export<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let format_str =
        parse_optional_string(args, "format")?.unwrap_or_else(|| "eval-jsonl".to_owned());
    let format = match format_str.to_ascii_lowercase().as_str() {
        "eval-jsonl" => FeedbackExportFormat::EvalJsonl,
        "traces-jsonl" => FeedbackExportFormat::TracesJsonl,
        other => {
            return Err(format!(
                "invalid feedback export format `{other}` (use eval-jsonl|traces-jsonl)"
            ));
        }
    };
    let since = parse_optional_string(args, "since")?;
    let raw = parse_optional_bool(args, "raw")?.unwrap_or(false);
    let out_path = parse_optional_string(args, "out_path")?
        .map(|s| validate_safe_input_path(&s, "out_path"))
        .transpose()?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Export {
            format,
            since,
            out_path: out_path.clone(),
            raw,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    if let Some(dest) = out_path {
        return Ok(json!({
            "status": "exported",
            "format": format_str,
            "path": dest.display().to_string(),
            "message": out.trim()
        }));
    }
    let (bounded, truncated) = truncate_utf8_bytes(&out, max_window_bytes);
    Ok(json!({
        "status": "exported_inline",
        "format": format_str,
        "redacted": !raw,
        "max_window_bytes": max_window_bytes,
        "truncated": truncated,
        "content": bounded
    }))
}

fn cmd_feedback_promote<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    max_window_bytes: usize,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let id =
        parse_optional_string(args, "id")?.ok_or_else(|| "`id` string is required".to_owned())?;
    validate_transcript_id(&id).map_err(|e| e.to_string())?;
    let sanitize = parse_optional_bool(args, "sanitize")?.unwrap_or(true);
    let out_path = parse_optional_string(args, "out_path")?
        .map(|s| validate_safe_input_path(&s, "out_path"))
        .transpose()?;
    let category = parse_optional_string(args, "category")?;
    let out = dispatch_feedback_command(
        FeedbackCommand::Promote {
            id: id.clone(),
            sanitize,
            out_path: out_path.clone(),
            category,
            json: true,
        },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    if out_path.is_none() && out.len() > max_window_bytes {
        let (bounded, _) = truncate_utf8_bytes(&out, max_window_bytes);
        return Ok(json!({
            "status": "promoted",
            "id": id,
            "max_window_bytes": max_window_bytes,
            "truncated": true,
            "content": bounded
        }));
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(&out) {
        return Ok(json!({
            "status": "promoted",
            "id": id,
            "truncated": false,
            "case": parsed
        }));
    }
    Ok(json!({
        "status": "promoted",
        "id": id,
        "message": out.trim()
    }))
}

fn cmd_feedback_prune<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let out = dispatch_feedback_command(
        FeedbackCommand::Prune { json: true },
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    serde_json::from_str(&out).map_err(|e| e.to_string())
}

fn cmd_dict_suggestions_list<K, C>(env: &AppEnv<K, C>) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let out = dispatch_feedback_command(
        FeedbackCommand::DictSuggestions(DictSuggestionsCommand::List { json: true }),
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    let suggestions: Value = serde_json::from_str(&out).map_err(|e| e.to_string())?;
    let count = suggestions.as_array().map_or(0, Vec::len);
    Ok(json!({
        "count": count,
        "suggestions": suggestions
    }))
}

fn cmd_dict_suggestions_decision<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    approve: bool,
) -> Result<Value, String>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let term = parse_optional_string(args, "term")?
        .ok_or_else(|| "`term` string is required".to_owned())?;
    let sub = if approve {
        DictSuggestionsCommand::Approve { term: term.clone() }
    } else {
        DictSuggestionsCommand::Reject { term: term.clone() }
    };
    let out = dispatch_feedback_command(
        FeedbackCommand::DictSuggestions(sub),
        &mut borrowed_mut_env(env),
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "status": if approve { "approved" } else { "rejected" },
        "term": term,
        "message": out.trim()
    }))
}

fn cmd_eval<K, C>(
    args: &Map<String, Value>,
    env: &AppEnv<K, C>,
    ctx: &DispatchContext<'_>,
) -> Result<Value, ErrorObject>
where
    K: KeyProvider + Clone + Send + Sync + 'static,
    C: ClipboardCopier,
{
    let suite_str = parse_optional_string(args, "suite")
        .map_err(invalid_params_err)?
        .unwrap_or_else(|| "all".to_owned());
    let suite = match suite_str.to_ascii_lowercase().as_str() {
        "all" => EvalSuiteFilter::All,
        "s1" => EvalSuiteFilter::S1,
        "s2" => EvalSuiteFilter::S2,
        "s3" => EvalSuiteFilter::S3,
        "wispr" => EvalSuiteFilter::Wispr,
        "dogfood" => EvalSuiteFilter::Dogfood,
        "dogfood-audio" => EvalSuiteFilter::DogfoodAudio,
        other => {
            return Err(invalid_params_err(format!(
                "invalid eval suite `{other}` (use all|s1|s2|s3|wispr|dogfood|dogfood-audio)"
            )));
        }
    };
    let backend_str = parse_optional_string(args, "backend")
        .map_err(invalid_params_err)?
        .unwrap_or_else(|| "deterministic".to_owned());
    let backend = match backend_str.to_ascii_lowercase().as_str() {
        "auto" => EvalBackendChoice::Auto,
        "qwen3" => EvalBackendChoice::Qwen3,
        "deterministic" => EvalBackendChoice::Deterministic,
        other => {
            return Err(invalid_params_err(format!(
                "invalid eval backend `{other}` (use auto|qwen3|deterministic)"
            )));
        }
    };
    let dataset = parse_optional_string(args, "dataset")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "dataset"))
        .transpose()
        .map_err(invalid_params_err)?;
    let baseline = parse_optional_string(args, "baseline")
        .map_err(invalid_params_err)?
        .map(|s| validate_safe_input_path(&s, "baseline"))
        .transpose()
        .map_err(invalid_params_err)?;
    let compare_last = parse_optional_bool(args, "compare_last")
        .map_err(invalid_params_err)?
        .unwrap_or(false);
    let record_history = parse_optional_bool(args, "record_history")
        .map_err(invalid_params_err)?
        .unwrap_or(false);

    if record_history && ctx.policy.is_some_and(|p| p.mode == PolicyTier::ReadOnly) {
        return Err(ErrorObject::new(
            ErrorCode::PolicyDenied,
            "services.speak.mode is read-only; record_history writes to eval_history.enc are denied",
        ));
    }

    let out = run_eval_in_env(
        &mut borrowed_mut_env(env),
        suite,
        dataset.as_deref(),
        backend,
        baseline.as_deref(),
        compare_last,
        record_history,
        true,
    )
    .map_err(|e| invalid_params_err(e.to_string()))?;
    serde_json::from_str(&out).map_err(|e| internal_err(e.to_string()))
}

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
