//! Single source of truth for OwO Speak's `owo-ctl/v1` [`AbilityManifest`], Draft 2020-12
//! command schemas, Pillar 5 on-disk `approvals/apr_*.json` single-use approval verification,
//! `RULE-036` secret scanning, and unified `command.invoke` / MCP dispatch.
//!
//! Strictly zero-network (no sockets or HTTP/TLS crates) so `owo-ui` and `owo-core-xpc`
//! retain zero network symbols (`./scripts/audit-zero-net.sh`).

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use owo_core::{
    CleanupLevel, CleanupProvider, DictionaryEntry, KeyProvider, MAX_CONFIG_BYTES, SnippetEntry,
    StylePreset, atomic_write_private, ensure_private_dir,
};
use owo_ctl::{
    AbilityManifest, CommandSpec, ErrorCode, ErrorObject, EventSpec, MAX_FRAME_BYTES, RiskTier,
    SurfaceSpec, is_valid_approval_id,
};
use owo_macos::{ThemePaths, load_unified_theme};
use owo_store::{
    ControlLiveState, DEFAULT_PAGE_LIMIT, FeedbackStore, MAX_DICTIONARY_ENTRIES,
    MAX_SNIPPET_ENTRIES, ServicePermissionKind, ServiceRpcHandler, ServiceRpcRequest,
    ServiceRpcResponse, ServiceSettingsPane, TranscriptStore, load_dictionary, load_snippets,
    render_transcript_markdown, save_dictionary_encrypted, save_snippets_encrypted,
    validate_non_tmp_dir, validate_transcript_id,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::commands::{
    AppEnv, ClipboardCopier, build_doctor_report, load_speak_config, save_speak_config,
};
use crate::error::{AppError, AppResult};
use crate::feedback_cli::{LeakKind, scan_adr0002_leaks};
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

/// All 30 canonical `speak.<action>` command names registered in OwO Speak's [`AbilityManifest`].
pub const SPEAK_COMMAND_NAMES: &[&str] = &[
    // Live runtime actions (relayed over ControlPipeRpcRequest to owo-ui)
    "speak.start_dictation",
    "speak.stop_dictation",
    "speak.meeting_start",
    "speak.meeting_stop",
    "speak.meeting_dismiss_prompt",
    "speak.transcript_copy_last",
    "speak.transcript_flag_last",
    "speak.permissions_status",
    "speak.permissions_request",
    "speak.permissions_open_settings",
    "speak.theme_set",
    // Status & diagnostics (read_only)
    "speak.status",
    "speak.health",
    "speak.version",
    "speak.doctor",
    "speak.models_status",
    // Config, vault & feedback actions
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
    "speak.feedback_purge",
    "speak.transcripts_list",
    "speak.transcripts_get",
    "speak.transcripts_export",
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
                description: "Start hands-free dictation capture in the live OwO Speak runtime."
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
                name: "speak.meeting_start".to_owned(),
                description: "Start dual-channel Meeting Mode capture.".to_owned(),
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
                description: "Copy the most recent transcript to the macOS pasteboard with transient markers."
                    .to_owned(),
                input_schema: empty_input_schema(),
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
                name: "speak.transcript_flag_last".to_owned(),
                description: "Flag the most recent dictation in the encrypted local Feedback Vault."
                    .to_owned(),
                input_schema: empty_input_schema(),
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
            // --- Config, vault & feedback actions ---
            CommandSpec {
                name: "speak.config_get".to_owned(),
                description: "Read validated non-secret OwO Speak configuration from ~/.config/owo/speak.toml."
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
                description: "Update validated non-security OwO Speak settings (audio, asr, cleanup, pill, public_glossary, style presets, hotkey shortcuts) atomically."
                    .to_owned(),
                input_schema: json_object(json!({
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
                name: "speak.security_config_set".to_owned(),
                description: "Update security-boundary toggles in speak.toml (control.sock, Mux readonly feed, AX context, raw audio retention, feedback capture)."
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
                        "feedback_capture_audio": { "type": "boolean" }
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
        surfaces: vec![SurfaceSpec {
            surface: SPEAK_SERVICE_ID.to_owned(),
            path: None,
            title: "OwO Speak".to_owned(),
            description: "Dictation, meeting mode, vault, and settings".to_owned(),
            route_params: Vec::new(),
        }],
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

    let output_value = if let Some(res) = try_dispatch_live_command(&spec.name, arguments, ctx) {
        res?
    } else {
        match spec.name.as_str() {
            // --- Status & diagnostics ---
            "speak.status" => cmd_status(env, ctx).map_err(internal_err)?,
            "speak.health" => cmd_health(env, ctx).map_err(internal_err)?,
            "speak.doctor" => cmd_doctor(arguments, env).map_err(internal_err)?,
            "speak.models_status" => cmd_models_status(env).map_err(internal_err)?,
            // --- Config, vault & feedback ---
            "speak.config_get" => cmd_config_get(env).map_err(internal_err)?,
            "speak.config_set" => cmd_config_set(arguments, env).map_err(invalid_params_err)?,
            "speak.security_config_set" => {
                cmd_security_config_set(arguments, env).map_err(invalid_params_err)?
            }
            "speak.dictionary_list" => cmd_dictionary_list(env).map_err(internal_err)?,
            "speak.dictionary_add" => {
                cmd_dictionary_add(arguments, env).map_err(invalid_params_err)?
            }
            "speak.dictionary_remove" => {
                cmd_dictionary_remove(arguments, env).map_err(invalid_params_err)?
            }
            "speak.snippets_list" => cmd_snippets_list(env).map_err(internal_err)?,
            "speak.snippets_add" => cmd_snippets_add(arguments, env).map_err(invalid_params_err)?,
            "speak.snippets_remove" => {
                cmd_snippets_remove(arguments, env).map_err(invalid_params_err)?
            }
            "speak.feedback_summary" => cmd_feedback_summary(env).map_err(internal_err)?,
            "speak.feedback_purge" => cmd_feedback_purge(env).map_err(internal_err)?,
            "speak.transcripts_list" => {
                cmd_transcripts_list(arguments, env).map_err(internal_err)?
            }
            "speak.transcripts_get" => {
                cmd_transcripts_get(arguments, env, max_window).map_err(invalid_params_err)?
            }
            "speak.transcripts_export" => {
                cmd_transcripts_export(arguments, env, max_window).map_err(invalid_params_err)?
            }
            other => {
                return Err(ErrorObject::new(
                    ErrorCode::MethodNotFound,
                    format!("command `{other}` not implemented"),
                ));
            }
        }
    };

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
        "speak.start_dictation" => Some(relay_live_rpc(ServiceRpcRequest::DictationStart, ctx)),
        "speak.stop_dictation" => Some(relay_live_rpc(ServiceRpcRequest::DictationStop, ctx)),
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
    serde_json::to_value(&cfg).map_err(|e| e.to_string())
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
        "config": cfg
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
