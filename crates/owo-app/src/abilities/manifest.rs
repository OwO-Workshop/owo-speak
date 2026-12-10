use super::*;

/// Canonical `owo-ctl/v1` service identifier for OwO Speak.
pub const SPEAK_SERVICE_ID: &str = "speak";

/// Wire prefix used by `owo mcp` (`owo_speak_<action>`).
pub const SPEAK_MCP_PREFIX: &str = "owo_speak_";

/// Maximum accepted on-disk approval token JSON file size (`64 KiB`).
pub(super) const MAX_APPROVAL_FILE_BYTES: usize = MAX_CONFIG_BYTES;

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
pub(super) fn json_object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

pub(super) fn empty_input_schema() -> Map<String, Value> {
    json_object(json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {}
    }))
}

pub(super) fn config_set_input_schema() -> Map<String, Value> {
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

pub(super) fn open_output_schema() -> Map<String, Value> {
    json_object(json!({
        "type": "object"
    }))
}

/// Builds OwO Speak's complete `owo-ctl/v1` [`AbilityManifest`] with `requires_approval`
/// computed dynamically from `policy` (`false` under default-open `Allow`, `true` only for
/// trust-boundary commands under opt-in `PromptUser` or explicit per-action `prompt-user` rules).
#[must_use]
pub fn build_speak_ability_manifest_for_policy(policy: &SpeakMcpPolicy) -> AbilityManifest {
    let mut commands = vec![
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
                requires_approval: false,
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
        ];
    for spec in &mut commands {
        spec.requires_approval = policy.requires_approval(
            &spec.name,
            TRUST_BOUNDARY_COMMAND_NAMES.contains(&spec.name.as_str()),
        );
    }
    AbilityManifest {
        commands,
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
