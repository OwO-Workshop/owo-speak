//! Schema conformance tests validating `SpeakConfig` directly against
//! `.owo-spec/schemas/v1/speak.schema.json`.

use std::collections::HashSet;
use std::path::PathBuf;

use owo_core::{
    AsrModel, CameraConfig, CleanupBackendKind, CleanupModel, ComputeUnits, MAX_CAMERA_ID_CHARS,
    MAX_PUBLIC_GLOSSARY_ITEMS, MAX_PUBLIC_GLOSSARY_TERM_CHARS, OwoError, PillPosition,
    SPEAK_CONFIG_SCHEMA_VERSION, SpeakConfig, SpotterModel, TriggerMode, VAULT_CIPHER,
    VAULT_ENVELOPE_FORMAT, VAULT_KEYCHAIN_ACCESSIBILITY,
};
use serde_json::Value;

fn load_canonical_schema() -> Result<Value, Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let schema_path = manifest_dir.join("../../.owo-spec/schemas/v1/speak.schema.json");
    let raw = std::fs::read_to_string(&schema_path)?;
    Ok(serde_json::from_str(&raw)?)
}

/// Validates a JSON value against the Draft 2020-12 subset used in `speak.schema.json`.
fn validate_against_schema(schema: &Value, instance: &Value, path: &str) -> Result<(), String> {
    let obj = schema
        .as_object()
        .ok_or_else(|| format!("{path}: schema node must be an object"))?;

    if let Some(expected_const) = obj.get("const")
        && instance != expected_const
    {
        return Err(format!(
            "{path}: expected const {expected_const}, got {instance}"
        ));
    }

    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
        && !enum_vals.contains(instance)
    {
        return Err(format!(
            "{path}: value {instance} not in enum {enum_vals:?}"
        ));
    }

    if let Some(ty) = obj.get("type").and_then(Value::as_str) {
        match ty {
            "object" => {
                let map = instance
                    .as_object()
                    .ok_or_else(|| format!("{path}: expected object, got {instance}"))?;

                if let Some(required) = obj.get("required").and_then(Value::as_array) {
                    for req in required {
                        if let Some(req_key) = req.as_str()
                            && !map.contains_key(req_key)
                        {
                            return Err(format!("{path}: missing required property `{req_key}`"));
                        }
                    }
                }

                let props = obj.get("properties").and_then(Value::as_object);
                let disallow_extra =
                    obj.get("additionalProperties").and_then(Value::as_bool) == Some(false);

                for (k, v) in map {
                    let child_path = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                        validate_against_schema(prop_schema, v, &child_path)?;
                    } else if disallow_extra {
                        return Err(format!(
                            "{path}: unexpected additional property `{k}` (additionalProperties: false)"
                        ));
                    }
                }
            }
            "array" => {
                let arr = instance
                    .as_array()
                    .ok_or_else(|| format!("{path}: expected array, got {instance}"))?;
                if let Some(max_items) = obj.get("maxItems").and_then(Value::as_u64)
                    && (arr.len() as u64) > max_items
                {
                    return Err(format!(
                        "{path}: array length {} exceeds maxItems {max_items}",
                        arr.len()
                    ));
                }
                if obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                    let mut seen = HashSet::new();
                    for item in arr {
                        let key = item.to_string();
                        if !seen.insert(key) {
                            return Err(format!("{path}: duplicate item {item}"));
                        }
                    }
                }
                if let Some(item_schema) = obj.get("items") {
                    for (idx, item) in arr.iter().enumerate() {
                        validate_against_schema(item_schema, item, &format!("{path}[{idx}]"))?;
                    }
                }
            }
            "string" => {
                let s = instance
                    .as_str()
                    .ok_or_else(|| format!("{path}: expected string, got {instance}"))?;
                let char_len = s.chars().count() as u64;
                if let Some(min_len) = obj.get("minLength").and_then(Value::as_u64)
                    && char_len < min_len
                {
                    return Err(format!(
                        "{path}: string length {char_len} below minLength {min_len}"
                    ));
                }
                if let Some(max_len) = obj.get("maxLength").and_then(Value::as_u64)
                    && char_len > max_len
                {
                    return Err(format!(
                        "{path}: string length {char_len} above maxLength {max_len}"
                    ));
                }
                if let Some(pattern) = obj.get("pattern").and_then(Value::as_str) {
                    if pattern == "^[a-z]{2}(-[A-Z]{2})?$|^auto$" {
                        if !matches_language_tag(s) {
                            return Err(format!("{path}: `{s}` does not match `{pattern}`"));
                        }
                    } else {
                        return Err(format!("{path}: unsupported schema pattern `{pattern}`"));
                    }
                }
            }
            "integer" => {
                let n = instance
                    .as_i64()
                    .ok_or_else(|| format!("{path}: expected integer, got {instance}"))?;
                if let Some(min) = obj.get("minimum").and_then(Value::as_i64)
                    && n < min
                {
                    return Err(format!("{path}: {n} < minimum {min}"));
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_i64)
                    && n > max
                {
                    return Err(format!("{path}: {n} > maximum {max}"));
                }
            }
            "number" => {
                let n = instance
                    .as_f64()
                    .ok_or_else(|| format!("{path}: expected number, got {instance}"))?;
                if let Some(min) = obj.get("minimum").and_then(Value::as_f64)
                    && n < min
                {
                    return Err(format!("{path}: {n} < minimum {min}"));
                }
                if let Some(max) = obj.get("maximum").and_then(Value::as_f64)
                    && n > max
                {
                    return Err(format!("{path}: {n} > maximum {max}"));
                }
            }
            "boolean" => {
                if !instance.is_boolean() {
                    return Err(format!("{path}: expected boolean, got {instance}"));
                }
            }
            other => return Err(format!("{path}: unsupported schema type `{other}`")),
        }
    }

    Ok(())
}

fn matches_language_tag(s: &str) -> bool {
    if s == "auto" {
        return true;
    }
    let bytes = s.as_bytes();
    match bytes.len() {
        2 => bytes[0].is_ascii_lowercase() && bytes[1].is_ascii_lowercase(),
        5 => {
            bytes[0].is_ascii_lowercase()
                && bytes[1].is_ascii_lowercase()
                && bytes[2] == b'-'
                && bytes[3].is_ascii_uppercase()
                && bytes[4].is_ascii_uppercase()
        }
        _ => false,
    }
}

#[test]
fn default_speak_config_validates_against_canonical_schema()
-> Result<(), Box<dyn std::error::Error>> {
    let schema = load_canonical_schema()?;
    let cfg = SpeakConfig::default();
    cfg.validate()?;

    let toml_text = toml::to_string_pretty(&cfg)?;
    let roundtrip = SpeakConfig::from_toml_str(&toml_text)?;
    assert_eq!(roundtrip, cfg);

    let json_val = serde_json::to_value(&roundtrip)?;
    validate_against_schema(&schema, &json_val, "")?;

    assert_eq!(cfg.schema_version, SPEAK_CONFIG_SCHEMA_VERSION);
    assert!(cfg.cleanup.anti_chatbot_guard);
    assert_eq!(cfg.vault.envelope_format, VAULT_ENVELOPE_FORMAT);
    assert_eq!(cfg.vault.cipher, VAULT_CIPHER);
    assert_eq!(
        cfg.vault.keychain_accessibility,
        VAULT_KEYCHAIN_ACCESSIBILITY
    );
    Ok(())
}

#[test]
fn sample_canonical_configs_validate_against_schema() -> Result<(), Box<dyn std::error::Error>> {
    let schema = load_canonical_schema()?;

    let minimal = SpeakConfig::from_toml_str("schema_version = 1\n")?;
    validate_against_schema(&schema, &serde_json::to_value(&minimal)?, "")?;

    let full_sample = r#"
schema_version = 1
public_glossary = ["CoreAudio", "Parakeet", "Qwen3", "tokio"]

[audio]
input_device = "BuiltInMicrophoneDevice"
sample_rate_hz = 48000
vad_aggressiveness = 3
realtime_workgroup = true

[asr]
model = "whisper-large-v3-turbo-mlx"
spotter_model = "none"
compute_units = "cpuAndGPU"
language = "en-US"
model_cache_dir = "~/Library/Application Support/owo/speak/models"

[cleanup]
enabled = true
backend = "owo-qwen3-metal"
model = "qwen3-1.7b"
prompt_lookup_decoding = false
anti_chatbot_guard = true
max_output_ratio = 2.0

[pill]
enabled = true
position = "cursor"
waveform_fps = 60
trigger_mode = "pad-talk-key"

[meetings]
enabled = true
capture_others_via_process_tap = true
retain_raw_audio = true
audio_retention_days = 30
emit_mux_readonly_feed = true
control_socket_enabled = false

[vault]
vault_dir = "~/Library/Application Support/owo/speak/vault"
envelope_format = "owoe-v1"
cipher = "aes-256-gcm"
keychain_accessibility = "WhenUnlockedThisDeviceOnly"
"#;

    let parsed = SpeakConfig::from_toml_str(full_sample)?;
    assert_eq!(parsed.audio.sample_rate_hz, 48_000);
    assert_eq!(parsed.audio.vad_aggressiveness, 3);
    assert_eq!(parsed.asr.model, AsrModel::WhisperLargeV3TurboMlx);
    assert_eq!(parsed.asr.spotter_model, SpotterModel::None);
    assert_eq!(parsed.asr.compute_units, ComputeUnits::CpuAndGpu);
    assert_eq!(parsed.asr.language, "en-US");
    assert_eq!(parsed.cleanup.backend, CleanupBackendKind::OwoQwen3Metal);
    assert_eq!(parsed.cleanup.model, CleanupModel::Qwen3_17b);
    assert!((parsed.cleanup.max_output_ratio - 2.0).abs() < f64::EPSILON);
    assert_eq!(parsed.pill.position, PillPosition::Cursor);
    assert_eq!(parsed.pill.waveform_fps, 60);
    assert_eq!(parsed.pill.trigger_mode, TriggerMode::PadTalkKey);
    assert!(!parsed.meetings.control_socket_enabled);
    assert_eq!(parsed.meetings.audio_retention_days, 30);
    assert_eq!(parsed.public_glossary.len(), 4);

    validate_against_schema(&schema, &serde_json::to_value(&parsed)?, "")?;
    Ok(())
}

#[test]
fn schema_constraints_reject_invalid_values() {
    assert!(matches!(
        SpeakConfig::from_toml_str(""),
        Err(OwoError::ConfigParse { .. })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 2\n"),
        Err(OwoError::ConfigValidation {
            field: "schema_version",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[cleanup]\nanti_chatbot_guard = false\n"),
        Err(OwoError::ConfigValidation {
            field: "cleanup.anti_chatbot_guard",
            ..
        })
    ));
    for bad_ratio in [0.99, 2.51, f64::NAN, f64::INFINITY] {
        let mut cfg = SpeakConfig::default();
        cfg.cleanup.max_output_ratio = bad_ratio;
        assert!(matches!(
            cfg.validate(),
            Err(OwoError::ConfigValidation {
                field: "cleanup.max_output_ratio",
                ..
            })
        ));
    }
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[audio]\nsample_rate_hz = 44100\n"),
        Err(OwoError::ConfigValidation {
            field: "audio.sample_rate_hz",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[audio]\nvad_aggressiveness = 4\n"),
        Err(OwoError::ConfigValidation {
            field: "audio.vad_aggressiveness",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[asr]\nlanguage = \"english\"\n"),
        Err(OwoError::ConfigValidation {
            field: "asr.language",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[pill]\nwaveform_fps = 90\n"),
        Err(OwoError::ConfigValidation {
            field: "pill.waveform_fps",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[meetings]\naudio_retention_days = 366\n"),
        Err(OwoError::ConfigValidation {
            field: "meetings.audio_retention_days",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[vault]\nenvelope_format = \"owot-v0\"\n"),
        Err(OwoError::ConfigValidation {
            field: "vault.envelope_format",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n[vault]\ncipher = \"chacha20\"\n"),
        Err(OwoError::ConfigValidation {
            field: "vault.cipher",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str(
            "schema_version = 1\n[vault]\nkeychain_accessibility = \"AfterFirstUnlock\"\n"
        ),
        Err(OwoError::ConfigValidation {
            field: "vault.keychain_accessibility",
            ..
        })
    ));

    let dup_glossary = SpeakConfig {
        public_glossary: vec!["Rust".to_owned(), "Rust".to_owned()],
        ..SpeakConfig::default()
    };
    assert!(matches!(
        dup_glossary.validate(),
        Err(OwoError::ConfigValidation {
            field: "public_glossary",
            ..
        })
    ));

    let over_glossary = SpeakConfig {
        public_glossary: (0..=MAX_PUBLIC_GLOSSARY_ITEMS)
            .map(|i| format!("term-{i}"))
            .collect(),
        ..SpeakConfig::default()
    };
    assert!(matches!(
        over_glossary.validate(),
        Err(OwoError::ConfigValidation {
            field: "public_glossary",
            ..
        })
    ));

    let long_term = SpeakConfig {
        public_glossary: vec!["a".repeat(MAX_PUBLIC_GLOSSARY_TERM_CHARS + 1)],
        ..SpeakConfig::default()
    };
    assert!(matches!(
        long_term.validate(),
        Err(OwoError::ConfigValidation {
            field: "public_glossary",
            ..
        })
    ));
}

#[test]
fn legacy_speak_toml_migrates_cleanly_to_canonical_schema() -> Result<(), Box<dyn std::error::Error>>
{
    let schema = load_canonical_schema()?;
    let legacy = r#"
mux_control_socket_enabled = false

[dictation]
enable_llm_cleanup = false
pre_roll_ms = 500
cleanup_level = "light"

[meeting]
enabled = true
capture_system_audio = false
retain_raw_audio = true

[models]
asr_model_id = "whisper-large-v3-turbo-mlx"
spotter_model_id = "none"
cleanup_model_id = "qwen3-1.7b"

[hud]
resting_pill_enabled = false

[feedback]
enabled = true
"#;

    let migrated = SpeakConfig::migrate_legacy_toml(legacy)?;
    assert_eq!(migrated.schema_version, 1);
    assert!(!migrated.meetings.control_socket_enabled);
    assert!(!migrated.meetings.capture_others_via_process_tap);
    assert!(migrated.meetings.retain_raw_audio);
    assert!(!migrated.cleanup.enabled);
    assert_eq!(migrated.cleanup.model, CleanupModel::Qwen3_17b);
    assert_eq!(migrated.asr.model, AsrModel::WhisperLargeV3TurboMlx);
    assert_eq!(migrated.asr.spotter_model, SpotterModel::None);
    assert!(!migrated.pill.enabled);
    assert_eq!(migrated.runtime.dictation.pre_roll_ms, 500);
    assert!(migrated.runtime.feedback.enabled);

    validate_against_schema(&schema, &serde_json::to_value(&migrated)?, "")?;
    Ok(())
}

#[test]
fn top_level_mux_control_socket_enabled_aligns_with_canonical_schema()
-> Result<(), Box<dyn std::error::Error>> {
    let schema = load_canonical_schema()?;

    let disabled =
        SpeakConfig::from_toml_str("schema_version = 1\nmux_control_socket_enabled = false\n")?;
    assert_eq!(disabled.schema_version, SPEAK_CONFIG_SCHEMA_VERSION);
    assert!(!disabled.meetings.control_socket_enabled);
    validate_against_schema(&schema, &serde_json::to_value(&disabled)?, "")?;

    let enabled =
        SpeakConfig::from_toml_str("schema_version = 1\nmux_control_socket_enabled = true\n")?;
    assert_eq!(enabled.schema_version, SPEAK_CONFIG_SCHEMA_VERSION);
    assert!(enabled.meetings.control_socket_enabled);

    let canonical_wins = SpeakConfig::from_toml_str(
        "schema_version = 1\nmux_control_socket_enabled = false\n\n[meetings]\ncontrol_socket_enabled = true\n",
    )?;
    assert!(canonical_wins.meetings.control_socket_enabled);

    let serialized = toml::to_string_pretty(&disabled)?;
    assert!(serialized.contains("schema_version = 1"));
    let reparsed = SpeakConfig::from_toml_str(&serialized)?;
    assert_eq!(reparsed, disabled);
    Ok(())
}

#[test]
fn camera_config_defaults_parse_roundtrip_and_validate() -> Result<(), Box<dyn std::error::Error>> {
    let default_cfg = SpeakConfig::default();
    assert_eq!(
        default_cfg.camera,
        CameraConfig {
            enabled: false,
            upstream_camera_id: None,
        }
    );
    assert!(default_cfg.camera.is_default());

    let parsed = SpeakConfig::from_toml_str(
        "schema_version = 1\n\n[camera]\nenabled = true\nupstream_camera_id = \"0x1420000005ac8514\"\n",
    )?;
    assert!(parsed.camera.enabled);
    assert_eq!(
        parsed.camera.upstream_camera_id.as_deref(),
        Some("0x1420000005ac8514")
    );
    assert!(!parsed.camera.is_default());

    let serialized = toml::to_string_pretty(&parsed)?;
    assert!(serialized.contains("[camera]"));
    let roundtrip = SpeakConfig::from_toml_str(&serialized)?;
    assert_eq!(roundtrip, parsed);

    let enabled_only =
        SpeakConfig::from_toml_str("schema_version = 1\n\n[camera]\nenabled = true\n")?;
    assert!(enabled_only.camera.enabled);
    assert_eq!(enabled_only.camera.upstream_camera_id, None);
    Ok(())
}

#[test]
fn camera_config_rejects_invalid_upstream_camera_id_and_unknown_fields() {
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n\n[camera]\nupstream_camera_id = \"\"\n"),
        Err(OwoError::ConfigValidation {
            field: "camera.upstream_camera_id",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str(
            "schema_version = 1\n\n[camera]\nupstream_camera_id = \"   \"\n"
        ),
        Err(OwoError::ConfigValidation {
            field: "camera.upstream_camera_id",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str(
            "schema_version = 1\n\n[camera]\nupstream_camera_id = \"cam\\n1\"\n"
        ),
        Err(OwoError::ConfigValidation {
            field: "camera.upstream_camera_id",
            ..
        })
    ));
    let overlong = format!(
        "schema_version = 1\n\n[camera]\nupstream_camera_id = \"{}\"\n",
        "c".repeat(MAX_CAMERA_ID_CHARS + 1)
    );
    assert!(matches!(
        SpeakConfig::from_toml_str(&overlong),
        Err(OwoError::ConfigValidation {
            field: "camera.upstream_camera_id",
            ..
        })
    ));
    assert!(matches!(
        SpeakConfig::from_toml_str("schema_version = 1\n\n[camera]\nunknown_flag = true\n"),
        Err(OwoError::ConfigParse { .. })
    ));
}
