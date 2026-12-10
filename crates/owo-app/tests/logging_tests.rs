//! Integration tests for OwO Speak structured logging (`~/Library/Logs/OwO/speak.jsonl`),
//! live `[logging]` level reload, and `ADR-0002` redaction guarantees.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use owo_app::logging::{
    SPEAK_LOG_SERVICE, apply_log_level_to, emit_to_logger, load_logging_settings_from_path,
    parse_logging_settings_from_toml, redact_speak_fields, resolve_level_from_logging_payload,
};
use owo_ctl::{LogLevel, LoggerConfig, OwoLogger, REDACTED, parse_owo_log_env};
use serde_json::{Map, Value, json};

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(tag: &str) -> Result<Self, String> {
        let base = std::env::var_os("OWO_TEST_TMPDIR")
            .or_else(|| std::env::var_os("TMPDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let uniq = format!(
            "owo-speak-log-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let dir = base.join(uniq);
        fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod temp dir: {e}"))?;
        Ok(Self(dir))
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("cleanup TempTestDir failed: {err}");
        }
    }
}

#[test]
fn speak_jsonl_emission_permissions_and_live_set_level_reload() -> Result<(), String> {
    let tmp = TempTestDir::new("emit-reload")?;
    let log_dir = tmp.0.join("logs");

    let logger = OwoLogger::new(LoggerConfig {
        service: SPEAK_LOG_SERVICE.to_owned(),
        level: LogLevel::Info,
        log_dir: Some(log_dir.clone()),
        max_file_bytes: 1024 * 1024,
        max_rotated_files: 3,
        env_override: None,
    })
    .map_err(|e| format!("init logger: {e}"))?;

    emit_to_logger(
        &logger,
        LogLevel::Debug,
        "speak::test",
        "filtered.before_reload",
        Map::new(),
    );
    assert!(
        !logger.log_path().exists(),
        "debug record must be dropped at info level"
    );

    let mut info_fields = Map::new();
    info_fields.insert("phase".to_owned(), Value::String("startup".to_owned()));
    emit_to_logger(
        &logger,
        LogLevel::Info,
        "speak::runtime",
        "runtime.started",
        info_fields,
    );

    let dir_mode = fs::metadata(&log_dir)
        .map_err(|e| format!("stat log_dir: {e}"))?
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700, "log directory must be 0700");

    let file_path = logger.log_path();
    assert_eq!(
        file_path.file_name().and_then(|n| n.to_str()),
        Some("speak.jsonl")
    );
    let file_mode = fs::metadata(&file_path)
        .map_err(|e| format!("stat speak.jsonl: {e}"))?
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(file_mode, 0o600, "speak.jsonl must be 0600");

    apply_log_level_to(&logger, LogLevel::Debug);
    emit_to_logger(
        &logger,
        LogLevel::Debug,
        "speak::test",
        "emitted.after_reload",
        Map::new(),
    );

    apply_log_level_to(&logger, LogLevel::Warn);
    emit_to_logger(
        &logger,
        LogLevel::Info,
        "speak::test",
        "filtered.after_warn",
        Map::new(),
    );

    let content = fs::read_to_string(&file_path).map_err(|e| format!("read speak.jsonl: {e}"))?;
    let records: Vec<Value> = content
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).map_err(|e| format!("parse jsonl: {e}")))
        .collect::<Result<_, _>>()?;

    assert!(
        records
            .iter()
            .any(|r| r["event"] == "runtime.started" && r["service"] == "speak"),
        "expected runtime.started record"
    );
    assert!(
        records
            .iter()
            .any(|r| r["event"] == "logging.reloaded" && r["fields"]["configured_level"] == "debug"),
        "expected logging.reloaded debug record after live set_level(Debug)"
    );
    assert!(
        records.iter().any(|r| r["event"] == "emitted.after_reload"),
        "expected debug record after live set_level(Debug)"
    );
    assert!(
        !records
            .iter()
            .any(|r| r["event"] == "filtered.before_reload" || r["event"] == "filtered.after_warn"),
        "filtered events must never be written"
    );

    Ok(())
}

#[test]
fn logging_level_precedence_and_owo_toml_parsing() -> Result<(), String> {
    let tmp = TempTestDir::new("precedence")?;
    let owo_toml = tmp.0.join("owo.toml");

    assert_eq!(
        load_logging_settings_from_path(&owo_toml).level,
        LogLevel::Info
    );

    let global_only = r#"
schema_version = 1
[logging]
level = "warn"
max_file_mb = 25
max_rotated_files = 8
"#;
    let s1 = parse_logging_settings_from_toml(global_only);
    assert_eq!(s1.level, LogLevel::Warn);
    assert_eq!(s1.max_file_mb, 25);
    assert_eq!(s1.max_rotated_files, 8);

    let service_override = r#"
schema_version = 1
[logging]
level = "warn"
[logging.services]
mux = "error"
speak = "debug"
"#;
    fs::write(&owo_toml, service_override).map_err(|e| format!("write owo.toml: {e}"))?;
    let s2 = load_logging_settings_from_path(&owo_toml);
    assert_eq!(s2.level, LogLevel::Debug);

    assert_eq!(
        parse_owo_log_env("warn,speak=trace", SPEAK_LOG_SERVICE),
        Some(LogLevel::Trace)
    );
    let env_logger = OwoLogger::new(LoggerConfig {
        service: SPEAK_LOG_SERVICE.to_owned(),
        level: LogLevel::Warn,
        log_dir: Some(tmp.0.join("env-logs")),
        max_file_bytes: 1024 * 1024,
        max_rotated_files: 2,
        env_override: parse_owo_log_env("warn,speak=trace", SPEAK_LOG_SERVICE),
    })
    .map_err(|e| format!("init env logger: {e}"))?;
    assert_eq!(env_logger.effective_level(), LogLevel::Trace);
    env_logger.set_level(LogLevel::Error);
    assert_eq!(
        env_logger.effective_level(),
        LogLevel::Trace,
        "OWO_LOG must take precedence over hot-reloaded owo.toml level"
    );

    let payload_with_service = json!({
        "level": "warn",
        "services": { "speak": "debug", "mux": "error" }
    });
    let map1 = payload_with_service
        .as_object()
        .ok_or("expected JSON object")?;
    assert_eq!(
        resolve_level_from_logging_payload(map1),
        Some(LogLevel::Debug)
    );

    let payload_global_only = json!({
        "level": "error",
        "services": { "mux": "trace" }
    });
    let map2 = payload_global_only
        .as_object()
        .ok_or("expected JSON object")?;
    assert_eq!(
        resolve_level_from_logging_payload(map2),
        Some(LogLevel::Error)
    );

    let payload_cleared = json!({ "services": {} });
    let map3 = payload_cleared.as_object().ok_or("expected JSON object")?;
    assert_eq!(
        resolve_level_from_logging_payload(map3),
        Some(LogLevel::Info)
    );

    Ok(())
}

#[test]
fn adr0002_redaction_holds_at_trace_level() -> Result<(), String> {
    let tmp = TempTestDir::new("redaction")?;
    let log_dir = tmp.0.join("logs");

    let logger = OwoLogger::new(LoggerConfig {
        service: SPEAK_LOG_SERVICE.to_owned(),
        level: LogLevel::Trace,
        log_dir: Some(log_dir),
        max_file_bytes: 1024 * 1024,
        max_rotated_files: 2,
        env_override: None,
    })
    .map_err(|e| format!("init trace logger: {e}"))?;

    let secret_transcript = "SECRET_TRANSCRIPT_BODY_9911";
    let secret_pcm = "RAW_PCM_FRAME_BYTES_8822";
    let secret_dict = "PERSONAL_DICT_ENTRY_7733";
    let secret_snippet = "PRIVATE_SNIPPET_BODY_6644";
    let secret_clipboard = "CLIPBOARD_SECRET_5555";
    let secret_vault = "DECRYPTED_OWOE_VAULT_4466";
    let fake_token = ["ghp", "_12345678901234567890abcd"].concat();

    let mut fields = Map::new();
    fields.insert(
        "transcript".to_owned(),
        Value::String(secret_transcript.into()),
    );
    fields.insert("pcm_chunk".to_owned(), Value::String(secret_pcm.into()));
    fields.insert(
        "dictionary_entry".to_owned(),
        Value::String(secret_dict.into()),
    );
    fields.insert(
        "snippet_text".to_owned(),
        Value::String(secret_snippet.into()),
    );
    fields.insert(
        "clipboard_body".to_owned(),
        Value::String(secret_clipboard.into()),
    );
    fields.insert(
        "vault_payload".to_owned(),
        Value::String(secret_vault.into()),
    );
    fields.insert(
        "clean_text".to_owned(),
        Value::String("CLEAN_TRANSCRIPT_1122".into()),
    );
    fields.insert(
        "message".to_owned(),
        Value::String(format!("leaked {fake_token}")),
    );
    fields.insert("safe_metric".to_owned(), Value::String("ok".into()));

    let scrubbed = redact_speak_fields(fields.clone());
    assert_eq!(scrubbed["safe_metric"], Value::String("ok".into()));
    for key in [
        "transcript",
        "pcm_chunk",
        "dictionary_entry",
        "snippet_text",
        "clipboard_body",
        "vault_payload",
    ] {
        assert_eq!(
            scrubbed.get(key).and_then(Value::as_str),
            Some(REDACTED),
            "expected key `{key}` to be redacted"
        );
    }

    emit_to_logger(
        &logger,
        LogLevel::Trace,
        "speak::dictation",
        "dictation.trace_check",
        fields,
    );

    let raw =
        fs::read_to_string(logger.log_path()).map_err(|e| format!("read speak.jsonl: {e}"))?;
    for forbidden in [
        secret_transcript,
        secret_pcm,
        secret_dict,
        secret_snippet,
        secret_clipboard,
        secret_vault,
        "CLEAN_TRANSCRIPT_1122",
        fake_token.as_str(),
    ] {
        assert!(
            !raw.contains(forbidden),
            "speak.jsonl must never contain `{forbidden}` at trace level"
        );
    }
    assert!(raw.contains("\"safe_metric\":\"ok\""));

    Ok(())
}
