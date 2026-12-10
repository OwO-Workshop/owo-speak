//! Structured JSONL logging (`~/Library/Logs/OwO/speak.jsonl`) and live `[logging]` reload
//! for OwO Speak (`policies/logging.md`, `ADR-0002`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

use owo_ctl::{
    DEFAULT_MAX_FILE_MB, DEFAULT_MAX_ROTATED_FILES, LogContext, LogLevel, LoggerConfig,
    MAX_MAX_FILE_MB, MAX_MAX_ROTATED_FILES, MIN_MAX_FILE_MB, MIN_MAX_ROTATED_FILES, OwoLogger,
    REDACTED, redact_fields,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::feedback_cli::{redact_pii_and_adr0002, scan_adr0002_leaks};

/// Canonical OwO logging service ID for OwO Speak (`~/Library/Logs/OwO/speak.jsonl`).
pub const SPEAK_LOG_SERVICE: &str = "speak";

/// Maximum bytes read when parsing `[logging]` from `~/.config/owo/owo.toml` (`64 KiB`).
const MAX_OWO_TOML_BYTES: u64 = 64 * 1024;

/// Latches stderr fallback warnings when the JSONL log sink fails (`policies/logging.md` §5.1).
static SINK_ERROR_WARNED: AtomicBool = AtomicBool::new(false);

/// Resolved `[logging]` settings for OwO Speak parsed from `~/.config/owo/owo.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeakLoggingSettings {
    /// Effective config level (`logging.services.speak` > `logging.level` > `info`).
    pub level: LogLevel,
    /// Size rotation threshold in MiB (`1..=256`).
    pub max_file_mb: u64,
    /// Maximum rotated historical files retained (`1..=32`).
    pub max_rotated_files: usize,
}

impl Default for SpeakLoggingSettings {
    fn default() -> Self {
        Self {
            level: LogLevel::Info,
            max_file_mb: DEFAULT_MAX_FILE_MB,
            max_rotated_files: DEFAULT_MAX_ROTATED_FILES,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct OwoTomlRoot {
    #[serde(default)]
    logging: OwoTomlLoggingSection,
}

#[derive(Debug, Default, Deserialize)]
struct OwoTomlLoggingSection {
    level: Option<String>,
    max_file_mb: Option<u64>,
    max_rotated_files: Option<usize>,
    #[serde(default)]
    services: BTreeMap<String, String>,
}

/// Resolves the canonical shared OwO hub config path (`~/.config/owo/owo.toml`).
#[must_use]
pub fn default_owo_toml_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("owo")
            .join("owo.toml")
    })
}

/// Parses `[logging]` from `owo.toml` text, resolving `logging.services.speak` > `logging.level` > `info`.
///
/// Invalid or missing values fall back safely to canonical defaults without failing startup.
#[must_use]
pub fn parse_logging_settings_from_toml(raw: &str) -> SpeakLoggingSettings {
    let Ok(parsed) = toml::from_str::<OwoTomlRoot>(raw) else {
        return SpeakLoggingSettings::default();
    };
    let section = parsed.logging;
    let level = section
        .services
        .get(SPEAK_LOG_SERVICE)
        .and_then(|s| LogLevel::from_str(s).ok())
        .or_else(|| {
            section
                .level
                .as_deref()
                .and_then(|s| LogLevel::from_str(s).ok())
        })
        .unwrap_or(LogLevel::Info);
    let max_file_mb = section
        .max_file_mb
        .unwrap_or(DEFAULT_MAX_FILE_MB)
        .clamp(MIN_MAX_FILE_MB, MAX_MAX_FILE_MB);
    let max_rotated_files = section
        .max_rotated_files
        .unwrap_or(DEFAULT_MAX_ROTATED_FILES)
        .clamp(MIN_MAX_ROTATED_FILES, MAX_MAX_ROTATED_FILES);
    SpeakLoggingSettings {
        level,
        max_file_mb,
        max_rotated_files,
    }
}

/// Loads `[logging]` settings from `path` with a bounded read, defaulting on missing/unreadable files.
#[must_use]
pub fn load_logging_settings_from_path(path: &Path) -> SpeakLoggingSettings {
    let Ok(file) = File::open(path) else {
        return SpeakLoggingSettings::default();
    };
    let mut buf = String::new();
    if file
        .take(MAX_OWO_TOML_BYTES)
        .read_to_string(&mut buf)
        .is_err()
    {
        return SpeakLoggingSettings::default();
    }
    parse_logging_settings_from_toml(&buf)
}

/// Resolves Speak's configured [`LogLevel`] from an `owod` `StateTable` `("control", "logging")`
/// or `logging.changed` JSON payload (`services.speak` > `level`).
#[must_use]
pub fn resolve_level_from_logging_payload(payload: &Map<String, Value>) -> Option<LogLevel> {
    if let Some(svc_level) = payload
        .get("services")
        .and_then(Value::as_object)
        .and_then(|services| services.get(SPEAK_LOG_SERVICE))
        .and_then(Value::as_str)
        && let Ok(parsed) = LogLevel::from_str(svc_level)
    {
        return Some(parsed);
    }
    payload
        .get("level")
        .and_then(Value::as_str)
        .and_then(|lvl| LogLevel::from_str(lvl).ok())
}

/// Initializes the process-wide [`OwoLogger`] for service `"speak"` using `~/.config/owo/owo.toml`
/// and `OWO_LOG` precedence (`OWO_LOG` > `logging.services.speak` > `logging.level` > `info`).
///
/// Fail-safe (`RULE-025`): logs a single stderr warning if initialization fails and never panics.
pub fn init_speak_logging() {
    let settings = default_owo_toml_path()
        .map(|p| load_logging_settings_from_path(&p))
        .unwrap_or_default();
    let mut cfg = LoggerConfig::for_service(SPEAK_LOG_SERVICE)
        .with_max_file_mb(settings.max_file_mb)
        .with_max_rotated_files(settings.max_rotated_files);
    cfg.level = settings.level;
    if let Err(err) = OwoLogger::init_global(cfg) {
        warn_sink_error_once(&format!(
            "owo-speak: structured logging unavailable ({err})"
        ));
    }
}

/// Applies `level` live to the process-wide Speak logger (zero restart).
///
/// `OWO_LOG` continues to take precedence via [`OwoLogger::effective_level`].
pub fn apply_speak_log_level(level: LogLevel) {
    if let Some(logger) = OwoLogger::global() {
        apply_log_level_to(logger, level);
    }
}

/// Applies `level` live to an explicit [`OwoLogger`] and emits a `debug` `logging.reloaded` event.
pub fn apply_log_level_to(logger: &OwoLogger, level: LogLevel) {
    let previous = logger.level();
    logger.set_level(level);
    if previous != level {
        let mut fields = Map::new();
        fields.insert(
            "configured_level".to_owned(),
            Value::String(level.as_str().to_owned()),
        );
        fields.insert(
            "effective_level".to_owned(),
            Value::String(logger.effective_level().as_str().to_owned()),
        );
        emit_to_logger(
            logger,
            LogLevel::Debug,
            "speak::logging",
            "logging.reloaded",
            fields,
        );
    }
}

/// Reloads `[logging]` from `owo_toml_path` and updates the global logger level live.
pub fn reload_speak_logging_from_path(owo_toml_path: &Path) -> LogLevel {
    let settings = load_logging_settings_from_path(owo_toml_path);
    apply_speak_log_level(settings.level);
    settings.level
}

/// Reloads `[logging]` from the default `~/.config/owo/owo.toml` path.
pub fn reload_speak_logging_from_default_path() -> LogLevel {
    default_owo_toml_path()
        .map(|p| reload_speak_logging_from_path(&p))
        .unwrap_or(LogLevel::Info)
}

/// Applies Speak-specific `ADR-0002` redaction on top of [`owo_ctl::redact_fields`].
///
/// Guarantees transcripts, raw PCM audio, personal dictionary entries, snippets, clipboard
/// contents, `.owoe` vault contents, and PII/secret patterns are never emitted at any log level.
#[must_use]
pub fn redact_speak_fields(fields: Map<String, Value>) -> Map<String, Value> {
    let base = redact_fields(fields);
    redact_speak_map(base)
}

fn redact_speak_map(fields: Map<String, Value>) -> Map<String, Value> {
    fields
        .into_iter()
        .map(|(k, v)| {
            if is_speak_sensitive_key(&k) {
                (k, Value::String(REDACTED.to_owned()))
            } else {
                (k, redact_speak_value(v))
            }
        })
        .collect()
}

fn redact_speak_value(val: Value) -> Value {
    match val {
        Value::String(s) => Value::String(redact_speak_string(&s)),
        Value::Array(items) => Value::Array(items.into_iter().map(redact_speak_value).collect()),
        Value::Object(map) => Value::Object(redact_speak_map(map)),
        other => other,
    }
}

fn is_speak_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    const SPEAK_SENSITIVE_KEYS: &[&str] = &[
        "pcm",
        "audio_samples",
        "audio_bytes",
        "dictionary",
        "snippet",
        "vault",
        "owoe",
        "pasteboard",
        "utterance",
        "partial_text",
        "dictation_text",
        "decrypted",
    ];
    SPEAK_SENSITIVE_KEYS
        .iter()
        .any(|needle| lower.contains(needle))
}

fn redact_speak_string(s: &str) -> String {
    if scan_adr0002_leaks(s).is_empty() {
        s.to_owned()
    } else {
        redact_pii_and_adr0002(s)
    }
}

fn warn_sink_error_once(msg: &str) {
    if !SINK_ERROR_WARNED.swap(true, Ordering::Relaxed) {
        crate::write_stderr(format_args!("{msg}"));
    }
}

/// Emits a redacted structured log record to an explicit [`OwoLogger`].
pub fn emit_to_logger(
    logger: &OwoLogger,
    level: LogLevel,
    target: &str,
    event: &str,
    fields: Map<String, Value>,
) {
    if !logger.is_enabled(level) {
        return;
    }
    let redacted = redact_speak_fields(fields);
    if let Err(err) = logger.emit(level, target, event, LogContext::default(), redacted) {
        warn_sink_error_once(&format!(
            "owo-speak: structured log write failed ({err}); continuing without file sink"
        ));
    }
}

/// Emits a structured log record to the global Speak logger if initialized.
pub fn log_event(level: LogLevel, target: &str, event: &str, fields: Map<String, Value>) {
    if let Some(logger) = OwoLogger::global() {
        emit_to_logger(logger, level, target, event, fields);
    }
}

/// Emits a structured diagnostic message record to the global Speak logger.
pub fn log_msg(level: LogLevel, target: &str, event: &str, message: impl AsRef<str>) {
    let Some(logger) = OwoLogger::global() else {
        return;
    };
    if !logger.is_enabled(level) {
        return;
    }
    let mut fields = Map::new();
    fields.insert(
        "message".to_owned(),
        Value::String(message.as_ref().to_owned()),
    );
    emit_to_logger(logger, level, target, event, fields);
}

/// Emits a structured `error` diagnostic to `speak.jsonl`.
pub fn log_error(target: &str, event: &str, message: impl AsRef<str>) {
    log_msg(LogLevel::Error, target, event, message);
}

/// Emits a structured `warn` diagnostic to `speak.jsonl`.
pub fn log_warn(target: &str, event: &str, message: impl AsRef<str>) {
    log_msg(LogLevel::Warn, target, event, message);
}

/// Emits a structured `info` diagnostic to `speak.jsonl`.
pub fn log_info(target: &str, event: &str, message: impl AsRef<str>) {
    log_msg(LogLevel::Info, target, event, message);
}

/// Emits a structured `debug` diagnostic to `speak.jsonl`.
pub fn log_debug(target: &str, event: &str, message: impl AsRef<str>) {
    log_msg(LogLevel::Debug, target, event, message);
}
