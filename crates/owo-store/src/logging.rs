//! Structured `owo_ctl::logging` helper for `owo-store` (`~/Library/Logs/OwO/speak.jsonl`).

use std::sync::atomic::{AtomicBool, Ordering};

use owo_ctl::{LogLevel, OwoLogger};
use serde_json::{Map, Value};

/// Emits a `warn` record for `owo-store`.
pub(crate) fn warn(event: &str, msg: impl AsRef<str>) {
    emit(LogLevel::Warn, event, msg);
}

/// Emits an `error` record for `owo-store`.
pub(crate) fn error(event: &str, msg: impl AsRef<str>) {
    emit(LogLevel::Error, event, msg);
}

/// Emits a structured log record for `owo-store` to the global `OwoLogger` if initialized.
pub(crate) fn emit(level: LogLevel, event: &str, message: impl AsRef<str>) {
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
    if let Err(err) = logger.log(level, "speak::store::control_socket", event, fields) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("owo-store: structured log write failed ({err})");
        }
    }
}
