//! Structured `owo_ctl::logging` helper for `owo-store` (`~/Library/Logs/OwO/speak.jsonl`).

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

use owo_ctl::{LogLevel, OwoLogger, REDACTED};
use serde_json::{Map, Value};

/// Emits a `warn` record for `owo-store`.
pub(crate) fn warn(event: &str, msg: impl AsRef<str>) {
    emit(LogLevel::Warn, event, msg);
}

/// Emits an `error` record for `owo-store`.
pub(crate) fn error(event: &str, msg: impl AsRef<str>) {
    emit(LogLevel::Error, event, msg);
}

/// Scrubs `/Users/<name>/...` and `/Volumes/<name>/...` segments per `ADR-0002`.
fn scrub_user_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some((idx, prefix)) = ["/Users/", "/Volumes/"]
        .iter()
        .filter_map(|p| rest.find(p).map(|i| (i, *p)))
        .min_by_key(|(i, _)| *i)
    {
        out.push_str(&rest[..idx]);
        out.push_str(REDACTED);
        let after = &rest[idx + prefix.len()..];
        let end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | ',' | ';'))
            .unwrap_or(after.len());
        rest = &after[end..];
    }
    out.push_str(rest);
    out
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
        Value::String(scrub_user_paths(message.as_ref())),
    );
    if let Err(err) = logger.log(level, "speak::store::control_socket", event, fields) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            let mut stderr = std::io::stderr().lock();
            if stderr
                .write_fmt(format_args!(
                    "owo-store: structured log write failed ({err})\n"
                ))
                .is_err()
            {
                // Broken pipe or closed stderr is intentionally ignored (RULE-025).
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_user_paths_redacts_home_and_volume_paths() {
        let user_path = [
            "/",
            "Users",
            "/alice/Library/Application Support/owo/control.sock",
        ]
        .concat();
        let vol_path = ["/", "Volumes", "/External/vault/record.owoe"].concat();
        let msg = format!("failed to open {user_path} and {vol_path}; retrying");
        let scrubbed = scrub_user_paths(&msg);
        assert!(!scrubbed.contains("alice"));
        assert!(!scrubbed.contains("External"));
        assert!(scrubbed.contains(REDACTED));
        assert!(scrubbed.ends_with("; retrying"));
    }
}
