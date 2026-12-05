//! "Open Settings…" for `OwO Speak.app`, which has no native settings window.
//!
//! Opens `owo-ui://speak/` inside OwO Mux when Mux is live, otherwise writes the offline
//! `ui_webview` bundle (`0600`) and opens it in the default browser. The bundle's trigger
//! choices come back as `owo-speak://` URLs carrying a per-process token, so Speak never opens
//! a TCP socket.

use std::fs;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use owo_core::{atomic_write_private, ensure_private_dir};
use owo_macos::TriggerKey;

use crate::commands::{AppEnv, DoctorBackendStatus};
use crate::error::{AppError, AppResult};
use crate::ui_webview::{SpeakWebViewSnapshot, render_speak_webview_html};

/// Prefix of every settings write-back URL handled by the `owo-speak` URL scheme.
pub const SETTINGS_URL_PREFIX: &str = "owo-speak://settings/set?";
/// Hex length of the per-process settings token (`128` bits).
pub const SETTINGS_TOKEN_HEX_LEN: usize = 32;
/// Upper bound on accepted settings URL length.
const MAX_SETTINGS_URL_BYTES: usize = 256;
/// OwO Mux control socket, relative to `$HOME` (matches `owo-mux` `DEFAULT_CONTROL_SOCKET_RELATIVE_PATH`).
const MUX_CONTROL_SOCKET_RELATIVE_PATH: &str = "Library/Application Support/owo-mux/control.sock";
/// Trusted `owo-mux` install locations relative to `$HOME`; `$PATH` is never consulted.
const TRUSTED_HOME_MUX_BINS: [&str; 2] = [".local/bin/owo-mux", ".cargo/bin/owo-mux"];
/// Trusted Homebrew `owo-mux` location.
const TRUSTED_HOMEBREW_MUX_BIN: &str = "/opt/homebrew/bin/owo-mux";
/// How long `owo-mux ctl ui open` may take before falling back to the browser.
const MUX_OPEN_TIMEOUT: Duration = Duration::from_secs(2);
/// Poll interval while waiting on `owo-mux ctl ui open`.
const MUX_OPEN_POLL: Duration = Duration::from_millis(15);

/// Where "Open Settings…" renders the local config web app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsTarget {
    /// OwO Mux is live: open `owo-ui://speak/` via this trusted `owo-mux` binary.
    Mux(PathBuf),
    /// Offline bundle in the default browser.
    Browser,
}

/// Stable URL/config slug for `trigger` (`fn`, `right-option`, `cmd-o`).
#[must_use]
pub const fn trigger_slug(trigger: TriggerKey) -> &'static str {
    match trigger {
        TriggerKey::Fn => "fn",
        TriggerKey::RightOption => "right-option",
        TriggerKey::CommandO => "cmd-o",
    }
}

/// Builds the `owo-speak://` URL that sets `hotkeys.dictation_shortcut` to `trigger`.
#[must_use]
pub fn settings_url(trigger: TriggerKey, token: &str) -> String {
    format!(
        "{SETTINGS_URL_PREFIX}dictation_shortcut={}&token={token}",
        trigger_slug(trigger)
    )
}

/// Validates a settings URL against `expected_token` and returns the requested dictation trigger.
///
/// Fails closed on any unknown/duplicate parameter, unsupported value, oversize URL, or token
/// mismatch, so a web page without the token cannot change settings.
pub fn parse_settings_url(url: &str, expected_token: &str) -> AppResult<TriggerKey> {
    let reject = |message: &str| AppError::Config {
        context: "owo-speak:// settings url",
        message: message.to_owned(),
    };
    if url.len() > MAX_SETTINGS_URL_BYTES {
        return Err(reject("url too long"));
    }
    if expected_token.len() != SETTINGS_TOKEN_HEX_LEN {
        return Err(reject("settings token unavailable"));
    }
    let query = url
        .strip_prefix(SETTINGS_URL_PREFIX)
        .ok_or_else(|| reject("unsupported url"))?;
    let mut shortcut = None;
    let mut token = None;
    for pair in query.split('&') {
        match pair.split_once('=') {
            Some(("dictation_shortcut", value)) if shortcut.is_none() => shortcut = Some(value),
            Some(("token", value)) if token.is_none() => token = Some(value),
            _ => return Err(reject("unexpected or duplicate parameter")),
        }
    }
    let token = token.ok_or_else(|| reject("missing token"))?;
    if !crate::mcp::ct_eq_bytes(token.as_bytes(), expected_token.as_bytes()) {
        return Err(reject("token mismatch"));
    }
    [
        TriggerKey::Fn,
        TriggerKey::RightOption,
        TriggerKey::CommandO,
    ]
    .into_iter()
    .find(|t| Some(trigger_slug(*t)) == shortcut)
    .ok_or_else(|| reject("unsupported dictation_shortcut"))
}

/// Generates a fresh 32-hex settings token from the OS CSPRNG.
pub fn new_settings_token() -> AppResult<String> {
    let mut bytes = [0_u8; SETTINGS_TOKEN_HEX_LEN / 2];
    getrandom::fill(&mut bytes).map_err(|err| AppError::Config {
        context: "settings token",
        message: format!("OS CSPRNG unavailable: {err}"),
    })?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Picks OwO Mux when its control socket is live and a trusted `owo-mux` binary exists.
#[must_use]
pub fn resolve_settings_target(home: &Path) -> SettingsTarget {
    let mux_live = fs::symlink_metadata(home.join(MUX_CONTROL_SOCKET_RELATIVE_PATH))
        .is_ok_and(|m| m.file_type().is_socket());
    match trusted_mux_bin(home) {
        Some(bin) if mux_live => SettingsTarget::Mux(bin),
        _ => SettingsTarget::Browser,
    }
}

/// First existing trusted `owo-mux` binary (`~/.local/bin`, `~/.cargo/bin`, Homebrew).
fn trusted_mux_bin(home: &Path) -> Option<PathBuf> {
    TRUSTED_HOME_MUX_BINS
        .iter()
        .map(|rel| home.join(rel))
        .chain(std::iter::once(PathBuf::from(TRUSTED_HOMEBREW_MUX_BIN)))
        .find(|p| p.is_file())
}

/// Asks OwO Mux to open `owo-ui://speak/`; `Ok(false)` means Mux refused or timed out.
pub fn open_in_mux(mux_bin: &Path) -> AppResult<bool> {
    let io_err = |source| AppError::Io {
        context: "running owo-mux ctl ui open",
        source,
    };
    let mut child = Command::new(mux_bin)
        .args(["ctl", "ui", "open", "--surface", "speak"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(io_err)?;
    let deadline = Instant::now() + MUX_OPEN_TIMEOUT;
    loop {
        if let Some(status) = child.try_wait().map_err(io_err)? {
            return Ok(status.success());
        }
        if Instant::now() >= deadline {
            child.kill().map_err(io_err)?;
            child.wait().map_err(io_err)?;
            return Ok(false);
        }
        std::thread::sleep(MUX_OPEN_POLL);
    }
}

/// Path of the offline settings bundle under `app_support_dir`.
#[must_use]
pub fn settings_bundle_path(app_support_dir: &Path) -> PathBuf {
    app_support_dir.join("ui").join("settings.html")
}

/// Atomically writes `html` to [`settings_bundle_path`] (`0700` dir, `0600` file).
pub fn write_settings_bundle(app_support_dir: &Path, html: &str) -> AppResult<PathBuf> {
    let dir = ensure_private_dir(&app_support_dir.join("ui"))?;
    Ok(atomic_write_private(
        &dir,
        Path::new("settings.html"),
        html.as_bytes(),
    )?)
}

/// Opens `path` in the default browser via LaunchServices.
pub fn open_in_browser(path: &Path) -> AppResult<()> {
    let status = Command::new("/usr/bin/open")
        .arg(path)
        .status()
        .map_err(|source| AppError::Io {
            context: "opening settings bundle in browser",
            source,
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(AppError::Config {
            context: "open settings bundle",
            message: format!("/usr/bin/open exited with {status}"),
        })
    }
}

/// "Open Settings…": OwO Mux when live, else the offline bundle in the default browser.
///
/// Blocking (Keychain reads, child process); call off the main thread.
/// `live` is `owo-ui`'s current backend status, shown instead of re-probing models in-process.
pub fn open_settings(
    token: Option<String>,
    notice: Option<String>,
    live: Option<DoctorBackendStatus>,
) -> AppResult<()> {
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| AppError::Config {
            context: "open settings",
            message: "HOME is not set".to_owned(),
        })?;
    if let SettingsTarget::Mux(bin) = resolve_settings_target(&home) {
        match open_in_mux(&bin) {
            Ok(true) => return Ok(()),
            Ok(false) => eprintln!("owo-ui: OwO Mux did not open owo-ui://speak/; using browser"),
            Err(err) => eprintln!("owo-ui: OwO Mux unreachable ({err}); using browser"),
        }
    }
    let env = AppEnv::production()?;
    let mut snapshot = SpeakWebViewSnapshot::collect(&env, None, None, live.as_ref())?;
    snapshot.settings_token = token;
    snapshot.notice = notice;
    // Never persist decrypted vault contents: this page is written without an explicit export.
    snapshot.dictionary.clear();
    snapshot.snippet_triggers.clear();
    snapshot.transcripts.clear();
    let path = write_settings_bundle(
        &env.paths.app_support_dir,
        &render_speak_webview_html(&snapshot),
    )?;
    open_in_browser(&path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";

    /// Scratch root under the cargo target dir (never `/tmp`).
    fn scratch(label: &str) -> PathBuf {
        std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
                manifest
                    .parent()
                    .and_then(Path::parent)
                    .unwrap_or(manifest)
                    .join("target")
            })
            .join(format!("owo-82-{label}-{}", std::process::id()))
    }

    #[test]
    fn settings_url_round_trips_every_trigger() -> AppResult<()> {
        for trigger in [
            TriggerKey::Fn,
            TriggerKey::RightOption,
            TriggerKey::CommandO,
        ] {
            assert_eq!(
                parse_settings_url(&settings_url(trigger, TOKEN), TOKEN)?,
                trigger
            );
        }
        let reordered = format!("{SETTINGS_URL_PREFIX}token={TOKEN}&dictation_shortcut=cmd-o");
        assert_eq!(parse_settings_url(&reordered, TOKEN)?, TriggerKey::CommandO);
        Ok(())
    }

    #[test]
    fn settings_url_fails_closed_on_bad_input() {
        let other = "ffffffffffffffffffffffffffffffff";
        let bad = [
            settings_url(TriggerKey::Fn, other),
            format!("{SETTINGS_URL_PREFIX}dictation_shortcut=fn"),
            format!("{SETTINGS_URL_PREFIX}dictation_shortcut=space&token={TOKEN}"),
            format!("{SETTINGS_URL_PREFIX}dictation_shortcut=fn&token={TOKEN}&x=1"),
            format!(
                "{SETTINGS_URL_PREFIX}dictation_shortcut=fn&dictation_shortcut=cmd-o&token={TOKEN}"
            ),
            format!("owo-speak://settings/purge?token={TOKEN}"),
            format!("https://example.invalid/?dictation_shortcut=fn&token={TOKEN}"),
            format!("{}&token={TOKEN}", settings_url(TriggerKey::Fn, TOKEN)),
            format!("{}{}", settings_url(TriggerKey::Fn, TOKEN), "a".repeat(300)),
        ];
        for url in &bad {
            assert!(parse_settings_url(url, TOKEN).is_err(), "accepted {url}");
        }
        assert!(parse_settings_url(&settings_url(TriggerKey::Fn, ""), "").is_err());
    }

    #[test]
    fn settings_token_is_32_lowercase_hex_and_fresh() -> AppResult<()> {
        let a = new_settings_token()?;
        let b = new_settings_token()?;
        assert_eq!(a.len(), SETTINGS_TOKEN_HEX_LEN);
        assert!(
            a.bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_ne!(a, b);
        Ok(())
    }

    #[test]
    fn settings_target_needs_live_mux_socket_and_trusted_bin() -> AppResult<()> {
        let home = scratch("target");
        let io = |source| AppError::Io {
            context: "settings target test",
            source,
        };
        let sock_path = home.join(MUX_CONTROL_SOCKET_RELATIVE_PATH);
        let bin = home.join(TRUSTED_HOME_MUX_BINS[0]);
        for p in [&sock_path, &bin] {
            fs::create_dir_all(p.parent().unwrap_or(&home)).map_err(io)?;
        }
        fs::write(&bin, b"").map_err(io)?;
        assert_eq!(trusted_mux_bin(&home), Some(bin));
        assert_eq!(resolve_settings_target(&home), SettingsTarget::Browser);

        // A regular file where the socket should be is not a live Mux.
        fs::write(&sock_path, b"").map_err(io)?;
        assert_eq!(resolve_settings_target(&home), SettingsTarget::Browser);
        fs::remove_dir_all(&home).map_err(io)?;
        Ok(())
    }

    #[test]
    fn settings_bundle_is_written_0600_in_0700_dir() -> AppResult<()> {
        use std::os::unix::fs::PermissionsExt;
        let root = scratch("bundle");
        let io = |source| AppError::Io {
            context: "settings bundle test",
            source,
        };
        fs::create_dir_all(&root).map_err(io)?;
        let written = write_settings_bundle(&root, "<!DOCTYPE html>")?;
        let file_mode = fs::metadata(&written).map_err(io)?.permissions().mode() & 0o777;
        let dir_mode = fs::metadata(root.join("ui"))
            .map_err(io)?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!((file_mode, dir_mode), (0o600, 0o700));
        assert_eq!(fs::read_to_string(&written).map_err(io)?, "<!DOCTYPE html>");
        fs::remove_dir_all(&root).map_err(io)?;
        Ok(())
    }
}
