//! Headless settings launcher for `OwO Speak.app` (`.owo-spec/products/owo-control.md` §3a).
//!
//! Opens settings strictly through `owo ui speak --detach`. When `owo` is absent, posts a macOS
//! notification with the Homebrew install command and falls back to no UI or private transport.

use std::ffi::{CString, OsStr};
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use owo_core::{atomic_write_private, ensure_private_dir};

use crate::error::{AppError, AppResult};

/// Canonical Homebrew install command shown when `owo` is not installed.
pub const OWO_INSTALL_COMMAND: &str = "brew install OwO-Workshop/owo/owo";
/// Canonical `owo ui` surface name for OwO Speak.
pub const OWO_UI_SURFACE: &str = "speak";
/// Canonical `owo ui` deep-link surface for live Meeting Mode transcripts.
pub const OWO_UI_MEETING_SURFACE: &str = "speak/meeting";
/// Marker file written (`0600`) inside `app_support_dir` after the first interactive launch.
const FIRST_RUN_MARKER: &str = ".first-run-complete";
/// Static AppleScript posting a macOS notification when `owo` is absent (zero untrusted input).
const MISSING_OWO_NOTIFICATION_SCRIPT: &str = "display notification \"Install OwO Control: brew install OwO-Workshop/owo/owo\" with title \"OwO Speak\" subtitle \"owo CLI not found\"";

/// Result of attempting to open the headless `speak` settings surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsLaunchOutcome {
    /// Launched `<bin> ui speak --detach`.
    Launched(PathBuf),
    /// `owo` was not found; posted the macOS install-command notification instead.
    NotifiedMissingOwo,
}

/// Returns `true` when `path` is an existing regular file, not world-writable, and executable
/// by the effective UID (`X_OK`).
fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || (meta.permissions().mode() & 0o002) != 0 {
        return false;
    }
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `cpath` is a NUL-terminated path passed to POSIX `access(2)` with `X_OK`.
    unsafe { libc::access(cpath.as_ptr(), libc::X_OK) == 0 }
}

/// Standard macOS install directories checked after `PATH` (Finder/Spotlight launches `.app`
/// bundles with a minimal `PATH` that omits Homebrew and user bin directories).
#[must_use]
pub fn default_owo_fallback_dirs(home: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = home {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join(".cargo/bin"));
    }
    dirs
}

/// Locates the `owo` executable by searching absolute `path_env` entries first, then `fallback_dirs`.
#[must_use]
pub fn resolve_owo_bin(path_env: Option<&OsStr>, fallback_dirs: &[PathBuf]) -> Option<PathBuf> {
    let path_candidates = path_env
        .into_iter()
        .flat_map(std::env::split_paths)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join("owo"));
    let fallback_candidates = fallback_dirs
        .iter()
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join("owo"));
    path_candidates
        .chain(fallback_candidates)
        .find(|candidate| is_executable_file(candidate))
}

/// Invokes `<owo_bin> ui <surface> --detach` directly without a shell.
pub fn launch_owo_ui_surface(owo_bin: &Path, surface: &str) -> AppResult<()> {
    let status = Command::new(owo_bin)
        .args(["ui", surface, "--detach"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|source| AppError::Io {
            context: "spawning owo ui --detach",
            source,
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(AppError::Config {
            context: "owo ui --detach",
            message: format!("{} ui {surface} exited with {status}", owo_bin.display()),
        })
    }
}

/// Invokes `<owo_bin> ui speak --detach` directly without a shell.
pub fn launch_owo_ui_speak(owo_bin: &Path) -> AppResult<()> {
    launch_owo_ui_surface(owo_bin, OWO_UI_SURFACE)
}

/// Posts a macOS notification with [`OWO_INSTALL_COMMAND`] when `owo` is absent.
pub fn notify_missing_owo_cli() -> AppResult<()> {
    let status = Command::new("/usr/bin/osascript")
        .args(["-e", MISSING_OWO_NOTIFICATION_SCRIPT])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|source| AppError::Io {
            context: "posting missing-owo macOS notification",
            source,
        })?;
    if status.success() {
        Ok(())
    } else {
        Err(AppError::Config {
            context: "missing-owo notification",
            message: format!("/usr/bin/osascript exited with {status}"),
        })
    }
}

/// Opens `owo ui speak --detach` if `owo` is present, or invokes `notify_missing` with
/// [`OWO_INSTALL_COMMAND`] when absent.
pub fn open_settings_surface_with<F, N>(
    path_env: Option<&OsStr>,
    fallback_dirs: &[PathBuf],
    launch: F,
    notify_missing: N,
) -> AppResult<SettingsLaunchOutcome>
where
    F: FnOnce(&Path) -> AppResult<()>,
    N: FnOnce(&str) -> AppResult<()>,
{
    if let Some(owo_bin) = resolve_owo_bin(path_env, fallback_dirs) {
        launch(&owo_bin)?;
        Ok(SettingsLaunchOutcome::Launched(owo_bin))
    } else {
        notify_missing(OWO_INSTALL_COMMAND)?;
        Ok(SettingsLaunchOutcome::NotifiedMissingOwo)
    }
}

/// Production entry point: opens `owo ui speak --detach` or posts the missing-`owo` notification.
///
/// Blocking (spawns a child process); call off the AppKit main thread.
pub fn open_settings_surface() -> AppResult<SettingsLaunchOutcome> {
    let path_env = std::env::var_os("PATH");
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    let fallback_dirs = default_owo_fallback_dirs(home.as_deref());
    open_settings_surface_with(
        path_env.as_deref(),
        &fallback_dirs,
        launch_owo_ui_speak,
        |_| notify_missing_owo_cli(),
    )
}

/// Opens `owo ui speak/meeting --detach` if `owo` is present; returns `Ok(None)` without
/// blocking or raising a notification when `owo` is absent.
pub fn open_meeting_surface_with<F>(
    path_env: Option<&OsStr>,
    fallback_dirs: &[PathBuf],
    launch: F,
) -> AppResult<Option<PathBuf>>
where
    F: FnOnce(&Path) -> AppResult<()>,
{
    let Some(owo_bin) = resolve_owo_bin(path_env, fallback_dirs) else {
        return Ok(None);
    };
    launch(&owo_bin)?;
    Ok(Some(owo_bin))
}

/// Production entry point: opens `owo ui speak/meeting --detach` if `owo` is installed, or
/// returns `Ok(None)` gracefully when absent.
///
/// Blocking (spawns a child process); call off the AppKit main thread.
pub fn open_meeting_surface() -> AppResult<Option<PathBuf>> {
    let path_env = std::env::var_os("PATH");
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    let fallback_dirs = default_owo_fallback_dirs(home.as_deref());
    open_meeting_surface_with(path_env.as_deref(), &fallback_dirs, |bin| {
        launch_owo_ui_surface(bin, OWO_UI_MEETING_SURFACE)
    })
}

/// Returns `true` when the daemon was started as a login item (must not auto-open settings).
#[must_use]
pub fn is_login_item_launch(args: &[String], login_item_env: Option<&str>) -> bool {
    let flag_set = args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--login-item" | "--background"));
    let env_set = login_item_env.is_some_and(|val| {
        matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    });
    flag_set || env_set
}

/// Records the first interactive launch under `app_support_dir` (`0600` in `0700` dir) and
/// returns `true` only on that first run. Login-item autostart always returns `Ok(false)`.
pub fn should_open_settings_on_first_run(
    app_support_dir: &Path,
    is_login_item: bool,
) -> AppResult<bool> {
    if is_login_item {
        return Ok(false);
    }
    let marker = app_support_dir.join(FIRST_RUN_MARKER);
    if marker.exists() {
        return Ok(false);
    }
    let dir = ensure_private_dir(app_support_dir)?;
    atomic_write_private(&dir, Path::new(FIRST_RUN_MARKER), b"1\n")?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            .join(format!("owo-98-{label}-{}", std::process::id()))
    }

    fn write_executable(path: &Path) -> AppResult<()> {
        let io = |source| AppError::Io {
            context: "writing test executable",
            source,
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(io)?;
        }
        fs::write(path, b"#!/bin/sh\nexit 0\n").map_err(io)?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).map_err(io)?;
        Ok(())
    }

    #[test]
    fn resolve_owo_bin_prefers_path_and_ignores_non_executable_files() -> AppResult<()> {
        let root = scratch("resolve");
        let io = |source| AppError::Io {
            context: "resolve test",
            source,
        };
        if root.exists() {
            fs::remove_dir_all(&root).map_err(io)?;
        }
        let non_exec_dir = root.join("non-exec");
        let path_dir = root.join("path-bin");
        let fallback_dir = root.join("fallback-bin");
        fs::create_dir_all(&non_exec_dir).map_err(io)?;
        fs::write(non_exec_dir.join("owo"), b"not executable").map_err(io)?;
        fs::set_permissions(non_exec_dir.join("owo"), fs::Permissions::from_mode(0o644))
            .map_err(io)?;
        write_executable(&path_dir.join("owo"))?;
        write_executable(&fallback_dir.join("owo"))?;

        let joined =
            std::env::join_paths([&non_exec_dir, &path_dir]).map_err(|err| AppError::Config {
                context: "join_paths",
                message: err.to_string(),
            })?;
        assert_eq!(
            resolve_owo_bin(
                Some(joined.as_os_str()),
                std::slice::from_ref(&fallback_dir)
            ),
            Some(path_dir.join("owo"))
        );
        assert_eq!(
            resolve_owo_bin(
                Some(non_exec_dir.as_os_str()),
                std::slice::from_ref(&fallback_dir)
            ),
            Some(fallback_dir.join("owo"))
        );
        assert_eq!(resolve_owo_bin(Some(non_exec_dir.as_os_str()), &[]), None);

        // Relative PATH entries and world-writable binaries are rejected fail-closed.
        let world_writable_dir = root.join("world-writable");
        write_executable(&world_writable_dir.join("owo"))?;
        fs::set_permissions(
            world_writable_dir.join("owo"),
            fs::Permissions::from_mode(0o777),
        )
        .map_err(io)?;
        assert_eq!(
            resolve_owo_bin(Some(world_writable_dir.as_os_str()), &[]),
            None
        );
        assert_eq!(
            resolve_owo_bin(Some(OsStr::new(".:relative/bin")), &[]),
            None
        );

        fs::remove_dir_all(&root).map_err(io)?;
        Ok(())
    }

    #[test]
    fn open_settings_surface_launches_when_owo_present_and_notifies_when_absent() -> AppResult<()> {
        let root = scratch("launch");
        let io = |source| AppError::Io {
            context: "launch test",
            source,
        };
        if root.exists() {
            fs::remove_dir_all(&root).map_err(io)?;
        }
        let bin_dir = root.join("bin");
        let expected_bin = bin_dir.join("owo");
        write_executable(&expected_bin)?;

        let mut launched = None;
        let mut notified = None;
        let outcome = open_settings_surface_with(
            Some(bin_dir.as_os_str()),
            &[],
            |bin| {
                launched = Some(bin.to_path_buf());
                Ok(())
            },
            |cmd| {
                notified = Some(cmd.to_owned());
                Ok(())
            },
        )?;
        assert_eq!(
            outcome,
            SettingsLaunchOutcome::Launched(expected_bin.clone())
        );
        assert_eq!(launched, Some(expected_bin));
        assert_eq!(notified, None);

        let empty_dir = root.join("empty");
        fs::create_dir_all(&empty_dir).map_err(io)?;
        let mut launched_absent = false;
        let mut notified_cmd = None;
        let absent_outcome = open_settings_surface_with(
            Some(empty_dir.as_os_str()),
            &[],
            |_| {
                launched_absent = true;
                Ok(())
            },
            |cmd| {
                notified_cmd = Some(cmd.to_owned());
                Ok(())
            },
        )?;
        assert_eq!(absent_outcome, SettingsLaunchOutcome::NotifiedMissingOwo);
        assert!(!launched_absent);
        assert_eq!(notified_cmd.as_deref(), Some(OWO_INSTALL_COMMAND));
        assert!(MISSING_OWO_NOTIFICATION_SCRIPT.contains(OWO_INSTALL_COMMAND));

        fs::remove_dir_all(&root).map_err(io)?;
        Ok(())
    }

    #[test]
    fn first_run_opens_once_and_login_item_opens_nothing() -> AppResult<()> {
        let root = scratch("first-run");
        let io = |source| AppError::Io {
            context: "first-run test",
            source,
        };
        if root.exists() {
            fs::remove_dir_all(&root).map_err(io)?;
        }
        fs::create_dir_all(&root).map_err(io)?;
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).map_err(io)?;

        assert!(is_login_item_launch(&["--login-item".to_owned()], None));
        assert!(is_login_item_launch(&["--background".to_owned()], None));
        assert!(is_login_item_launch(&[], Some("1")));
        assert!(!is_login_item_launch(&[], None));

        // Login-item autostart never opens settings and does not consume first-run state.
        assert!(!should_open_settings_on_first_run(&root, true)?);
        assert!(should_open_settings_on_first_run(&root, false)?);
        assert!(!should_open_settings_on_first_run(&root, false)?);

        let mode = fs::metadata(root.join(FIRST_RUN_MARKER))
            .map_err(io)?
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        fs::remove_dir_all(&root).map_err(io)?;
        Ok(())
    }

    #[test]
    fn open_meeting_surface_launches_when_present_and_ignores_missing_owo() -> AppResult<()> {
        let root = scratch("meeting-launch");
        let io = |source| AppError::Io {
            context: "meeting launch test",
            source,
        };
        if root.exists() {
            fs::remove_dir_all(&root).map_err(io)?;
        }
        let bin_dir = root.join("bin");
        let expected_bin = bin_dir.join("owo");
        write_executable(&expected_bin)?;

        let mut launched = None;
        let present = open_meeting_surface_with(Some(bin_dir.as_os_str()), &[], |bin| {
            launched = Some(bin.to_path_buf());
            Ok(())
        })?;
        assert_eq!(present, Some(expected_bin.clone()));
        assert_eq!(launched, Some(expected_bin));
        assert_eq!(OWO_UI_MEETING_SURFACE, "speak/meeting");

        let empty_dir = root.join("empty");
        fs::create_dir_all(&empty_dir).map_err(io)?;
        let mut called_when_absent = false;
        let absent = open_meeting_surface_with(Some(empty_dir.as_os_str()), &[], |_| {
            called_when_absent = true;
            Ok(())
        })?;
        assert_eq!(absent, None);
        assert!(!called_when_absent);

        fs::remove_dir_all(&root).map_err(io)?;
        Ok(())
    }
}
