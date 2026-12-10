//! Fail-closed, status-only disclosure state publisher for the OwO Speak virtual camera extension.
//!
//! Writes a tiny versioned JSON status file atomically (`0700` dir, `0600` file, never `/tmp`,
//! zero transcript content) and posts a lightweight macOS Darwin notification so the
//! `CMIOExtension` wakes immediately without disk polling.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use objc2_core_foundation::{CFNotificationCenter, CFString};
use owo_core::{CameraConfig, OwoError, OwoResult, atomic_write_private};
use serde::{Deserialize, Serialize};

/// Canonical camera disclosure state JSON schema version (`1`).
pub const CAMERA_STATE_SCHEMA_VERSION: u32 = 1;
/// Default filename inside `~/Library/Application Support/owo/speak/`.
pub const CAMERA_STATE_FILENAME: &str = "camera-state.json";
/// Optional environment variable overriding the camera state JSON path (primarily for tests).
pub const CAMERA_STATE_ENV_VAR: &str = "OWO_SPEAK_CAMERA_STATE_PATH";
/// Lightweight Darwin notification posted after each atomic camera state write.
pub const CAMERA_STATE_DARWIN_NOTIFICATION: &str =
    "dev.constdecimalserrno.owo-speak.camera-state-changed";
/// Default freshness TTL in milliseconds before the camera extension fails closed to clean passthrough.
pub const DEFAULT_CAMERA_STATE_TTL_MS: u64 = 5_000;
/// Default heartbeat refresh cadence in milliseconds while `Dictating` or `Recording` is active.
pub const DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS: u64 = 1_500;

/// Fail-closed virtual camera overlay disclosure state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CameraDisclosureState {
    /// Clean camera passthrough (no disclosure badge).
    #[default]
    Off,
    /// Dictation is active (`"Dictating"` badge).
    Dictating,
    /// Meeting recording is active (`"Recording"` badge; takes precedence over `Dictating`).
    Recording,
}

/// Computes the fail-closed disclosure state with strict precedence:
/// disabled (`enabled == false`) always yields [`CameraDisclosureState::Off`]; otherwise
/// `Recording > Dictating > Off`.
#[must_use]
pub const fn resolve_disclosure_state(
    enabled: bool,
    is_dictating: bool,
    is_recording: bool,
) -> CameraDisclosureState {
    if !enabled {
        CameraDisclosureState::Off
    } else if is_recording {
        CameraDisclosureState::Recording
    } else if is_dictating {
        CameraDisclosureState::Dictating
    } else {
        CameraDisclosureState::Off
    }
}

/// Versioned, status-only JSON payload written for the OwO Speak `CMIOExtension`.
///
/// Contains strictly non-transcript status metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraDisclosurePayload {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Active disclosure state (`"off"`, `"dictating"`, or `"recording"`).
    pub state: CameraDisclosureState,
    /// Wall-clock publish timestamp in Unix milliseconds.
    pub updated_unix_ms: u64,
    /// Freshness TTL in milliseconds before the extension fails closed to `"off"`.
    pub ttl_ms: u64,
    /// Publisher process ID (`std::process::id()`).
    pub pid: u32,
    /// Optional upstream physical camera `uniqueID` (`None` → auto-select default physical camera).
    pub upstream_camera_id: Option<String>,
}

/// Resolves the camera state JSON path, honoring a non-empty override path or falling back to
/// `<app_support_dir>/camera-state.json`.
#[must_use]
pub fn resolve_camera_state_path(app_support_dir: &Path, env_override: Option<&OsStr>) -> PathBuf {
    if let Some(raw) = env_override
        && !raw.is_empty()
    {
        return PathBuf::from(raw);
    }
    app_support_dir.join(CAMERA_STATE_FILENAME)
}

/// Returns the current wall-clock timestamp in Unix milliseconds, clamping to `0` if the system
/// clock precedes the Unix epoch.
#[must_use]
pub fn current_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Lightweight notification sink used to wake the `CMIOExtension` after each atomic write.
pub trait DarwinNotifier {
    /// Posts a Darwin notification by name.
    fn post(&self, name: &str);
}

/// Production macOS Darwin notification poster backed by `CFNotificationCenterGetDarwinNotifyCenter`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemDarwinNotifier;

impl DarwinNotifier for SystemDarwinNotifier {
    fn post(&self, name: &str) {
        if let Some(center) = CFNotificationCenter::darwin_notify_center() {
            let cf_name = CFString::from_str(name);
            // SAFETY: `center` is the retained process-wide Darwin notification center; Darwin
            // notifications ignore `object` and `user_info` (both NULL) and copy `cf_name`.
            unsafe {
                center.post_notification(Some(&cf_name), std::ptr::null(), None, true);
            }
        }
    }
}

/// Fail-closed atomic publisher for `camera-state.json` + Darwin wake notification.
///
/// Writes `Off` on [`Drop`] if the last published state was active (`Dictating` or `Recording`).
pub struct CameraDisclosurePublisher<N: DarwinNotifier = SystemDarwinNotifier> {
    dir: PathBuf,
    filename: PathBuf,
    notifier: N,
    last_state: Option<CameraDisclosureState>,
    last_upstream_camera_id: Option<String>,
    last_published_unix_ms: Option<u64>,
    last_failed_attempt_unix_ms: Option<u64>,
}

impl CameraDisclosurePublisher<SystemDarwinNotifier> {
    /// Creates a publisher targeting `state_path` with [`SystemDarwinNotifier`].
    ///
    /// Fails closed with [`OwoError::UnsafePath`] if `state_path` is relative, inside `/tmp`,
    /// `/private/tmp`, `/var/tmp`, or `/private/var/tmp`, contains `.`/`..`, ends with `/`, or
    /// lacks a valid parent directory and filename.
    pub fn new(state_path: PathBuf) -> OwoResult<Self> {
        Self::with_notifier(state_path, SystemDarwinNotifier)
    }
}

impl<N: DarwinNotifier> CameraDisclosurePublisher<N> {
    /// Creates a publisher targeting `state_path` with an injectable [`DarwinNotifier`].
    pub fn with_notifier(state_path: PathBuf, notifier: N) -> OwoResult<Self> {
        let (dir, filename) = split_safe_state_path(&state_path)?;
        Ok(Self {
            dir,
            filename,
            notifier,
            last_state: None,
            last_upstream_camera_id: None,
            last_published_unix_ms: None,
            last_failed_attempt_unix_ms: None,
        })
    }

    /// Synchronizes disclosure state with live config and dictation/meeting flags at `now_unix_ms`.
    ///
    /// Returns `Ok(true)` when a new payload was atomically written and notified, or `Ok(false)`
    /// when no write was needed (disabled and idle, heartbeat not yet due, or retry throttled
    /// after a recent write error).
    pub fn sync(
        &mut self,
        config: &CameraConfig,
        is_dictating: bool,
        is_recording: bool,
        now_unix_ms: u64,
    ) -> OwoResult<bool> {
        let next_state = resolve_disclosure_state(config.enabled, is_dictating, is_recording);
        let next_upstream = config
            .enabled
            .then(|| config.upstream_camera_id.clone())
            .flatten();

        if !config.enabled && self.last_state.is_none() {
            return Ok(false);
        }

        if let Some(failed_at) = self.last_failed_attempt_unix_ms
            && !interval_elapsed(failed_at, now_unix_ms, DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS)
        {
            return Ok(false);
        }

        let state_changed = self.last_state != Some(next_state);
        let upstream_changed = self.last_upstream_camera_id != next_upstream;
        let heartbeat_due = next_state != CameraDisclosureState::Off
            && self.last_published_unix_ms.is_none_or(|prev| {
                interval_elapsed(prev, now_unix_ms, DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS)
            });

        let should_write = if next_state == CameraDisclosureState::Off {
            state_changed || (config.enabled && upstream_changed)
        } else {
            state_changed || upstream_changed || heartbeat_due
        };

        if !should_write {
            return Ok(false);
        }

        match self.write_payload(next_state, next_upstream, now_unix_ms) {
            Ok(()) => {
                self.last_failed_attempt_unix_ms = None;
                Ok(true)
            }
            Err(err) => {
                self.last_failed_attempt_unix_ms = Some(now_unix_ms);
                Err(err)
            }
        }
    }

    fn publish_off(&mut self, now_unix_ms: u64) -> OwoResult<bool> {
        if !matches!(
            self.last_state,
            Some(CameraDisclosureState::Dictating | CameraDisclosureState::Recording)
        ) {
            return Ok(false);
        }
        let upstream = self.last_upstream_camera_id.clone();
        self.write_payload(CameraDisclosureState::Off, upstream, now_unix_ms)?;
        Ok(true)
    }

    fn write_payload(
        &mut self,
        state: CameraDisclosureState,
        upstream_camera_id: Option<String>,
        now_unix_ms: u64,
    ) -> OwoResult<()> {
        let payload = CameraDisclosurePayload {
            schema_version: CAMERA_STATE_SCHEMA_VERSION,
            state,
            updated_unix_ms: now_unix_ms,
            ttl_ms: DEFAULT_CAMERA_STATE_TTL_MS,
            pid: std::process::id(),
            upstream_camera_id: upstream_camera_id.clone(),
        };
        let bytes = serde_json::to_vec(&payload).map_err(|err| OwoError::InvalidDomainValue {
            field: "camera_disclosure",
            reason: format!("failed to serialize camera disclosure payload: {err}"),
        })?;
        let _ = atomic_write_private(&self.dir, &self.filename, &bytes)?;
        self.notifier.post(CAMERA_STATE_DARWIN_NOTIFICATION);
        self.last_state = Some(state);
        self.last_upstream_camera_id = upstream_camera_id;
        self.last_published_unix_ms = Some(now_unix_ms);
        Ok(())
    }
}

impl<N: DarwinNotifier> Drop for CameraDisclosurePublisher<N> {
    fn drop(&mut self) {
        if let Err(err) = self.publish_off(current_unix_ms()) {
            eprintln!("owo-macos: failed to write Off camera disclosure state on drop: {err}");
        }
    }
}

/// Returns `true` when `now_unix_ms` is at least `interval_ms` past `prev_unix_ms`, or when the
/// wall clock stepped backwards (`now_unix_ms < prev_unix_ms`) so active heartbeats never stall.
const fn interval_elapsed(prev_unix_ms: u64, now_unix_ms: u64, interval_ms: u64) -> bool {
    now_unix_ms < prev_unix_ms || now_unix_ms - prev_unix_ms >= interval_ms
}

/// Splits `state_path` into its parent directory and single normal filename, requiring an absolute
/// path outside `/tmp`, `/private/tmp`, `/var/tmp`, and `/private/var/tmp`, with no `.`/`..`
/// components and no trailing slash.
fn split_safe_state_path(state_path: &Path) -> OwoResult<(PathBuf, PathBuf)> {
    if state_path.as_os_str().is_empty() || !state_path.is_absolute() {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must be a non-empty absolute path".to_owned(),
        });
    }
    if state_path.as_os_str().as_encoded_bytes().ends_with(b"/") {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not end with `/`".to_owned(),
        });
    }
    const FORBIDDEN_TMP_PREFIXES: &[&str] =
        &["/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp"];
    if FORBIDDEN_TMP_PREFIXES
        .iter()
        .any(|prefix| state_path.starts_with(prefix))
    {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not reside in a shared temp directory".to_owned(),
        });
    }
    if state_path
        .as_os_str()
        .as_encoded_bytes()
        .split(|&b| b == b'/')
        .any(|seg| seg == b"." || seg == b"..")
    {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not contain `.` or `..`".to_owned(),
        });
    }
    let parent = state_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| OwoError::UnsafePath {
            reason: "camera state path must include a parent directory".to_owned(),
        })?;
    let file_name = state_path.file_name().ok_or_else(|| OwoError::UnsafePath {
        reason: "camera state path must include a filename".to_owned(),
    })?;
    Ok((parent.to_path_buf(), PathBuf::from(file_name)))
}
