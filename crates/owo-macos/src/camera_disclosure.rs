//! Fail-closed, status-only disclosure state publisher for the OwO Speak virtual camera extension.
//!
//! Writes a tiny versioned JSON status file atomically (`0700` dir, `0600` file, never `/tmp`,
//! zero transcript content) and posts a lightweight macOS Darwin notification so the
//! `CMIOExtension` wakes immediately without disk polling.

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use objc2_core_foundation::{CFNotificationCenter, CFString};
use owo_core::{CameraConfig, OwoError, OwoResult, StagedPrivateFile};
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
    ttl_ms: u64,
    heartbeat_interval_ms: u64,
    pid: u32,
    notifier: N,
    last_state: Option<CameraDisclosureState>,
    last_upstream_camera_id: Option<String>,
    last_published_unix_ms: Option<u64>,
}

impl CameraDisclosurePublisher<SystemDarwinNotifier> {
    /// Creates a publisher targeting `state_path` with [`SystemDarwinNotifier`].
    ///
    /// Fails closed with [`OwoError::UnsafePath`] if `state_path` is inside `/tmp` or
    /// `/private/tmp`, or lacks a valid parent directory and single normal filename.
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
            ttl_ms: DEFAULT_CAMERA_STATE_TTL_MS,
            heartbeat_interval_ms: DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS,
            pid: std::process::id(),
            notifier,
            last_state: None,
            last_upstream_camera_id: None,
            last_published_unix_ms: None,
        })
    }

    /// Synchronizes disclosure state with live config and dictation/meeting flags at `now_unix_ms`.
    ///
    /// Returns `Ok(true)` when a new payload was atomically written and notified, or `Ok(false)`
    /// when no write was needed (disabled and already idle, or heartbeat not yet due).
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

        let state_changed = self.last_state != Some(next_state);
        let upstream_changed = self.last_upstream_camera_id != next_upstream;
        let heartbeat_due = next_state != CameraDisclosureState::Off
            && self
                .last_published_unix_ms
                .is_none_or(|prev| now_unix_ms.saturating_sub(prev) >= self.heartbeat_interval_ms);

        let should_write = if next_state == CameraDisclosureState::Off {
            state_changed || (config.enabled && upstream_changed)
        } else {
            state_changed || upstream_changed || heartbeat_due
        };

        if !should_write {
            return Ok(false);
        }

        self.write_payload(next_state, next_upstream, now_unix_ms)?;
        Ok(true)
    }

    /// Writes fail-closed [`CameraDisclosureState::Off`] if an active state was previously published.
    pub fn publish_off(&mut self, now_unix_ms: u64) -> OwoResult<bool> {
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
            ttl_ms: self.ttl_ms,
            pid: self.pid,
            upstream_camera_id: upstream_camera_id.clone(),
        };
        let bytes = serde_json::to_vec(&payload).map_err(|err| OwoError::InvalidDomainValue {
            field: "camera_disclosure",
            reason: format!("failed to serialize camera disclosure payload: {err}"),
        })?;
        let staged = StagedPrivateFile::create(&self.dir)?;
        let _ = staged.commit(&self.filename, &bytes)?;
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

/// Splits `state_path` into its parent directory and single normal filename, rejecting `/tmp`,
/// `/private/tmp`, traversal components, or missing filenames.
fn split_safe_state_path(state_path: &Path) -> OwoResult<(PathBuf, PathBuf)> {
    if state_path.as_os_str().is_empty() {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not be empty".to_owned(),
        });
    }
    if state_path.starts_with("/tmp") || state_path.starts_with("/private/tmp") {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not reside in /tmp or /private/tmp".to_owned(),
        });
    }
    if state_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(OwoError::UnsafePath {
            reason: "camera state path must not contain `..`".to_owned(),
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
