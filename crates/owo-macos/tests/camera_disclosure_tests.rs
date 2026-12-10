//! TDD integration tests for `owo_macos::camera_disclosure`.

use std::collections::BTreeSet;
use std::fs::{self, Permissions};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use owo_core::{CameraConfig, OwoError, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE};
use owo_macos::{
    CAMERA_STATE_DARWIN_NOTIFICATION, CAMERA_STATE_FILENAME, CAMERA_STATE_SCHEMA_VERSION,
    CameraDisclosurePayload, CameraDisclosurePublisher, CameraDisclosureState,
    DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS, DEFAULT_CAMERA_STATE_TTL_MS, DarwinNotifier,
    SystemDarwinNotifier, resolve_camera_state_path, resolve_disclosure_state,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&base)?;
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = base.join(format!("owo-cam-{label}-{pid}-{id}"));
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        fs::set_permissions(&path, Permissions::from_mode(PRIVATE_DIR_MODE))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::set_permissions(&self.path, Permissions::from_mode(PRIVATE_DIR_MODE))
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("owo-macos test: failed to restore permissions: {err}");
        }
        if let Err(err) = fs::remove_dir_all(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!("owo-macos test: failed to remove test dir: {err}");
        }
    }
}

#[derive(Clone, Default)]
struct RecordingNotifier {
    events: Arc<Mutex<Vec<String>>>,
}

impl RecordingNotifier {
    fn take(&self) -> Vec<String> {
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

impl DarwinNotifier for RecordingNotifier {
    fn post(&self, name: &str) {
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(name.to_owned());
    }
}

fn read_payload(
    path: &Path,
) -> Result<(serde_json::Value, CameraDisclosurePayload), Box<dyn std::error::Error>> {
    let raw = fs::read(path)?;
    let value: serde_json::Value = serde_json::from_slice(&raw)?;
    let payload: CameraDisclosurePayload = serde_json::from_slice(&raw)?;
    Ok((value, payload))
}

#[test]
fn resolve_disclosure_state_enforces_precedence_and_fail_closed_disabled() {
    assert_eq!(
        resolve_disclosure_state(false, false, false),
        CameraDisclosureState::Off
    );
    assert_eq!(
        resolve_disclosure_state(false, true, false),
        CameraDisclosureState::Off
    );
    assert_eq!(
        resolve_disclosure_state(false, false, true),
        CameraDisclosureState::Off
    );
    assert_eq!(
        resolve_disclosure_state(false, true, true),
        CameraDisclosureState::Off
    );

    assert_eq!(
        resolve_disclosure_state(true, false, false),
        CameraDisclosureState::Off
    );
    assert_eq!(
        resolve_disclosure_state(true, true, false),
        CameraDisclosureState::Dictating
    );
    assert_eq!(
        resolve_disclosure_state(true, false, true),
        CameraDisclosureState::Recording
    );
    assert_eq!(
        resolve_disclosure_state(true, true, true),
        CameraDisclosureState::Recording
    );
}

#[test]
fn publisher_writes_exact_schema_0700_0600_atomic_and_notifies()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("schema")?;
    let nested_dir = dir.path().join("speak");
    let state_path = nested_dir.join("camera-state.json");
    let notifier = RecordingNotifier::default();

    let mut publisher =
        CameraDisclosurePublisher::with_notifier(state_path.clone(), notifier.clone())?;

    let disabled = CameraConfig::default();
    assert!(!publisher.sync(&disabled, true, true, 1_000)?);
    assert!(!state_path.exists());
    assert!(notifier.take().is_empty());

    let enabled = CameraConfig {
        enabled: true,
        upstream_camera_id: Some("0x1420000005ac8514".to_owned()),
    };

    assert!(publisher.sync(&enabled, true, false, 10_000)?);
    assert_eq!(
        notifier.take(),
        vec![CAMERA_STATE_DARWIN_NOTIFICATION.to_owned()]
    );

    let dir_mode = fs::metadata(&nested_dir)?.permissions().mode() & 0o7777;
    assert_eq!(dir_mode, PRIVATE_DIR_MODE);
    let file_mode = fs::metadata(&state_path)?.permissions().mode() & 0o7777;
    assert_eq!(file_mode, PRIVATE_FILE_MODE);

    let (val, payload) = read_payload(&state_path)?;
    let keys: BTreeSet<String> = val
        .as_object()
        .ok_or("payload must be a JSON object")?
        .keys()
        .cloned()
        .collect();
    let expected_keys: BTreeSet<String> = [
        "schema_version",
        "state",
        "updated_unix_ms",
        "ttl_ms",
        "pid",
        "upstream_camera_id",
    ]
    .into_iter()
    .map(ToOwned::to_owned)
    .collect();
    assert_eq!(keys, expected_keys);
    assert_eq!(val["state"], "dictating");
    assert_eq!(payload.schema_version, CAMERA_STATE_SCHEMA_VERSION);
    assert_eq!(payload.state, CameraDisclosureState::Dictating);
    assert_eq!(payload.updated_unix_ms, 10_000);
    assert_eq!(payload.ttl_ms, DEFAULT_CAMERA_STATE_TTL_MS);
    assert_eq!(payload.pid, std::process::id());
    assert_eq!(
        payload.upstream_camera_id.as_deref(),
        Some("0x1420000005ac8514")
    );

    assert!(publisher.sync(&enabled, true, true, 10_100)?);
    let (val, payload) = read_payload(&state_path)?;
    assert_eq!(val["state"], "recording");
    assert_eq!(payload.state, CameraDisclosureState::Recording);
    assert_eq!(
        notifier.take(),
        vec![CAMERA_STATE_DARWIN_NOTIFICATION.to_owned()]
    );

    assert!(publisher.sync(&enabled, false, false, 10_200)?);
    let (val, payload) = read_payload(&state_path)?;
    assert_eq!(val["state"], "off");
    assert_eq!(payload.state, CameraDisclosureState::Off);
    assert_eq!(
        notifier.take(),
        vec![CAMERA_STATE_DARWIN_NOTIFICATION.to_owned()]
    );

    let leftover_temps = fs::read_dir(&nested_dir)?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(".owo-tmp-"))
        .count();
    assert_eq!(leftover_temps, 0);
    Ok(())
}

#[test]
fn publisher_refreshes_heartbeat_while_active_and_stops_when_off()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("heartbeat")?;
    let state_path = dir.path().join("camera-state.json");
    let notifier = RecordingNotifier::default();
    let mut publisher =
        CameraDisclosurePublisher::with_notifier(state_path.clone(), notifier.clone())?;
    let cfg = CameraConfig {
        enabled: true,
        upstream_camera_id: None,
    };

    assert!(publisher.sync(&cfg, true, false, 10_000)?);
    assert_eq!(notifier.take().len(), 1);

    assert!(!publisher.sync(
        &cfg,
        true,
        false,
        10_000 + DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS - 1
    )?);
    assert!(notifier.take().is_empty());

    let heartbeat_ts = 10_000 + DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS;
    assert!(publisher.sync(&cfg, true, false, heartbeat_ts)?);
    assert_eq!(notifier.take().len(), 1);
    let (_, payload) = read_payload(&state_path)?;
    assert_eq!(payload.updated_unix_ms, heartbeat_ts);
    assert_eq!(payload.upstream_camera_id, None);

    assert!(publisher.sync(&cfg, true, false, heartbeat_ts - 500)?);
    assert_eq!(notifier.take().len(), 1);
    let (_, backstep_payload) = read_payload(&state_path)?;
    assert_eq!(backstep_payload.updated_unix_ms, heartbeat_ts - 500);

    assert!(publisher.sync(&cfg, false, false, heartbeat_ts + 200)?);
    assert_eq!(notifier.take().len(), 1);
    assert!(!publisher.sync(&cfg, false, false, heartbeat_ts + 10_000)?);
    assert!(notifier.take().is_empty());
    Ok(())
}

#[test]
fn publisher_disabling_config_fails_closed_to_off() -> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("disable")?;
    let state_path = dir.path().join("camera-state.json");
    let notifier = RecordingNotifier::default();
    let mut publisher =
        CameraDisclosurePublisher::with_notifier(state_path.clone(), notifier.clone())?;

    let enabled = CameraConfig {
        enabled: true,
        upstream_camera_id: Some("cam-1".to_owned()),
    };
    assert!(publisher.sync(&enabled, false, true, 5_000)?);
    let _ = notifier.take();

    let disabled = CameraConfig::default();
    assert!(publisher.sync(&disabled, false, true, 5_100)?);
    let (_, payload) = read_payload(&state_path)?;
    assert_eq!(payload.state, CameraDisclosureState::Off);
    assert_eq!(payload.upstream_camera_id, None);
    assert_eq!(
        notifier.take(),
        vec![CAMERA_STATE_DARWIN_NOTIFICATION.to_owned()]
    );
    Ok(())
}

#[test]
fn publisher_drop_writes_off_when_active() -> Result<(), Box<dyn std::error::Error>> {
    let dir = TestDir::new("drop")?;
    let state_path = dir.path().join("camera-state.json");
    let notifier = RecordingNotifier::default();
    let cfg = CameraConfig {
        enabled: true,
        upstream_camera_id: None,
    };

    {
        let mut publisher =
            CameraDisclosurePublisher::with_notifier(state_path.clone(), notifier.clone())?;
        assert!(publisher.sync(&cfg, false, true, 20_000)?);
        let (_, payload) = read_payload(&state_path)?;
        assert_eq!(payload.state, CameraDisclosureState::Recording);
        let _ = notifier.take();
    }

    let (_, payload) = read_payload(&state_path)?;
    assert_eq!(payload.state, CameraDisclosureState::Off);
    assert_eq!(
        notifier.take(),
        vec![CAMERA_STATE_DARWIN_NOTIFICATION.to_owned()]
    );
    Ok(())
}

#[test]
fn publisher_rejects_symlink_target_and_tmp_paths() -> Result<(), Box<dyn std::error::Error>> {
    for bad in [
        "/tmp/camera-state.json",
        "/private/tmp/camera-state.json",
        "/var/tmp/camera-state.json",
        "/private/var/tmp/camera-state.json",
        "relative/camera-state.json",
        "/opt/owo/camera-state.json/",
        "/opt/owo/./camera-state.json",
        "/",
    ] {
        assert!(matches!(
            CameraDisclosurePublisher::with_notifier(
                PathBuf::from(bad),
                RecordingNotifier::default(),
            ),
            Err(OwoError::UnsafePath { .. })
        ));
    }

    let dir = TestDir::new("symlink")?;
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, b"untouched")?;
    let state_path = dir.path().join("camera-state.json");
    symlink(&victim, &state_path)?;

    let mut publisher =
        CameraDisclosurePublisher::with_notifier(state_path, RecordingNotifier::default())?;
    let cfg = CameraConfig {
        enabled: true,
        upstream_camera_id: None,
    };
    let Err(err) = publisher.sync(&cfg, true, false, 30_000) else {
        return Err("symlink target must be rejected".into());
    };
    assert!(matches!(err, OwoError::SymlinkRejected { .. }));
    assert!(!publisher.sync(&cfg, true, false, 30_100)?);
    assert!(matches!(
        publisher.sync(
            &cfg,
            true,
            false,
            30_000 + DEFAULT_CAMERA_HEARTBEAT_INTERVAL_MS
        ),
        Err(OwoError::SymlinkRejected { .. })
    ));
    assert_eq!(fs::read(&victim)?, b"untouched");
    Ok(())
}

#[test]
fn resolve_camera_state_path_uses_default_or_non_empty_override() {
    let support = Path::new("/opt/owo-test/speak");
    assert_eq!(
        resolve_camera_state_path(support, None),
        support.join(CAMERA_STATE_FILENAME)
    );
    assert_eq!(
        resolve_camera_state_path(support, Some(std::ffi::OsStr::new(""))),
        support.join(CAMERA_STATE_FILENAME)
    );
    assert_eq!(
        resolve_camera_state_path(
            support,
            Some(std::ffi::OsStr::new("/custom/camera-state.json"))
        ),
        PathBuf::from("/custom/camera-state.json")
    );
}

#[test]
fn system_darwin_notifier_posts_without_error() {
    SystemDarwinNotifier.post(CAMERA_STATE_DARWIN_NOTIFICATION);
}
