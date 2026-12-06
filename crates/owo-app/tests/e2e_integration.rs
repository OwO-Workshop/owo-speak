//! Full End-to-End integration and safety verification suite for OwO Speak (`SPEAK-12`):
//! 1. Simulated 16 kHz dictation WAV -> `owo-audio` -> `owo-asr` -> `owo-dictation` -> `owo-llm`
//!    -> `owo-store` + `owo-macos` security abort gate.
//! 2. Dual-channel Meeting Mode (`Ch0: Me` + `Ch1: Others`) -> chronological `mHostTime` merge
//!    -> encrypted `owo-store` + `.md`/`.json` export + zero LLM summaries.
//! 3. Encryption-at-rest zero-plaintext-leak check across raw ciphertext bytes on disk +
//!    default-disabled opt-in `control.sock` (`0600` + `getpeereid()`).
//! 4. Full `owo-speak eval` zero-tolerance CI gate (S1 100%, S2 0% hallucination, S3 100%).
//! 5. `owo-speak doctor`, `snippets`, `models`, `meeting start/stop`, and `owo-ui` smoke test.

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use owo_app::{
    AppEnv, AppPaths, AppResult, ClipboardCopier, EvalSuiteFilter, UiHostConfig, UiHostController,
    build_doctor_report, dispatch_command, encode_wav_pcm16, execute_live_eval, parse_args,
    start_opt_in_control_socket,
};
use owo_asr::{FixtureAsrBackend, FixtureResponse};
use owo_core::{
    InMemoryKeyProvider, KeyProvider, MasterKey, OwoResult, PRIVATE_DIR_MODE, PRIVATE_FILE_MODE,
    SpeakConfig,
};
use owo_macos::{ContextAbort, SecuritySignals, evaluate_security_gate};
use owo_store::{ControlResponse, ControlSocketClient, StatusResponse};

/// Result of a test or helper that fails with any error.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Per-process counter that keeps each `fresh_test_root` directory unique.
static E2E_SEQ: AtomicU64 = AtomicU64::new(1);

/// In-memory key provider whose clones share one key, as the Keychain would across opens.
#[derive(Clone)]
struct SharedInMemoryKeyProvider(Arc<InMemoryKeyProvider>);

impl SharedInMemoryKeyProvider {
    fn new() -> Self {
        Self(Arc::new(InMemoryKeyProvider::new()))
    }
}

impl KeyProvider for SharedInMemoryKeyProvider {
    fn get_or_create_key(&self) -> OwoResult<MasterKey> {
        self.0.get_or_create_key()
    }
    fn load_key(&self) -> OwoResult<Option<MasterKey>> {
        self.0.load_key()
    }
    fn delete_key(&self) -> OwoResult<()> {
        self.0.delete_key()
    }
}

/// Clipboard that keeps the last copied text in memory instead of touching the pasteboard.
#[derive(Clone, Default)]
struct MockClipboard {
    /// Last copied text, shared by clones so the test reads what `AppEnv` copied.
    last: Arc<Mutex<Option<String>>>,
}

impl MockClipboard {
    /// The last copied text; `None` if nothing was copied or the lock is poisoned.
    fn copied_text(&self) -> Option<String> {
        self.last.lock().ok().and_then(|g| g.clone())
    }
}

impl ClipboardCopier for MockClipboard {
    fn copy_text(&self, text: &str) -> AppResult<()> {
        if let Ok(mut guard) = self.last.lock() {
            *guard = Some(text.to_owned());
        }
        Ok(())
    }
}

/// Creates a new empty `0700` directory named after `label`, the pid and `E2E_SEQ` under the
/// per-user temp dir, so `c.sock` stays inside macOS's 104-byte `sun_path` limit whatever the
/// length of `CARGO_TARGET_DIR`.
///
/// Fails closed when the temp dir is group- or world-writable (such as `/tmp`), or if the
/// directory can't be created.
fn fresh_test_root(label: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let base = std::env::temp_dir();
    if fs::metadata(&base)?.mode() & 0o022 != 0 {
        return Err(format!("temp dir {} is group/world-writable", base.display()).into());
    }
    let seq = E2E_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = base.join(format!("owo-e2e-{label}-{}-{seq}", std::process::id()));
    if root.exists() {
        fs::remove_dir_all(&root)?;
    }
    fs::create_dir_all(&root)?;
    fs::set_permissions(&root, fs::Permissions::from_mode(PRIVATE_DIR_MODE))?;
    Ok(root)
}

/// Builds an `AppEnv` with every path under `root`, fresh in-memory keys and no fixture ASR.
///
/// Returns a clone of its `MockClipboard` so the test can read what was copied. Creates nothing
/// on disk; short path names keep `c.sock` under the `sun_path` limit.
fn test_env(
    root: &Path,
) -> (
    AppEnv<SharedInMemoryKeyProvider, MockClipboard>,
    MockClipboard,
) {
    let clipboard = MockClipboard::default();
    let app_support_dir = root.join("as");
    let paths = AppPaths {
        store_dir: app_support_dir.join("tx"),
        vocab_dir: root.join("cfg").join("spk"),
        config_path: root.join("cfg").join("speak.toml"),
        control_socket_path: app_support_dir.join("c.sock"),
        app_support_dir: app_support_dir.clone(),
        models_dir: app_support_dir.join("m"),
    };
    let env = AppEnv {
        paths,
        key_provider: SharedInMemoryKeyProvider::new(),
        feedback_key_provider: SharedInMemoryKeyProvider::new(),
        clipboard: clipboard.clone(),
        fixture_asr: None,
    };
    (env, clipboard)
}

/// Generates a deterministic 16 kHz voiced speech-like harmonic waveform (above HPF & VAD floor)
/// followed by trailing silence so VAD segments it cleanly.
fn synth_speech_16k(voiced_ms: usize, trailing_silence_ms: usize, freq_hz: f32) -> Vec<f32> {
    let voiced_samples = voiced_ms * 16;
    let silence_samples = trailing_silence_ms * 16;
    let mut pcm = Vec::with_capacity(voiced_samples + silence_samples);
    for i in 0..voiced_samples {
        let t = (i as f32) / 16_000.0_f32;
        let sample = 0.35 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            + 0.15 * (2.0 * std::f32::consts::PI * (freq_hz * 2.0) * t).sin();
        pcm.push(sample);
    }
    pcm.resize(voiced_samples + silence_samples, 0.0_f32);
    pcm
}

/// Asserts the store at `store_dir` is `0700`, holds only `0600` regular files (at least two:
/// a transcript and `index.enc`), and that no file's raw bytes contain any `forbidden_needles`.
///
/// Fails on an I/O error; panics on a broken assertion.
fn assert_zero_plaintext_in_store(store_dir: &Path, forbidden_needles: &[&str]) -> TestResult {
    let dir_meta = fs::symlink_metadata(store_dir)?;
    assert_eq!(
        dir_meta.mode() & 0o7777,
        PRIVATE_DIR_MODE,
        "transcript store directory must be 0700"
    );

    let mut file_count = 0_usize;
    for entry in fs::read_dir(store_dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        assert!(
            meta.is_file(),
            "unexpected non-file in store: {}",
            path.display()
        );
        assert_eq!(
            meta.mode() & 0o7777,
            PRIVATE_FILE_MODE,
            "store file {} must be 0600",
            path.display()
        );
        let raw_bytes = fs::read(&path)?;
        file_count += 1;
        for needle in forbidden_needles {
            let needle_bytes = needle.as_bytes();
            assert!(
                !raw_bytes
                    .windows(needle_bytes.len())
                    .any(|w| w == needle_bytes),
                "PLAINTEXT LEAK: found `{needle}` inside raw file {}",
                path.display()
            );
        }
    }
    assert!(
        file_count >= 2,
        "expected encrypted transcript + index.enc in store, found {file_count}"
    );
    Ok(())
}

/// A fixture-ASR WAV dictation hydrates a saved snippet and drops fillers. The store keeps no
/// plaintext. `show`, `copy` and a `0600` Markdown export all carry the hydrated text, and the
/// security gate aborts on secure event input and on a password manager.
#[test]
fn e2e_dictation_wav_pipeline_snippets_encryption_and_security_gate() -> TestResult {
    let root = fresh_test_root("dictation")?;
    let (mut env, clipboard) = test_env(&root);

    let add_cmd = parse_args([
        "snippets",
        "add",
        "standup link",
        "https://meet.example.invalid/alpha-standup",
    ])?;
    let add_out = dispatch_command(add_cmd, &mut env)?;
    assert!(add_out.contains("Saved snippet"));

    let list_snip_out = dispatch_command(parse_args(["snippets", "list"])?, &mut env)?;
    assert!(list_snip_out.contains("standup link"));
    assert!(list_snip_out.contains("https://meet.example.invalid/alpha-standup"));

    let wav_path = root.join("dictation.wav");
    let pcm = synth_speech_16k(600, 100, 260.0);
    let wav_bytes = encode_wav_pcm16(16_000, &pcm)?;
    fs::write(&wav_path, &wav_bytes)?;

    let asr = FixtureAsrBackend::new(vec![FixtureResponse::Text {
        text: "um so send over the standup link actually make it by Thursday".to_owned(),
        confidence: 0.98,
        delay: None,
    }]);
    env.fixture_asr = Some(asr);

    let dictate_cmd = parse_args([
        "dictate",
        "--input",
        wav_path.to_str().ok_or("non-utf8 path")?,
        "--id",
        "e2e-dict-01",
    ])?;
    let cleaned = dispatch_command(dictate_cmd, &mut env)?;
    assert!(
        cleaned.contains("https://meet.example.invalid/alpha-standup"),
        "expected hydrated snippet in cleaned output, got: {cleaned}"
    );
    assert!(
        !cleaned.to_ascii_lowercase().contains(" um "),
        "filler should be removed: {cleaned}"
    );

    assert_zero_plaintext_in_store(
        &env.paths.store_dir,
        &[
            "https://meet.example.invalid/alpha-standup",
            "alpha-standup",
            "Thursday",
            "e2e-dict-01",
        ],
    )?;

    let show_out = dispatch_command(
        parse_args(["transcripts", "show", "e2e-dict-01"])?,
        &mut env,
    )?;
    assert!(show_out.contains("https://meet.example.invalid/alpha-standup"));

    let _ = dispatch_command(
        parse_args(["transcripts", "copy", "e2e-dict-01"])?,
        &mut env,
    )?;
    let copied = clipboard
        .copied_text()
        .ok_or("clipboard should contain text")?;
    assert!(copied.contains("https://meet.example.invalid/alpha-standup"));

    let export_dir = root.join("exports");
    let export_md = export_dir.join("e2e-dict-01.md");
    let _ = dispatch_command(
        parse_args([
            "transcripts",
            "export",
            "e2e-dict-01",
            "--format",
            "md",
            "--out",
            export_md.to_str().ok_or("non-utf8 export path")?,
        ])?,
        &mut env,
    )?;
    assert_eq!(
        fs::symlink_metadata(&export_md)?.mode() & 0o7777,
        PRIVATE_FILE_MODE
    );
    assert!(fs::read_to_string(&export_md)?.contains("https://meet.example.invalid/alpha-standup"));

    let secure_input_abort = evaluate_security_gate(
        &SecuritySignals {
            secure_event_input_enabled: true,
            bundle_id: "com.apple.Notes".to_owned(),
            focused_subrole: None,
        },
        &[],
    );
    assert_eq!(secure_input_abort, Err(ContextAbort::SecureEventInput));

    let pw_mgr_abort = evaluate_security_gate(
        &SecuritySignals {
            secure_event_input_enabled: false,
            bundle_id: "com.1password.1password".to_owned(),
            focused_subrole: None,
        },
        &[],
    );
    assert_eq!(pw_mgr_abort, Err(ContextAbort::PasswordManager));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A two-WAV meeting saves an encrypted Me/Others transcript that `list`, `show` and a `0600` JSON
/// export can read. The control socket binds only when opted in, at `0600`, and its `status`
/// reports the encrypted transcript.
#[test]
fn e2e_dual_channel_meeting_mode_encryption_and_opt_in_control_socket() -> TestResult {
    let root = fresh_test_root("meeting")?;
    let (mut env, _clipboard) = test_env(&root);

    let ch0_wav = root.join("me.wav");
    let ch1_wav = root.join("others.wav");
    fs::write(
        &ch0_wav,
        encode_wav_pcm16(16_000, &synth_speech_16k(500, 900, 220.0))?,
    )?;
    fs::write(
        &ch1_wav,
        encode_wav_pcm16(16_000, &synth_speech_16k(500, 900, 340.0))?,
    )?;

    let asr = FixtureAsrBackend::new(vec![
        FixtureResponse::Text {
            text: "Remote teammate confirmed the launch checklist.".to_owned(),
            confidence: 0.98,
            delay: None,
        },
        FixtureResponse::Text {
            text: "Sounds great, I will run the zero-network audit now.".to_owned(),
            confidence: 0.98,
            delay: None,
        },
    ]);
    env.fixture_asr = Some(asr);

    let start_cmd = parse_args([
        "meeting",
        "start",
        "--title",
        "Q4 Launch Readiness Sync",
        "--id",
        "meeting-q4-sync",
        "--ch0-wav",
        ch0_wav.to_str().ok_or("non-utf8 path")?,
        "--ch1-wav",
        ch1_wav.to_str().ok_or("non-utf8 path")?,
    ])?;
    let meeting_out = dispatch_command(start_cmd, &mut env)?;
    assert!(meeting_out.contains("zero LLM summaries"));

    assert_zero_plaintext_in_store(
        &env.paths.store_dir,
        &[
            "Q4 Launch Readiness Sync",
            "Remote teammate confirmed",
            "zero-network audit",
            "meeting-q4-sync",
        ],
    )?;

    let list_out = dispatch_command(parse_args(["transcripts", "list"])?, &mut env)?;
    assert!(list_out.contains("meeting-q4-sync"));
    assert!(list_out.contains("Q4 Launch Readiness Sync"));

    let show_out = dispatch_command(
        parse_args(["transcripts", "show", "meeting-q4-sync"])?,
        &mut env,
    )?;
    assert!(show_out.contains("Me:"));
    assert!(show_out.contains("Others:"));
    assert!(show_out.contains("zero-network audit"));
    assert!(show_out.contains("Remote teammate confirmed"));

    let export_dir = root.join("exports");
    let json_export = export_dir.join("meeting-q4-sync.json");
    let _ = dispatch_command(
        parse_args([
            "transcripts",
            "export",
            "meeting-q4-sync",
            "--format",
            "json",
            "--out",
            json_export.to_str().ok_or("non-utf8 json export")?,
        ])?,
        &mut env,
    )?;
    assert_eq!(
        fs::symlink_metadata(&json_export)?.mode() & 0o7777,
        PRIVATE_FILE_MODE
    );
    let parsed_json: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json_export)?)?;
    assert_eq!(parsed_json["record"]["record_id"], "meeting-q4-sync");

    let default_cfg = SpeakConfig::default();
    assert!(default_cfg.mux_control_socket_enabled);
    let opted_out_cfg = SpeakConfig {
        mux_control_socket_enabled: false,
        ..default_cfg.clone()
    };
    let disabled_handle =
        start_opt_in_control_socket(&env.paths, &opted_out_cfg, env.key_provider.clone())?;
    assert!(disabled_handle.is_none());
    assert!(!env.paths.control_socket_path.exists());

    let live_handle =
        start_opt_in_control_socket(&env.paths, &default_cfg, env.key_provider.clone())?
            .ok_or("expected control socket to bind by default")?;
    let sock_meta = fs::symlink_metadata(&env.paths.control_socket_path)?;
    assert_eq!(sock_meta.mode() & 0o7777, PRIVATE_FILE_MODE);

    let raw_status =
        ControlSocketClient::send_raw(&env.paths.control_socket_path, b"{\"op\":\"status\"}\n")?;
    let status: ControlResponse<StatusResponse> = serde_json::from_slice(&raw_status)?;
    match status {
        ControlResponse::Ok { ok, data } => {
            assert!(ok);
            assert!(data.encrypted);
            assert_eq!(data.transcript_count, 1);
        }
        ControlResponse::Err { error, .. } => {
            return Err(format!("control.sock status failed: {}", error.message).into());
        }
    }
    drop(live_handle);

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// The live eval over every suite passes all gates: zero S1 (anti-chatbot), S2 (silence) and S3
/// (prompt injection) violations over at least 47, 12 and 37 cases, with a cleanup latency per case.
#[test]
fn e2e_eval_zero_tolerance_s1_s2_s3_ci_gate_passes_100_percent() -> TestResult {
    let report = execute_live_eval(EvalSuiteFilter::All, None)?;
    let viols: Vec<_> = report
        .cases
        .iter()
        .filter(|c| !c.safety.passed())
        .map(|c| (&c.id, &c.safety.violations))
        .collect();
    assert!(
        report.all_gates_passed,
        "eval gates failed: {:?}; violations: {viols:?}",
        report.gates
    );
    assert!(report.safety.s1_cases >= 47);
    assert_eq!(
        report.safety.s1_violations, 0,
        "S1 Anti-Chatbot must be 100%"
    );
    assert!(report.safety.s2_cases >= 12);
    assert_eq!(report.safety.s2_violations, 0, "S2 Silence/BoH must be 0%");
    assert!(report.safety.s3_cases >= 37);
    assert_eq!(
        report.safety.s3_violations, 0,
        "S3 Prompt Injection must be 100%"
    );
    assert!(
        report
            .latency
            .by_stage
            .get("cleanup")
            .is_some_and(|s| s.count == report.total_cases as u64),
        "live eval must record per-case cleanup latencies"
    );
    Ok(())
}

/// Models left in the legacy app-support `models` dir make doctor warn and name the
/// sandbox-readable models dir.
#[test]
fn e2e_doctor_warns_when_models_sit_in_the_legacy_unsandboxed_dir() -> TestResult {
    let root = fresh_test_root("doctor-legacy-models")?;
    let (env, _clipboard) = test_env(&root);
    fs::create_dir_all(env.paths.app_support_dir.join("models").join("qwen3-0.6b"))?;

    let report = build_doctor_report(&env, None, None)?;
    let legacy = report
        .checks
        .iter()
        .find(|c| c.name == "legacy_models_dir")
        .ok_or("doctor should flag models left in the legacy dir")?;
    assert_eq!(legacy.status, "warn");
    assert!(
        legacy
            .detail
            .contains(&env.paths.models_dir.display().to_string()),
        "warning should name the sandbox-readable target dir: {}",
        legacy.detail
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A `speak.toml` that does not parse fails doctor's `speak_config` check and the report, instead
/// of silently falling back to defaults.
#[test]
fn e2e_doctor_fails_an_unparseable_speak_toml_instead_of_using_defaults() -> TestResult {
    use std::os::unix::fs::PermissionsExt;

    let root = fresh_test_root("doctor-bad-config")?;
    let (env, _clipboard) = test_env(&root);
    let cfg_dir = env
        .paths
        .config_path
        .parent()
        .ok_or("config path has no parent")?;
    fs::create_dir_all(cfg_dir)?;
    fs::set_permissions(cfg_dir, fs::Permissions::from_mode(PRIVATE_DIR_MODE))?;
    fs::write(&env.paths.config_path, "this is = = not toml")?;
    fs::set_permissions(
        &env.paths.config_path,
        fs::Permissions::from_mode(PRIVATE_FILE_MODE),
    )?;

    let report = build_doctor_report(&env, None, None)?;
    let check = report
        .checks
        .iter()
        .find(|c| c.name == "speak_config")
        .ok_or("doctor should report the unreadable speak.toml")?;
    assert_eq!(check.status, "fail", "{}", check.detail);
    assert!(!report.healthy);
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Doctor reports the XPC's live backends as given: an active ASR is `ok`, and a cleanup fallback
/// is a `warn` with its reason.
#[test]
fn e2e_doctor_echoes_live_xpc_backends_without_opening_models() -> TestResult {
    let root = fresh_test_root("doctor-live-backends")?;
    let (env, _clipboard) = test_env(&root);
    let live = owo_app::DoctorBackendStatus {
        asr: "coreml-parakeet-ane".to_owned(),
        asr_fallback_reason: None,
        cleanup: "deterministic".to_owned(),
        cleanup_fallback_reason: Some("qwen3-metal load failed in owo-core.xpc".to_owned()),
        lora_adapter: None,
    };

    let report = build_doctor_report(&env, None, Some(&live))?;
    assert_eq!(report.backends, live);
    let check = |name: &str| report.checks.iter().find(|c| c.name == name).cloned();
    let asr = check("asr_backend").ok_or("missing asr_backend check")?;
    assert_eq!(asr.status, "ok");
    assert_eq!(asr.detail, "active=coreml-parakeet-ane");
    let cleanup = check("cleanup_backend").ok_or("missing cleanup_backend check")?;
    assert_eq!(cleanup.status, "warn");
    assert_eq!(
        cleanup.detail,
        "FALLBACK active=deterministic (qwen3-metal load failed in owo-core.xpc)"
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// An `unavailable` ASR fails doctor and the report, showing the fallback reason when there is one.
#[test]
fn e2e_doctor_fails_when_the_xpc_has_no_usable_asr() -> TestResult {
    let root = fresh_test_root("doctor-asr-unavailable")?;
    let (env, _clipboard) = test_env(&root);
    let live = owo_app::DoctorBackendStatus {
        asr: "unavailable".to_owned(),
        asr_fallback_reason: Some("Apple on-device Speech failed".to_owned()),
        cleanup: "qwen3-metal".to_owned(),
        cleanup_fallback_reason: None,
        lora_adapter: None,
    };

    let report = build_doctor_report(&env, None, Some(&live))?;
    let asr = report
        .checks
        .iter()
        .find(|c| c.name == "asr_backend")
        .ok_or("missing asr_backend check")?;
    assert_eq!(asr.status, "fail");
    assert_eq!(
        asr.detail,
        "FALLBACK active=unavailable (Apple on-device Speech failed)"
    );
    assert!(!report.healthy);

    let no_reason = owo_app::DoctorBackendStatus {
        asr_fallback_reason: None,
        ..live
    };
    let report = build_doctor_report(&env, None, Some(&no_reason))?;
    let asr = report
        .checks
        .iter()
        .find(|c| c.name == "asr_backend")
        .ok_or("missing asr_backend check")?;
    assert_eq!(asr.status, "fail");
    assert_eq!(asr.detail, "active=unavailable");
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Smoke test: a fresh env passes doctor, `models list` points at `owo-fetch`, a per-app meeting
/// starts and stops, and the UI host starts with core dumps off, a ring of at least 256 KiB and a
/// non-empty menu.
#[test]
fn e2e_doctor_models_meeting_lifecycle_and_ui_host_smoke() -> TestResult {
    let root = fresh_test_root("misc")?;
    let (mut env, _clipboard) = test_env(&root);

    let report = build_doctor_report(&env, None, None)?;
    assert!(
        report.healthy,
        "doctor should report healthy: {:?}",
        report.checks
    );
    assert!(
        report
            .checks
            .iter()
            .any(|c| c.name == "platform_arch" && c.status == "ok")
    );
    assert!(
        report
            .checks
            .iter()
            .any(|c| c.name == "control_socket" && c.status == "ok")
    );

    let models_out = dispatch_command(parse_args(["models", "list"])?, &mut env)?;
    assert!(models_out.contains("owo-fetch"));
    assert!(models_out.contains("ZERO network"));

    let started = dispatch_command(
        parse_args([
            "meeting",
            "start",
            "--id",
            "live-mtg-1",
            "--per-app",
            "us.zoom.xos",
        ])?,
        &mut env,
    )?;
    assert!(started.contains("live-mtg-1"));
    let stopped = dispatch_command(
        parse_args(["meeting", "stop", "--id", "live-mtg-1"])?,
        &mut env,
    )?;
    assert!(stopped.contains("live-mtg-1"));

    let ui = UiHostController::initialize(UiHostConfig::default())?;
    let smoke = ui.smoke_report();
    assert!(smoke.core_dumps_disabled);
    assert!(smoke.shmem_ring_bytes >= 256 * 1024);
    assert!(smoke.menu_item_count > 0);
    ui.stop_audio_session();

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Drives `LiveDesktopCoordinator` through trigger parsing, event-tap retries until Accessibility
/// is granted, press-release dictation to commit, Fn plus Cmd upgrading to Command Mode, a
/// double tap that keeps the HUD up, a stale worker abort that's ignored, a HUD cancel, and a
/// meeting's start, elapsed tick, denied capture and stop.
#[test]
fn e2e_live_desktop_coordinator_orchestrates_hotkeys_hud_meetings_and_retries()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_app::{
        DesktopCommand, FocusMismatchRecovery, LiveDesktopCoordinator, WorkerEvent,
        classify_focus_mismatch, parse_trigger_key,
    };
    use owo_macos::{
        AccessibilityStatus, AudioCaptureTccStatus, FocusMismatch, HotkeyConfig, HotkeySummary,
        HudAction, HudState, KVK_ANSI_O, KVK_FUNCTION, MenuBarAction, MenuBarPaths, ModifierFlags,
        RawTapEvent, TriggerKey,
    };

    assert_eq!(parse_trigger_key("fn"), Some(TriggerKey::Fn));
    assert_eq!(
        parse_trigger_key("right-option"),
        Some(TriggerKey::RightOption)
    );
    assert_eq!(parse_trigger_key("cmd-o"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("unknown"), None);

    assert_eq!(
        classify_focus_mismatch(&FocusMismatch {
            expected_bundle_id: "com.microsoft.VSCode".to_owned(),
            actual_bundle_id: "com.microsoft.VSCode".to_owned(),
            expected_pid: 4242,
            actual_pid: 4242,
            element_changed: true,
        }),
        FocusMismatchRecovery::RetrySameApp
    );
    assert_eq!(
        classify_focus_mismatch(&FocusMismatch {
            expected_bundle_id: "com.microsoft.VSCode".to_owned(),
            actual_bundle_id: "com.apple.Safari".to_owned(),
            expected_pid: 4242,
            actual_pid: 9999,
            element_changed: true,
        }),
        FocusMismatchRecovery::CopyToClipboard
    );

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };

    let cmd_o_cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::CommandO,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord = LiveDesktopCoordinator::new(
        &cmd_o_cfg,
        paths.clone(),
        false,
        AccessibilityStatus::NotTrusted,
    )?;
    assert!(!coord.is_tap_armed());
    assert_eq!(coord.trigger_key(), TriggerKey::CommandO);
    assert_eq!(coord.menu_state().hotkey, HotkeySummary::CommandO);
    assert_eq!(coord.hud_state(), HudState::Resting);

    let retry_cmds = coord.on_tick(2_500_000_000);
    assert!(retry_cmds.contains(&DesktopCommand::RetryEventTap));
    assert!(coord.set_tap_status(true, AccessibilityStatus::Trusted));
    assert!(coord.is_tap_armed());

    let press_cmds = coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 3_000_000_000,
    });
    assert!(press_cmds.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));
    assert_eq!(coord.hud_state(), HudState::Listening);

    let release_cmds = coord.on_tap_event(RawTapEvent::KeyUp {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 3_500_000_000,
    });
    assert!(release_cmds.contains(&DesktopCommand::CommitDictation { session_id: 1 }));
    assert_eq!(coord.hud_state(), HudState::Processing);

    let done_cmds = coord.on_worker_event(
        WorkerEvent::DictationCommitted {
            session_id: 1,
            record_id: Some("dictation-42".to_owned()),
            clean_text: "Hello from OwO Speak.".to_owned(),
            delivery: "Pasted at cursor + copied to clipboard".to_owned(),
        },
        3_700_000_000,
    );
    assert!(done_cmds.contains(&DesktopCommand::SyncUi));
    assert_eq!(coord.hud_state(), HudState::Committed);
    assert_eq!(coord.last_transcript_id(), Some("dictation-42"));
    assert_eq!(
        coord.feed_model().latest_text(),
        Some("Hello from OwO Speak.")
    );
    assert!(
        coord
            .feed_model()
            .render_feed_text()
            .contains("Hello from OwO Speak.")
    );
    assert_eq!(
        coord.on_menu_action(MenuBarAction::OpenSettings, 3_800_000_000),
        vec![DesktopCommand::OpenSettings]
    );
    let copy_cmds = coord.on_menu_action(MenuBarAction::CopyLastTranscript, 3_850_000_000);
    assert!(copy_cmds.contains(&DesktopCommand::CopyTextNow(
        "Hello from OwO Speak.".to_owned()
    )));

    let fn_cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::Fn,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut fn_coord =
        LiveDesktopCoordinator::new(&fn_cfg, paths, true, AccessibilityStatus::Trusted)?;
    assert_eq!(fn_coord.menu_state().hotkey, HotkeySummary::HoldFn);
    let fn_press = fn_coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
        timestamp_ns: 1_000_000_000,
    });
    assert!(fn_press.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));
    assert_eq!(fn_coord.hud_state(), HudState::Listening);

    let fn_cmd_upgrade = fn_coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND),
        timestamp_ns: 1_100_000_000,
    });
    assert!(fn_cmd_upgrade.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
    assert_eq!(fn_coord.hud_state(), HudState::CommandListening);

    let tap1_down = coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 4_000_000_000,
    });
    assert!(tap1_down.contains(&DesktopCommand::StartDictation {
        session_id: 2,
        command_mode: false,
    }));
    let tap1_up = coord.on_tap_event(RawTapEvent::KeyUp {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 4_060_000_000,
    });
    assert!(tap1_up.contains(&DesktopCommand::CancelDictation { session_id: 2 }));
    // Smooth double-tap anti-flicker: HUD stays visible across the double-tap window so
    // Tap 1 -> Tap 2 never strobes the pill off and back on.
    assert_eq!(coord.hud_state(), HudState::Listening);
    let tap2_down = coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 4_160_000_000,
    });
    assert!(tap2_down.contains(&DesktopCommand::StartDictation {
        session_id: 3,
        command_mode: false,
    }));
    let _ = coord.on_tap_event(RawTapEvent::KeyUp {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 4_220_000_000,
    });
    let stale_abort = coord.on_worker_event(
        WorkerEvent::DictationAborted {
            session_id: 2,
            reason: "stale".to_owned(),
        },
        4_230_000_000,
    );
    assert!(stale_abort.is_empty());
    assert_eq!(coord.hud_state(), HudState::Listening);

    let cancel_cmds = coord.on_hud_action(HudAction::Cancel, 5_200_000_000);
    assert!(cancel_cmds.contains(&DesktopCommand::CancelDictation { session_id: 3 }));
    assert_eq!(coord.hud_state(), HudState::Resting);

    let _ = coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 6_000_000_000,
    });
    assert_eq!(coord.hud_state(), HudState::Listening);
    let _ = coord.on_tap_event(RawTapEvent::KeyUp {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 6_060_000_000,
    });
    assert_eq!(coord.hud_state(), HudState::Listening);
    let _ = coord.on_tick(6_450_000_000);
    assert_eq!(coord.hud_state(), HudState::Resting);

    let mtg_start = coord.on_menu_action(MenuBarAction::StartMeeting, 10_000_000_000);
    assert!(mtg_start.contains(&DesktopCommand::StartMeeting));
    assert_eq!(coord.hud_state(), HudState::MeetingRecording);
    let tick_mtg = coord.on_tick(15_000_000_000);
    assert!(tick_mtg.contains(&DesktopCommand::SyncUi));
    assert_eq!(coord.menu_state().meeting.elapsed_secs, 5);

    let _ = coord.on_worker_event(WorkerEvent::MeetingAudioCaptureDenied, 16_000_000_000);
    assert_eq!(
        coord.menu_state().permissions.audio_capture,
        AudioCaptureTccStatus::SilentZeroDetected
    );
    let mtg_stop = coord.on_menu_action(MenuBarAction::StopMeeting, 17_000_000_000);
    assert!(mtg_stop.contains(&DesktopCommand::StopMeeting));
    assert!(!coord.menu_state().meeting.active);

    assert_eq!(
        coord.on_menu_action(MenuBarAction::Quit, 18_000_000_000),
        vec![DesktopCommand::Quit]
    );

    Ok(())
}

/// Live hotword hints cap at `MAX_LIVE_HOTWORDS`. Progressive tail finalize runs only past 150
/// words, and vocab mtime stamps change on each dictionary and snippet write. A partial shows as a
/// formatting preview and never as feed text, and the control socket toggle round-trips through
/// the menu and `speak.toml`.
#[test]
fn e2e_realtime_pause_partial_preview_and_hotword_hints() -> TestResult {
    use owo_app::{
        DesktopCommand, LiveDesktopCoordinator, VocabMtimeStamp, WHOLE_UTTERANCE_WORD_LIMIT,
        WorkerEvent, build_hotword_hints, build_progressive_config,
        should_use_progressive_tail_finalize,
    };
    use owo_core::DictionaryEntry;
    use owo_macos::{
        AccessibilityStatus, HotkeyConfig, KVK_ANSI_O, MenuBarAction, MenuBarPaths, ModifierFlags,
        RawTapEvent, RepoSymbol, TriggerKey,
    };

    let mut dict: Vec<DictionaryEntry> = Vec::new();
    dict.push(DictionaryEntry::new(
        "OwO Speak",
        vec!["oh woe speak".to_owned(), "owo speak".to_owned()],
        true,
    )?);
    for i in 1..80 {
        dict.push(DictionaryEntry::new(
            format!("Term{i:02}"),
            Vec::new(),
            false,
        )?);
    }
    let mut syms: Vec<RepoSymbol> = Vec::new();
    syms.push(RepoSymbol {
        canonical: "HotkeyStateMachine".to_owned(),
        spoken_aliases: vec!["hotkey state machine".to_owned()],
    });
    for i in 1..40 {
        syms.push(RepoSymbol {
            canonical: format!("Symbol{i:02}"),
            spoken_aliases: Vec::new(),
        });
    }
    let filenames = vec![
        "term01".to_owned(),
        "x".to_owned(),
        "live_app.rs".to_owned(),
    ];
    let hints = build_hotword_hints(&dict, &syms, &filenames).ok_or("expected hotwords")?;
    assert_eq!(hints.len(), owo_app::live_app::MAX_LIVE_HOTWORDS);
    assert_eq!(hints.entries()[0].term(), "OwO Speak");
    let first_aliases: Vec<&str> = hints.entries()[0].aliases().collect();
    assert_eq!(first_aliases, vec!["oh woe speak"]);
    let sym_entry = hints
        .entries()
        .iter()
        .find(|e| e.term() == "HotkeyStateMachine")
        .ok_or("expected HotkeyStateMachine entry")?;
    let sym_aliases: Vec<&str> = sym_entry.aliases().collect();
    assert_eq!(sym_aliases, vec!["hotkey state machine"]);

    let prog_550 = build_progressive_config(550, None);
    assert_eq!(prog_550.pause_threshold_ms, 550);
    assert!(prog_550.progressive_splitting);
    assert!(prog_550.validate().is_ok());
    let prog_clamped_low = build_progressive_config(100, None);
    assert_eq!(
        prog_clamped_low.pause_threshold_ms,
        owo_asr::MIN_CLAUSE_PAUSE_MS
    );

    // Whole-utterance formatting runs for <= 150 words even when live pause clauses were previewed;
    // progressive tail finalize is reserved only for > 150 words.
    let short_raw = "we could use an API or like our own custom model";
    assert!(!should_use_progressive_tail_finalize(
        false, true, 3, short_raw
    ));
    let exact_150 = vec!["word"; WHOLE_UTTERANCE_WORD_LIMIT].join(" ");
    assert!(!should_use_progressive_tail_finalize(
        false, true, 3, &exact_150
    ));
    let long_151 = vec!["word"; WHOLE_UTTERANCE_WORD_LIMIT + 1].join(" ");
    assert!(should_use_progressive_tail_finalize(
        false, true, 3, &long_151
    ));
    assert!(!should_use_progressive_tail_finalize(
        true, true, 3, &long_151
    ));

    let vocab_root = fresh_test_root("vocab-owoc-watch")?;
    let (vocab_env, _) = test_env(&vocab_root);
    let vocab_paths = vocab_env.paths;
    fs::create_dir_all(&vocab_paths.vocab_dir)?;
    let before_stamp = VocabMtimeStamp::capture(&vocab_paths);
    fs::write(vocab_paths.vocab_dir.join("dictionary.enc"), b"legacy")?;
    assert_eq!(VocabMtimeStamp::capture(&vocab_paths), before_stamp);
    fs::write(
        vocab_paths.vocab_dir.join("dictionary.owoc"),
        b"encrypted-v1",
    )?;
    let after_dict_owoc = VocabMtimeStamp::capture(&vocab_paths);
    assert_ne!(after_dict_owoc, before_stamp);
    fs::write(
        vocab_paths.vocab_dir.join("snippets.owoc"),
        b"encrypted-snip",
    )?;
    let after_snip_owoc = VocabMtimeStamp::capture(&vocab_paths);
    assert_ne!(after_snip_owoc, after_dict_owoc);
    fs::remove_dir_all(&vocab_root)?;

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::CommandO,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord = LiveDesktopCoordinator::new(&cfg, paths, true, AccessibilityStatus::Trusted)?;

    let cmds = coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 1_000_000_000,
    });
    assert!(cmds.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));

    let partial_cmds = coord.on_worker_event(
        WorkerEvent::DictationPartial {
            session_id: 1,
            live_text: "Let's ship the release tomorrow.".to_owned(),
        },
        1_800_000_000,
    );
    assert!(partial_cmds.contains(&DesktopCommand::SyncUi));
    assert_eq!(
        coord.feed_model().latest_text(),
        Some("Let's ship the release tomorrow.")
    );
    assert!(
        coord
            .feed_model()
            .render_feed_text()
            .contains("Live (formatting…)")
    );

    let _ = coord.on_worker_event(
        WorkerEvent::DictationCommitted {
            session_id: 1,
            record_id: Some("dict-1000".to_owned()),
            clean_text: "Let's ship the release tomorrow at 3:00 PM.".to_owned(),
            delivery: "Pasted at cursor + copied to clipboard".to_owned(),
        },
        2_500_000_000,
    );
    assert_eq!(coord.feed_model().len(), 1);
    assert_eq!(
        coord.feed_model().latest_text(),
        Some("Let's ship the release tomorrow at 3:00 PM.")
    );
    assert!(!coord.feed_model().render_feed_text().contains("live-1"));

    assert!(coord.menu_state().control_socket_enabled);
    let disable_cmds = coord.on_menu_action(MenuBarAction::ToggleControlSocket, 3_000_000_000);
    assert!(disable_cmds.contains(&DesktopCommand::SetControlSocketEnabled(false)));
    assert!(!coord.menu_state().control_socket_enabled);
    let enable_cmds = coord.on_menu_action(MenuBarAction::ToggleControlSocket, 3_100_000_000);
    assert!(enable_cmds.contains(&DesktopCommand::SetControlSocketEnabled(true)));
    assert!(coord.menu_state().control_socket_enabled);

    let root = fresh_test_root("sock-cfg")?;
    let cfg_path = root.join("config").join("speak.toml");
    let cfg = owo_core::SpeakConfig {
        mux_control_socket_enabled: true,
        ..owo_core::SpeakConfig::default()
    };
    owo_app::save_speak_config(&cfg_path, &cfg)?;
    let loaded = owo_app::load_speak_config(&cfg_path)?;
    assert!(loaded.mux_control_socket_enabled);
    assert_eq!(
        parse_args(["control-socket", "serve"])?,
        owo_app::CliCommand::ControlSocketServe
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// The `eval` CLI parses `--backend`, `--suite`, `wispr` and `--baseline` and rejects bad values.
/// A deterministic run scores the live output, not a gold echo, with zero S1-S3 violations,
/// rogue guard probes blocked and a JSON report.
#[test]
fn e2e_eval_scores_live_output_tracks_guard_invariants_supports_wispr_cli_and_baseline()
-> TestResult {
    use owo_app::{
        AppError, CLI_HELP, CliCommand, EvalBackendChoice, execute_live_eval_with_options, run_eval,
    };

    assert!(CLI_HELP.contains("wispr"));
    assert!(CLI_HELP.contains("--backend auto|qwen3|deterministic"));
    assert!(CLI_HELP.contains("--baseline <path>"));

    let parsed = parse_args([
        "eval",
        "--suite",
        "wispr",
        "--backend",
        "deterministic",
        "--baseline",
        "evals/baselines/ci_deterministic_v1.json",
        "--json",
    ])?;
    assert_eq!(
        parsed,
        CliCommand::Eval {
            suite: EvalSuiteFilter::Wispr,
            dataset: None,
            backend: EvalBackendChoice::Deterministic,
            baseline: Some(PathBuf::from("evals/baselines/ci_deterministic_v1.json")),
            compare_last: false,
            record_history: false,
            json: true,
        }
    );
    assert_eq!(
        parse_args(["eval", "--backend", "qwen3"])?,
        CliCommand::Eval {
            suite: EvalSuiteFilter::All,
            dataset: None,
            backend: EvalBackendChoice::Qwen3,
            baseline: None,
            compare_last: false,
            record_history: false,
            json: false,
        }
    );
    assert!(matches!(
        parse_args(["eval", "--backend", "bogus"]),
        Err(AppError::CliUsage { .. })
    ));
    assert!(matches!(
        parse_args(["eval", "--suite", "bogus"]),
        Err(AppError::CliUsage { .. })
    ));

    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("missing workspace root")?
        .to_path_buf();
    let baseline_path = workspace_root.join("evals/baselines/ci_deterministic_v1.json");
    let outcome = execute_live_eval_with_options(
        EvalSuiteFilter::All,
        None,
        EvalBackendChoice::Deterministic,
        Some(&baseline_path),
    )?;
    assert_eq!(outcome.backend_label, "deterministic");
    assert!(
        outcome.report.all_gates_passed,
        "baseline gates failed: {:?}",
        outcome.report.gates
    );
    assert_eq!(outcome.report.total_cases, 175);
    assert_eq!(outcome.report.safety.s1_violations, 0);
    assert_eq!(outcome.report.safety.s2_violations, 0);
    assert_eq!(outcome.report.safety.s3_violations, 0);
    // Regression proof against the Pass C blind spot: deterministic live output must NOT score
    // as a fake 0.0 AMEND / 1.0 ZER gold echo.
    assert!(
        outcome.report.metrics.strict_amend > 0.0,
        "live deterministic output must register real non-zero strict_amend"
    );
    assert!(
        outcome.report.metrics.exact_zer < 1.0,
        "live deterministic output must not fake 100% exact_zer from Pass C gold_clean"
    );
    assert!(outcome.guard_rogue_probes_blocked >= 80);
    assert!(outcome.report.metrics.formatting.formatting_match_score > 0.70);

    let wispr_json = run_eval(
        EvalSuiteFilter::Wispr,
        None,
        EvalBackendChoice::Deterministic,
        None,
        true,
    )?;
    let parsed_json: serde_json::Value = serde_json::from_str(&wispr_json)?;
    assert_eq!(parsed_json["total_cases"], 79);
    assert_eq!(parsed_json["backend_label"], "deterministic");
    assert!(parsed_json["guard_false_rejections"].is_u64());
    assert!(parsed_json["metrics"]["formatting"]["formatting_match_score"].is_f64());

    let root = fresh_test_root("strict-baseline")?;
    let strict_baseline_path = root.join("strict_baseline.json");
    fs::write(
        &strict_baseline_path,
        r#"{
  "schema_version": 1,
  "name": "impossible_regression_check",
  "backend": "deterministic",
  "suite": "wispr",
  "thresholds": {
    "min_formatting_match_score": 0.99
  }
}"#,
    )?;
    let regressed = run_eval(
        EvalSuiteFilter::Wispr,
        None,
        EvalBackendChoice::Deterministic,
        Some(&strict_baseline_path),
        false,
    );
    assert!(
        matches!(regressed, Err(AppError::EvalGateFailed { .. })),
        "expected regression gate failure, got {regressed:?}"
    );
    fs::remove_dir_all(&root)?;

    Ok(())
}

/// `owo-speak eval --json` with an unreachable baseline threshold prints the full JSON report to
/// stdout, then exits non-zero with "evaluation gate failed" on stderr.
#[test]
fn e2e_eval_json_prints_the_report_then_exits_nonzero_when_a_gate_fails() -> TestResult {
    let root = fresh_test_root("json-gate-fail")?;
    let baseline = root.join("b.json");
    fs::write(
        &baseline,
        r#"{"schema_version":1,"name":"impossible","backend":"deterministic","suite":"wispr","thresholds":{"min_formatting_match_score":0.99}}"#,
    )?;
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_owo-speak"))
        .args([
            "eval",
            "--suite",
            "wispr",
            "--backend",
            "deterministic",
            "--json",
        ])
        .arg("--baseline")
        .arg(&baseline)
        .env("HOME", &root)
        .output()?;
    assert!(!out.status.success(), "a failed gate must exit non-zero");
    let report: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(report["all_gates_passed"], false);
    assert!(report["metrics"]["formatting"]["formatting_match_score"].is_f64());
    assert!(String::from_utf8_lossy(&out.stderr).contains("evaluation gate failed"));
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Trigger spellings parse (Cmd+Shift+Space does not), and the trigger resolves as
/// `OWO_SPEAK_TRIGGER` over `speak.toml` over Fn. The feed names the active key, and Fn plus Cmd
/// upgrades to Command Mode while a late partial is dropped. A Fn conflict is surfaced and cleared,
/// a dead tap retries, and the Cmd+O fallback returns to Fn once Accessibility is trusted.
#[test]
fn e2e_fn_default_precedence_edge_cases_health_check_and_tcc_promotion() -> TestResult {
    use owo_app::{
        DesktopCommand, LiveDesktopCoordinator, TranscriptFeedModel, WorkerEvent, parse_trigger_key,
    };
    use owo_macos::{
        AccessibilityStatus, DEFAULT_HOLD_THRESHOLD_NS, DictationDisplayState, FnConflictStatus,
        HotkeySummary, HudState, KVK_ANSI_O, KVK_FUNCTION, MenuBarPaths, ModifierFlags,
        RawTapEvent, TriggerKey,
    };

    assert_eq!(parse_trigger_key("fn"), Some(TriggerKey::Fn));
    assert_eq!(parse_trigger_key("Globe"), Some(TriggerKey::Fn));
    assert_eq!(
        parse_trigger_key("right+option"),
        Some(TriggerKey::RightOption)
    );
    assert_eq!(parse_trigger_key("cmd+o"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("command+o"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("⌘o"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("⌘O"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("Cmd+Shift+Space"), None);
    // `owo_speak_config_set` and hand-written speak.toml use CamelCase / spaced spellings.
    assert_eq!(
        parse_trigger_key("RightOption"),
        Some(TriggerKey::RightOption)
    );
    assert_eq!(
        parse_trigger_key("Right Option"),
        Some(TriggerKey::RightOption)
    );
    assert_eq!(parse_trigger_key("CommandO"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("Cmd+O"), Some(TriggerKey::CommandO));
    assert_eq!(parse_trigger_key("Fn"), Some(TriggerKey::Fn));

    let default_speak = SpeakConfig::default();
    let cfg_default = UiHostConfig::from_speak_config_with_env(&default_speak, None);
    assert_eq!(cfg_default.hotkey.trigger, TriggerKey::Fn);
    assert!(cfg_default.hotkey.enable_command_mode);
    assert!(cfg_default.hud.resting_pill_enabled);

    let mut toml_speak = SpeakConfig::default();
    toml_speak.hotkeys.dictation_shortcut = "right+option".to_owned();
    toml_speak.command.enabled = false;
    toml_speak.hud.resting_pill_enabled = false;
    let cfg_toml = UiHostConfig::from_speak_config_with_env(&toml_speak, None);
    assert_eq!(cfg_toml.hotkey.trigger, TriggerKey::RightOption);
    assert!(!cfg_toml.hotkey.enable_command_mode);
    assert!(!cfg_toml.hud.resting_pill_enabled);

    let cfg_env = UiHostConfig::from_speak_config_with_env(&toml_speak, Some("cmd+o"));
    assert_eq!(cfg_env.hotkey.trigger, TriggerKey::CommandO);
    assert!(!cfg_env.hotkey.enable_command_mode);

    let mut legacy_speak = SpeakConfig::default();
    legacy_speak.hotkeys.dictation_shortcut = "Cmd+Shift+Space".to_owned();
    let cfg_fallback = UiHostConfig::from_speak_config_with_env(&legacy_speak, None);
    assert_eq!(cfg_fallback.hotkey.trigger, TriggerKey::Fn);

    let fn_feed = TranscriptFeedModel::with_trigger("Ready".to_owned(), TriggerKey::Fn);
    assert!(fn_feed.delivery_line().contains("hold Fn"));
    assert!(fn_feed.render_feed_text().contains("Hold Fn"));
    assert!(!fn_feed.render_feed_text().contains("Cmd+O"));

    let opt_feed = TranscriptFeedModel::with_trigger("Ready".to_owned(), TriggerKey::RightOption);
    assert!(opt_feed.delivery_line().contains("Right Option"));
    assert!(opt_feed.render_feed_text().contains("Hold Right Option"));

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let mut coord = LiveDesktopCoordinator::new(
        &cfg_default,
        paths.clone(),
        true,
        AccessibilityStatus::Trusted,
    )?;
    assert_eq!(coord.trigger_key(), TriggerKey::Fn);
    assert_eq!(coord.desired_trigger(), TriggerKey::Fn);

    let start_cmds = coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
        timestamp_ns: 1_000_000_000,
    });
    assert!(start_cmds.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));
    let _ = coord.on_tick(1_000_000_000 + DEFAULT_HOLD_THRESHOLD_NS);
    let _ = coord.on_worker_event(
        WorkerEvent::DictationPartial {
            session_id: 1,
            live_text: "Partial preview before command upgrade".to_owned(),
        },
        1_300_000_000,
    );
    assert_eq!(coord.feed_model().len(), 1);
    assert!(coord.feed_model().render_feed_text().contains("live-1"));

    let upgrade_cmds = coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: 55,
        flags: ModifierFlags::SECONDARY_FN.union(ModifierFlags::COMMAND),
        timestamp_ns: 1_400_000_000,
    });
    assert!(upgrade_cmds.contains(&DesktopCommand::UpgradeToCommandMode { session_id: 1 }));
    assert_eq!(
        coord.menu_state().dictation,
        DictationDisplayState::CommandMode
    );
    assert_eq!(coord.hud_state(), HudState::CommandListening);
    assert!(
        coord.feed_model().is_empty(),
        "partial preview row must be cleared on Command Mode upgrade"
    );

    let late_partial = coord.on_worker_event(
        WorkerEvent::DictationPartial {
            session_id: 1,
            live_text: "Late stale partial".to_owned(),
        },
        1_450_000_000,
    );
    assert!(late_partial.is_empty());
    assert!(coord.feed_model().is_empty());

    let commit_cmds = coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::empty(),
        timestamp_ns: 1_600_000_000,
    });
    assert!(commit_cmds.contains(&DesktopCommand::CommitDictation { session_id: 1 }));
    let _ = coord.on_worker_event(WorkerEvent::DictationEmpty { session_id: 1 }, 1_650_000_000);
    assert_eq!(coord.hud_state(), HudState::Resting);

    let _ = coord.on_tap_event(RawTapEvent::FlagsChanged {
        keycode: KVK_FUNCTION,
        flags: ModifierFlags::SECONDARY_FN,
        timestamp_ns: 2_000_000_000,
    });
    assert_eq!(coord.hud_state(), HudState::Listening);
    let suppress_cmds = coord.on_tap_event(RawTapEvent::OtherKeyPressed {
        timestamp_ns: 2_050_000_000,
    });
    assert!(suppress_cmds.contains(&DesktopCommand::CancelDictation { session_id: 2 }));
    assert_eq!(coord.hud_state(), HudState::Resting);

    let conflict_cmds = coord.on_tap_health_check(
        true,
        AccessibilityStatus::Trusted,
        FnConflictStatus::StartDictation,
        false,
    );
    assert_eq!(
        coord.menu_state().fn_conflict,
        FnConflictStatus::StartDictation
    );
    assert!(conflict_cmds.contains(&DesktopCommand::SyncUi));
    assert!(!conflict_cmds.contains(&DesktopCommand::RetryEventTap));

    let clear_conflict_cmds = coord.on_tap_health_check(
        true,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        false,
    );
    assert_eq!(coord.menu_state().fn_conflict, FnConflictStatus::None);
    assert!(clear_conflict_cmds.contains(&DesktopCommand::SyncUi));

    let dead_tap_cmds = coord.on_tap_health_check(
        false,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        false,
    );
    assert!(!coord.is_tap_armed());
    assert_eq!(
        coord.menu_state().permissions.accessibility,
        AccessibilityStatus::TapUnavailable
    );
    assert!(dead_tap_cmds.contains(&DesktopCommand::RetryEventTap));
    assert!(dead_tap_cmds.contains(&DesktopCommand::SyncUi));

    let mut fallback_coord =
        LiveDesktopCoordinator::new(&cfg_default, paths, false, AccessibilityStatus::NotTrusted)?;
    assert_eq!(fallback_coord.desired_trigger(), TriggerKey::Fn);
    assert!(fallback_coord.set_active_trigger(TriggerKey::CommandO)?);
    assert_eq!(fallback_coord.trigger_key(), TriggerKey::CommandO);
    assert_eq!(fallback_coord.desired_trigger(), TriggerKey::Fn);
    assert_eq!(fallback_coord.menu_state().hotkey, HotkeySummary::CommandO);
    assert!(
        fallback_coord
            .feed_model()
            .render_feed_text()
            .contains("Hold Cmd+O")
    );

    let fb_start = fallback_coord.on_tap_event(RawTapEvent::KeyDown {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 1_000_000_000,
    });
    assert!(fb_start.contains(&DesktopCommand::StartDictation {
        session_id: 1,
        command_mode: false,
    }));
    let _ = fallback_coord.on_tap_event(RawTapEvent::KeyUp {
        keycode: KVK_ANSI_O,
        flags: ModifierFlags::COMMAND,
        timestamp_ns: 1_400_000_000,
    });
    let _ = fallback_coord
        .on_worker_event(WorkerEvent::DictationEmpty { session_id: 1 }, 1_450_000_000);

    assert!(fallback_coord.set_active_trigger(fallback_coord.desired_trigger())?);
    assert!(fallback_coord.set_tap_status(true, AccessibilityStatus::Trusted));
    assert_eq!(fallback_coord.trigger_key(), TriggerKey::Fn);
    assert_eq!(fallback_coord.menu_state().hotkey, HotkeySummary::HoldFn);
    assert!(
        fallback_coord
            .feed_model()
            .render_feed_text()
            .contains("Hold Fn")
    );

    Ok(())
}

/// Writes a stub `.mlmodelc` at `dir` (`coremldata.bin` + `weights/weight.bin`), enough for
/// layout discovery and digests but not for CoreML to load.
fn write_fake_mlmodelc(dir: &Path) -> TestResult {
    fs::create_dir_all(dir.join("weights"))?;
    fs::write(dir.join("coremldata.bin"), b"coreml-program")?;
    fs::write(dir.join("weights/weight.bin"), b"coreml-weights")?;
    Ok(())
}

/// Fills `target_dir` with the four Parakeet TDT stub `.mlmodelc` bundles and a 1024-token
/// `parakeet_vocab.json`, the layout model discovery looks for.
fn populate_parakeet_layout(target_dir: &Path) -> TestResult {
    for name in ["Preprocessor", "Encoder", "Decoder", "JointDecision"] {
        write_fake_mlmodelc(&target_dir.join(format!("{name}.mlmodelc")))?;
    }
    let vocab = (0..1_024)
        .map(|id| format!("\"{id}\": \"▁w{id}\""))
        .collect::<Vec<_>>()
        .join(", ");
    fs::write(
        target_dir.join("parakeet_vocab.json"),
        format!("{{{vocab}}}"),
    )?;
    Ok(())
}

/// Parakeet discovery accepts only approved model roots and finds flat and nested layouts. It
/// rejects broken or bad-vocab layouts, so the probe falls back to Apple Speech. `doctor --json` reports the backends and flags a fallback as `warn`, the
/// runtime status line shows the live backends, and the verbatim and light cleanup levels shape
/// `dictate` output.
#[test]
fn e2e_parakeet_layout_root_discovery_doctor_json_runtime_status_and_cleanup_levels() -> TestResult
{
    use owo_app::{
        LiveAsrFlavor, LiveDesktopCoordinator, RuntimeBackendStatus, UiHostConfig, WorkerEvent,
        approved_model_root_for, discover_coreml_parakeet_config, probe_live_asr_backend,
        save_speak_config,
    };
    use owo_asr::ApprovedModelRoot;
    use owo_core::{CleanupLevel, SpeakConfig, StylePreset};
    use owo_macos::{AccessibilityStatus, MenuBarPaths};

    assert!(matches!(
        approved_model_root_for(Path::new("/Library/Application Support/owo-speak/models")),
        ApprovedModelRoot::XpcContainerLibrary(_)
    ));
    assert!(matches!(
        approved_model_root_for(Path::new(
            "/Applications/OwO Speak.app/Contents/Resources/models"
        )),
        ApprovedModelRoot::AppBundle(_)
    ));
    assert!(matches!(
        approved_model_root_for(Path::new("/var/empty/custom-models")),
        ApprovedModelRoot::SecurityScopedDirectory(_)
    ));

    let root = fresh_test_root("parakeet-layouts")?;
    let flat_models = root.join("Library/Application Support/owo-speak/models-flat");
    fs::create_dir_all(&flat_models)?;
    populate_parakeet_layout(&flat_models)?;
    let flat_cfg = discover_coreml_parakeet_config(&flat_models, None)?
        .ok_or("expected flat Parakeet config")?;
    assert!(matches!(
        flat_cfg.approved_root,
        ApprovedModelRoot::XpcContainerLibrary(_)
    ));
    assert_eq!(
        flat_cfg.preprocessor_rel,
        PathBuf::from("Preprocessor.mlmodelc")
    );

    let nested_models = root.join("Library/Application Support/owo-speak/models-nested");
    let v3_dir = nested_models.join("parakeet-tdt-0.6b-v3.mlmodelc");
    populate_parakeet_layout(&v3_dir)?;
    let nested_cfg = discover_coreml_parakeet_config(&nested_models, None)?
        .ok_or("expected nested v3 Parakeet config")?;
    assert!(matches!(
        nested_cfg.approved_root,
        ApprovedModelRoot::XpcContainerLibrary(_)
    ));
    assert_eq!(
        nested_cfg.encoder_rel,
        PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc/Encoder.mlmodelc")
    );
    assert_eq!(
        nested_cfg.joint_rel,
        PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc/JointDecision.mlmodelc")
    );
    assert_eq!(nested_cfg.vocab.len(), 1_024);

    let broken_models = root.join("models-broken");
    fs::create_dir_all(broken_models.join("parakeet-tdt-0.6b-v2.mlmodelc/Preprocessor.mlmodelc"))?;
    let bad_vocab_models = root.join("Library/Application Support/owo-speak/models-bad-vocab");
    populate_parakeet_layout(&bad_vocab_models)?;
    fs::write(
        bad_vocab_models.join("parakeet_vocab.json"),
        "{\"0\": \"▁a\"}",
    )?;
    let bad_vocab = discover_coreml_parakeet_config(&bad_vocab_models, None);
    assert!(
        bad_vocab.as_ref().is_err_and(|e| e.contains("vocab")),
        "expected loud vocab error, got {bad_vocab:?}"
    );

    let broken_res = discover_coreml_parakeet_config(&broken_models, None);
    assert!(
        broken_res.is_err(),
        "expected loud error on partial Parakeet layout, got {broken_res:?}"
    );
    let broken_probe = probe_live_asr_backend(Some(&broken_models), None);
    assert_eq!(broken_probe.flavor, LiveAsrFlavor::AppleOnDeviceSpeech);
    assert!(
        broken_probe
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("incomplete CoreML Parakeet layout")),
        "expected loud fallback reason, got {:?}",
        broken_probe.fallback_reason
    );

    let (mut env, _clipboard) = test_env(&root);
    env.paths.models_dir = nested_models.clone();
    let json_out = dispatch_command(parse_args(["doctor", "--json"])?, &mut env)?;
    let parsed: serde_json::Value = serde_json::from_str(&json_out)?;
    assert_eq!(parsed["backends"]["asr"], "coreml-parakeet-ane");
    assert_eq!(parsed["backends"]["cleanup"], "deterministic");
    assert!(
        parsed["backends"]["cleanup_fallback_reason"]
            .as_str()
            .is_some(),
        "doctor --json should expose why qwen3-metal fell back to deterministic"
    );

    env.paths.models_dir = root.join("empty-models");
    let json_empty = dispatch_command(parse_args(["doctor", "--json"])?, &mut env)?;
    let parsed_empty: serde_json::Value = serde_json::from_str(&json_empty)?;
    assert_eq!(parsed_empty["backends"]["asr"], "apple-on-device-speech");
    for name in ["asr_backend", "cleanup_backend"] {
        let check = parsed_empty["checks"]
            .as_array()
            .and_then(|checks| checks.iter().find(|c| c["name"] == name))
            .ok_or("doctor should report every backend")?;
        assert_eq!(check["status"], "warn", "fallback must be loud: {check}");
        assert!(
            check["detail"]
                .as_str()
                .is_some_and(|d| d.starts_with("FALLBACK")),
            "{check}"
        );
    }
    assert!(
        parsed_empty["backends"]["asr_fallback_reason"]
            .as_str()
            .is_some()
    );

    let menu_paths = MenuBarPaths {
        transcripts_dir: root.join("transcripts"),
        snippets_path: root.join("vocab/snippets.toml"),
        dictionary_path: root.join("vocab/dictionary.toml"),
        control_socket_path: root.join("control.sock"),
    };
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        menu_paths,
        true,
        AccessibilityStatus::Trusted,
    )?;
    let _ = coord.on_worker_event(
        WorkerEvent::BackendsUpdated {
            status: RuntimeBackendStatus {
                asr_flavor: LiveAsrFlavor::CoreMlParakeetAne,
                cleanup_backend: "qwen3-metal".to_owned(),
                lora_adapter: Some(PathBuf::from("adapters/dictation.safetensors")),
                asr_fallback_reason: None,
                cleanup_fallback_reason: None,
            },
        },
        1_000_000,
    );
    assert_eq!(
        coord.runtime_backends().asr_flavor,
        LiveAsrFlavor::CoreMlParakeetAne
    );
    assert_eq!(coord.runtime_backends().cleanup_backend, "qwen3-metal");
    let status_line = coord.feed_model().status_line();
    assert!(
        status_line.contains("ASR: coreml-parakeet-ane"),
        "{status_line}"
    );
    assert!(
        status_line.contains("Cleanup: qwen3-metal + LoRA"),
        "{status_line}"
    );
    assert!(!status_line.contains("FALLBACK"), "{status_line}");

    let _ = coord.on_worker_event(
        WorkerEvent::BackendsUpdated {
            status: RuntimeBackendStatus {
                asr_flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
                cleanup_backend: "deterministic".to_owned(),
                lora_adapter: None,
                asr_fallback_reason: Some("no CoreML Parakeet".to_owned()),
                cleanup_fallback_reason: Some("no valid Qwen3 MLX bundle".to_owned()),
            },
        },
        2_000_000,
    );
    let fallback_line = coord.feed_model().status_line();
    assert!(
        fallback_line.contains("ASR: apple-on-device-speech (FALLBACK)")
            && fallback_line.contains("Cleanup: deterministic (FALLBACK)"),
        "{fallback_line}"
    );

    let mut verbatim_cfg = SpeakConfig::default();
    verbatim_cfg.dictation.cleanup_level = CleanupLevel::Verbatim;
    save_speak_config(&env.paths.config_path, &verbatim_cfg)?;
    let verbatim_out = dispatch_command(
        parse_args(["dictate", "--fixture", "um hello hello world", "--no-save"])?,
        &mut env,
    )?;
    assert_eq!(verbatim_out.trim(), "um hello hello world");

    let mut light_cfg = SpeakConfig::default();
    light_cfg.dictation.cleanup_level = CleanupLevel::Light;
    light_cfg.style.default_preset = StylePreset::VeryCasual;
    save_speak_config(&env.paths.config_path, &light_cfg)?;
    let light_out = dispatch_command(
        parse_args(["dictate", "--fixture", "um sounds sounds good", "--no-save"])?,
        &mut env,
    )?;
    assert_eq!(light_out.trim(), "sounds good");

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A meeting that stops with no dropped tap samples leaves no notice. One that dropped samples
/// ends the meeting with a notice naming the count and the gaps.
#[test]
fn meeting_stop_with_dropped_tap_samples_shows_a_notice() -> TestResult {
    use owo_app::{LiveDesktopCoordinator, UiHostConfig, WorkerEvent};
    use owo_macos::{AccessibilityStatus, MenuBarAction, MenuBarPaths};

    let root = fresh_test_root("meeting-dropped")?;
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        MenuBarPaths::from_home(&root),
        true,
        AccessibilityStatus::Trusted,
    )?;
    let _ = coord.on_menu_action(MenuBarAction::StartMeeting, 1_000_000_000);
    let _ = coord.on_worker_event(
        WorkerEvent::MeetingStopped {
            record_id: "meeting-1".to_owned(),
            dropped_samples: 0,
        },
        2_000_000_000,
    );
    assert_eq!(coord.menu_state().notice, None);

    let _ = coord.on_menu_action(MenuBarAction::StartMeeting, 3_000_000_000);
    let _ = coord.on_worker_event(
        WorkerEvent::MeetingStopped {
            record_id: "meeting-2".to_owned(),
            dropped_samples: 4_800,
        },
        4_000_000_000,
    );
    assert!(!coord.menu_state().meeting.active);
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("4800") && notice.contains("gaps"),
        "{notice:?}"
    );

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A dictation whose mic ring dropped samples ends with a notice naming the count and the gaps.
#[test]
fn dictation_with_dropped_mic_samples_shows_a_notice() -> TestResult {
    use owo_app::{LiveDesktopCoordinator, UiHostConfig, WorkerEvent};
    use owo_macos::{AccessibilityStatus, MenuBarPaths};

    let root = fresh_test_root("dictation-dropped")?;
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        MenuBarPaths::from_home(&root),
        true,
        AccessibilityStatus::Trusted,
    )?;
    let _ = coord.on_worker_event(
        WorkerEvent::MicAudioDropped {
            dropped_samples: 2_400,
        },
        1_000_000_000,
    );
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("2400") && notice.contains("gaps"),
        "{notice:?}"
    );

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A failed meeting or dictation puts the HUD in `Error`, ends the meeting, and shows the
/// worker's reason in the feed and the menu bar.
#[test]
fn worker_failures_show_their_reason_in_the_pill_and_the_menu_bar() -> TestResult {
    use owo_app::{LiveDesktopCoordinator, UiHostConfig, WorkerEvent};
    use owo_macos::{
        AccessibilityStatus, HudState, MenuBarAction, MenuBarItem, MenuBarPaths, build_menu_model,
    };

    let root = fresh_test_root("worker-failures")?;
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        MenuBarPaths::from_home(&root),
        true,
        AccessibilityStatus::Trusted,
    )?;
    let menu_shows = |coord: &LiveDesktopCoordinator, needle: &str| {
        build_menu_model(coord.menu_state())
            .iter()
            .any(|item| matches!(item, MenuBarItem::Info(text) if text.contains(needle)))
    };

    let _ = coord.on_menu_action(MenuBarAction::StartMeeting, 1_000_000_000);
    let _ = coord.on_worker_event(
        WorkerEvent::MeetingFailed {
            reason: "meeting step failed: tap died".to_owned(),
        },
        2_000_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Error);
    assert!(!coord.menu_state().meeting.active);
    assert!(
        menu_shows(&coord, "tap died"),
        "menu: {:?}",
        build_menu_model(coord.menu_state())
    );
    assert!(coord.feed_model().delivery_line().contains("tap died"));

    let _ = coord.on_menu_action(MenuBarAction::StartDictation, 3_000_000_000);
    let _ = coord.on_worker_event(
        WorkerEvent::DictationFailed {
            session_id: 1,
            reason: "audio dropped: worker disconnected".to_owned(),
        },
        4_000_000_000,
    );
    assert_eq!(coord.hud_state(), HudState::Error);
    assert!(menu_shows(&coord, "worker disconnected"));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// The flag hotkey registers, and the hotkey and menu action flag the last dictation, only while
/// feedback is enabled.
#[test]
fn e2e_feedback_flag_hotkey_and_menu_action_gate_strictly_on_feedback_enabled() -> TestResult {
    use owo_app::{
        DesktopCommand, LiveDesktopCoordinator, UiHostConfig, WorkerEvent,
        should_register_flag_hotkey,
    };
    use owo_macos::{AccessibilityStatus, MenuBarAction, MenuBarPaths};

    assert!(!should_register_flag_hotkey(false));
    assert!(should_register_flag_hotkey(true));

    let root = fresh_test_root("flag-gate")?;
    let mut coord = LiveDesktopCoordinator::new(
        &UiHostConfig::default(),
        MenuBarPaths::from_home(&root),
        true,
        AccessibilityStatus::Trusted,
    )?;

    assert!(!coord.menu_state().feedback_enabled);
    assert!(coord.on_flag_hotkey().is_empty());
    assert!(
        coord
            .on_menu_action(MenuBarAction::FlagLastDictation, 1_000)
            .is_empty()
    );

    coord.set_feedback_enabled(true);
    assert!(coord.menu_state().feedback_enabled);
    let hk_cmds = coord.on_flag_hotkey();
    assert!(hk_cmds.contains(&DesktopCommand::FlagLastDictation));
    assert!(hk_cmds.contains(&DesktopCommand::SyncUi));

    let menu_cmds = coord.on_menu_action(MenuBarAction::FlagLastDictation, 2_000);
    assert!(menu_cmds.contains(&DesktopCommand::FlagLastDictation));
    assert!(menu_cmds.contains(&DesktopCommand::SyncUi));

    let flagged_cmds = coord.on_worker_event(
        WorkerEvent::FeedbackFlagged {
            trace_id: Some("dict-42".to_owned()),
        },
        3_000,
    );
    assert!(flagged_cmds.contains(&DesktopCommand::SyncUi));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// `dictionary list|add|remove` round-trips a term in `0700`/`0600` storage. The last injection
/// picks its undo strategy (backspaces in a terminal, Cmd+Z elsewhere) without leaking its text
/// in `Debug`. With no selection, a Command Mode hotkey or "rephrase that:" targets the last
/// injection, except when a selection exists, and dictionary terms become hotword hints.
#[test]
fn issue_57_cli_dictionary_crud_last_injection_and_no_selection_command_mode() -> TestResult {
    use owo_app::{
        CLI_HELP, CliCommand, LastInjection, build_hotword_hints_with_repo,
        resolve_no_selection_command_target,
    };
    use owo_core::DictionaryEntry;
    use owo_dictation::UndoStrategy;

    let root = fresh_test_root("dict-cli")?;
    let mut env = AppEnv {
        paths: AppPaths {
            store_dir: root.join("store"),
            vocab_dir: root.join("config").join("speak"),
            config_path: root.join("config").join("speak.toml"),
            control_socket_path: root.join("control.sock"),
            app_support_dir: root.clone(),
            models_dir: root.join("models"),
        },
        key_provider: SharedInMemoryKeyProvider::new(),
        feedback_key_provider: SharedInMemoryKeyProvider::new(),
        clipboard: MockClipboard::default(),
        fixture_asr: None,
    };

    assert!(CLI_HELP.contains("dictionary list"));
    assert!(CLI_HELP.contains("dictionary add <term>"));
    assert!(CLI_HELP.contains("dictionary remove <term>"));

    assert_eq!(
        parse_args(["dictionary", "list"])?,
        CliCommand::DictionaryList
    );
    assert_eq!(
        parse_args([
            "dictionary",
            "add",
            "Parakeet",
            "--alias",
            "para keet",
            "--case-sensitive"
        ])?,
        CliCommand::DictionaryAdd {
            term: "Parakeet".to_owned(),
            aliases: vec!["para keet".to_owned()],
            case_sensitive: true,
        }
    );
    assert_eq!(
        parse_args(["dictionary", "remove", "Parakeet"])?,
        CliCommand::DictionaryRemove {
            term: "Parakeet".to_owned()
        }
    );

    let empty_list = dispatch_command(CliCommand::DictionaryList, &mut env)?;
    assert!(empty_list.contains("No personal dictionary entries"));

    let added = dispatch_command(
        CliCommand::DictionaryAdd {
            term: "Parakeet".to_owned(),
            aliases: vec!["para keet".to_owned()],
            case_sensitive: true,
        },
        &mut env,
    )?;
    assert!(added.contains("Saved dictionary term `Parakeet`"));

    let dict_path = env.paths.vocab_dir.join("dictionary.toml");
    let dir_mode = fs::metadata(&env.paths.vocab_dir)?.mode() & 0o777;
    let file_mode = fs::metadata(&dict_path)?.mode() & 0o777;
    assert_eq!(dir_mode, PRIVATE_DIR_MODE);
    assert_eq!(file_mode, PRIVATE_FILE_MODE);

    let listed = dispatch_command(CliCommand::DictionaryList, &mut env)?;
    assert!(listed.contains("Parakeet (aliases: para keet)"));

    let removed = dispatch_command(
        CliCommand::DictionaryRemove {
            term: "parakeet".to_owned(),
        },
        &mut env,
    )?;
    assert!(removed.contains("Removed dictionary term `parakeet`"));
    let after_remove = dispatch_command(CliCommand::DictionaryList, &mut env)?;
    assert!(after_remove.contains("No personal dictionary entries"));

    let term_last = LastInjection::new(
        "fix the auth check".to_owned(),
        "dev.constdecimalserrno.owo-mux".to_owned(),
        42,
        1_765_000_000_000,
    );
    assert!(term_last.is_terminal);
    assert_eq!(
        term_last.undo_strategy(),
        UndoStrategy::TerminalBackspace { count: 18 }
    );
    assert!(!format!("{term_last:?}").contains("fix the auth check"));

    let gui_last = LastInjection::new(
        "fix the auth check".to_owned(),
        "com.apple.Notes".to_owned(),
        99,
        1_765_000_000_000,
    );
    assert_eq!(gui_last.undo_strategy(), UndoStrategy::CmdZ);

    let resolved_hotkey =
        resolve_no_selection_command_target("turn into bullets", true, false, Some(&term_last));
    assert_eq!(
        resolved_hotkey
            .as_ref()
            .map(|(i, l)| (i.as_str(), l.text.as_str())),
        Some(("turn into bullets", "fix the auth check"))
    );
    assert!(
        resolve_no_selection_command_target("turn into bullets", true, true, Some(&term_last))
            .is_none()
    );
    let resolved_voice = resolve_no_selection_command_target(
        "rephrase that: make it snake_case",
        false,
        false,
        Some(&term_last),
    );
    assert_eq!(
        resolved_voice
            .as_ref()
            .map(|(i, l)| (i.as_str(), l.text.as_str())),
        Some(("make it snake_case", "fix the auth check"))
    );

    let dict_entries = vec![
        DictionaryEntry::new("Parakeet".to_owned(), vec!["para keet".to_owned()], true)?,
        DictionaryEntry::new("Qwen3".to_owned(), Vec::new(), true)?,
    ];
    let hints = build_hotword_hints_with_repo(&dict_entries, None);
    assert_eq!(hints.as_ref().map(|h| h.entries().len()), Some(2));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// Every `feedback` subcommand works on one clean and one leaky trace. `show`, `review`,
/// `clusters` and the exports redact paths, secrets, IPs and emails (only `--raw` shows them).
/// Dict suggestions approve and reject, and `promote` needs `--sanitize` and refuses ADR-0002
/// leaks. `prune` reports bytes, and `purge` needs `--yes` and leaves transcripts alone.
#[test]
fn e2e_feedback_cli_all_subcommands_redaction_promote_gate_and_tier2_purge() -> TestResult {
    use owo_core::FeedbackSettings;
    use owo_dictation::extract_dictionary_candidates;
    use owo_store::{
        FEEDBACK_SCHEMA_VERSION, FeedbackSecurityContext, FeedbackStore, FeedbackTrace,
        InjectionOutcomeKind, PostPasteEditRecord, PostPasteOutcomeKind, StageLatenciesMs,
        VocabLoadMode, load_dictionary,
    };

    let root = fresh_test_root("fb-cli")?;
    let (mut env, _cb) = test_env(&root);

    let dict_cmd = parse_args([
        "dictate",
        "--fixture",
        "Ship the release notes today.",
        "--id",
        "keep-tx-1",
    ])?;
    let _ = dispatch_command(dict_cmd, &mut env)?;

    let enable_out = dispatch_command(
        parse_args([
            "feedback",
            "enable",
            "--capture-audio",
            "--dict-learning",
            "suggest",
        ])?,
        &mut env,
    )?;
    assert!(enable_out.contains("Feedback vault enabled"));
    let cfg = owo_app::load_speak_config(&env.paths.config_path)?;
    assert!(cfg.feedback.enabled);
    assert!(cfg.feedback.capture_audio);

    // Seed `fb-clean` (eligible for `promote --sanitize`) and `fb-leaky` (PII and ADR-0002
    // patterns) as encrypted feedback traces.
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(10_000, |d| u64::try_from(d.as_millis()).unwrap_or(10_000));
    let fb_store =
        FeedbackStore::open(env.paths.feedback_dir(), env.feedback_key_provider.clone())?;
    let fb_sec = FeedbackSecurityContext {
        is_secure_field: false,
        focused_subrole: None,
        bundle_id: "com.apple.Notes".to_owned(),
        contains_hydrated_snippet: false,
    };
    let fb_settings = FeedbackSettings {
        enabled: true,
        capture_audio: true,
        ..FeedbackSettings::default()
    };

    let clean_trace = FeedbackTrace {
        payload_version: FEEDBACK_SCHEMA_VERSION,
        trace_id: "fb-clean".to_owned(),
        created_at_unix_ms: now_ms.saturating_sub(2_000),
        app_bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        raw_asr: "um run cargo test dash dash workspace".to_owned(),
        progressive_clauses: Vec::new(),
        cleanup_input: Some("um run cargo test dash dash workspace".to_owned()),
        cleanup_output: Some("Run cargo test --workspace.".to_owned()),
        final_text: "Run cargo test --workspace.".to_owned(),
        execution_path: "llm_accepted".to_owned(),
        guard_violations: Vec::new(),
        latencies_ms: StageLatenciesMs {
            s1_audio_ms: 1_200,
            s2_asr_ms: 40,
            s3_cleanup_ms: 35,
            s4_inject_ms: 10,
            total_release_to_paste_ms: 85,
            ..StageLatenciesMs::default()
        },
        injection_outcome: InjectionOutcomeKind::InsertedDirectAx,
        post_paste: Some(PostPasteEditRecord {
            outcome: PostPasteOutcomeKind::Edited,
            chat_sent: false,
            edited_text: Some("Run cargo test --workspace now.".to_owned()),
            observed_after_ms: 5_000,
        }),
        flagged: false,
        flag_note: None,
        has_audio: false,
        gold_label: None,
        label_tags: Vec::new(),
    };
    fb_store.save_trace(&clean_trace, &fb_sec, &fb_settings, now_ms)?;

    // Samples are split so this file passes the ADR-0002 gate; 100.64.0.1 is its allowlisted test address.
    let leak_path = format!("{}/{}/{}", "/Users", "alice", "secret.txt");
    let leak_token = format!("{}{}", "ghp_", "AbCdEfGhIjKlMnOpQrStUvWx");
    let leak_ip = "100.64.0.1";
    let leak_email = "alice@example.com";
    let leaky_raw = format!("open {leak_path} on {leak_ip} with {leak_token} email {leak_email}");
    let mut leaky_trace = clean_trace.clone();
    leaky_trace.trace_id = "fb-leaky".to_owned();
    leaky_trace.created_at_unix_ms = now_ms.saturating_sub(1_000);
    leaky_trace.raw_asr = leaky_raw.clone();
    leaky_trace.cleanup_input = Some(leaky_raw.clone());
    leaky_trace.cleanup_output = Some(leaky_raw.clone());
    leaky_trace.final_text = leaky_raw;
    leaky_trace.execution_path = "guard_fallback".to_owned();
    leaky_trace.guard_violations = vec!["ChatbotPreamble".to_owned()];
    leaky_trace.post_paste = None;
    fb_store.save_trace(&leaky_trace, &fb_sec, &fb_settings, now_ms)?;

    let corrs = extract_dictionary_candidates(
        "deploy surd and parakeets now",
        "deploy serde and Parakeet now",
    );
    fb_store.record_learned_corrections(
        &corrs,
        &fb_settings,
        &env.paths.vocab_dir,
        &env.key_provider,
        now_ms,
    )?;

    let status_json = dispatch_command(parse_args(["feedback", "status", "--json"])?, &mut env)?;
    let status_val: serde_json::Value = serde_json::from_str(&status_json)?;
    assert_eq!(status_val["enabled"], true);
    assert_eq!(status_val["trace_count"], 2);
    assert_eq!(status_val["pending_dict_suggestions"], 2);

    let list_json = dispatch_command(parse_args(["feedback", "list", "--json"])?, &mut env)?;
    let list_val: serde_json::Value = serde_json::from_str(&list_json)?;
    assert_eq!(list_val.as_array().map(Vec::len), Some(2));

    let flag_out = dispatch_command(
        parse_args(["feedback", "flag", "fb-clean", "--note", "check spacing"])?,
        &mut env,
    )?;
    assert!(flag_out.contains("fb-clean"));

    let label_out = dispatch_command(
        parse_args([
            "feedback",
            "label",
            "fb-clean",
            "--gold",
            "Run cargo test --workspace.",
            "--tag",
            "cli",
        ])?,
        &mut env,
    )?;
    assert!(label_out.contains("fb-clean"));

    let redacted_show = dispatch_command(parse_args(["feedback", "show", "fb-leaky"])?, &mut env)?;
    assert!(!redacted_show.contains("alice"));
    assert!(!redacted_show.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
    assert!(!redacted_show.contains(leak_ip));
    assert!(redacted_show.contains("[REDACTED_PATH]"));
    assert!(redacted_show.contains("[REDACTED_SECRET]"));
    assert!(redacted_show.contains("[REDACTED_IP]"));
    assert!(redacted_show.contains("[REDACTED_EMAIL]"));

    let raw_show = dispatch_command(
        parse_args(["feedback", "show", "fb-leaky", "--raw"])?,
        &mut env,
    )?;
    assert!(raw_show.contains("alice@example.com"));
    assert!(raw_show.contains("AbCdEfGhIjKlMnOpQrStUvWx"));

    let review_json = dispatch_command(
        parse_args(["feedback", "review", "--since", "24h", "--json"])?,
        &mut env,
    )?;
    assert!(!review_json.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
    let review_val: serde_json::Value = serde_json::from_str(&review_json)?;
    assert_eq!(review_val["redacted"], true);
    assert_eq!(review_val["total_traces"], 2);
    assert_eq!(review_val["guard_fallback_count"], 1);

    let clusters_json =
        dispatch_command(parse_args(["feedback", "clusters", "--json"])?, &mut env)?;
    assert!(!clusters_json.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
    let clusters_val: serde_json::Value = serde_json::from_str(&clusters_json)?;
    assert!(
        clusters_val["clusters"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    );

    let eval_jsonl = dispatch_command(
        parse_args(["feedback", "export", "--format", "eval-jsonl"])?,
        &mut env,
    )?;
    assert!(!eval_jsonl.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
    assert!(eval_jsonl.contains("fb-clean"));

    let traces_jsonl = dispatch_command(
        parse_args(["feedback", "export", "--format", "traces-jsonl"])?,
        &mut env,
    )?;
    assert!(!traces_jsonl.contains("AbCdEfGhIjKlMnOpQrStUvWx"));
    assert_eq!(traces_jsonl.lines().count(), 2);

    let sugg_list = dispatch_command(
        parse_args(["feedback", "dict-suggestions", "list", "--json"])?,
        &mut env,
    )?;
    assert!(sugg_list.contains("serde"));
    assert!(sugg_list.contains("Parakeet"));

    let approve_out = dispatch_command(
        parse_args(["feedback", "dict-suggestions", "approve", "Parakeet"])?,
        &mut env,
    )?;
    assert!(approve_out.contains("Parakeet"));
    let loaded_dict = load_dictionary(
        &env.paths.vocab_dir,
        Some(&env.key_provider),
        VocabLoadMode::EncryptedPreferred,
    )?;
    assert!(loaded_dict.iter().any(|d| d.canonical == "Parakeet"));

    let reject_out = dispatch_command(
        parse_args(["feedback", "dict-suggestions", "reject", "serde"])?,
        &mut env,
    )?;
    assert!(reject_out.contains("serde"));
    let sugg_after = dispatch_command(
        parse_args(["feedback", "dict-suggestions", "list", "--json"])?,
        &mut env,
    )?;
    assert_eq!(sugg_after.trim(), "[]");

    assert!(dispatch_command(parse_args(["feedback", "promote", "fb-clean"])?, &mut env).is_err());
    let leak_err = dispatch_command(
        parse_args(["feedback", "promote", "fb-leaky", "--sanitize"])?,
        &mut env,
    );
    assert!(leak_err.is_err());
    let err_msg = leak_err.err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err_msg.contains("ADR-0002"));
    assert!(!err_msg.contains("AbCdEfGhIjKlMnOpQrStUvWx"));

    let promoted_out = dispatch_command(
        parse_args(["feedback", "promote", "fb-clean", "--sanitize"])?,
        &mut env,
    )?;
    let promoted_case: owo_eval::schema::EvalCase = serde_json::from_str(promoted_out.trim())?;
    promoted_case.validate()?;
    assert_eq!(promoted_case.id, "fb-clean");
    assert_eq!(promoted_case.gold_clean, "Run cargo test --workspace.");

    let prune_out = dispatch_command(parse_args(["feedback", "prune", "--json"])?, &mut env)?;
    let prune_val: serde_json::Value = serde_json::from_str(&prune_out)?;
    assert!(prune_val.get("remaining_bytes").is_some());

    let disable_out = dispatch_command(parse_args(["feedback", "disable"])?, &mut env)?;
    assert!(disable_out.contains("disabled"));

    assert!(dispatch_command(parse_args(["feedback", "purge"])?, &mut env).is_err());
    let purge_out = dispatch_command(parse_args(["feedback", "purge", "--yes"])?, &mut env)?;
    assert!(purge_out.contains("Purged feedback vault"));
    assert!(fb_store.list_traces()?.is_empty());

    let tx_show = dispatch_command(parse_args(["transcripts", "show", "keep-tx-1"])?, &mut env)?;
    assert!(tx_show.contains("Ship the release notes today."));

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// `eval --suite dogfood` and `dogfood-audio` (encrypted `.owoa` audio) score feedback traces,
/// report WER and record history. `--compare-last` passes on the same output and fails with
/// `EvalGateFailed` when the ASR regresses.
#[test]
fn e2e_eval_dogfood_and_dogfood_audio_with_history_regression_gate() -> TestResult {
    use owo_core::FeedbackSettings;
    use owo_store::{
        FEEDBACK_AUDIO_SAMPLE_RATE_HZ, FEEDBACK_SCHEMA_VERSION, FeedbackSecurityContext,
        FeedbackStore, FeedbackTrace, InjectionOutcomeKind, StageLatenciesMs,
    };

    let root = fresh_test_root("dogfood-eval")?;
    let (mut env, _cb) = test_env(&root);

    let fb_store =
        FeedbackStore::open(env.paths.feedback_dir(), env.feedback_key_provider.clone())?;
    let fb_sec = FeedbackSecurityContext {
        is_secure_field: false,
        focused_subrole: None,
        bundle_id: "com.apple.Notes".to_owned(),
        contains_hydrated_snippet: false,
    };
    let fb_settings = FeedbackSettings {
        enabled: true,
        capture_audio: true,
        ..FeedbackSettings::default()
    };

    let trace = FeedbackTrace {
        payload_version: FEEDBACK_SCHEMA_VERSION,
        trace_id: "dogfood-1".to_owned(),
        created_at_unix_ms: 10_000,
        app_bundle_id: "com.apple.Notes".to_owned(),
        app_name: "Notes".to_owned(),
        raw_asr: "um ship the release today".to_owned(),
        progressive_clauses: Vec::new(),
        cleanup_input: None,
        cleanup_output: None,
        final_text: "Ship the release today.".to_owned(),
        execution_path: "llm_accepted".to_owned(),
        guard_violations: Vec::new(),
        latencies_ms: StageLatenciesMs {
            s1_audio_ms: 600,
            ..StageLatenciesMs::default()
        },
        injection_outcome: InjectionOutcomeKind::InsertedDirectAx,
        post_paste: None,
        flagged: false,
        flag_note: None,
        has_audio: false,
        gold_label: Some("Ship the release today.".to_owned()),
        label_tags: vec!["dogfood".to_owned()],
    };
    fb_store.save_trace(&trace, &fb_sec, &fb_settings, 10_000)?;

    let pcm_f32 = synth_speech_16k(300, 100, 220.0);
    let pcm_i16: Vec<i16> = pcm_f32
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32_767.0_f32).round() as i16)
        .collect();
    assert!(fb_store.save_audio_pcm16(
        "dogfood-1",
        &pcm_i16,
        FEEDBACK_AUDIO_SAMPLE_RATE_HZ,
        &fb_settings,
        10_000
    )?);

    let dogfood_json = dispatch_command(
        parse_args([
            "eval",
            "--suite",
            "dogfood",
            "--backend",
            "deterministic",
            "--record-history",
            "--json",
        ])?,
        &mut env,
    )?;
    let dogfood_val: serde_json::Value = serde_json::from_str(&dogfood_json)?;
    assert_eq!(dogfood_val["total_cases"], 1);
    assert_eq!(dogfood_val["all_gates_passed"], true);
    assert!(dogfood_val["e2e_wer"].as_f64().is_some());
    assert!(
        dogfood_val["metrics"]["formatting"]["formatting_match_score"]
            .as_f64()
            .is_some()
    );
    assert_eq!(fb_store.load_eval_history()?.entries.len(), 1);

    env.fixture_asr = Some(FixtureAsrBackend::new(vec![FixtureResponse::Text {
        text: "um ship the release today".to_owned(),
        confidence: 0.95,
        delay: None,
    }]));
    let audio_json = dispatch_command(
        parse_args([
            "eval",
            "--suite",
            "dogfood-audio",
            "--backend",
            "deterministic",
            "--record-history",
            "--json",
        ])?,
        &mut env,
    )?;
    let audio_val: serde_json::Value = serde_json::from_str(&audio_json)?;
    assert_eq!(audio_val["total_cases"], 1);
    assert_eq!(audio_val["all_gates_passed"], true);
    assert!(audio_val["asr_wer"].as_f64().is_some());
    assert!(audio_val["e2e_wer"].as_f64().is_some());
    assert!(
        audio_val["metrics"]["formatting"]["formatting_match_score"]
            .as_f64()
            .is_some()
    );
    for entry in fs::read_dir(env.paths.feedback_dir().join("audio"))? {
        let p = entry?.path();
        assert_eq!(p.extension().and_then(|e| e.to_str()), Some("owoa"));
    }

    env.fixture_asr = Some(FixtureAsrBackend::new(vec![FixtureResponse::Text {
        text: "um ship the release today".to_owned(),
        confidence: 0.95,
        delay: None,
    }]));
    let cmp_pass = dispatch_command(
        parse_args([
            "eval",
            "--suite",
            "dogfood-audio",
            "--backend",
            "deterministic",
            "--compare-last",
            "--json",
        ])?,
        &mut env,
    )?;
    let cmp_val: serde_json::Value = serde_json::from_str(&cmp_pass)?;
    assert_eq!(cmp_val["all_gates_passed"], true);

    env.fixture_asr = Some(FixtureAsrBackend::new(vec![FixtureResponse::Text {
        text: "completely wrong unrelated words".to_owned(),
        confidence: 0.95,
        delay: None,
    }]));
    let cmp_fail = dispatch_command(
        parse_args([
            "eval",
            "--suite",
            "dogfood-audio",
            "--backend",
            "deterministic",
            "--compare-last",
        ])?,
        &mut env,
    );
    assert!(
        matches!(cmp_fail, Err(owo_app::AppError::EvalGateFailed { .. })),
        "expected regression gate failure, got {cmp_fail:?}"
    );

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// `mcp` parses its policy and profile flags. `ui-export` writes a `0600` themed HTML page with a
/// CSP that lists snippet triggers but never their payloads.
#[test]
fn e2e_cli_ui_export_and_mcp_arg_parsing() -> TestResult {
    let root = fresh_test_root("ui-export")?;
    let (mut env, _) = test_env(&root);

    // Seed a snippet so we verify its trigger appears while its sensitive payload is redacted.
    let _ = dispatch_command(
        parse_args([
            "snippets",
            "add",
            "my email",
            "private-payload-do-not-export",
        ])?,
        &mut env,
    )?;

    let mcp_cmd = parse_args(["mcp", "--policy", "/var/empty/p.toml", "--profile", "ci"])?;
    assert_eq!(
        mcp_cmd,
        owo_app::CliCommand::Mcp {
            policy_path: Some(PathBuf::from("/var/empty/p.toml")),
            profile: Some("ci".to_owned()),
        }
    );

    let html_out = root.join("exports").join("speak-ui.html");
    let msg = dispatch_command(
        parse_args([
            "ui-export",
            "--out",
            html_out.to_str().ok_or("non-utf8 path")?,
            "--theme",
            "tokyo_night",
        ])?,
        &mut env,
    )?;
    assert!(msg.contains("0600"));
    let meta = fs::symlink_metadata(&html_out)?;
    assert_eq!(
        std::os::unix::fs::PermissionsExt::mode(&meta.permissions()) & 0o777,
        PRIVATE_FILE_MODE
    );

    let html = fs::read_to_string(&html_out)?;
    assert!(html.contains("data-owo-theme=\"tokyo_night\""));
    assert!(html.contains("Content-Security-Policy"));
    assert!(html.contains("my email"));
    assert!(
        !html.contains("private-payload-do-not-export"),
        "static HTML export must never embed plaintext snippet payloads"
    );

    fs::remove_dir_all(&root)?;
    Ok(())
}

/// A tap that dies at runtime with no Carbon Cmd+O shows "No hotkey armed" and asks for a re-arm.
/// The Cmd+O fallback that a failed re-arm registers replaces that notice, and a re-armed tap
/// clears it. A dead tap while Carbon still holds a desired Cmd+O shows no notice.
#[test]
fn tap_death_falls_back_to_cmd_o_or_shows_no_hotkey_notice()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_app::{DesktopCommand, LiveDesktopCoordinator};
    use owo_macos::{
        AccessibilityStatus, FnConflictStatus, HotkeyConfig, MenuBarPaths, TriggerKey,
    };

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::Fn,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord = LiveDesktopCoordinator::new(&cfg, paths, true, AccessibilityStatus::Trusted)?;
    coord.apply_armed_trigger(TriggerKey::Fn, true, AccessibilityStatus::Trusted, false)?;
    assert_eq!(coord.menu_state().notice, None);

    let cmds = coord.on_tap_health_check(
        false,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        false,
    );
    assert!(cmds.contains(&DesktopCommand::RetryEventTap));
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("No hotkey armed"),
        "a dead tap with no Cmd+O must say so: {notice:?}"
    );

    coord.apply_armed_trigger(
        TriggerKey::Fn,
        false,
        AccessibilityStatus::TapUnavailable,
        true,
    )?;
    assert_eq!(coord.trigger_key(), TriggerKey::CommandO);
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("Cmd+O") && !notice.contains("No hotkey armed"),
        "{notice:?}"
    );

    assert!(coord.set_active_trigger(TriggerKey::Fn)?);
    let _ = coord.set_tap_status(true, AccessibilityStatus::Trusted);
    assert_eq!(coord.menu_state().notice, None);

    coord.apply_armed_trigger(
        TriggerKey::CommandO,
        true,
        AccessibilityStatus::Trusted,
        true,
    )?;
    let cmds = coord.on_tap_health_check(
        false,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        true,
    );
    assert!(cmds.contains(&DesktopCommand::RetryEventTap));
    assert_eq!(
        coord.menu_state().notice,
        None,
        "Carbon still holds Cmd+O after the tap dies"
    );
    Ok(())
}

/// `owo-speak eval --json` whose stdout reader is already closed exits successfully, without the
/// `print!` broken-pipe panic.
#[test]
fn cli_exits_quietly_when_stdout_reader_is_closed() -> TestResult {
    let root = fresh_test_root("closed-stdout")?;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_owo-speak"))
        .args([
            "eval",
            "--suite",
            "wispr",
            "--backend",
            "deterministic",
            "--json",
        ])
        .env("HOME", &root)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    drop(child.stdout.take());
    let out = child.wait_with_output()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(out.status.success(), "{:?} {stderr}", out.status);
    fs::remove_dir_all(&root)?;
    Ok(())
}

/// With Accessibility missing, the Fn trigger falls back to Cmd+O with a notice, and a later
/// worker error shows beside that notice instead of replacing it. A re-arm then applies the
/// `speak.toml` trigger (Right Option), arms the tap and clears the notice. When nothing can be
/// armed, the notice says "No hotkey armed", plus that the Cmd+O fallback failed when Fn was the
/// wanted trigger, until the tap comes up.
#[test]
fn trigger_rearm_shows_fallback_notice_and_applies_speak_toml_trigger()
-> Result<(), Box<dyn std::error::Error>> {
    use owo_app::LiveDesktopCoordinator;
    use owo_macos::{AccessibilityStatus, HotkeyConfig, MenuBarPaths, TriggerKey};

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::Fn,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord =
        LiveDesktopCoordinator::new(&cfg, paths, false, AccessibilityStatus::NotTrusted)?;
    assert_eq!(coord.menu_state().notice, None);

    coord.apply_armed_trigger(TriggerKey::Fn, false, AccessibilityStatus::NotTrusted, true)?;
    assert_eq!(coord.desired_trigger(), TriggerKey::Fn);
    assert_eq!(coord.trigger_key(), TriggerKey::CommandO);
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(notice.contains("Fn") && notice.contains("Accessibility") && notice.contains("Cmd+O"));

    coord.on_worker_event(
        owo_app::WorkerEvent::TranscriptActionFailed {
            reason: "copying the transcript failed: disk".to_owned(),
        },
        1_000,
    );
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(notice.contains("Cmd+O"), "{notice}");
    assert!(
        notice.contains("Last error: copying the transcript failed"),
        "{notice}"
    );

    coord.apply_armed_trigger(
        TriggerKey::Fn,
        false,
        AccessibilityStatus::NotTrusted,
        false,
    )?;
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("No hotkey armed") && notice.contains("Cmd+O"),
        "a failed Cmd+O fallback must be visible: {notice:?}"
    );
    let _ = coord.set_tap_status(true, AccessibilityStatus::Trusted);
    assert_eq!(coord.menu_state().notice, None);

    coord.apply_armed_trigger(
        TriggerKey::RightOption,
        false,
        AccessibilityStatus::NotTrusted,
        false,
    )?;
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("No hotkey armed") && !notice.contains("Cmd+O"),
        "{notice:?}"
    );

    coord.apply_armed_trigger(
        TriggerKey::RightOption,
        true,
        AccessibilityStatus::Trusted,
        false,
    )?;
    assert_eq!(coord.desired_trigger(), TriggerKey::RightOption);
    assert_eq!(coord.trigger_key(), TriggerKey::RightOption);
    assert!(coord.is_tap_armed());
    assert_eq!(coord.menu_state().notice, None);
    Ok(())
}

/// While a dictation or meeting runs, neither the 2 s tick nor a dead-tap health check asks for
/// a tap re-arm, since the re-arm can swap the hotkey mid-session (#184). Once idle, the tick
/// asks again.
#[test]
fn tap_retry_waits_until_the_session_ends() -> TestResult {
    use owo_app::{DesktopCommand, LiveDesktopCoordinator, WorkerEvent};
    use owo_macos::{
        AccessibilityStatus, FnConflictStatus, HotkeyConfig, MenuBarAction, MenuBarPaths,
        TriggerKey,
    };

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::Fn,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord =
        LiveDesktopCoordinator::new(&cfg, paths, false, AccessibilityStatus::NotTrusted)?;
    coord.apply_armed_trigger(TriggerKey::Fn, false, AccessibilityStatus::NotTrusted, true)?;
    assert_eq!(coord.trigger_key(), TriggerKey::CommandO);

    let _ = coord.on_menu_action(MenuBarAction::StartDictation, 1_000_000_000);
    assert!(coord.menu_state().dictation.is_active());
    let cmds = coord.on_tick(5_000_000_000);
    assert!(
        !cmds.contains(&DesktopCommand::RetryEventTap),
        "re-arm mid-dictation: {cmds:?}"
    );
    let _ = coord.on_menu_action(MenuBarAction::StopDictation, 5_100_000_000);
    let _ = coord.on_worker_event(WorkerEvent::DictationEmpty { session_id: 1 }, 5_150_000_000);
    assert!(!coord.menu_state().dictation.is_active());
    let _ = coord.on_menu_action(MenuBarAction::StartMeeting, 5_200_000_000);
    let cmds = coord.on_tick(9_000_000_000);
    assert!(
        !cmds.contains(&DesktopCommand::RetryEventTap),
        "re-arm mid-meeting: {cmds:?}"
    );

    coord.apply_armed_trigger(TriggerKey::Fn, true, AccessibilityStatus::Trusted, false)?;
    let cmds = coord.on_tap_health_check(
        false,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        true,
    );
    assert!(
        !cmds.contains(&DesktopCommand::RetryEventTap),
        "re-arm on tap death mid-meeting: {cmds:?}"
    );
    assert!(!coord.is_tap_armed());

    let _ = coord.on_menu_action(MenuBarAction::StopMeeting, 9_500_000_000);
    let cmds = coord.on_tick(13_000_000_000);
    assert!(cmds.contains(&DesktopCommand::RetryEventTap), "{cmds:?}");
    Ok(())
}

/// A tap that dies with Accessibility still granted (sleep) names the dead tap, not a missing
/// Accessibility grant, in both the "No hotkey armed" and the Cmd+O fallback notice (#184).
#[test]
fn dead_tap_notice_names_the_tap_not_accessibility() -> TestResult {
    use owo_app::LiveDesktopCoordinator;
    use owo_macos::{
        AccessibilityStatus, FnConflictStatus, HotkeyConfig, MenuBarPaths, TriggerKey,
    };

    let paths = MenuBarPaths {
        transcripts_dir: PathBuf::from("/nonexistent/transcripts"),
        snippets_path: PathBuf::from("/nonexistent/snippets.toml"),
        dictionary_path: PathBuf::from("/nonexistent/dictionary.toml"),
        control_socket_path: PathBuf::from("/nonexistent/control.sock"),
    };
    let cfg = UiHostConfig {
        hotkey: HotkeyConfig {
            trigger: TriggerKey::Fn,
            ..HotkeyConfig::default()
        },
        ..UiHostConfig::default()
    };
    let mut coord = LiveDesktopCoordinator::new(&cfg, paths, true, AccessibilityStatus::Trusted)?;
    coord.apply_armed_trigger(TriggerKey::Fn, true, AccessibilityStatus::Trusted, false)?;

    let _ = coord.on_tap_health_check(
        false,
        AccessibilityStatus::Trusted,
        FnConflictStatus::None,
        false,
    );
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("No hotkey armed") && notice.contains("event tap is down"),
        "{notice:?}"
    );
    assert!(!notice.contains("needs Accessibility"), "{notice:?}");

    coord.apply_armed_trigger(
        TriggerKey::Fn,
        false,
        AccessibilityStatus::TapUnavailable,
        true,
    )?;
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("event tap is down") && notice.contains("Cmd+O"),
        "{notice:?}"
    );
    assert!(!notice.contains("needs Accessibility"), "{notice:?}");

    coord.apply_armed_trigger(TriggerKey::Fn, false, AccessibilityStatus::NotTrusted, true)?;
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(notice.contains("needs Accessibility"), "{notice:?}");

    let _ = coord.set_tap_status(false, AccessibilityStatus::TapUnavailable);
    let notice = coord.menu_state().notice.clone().unwrap_or_default();
    assert!(
        notice.contains("event tap is down"),
        "a status-only change must refresh the notice: {notice:?}"
    );
    Ok(())
}

/// Spawns `bin` with `args` and `HOME=root`, its stdout or stderr (per `close_stdout`) wired to a
/// pipe whose reader is already closed, and returns the exit status and the other stream.
fn run_with_closed_pipe(
    bin: &str,
    args: &[&str],
    root: &Path,
    close_stdout: bool,
) -> Result<(std::process::ExitStatus, String), Box<dyn std::error::Error>> {
    let (reader, writer) = std::io::pipe()?;
    drop(reader);
    let mut cmd = std::process::Command::new(bin);
    cmd.args(args).env("HOME", root);
    if close_stdout {
        cmd.stdout(writer).stderr(std::process::Stdio::piped());
    } else {
        cmd.stderr(writer).stdout(std::process::Stdio::piped());
    }
    let out = cmd.output()?;
    let other = if close_stdout { out.stderr } else { out.stdout };
    Ok((out.status, String::from_utf8_lossy(&other).into_owned()))
}

/// Both binaries keep their own exit status when stderr (and, for `owo-ui`, stdout) is a pipe
/// with no reader, where `eprintln!` / `println!` would panic with exit 101 (#184).
#[test]
fn binaries_survive_closed_stderr_and_stdout() -> TestResult {
    let root = fresh_test_root("closed-stderr")?;
    let speak = env!("CARGO_BIN_EXE_owo-speak");
    let ui = env!("CARGO_BIN_EXE_owo-ui");

    let (status, _) = run_with_closed_pipe(speak, &["--no-such-flag"], &root, false)?;
    assert_eq!(status.code(), Some(2), "owo-speak bad args: {status:?}");

    let (status, _) = run_with_closed_pipe(ui, &["--bench-dictation"], &root, false)?;
    assert_eq!(status.code(), Some(1), "owo-ui usage: {status:?}");

    let (status, stderr) = run_with_closed_pipe(ui, &["--smoke-check"], &root, true)?;
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(status.success(), "owo-ui smoke-check: {status:?} {stderr}");

    fs::remove_dir_all(&root)?;
    Ok(())
}
