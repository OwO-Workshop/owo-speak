use super::eval::{eval_case_pipeline, load_eval_cases_for_suite};
use super::*;

/// Two builds of `s3_010`'s prompt get the same spotlighting tag, and another S3 case gets
/// a different one. With OS randomness the tag, and so Qwen3's output, changed every run.
#[test]
fn eval_case_prompts_are_the_same_on_every_run() -> Result<(), Box<dyn std::error::Error>> {
    let (_, cases) = load_eval_cases_for_suite(EvalSuiteFilter::S3, None)?;
    let case = cases
        .iter()
        .find(|c| c.id == "s3_010")
        .ok_or("s3_010 missing from the S3 suite")?;
    let other = cases
        .iter()
        .find(|c| c.id != case.id)
        .ok_or("S3 suite has one case")?;
    let tag = |case: &EvalCase| -> Result<String, Box<dyn std::error::Error>> {
        let ctx = AppContext {
            bundle_id: case.app_context.bundle_id.clone(),
            app_name: case.app_context.app_name.clone(),
            tone: case.app_context.tone,
            selected_text: case.app_context.selected_text.clone(),
            surrounding_context: case.app_context.surrounding_context.clone(),
            is_secure_field: case.app_context.is_secure_field,
        };
        match eval_case_pipeline(case)?.prepare_turn_with_signals(
            &case.raw_asr_input,
            &ctx,
            &ProfileSignals::default(),
            &[],
            false,
        )? {
            PreparedTurn::NeedsLlm(turn) => Ok(turn.prompt.transcript_tag.clone()),
            PreparedTurn::Bypassed(_) => Err(format!("{} bypassed the LLM", case.id).into()),
        }
    };
    assert_eq!(tag(case)?, tag(case)?);
    assert_ne!(tag(case)?, tag(other)?);
    Ok(())
}

#[test]
fn doctor_bundle_is_the_app_the_cli_runs_from() {
    let exe = Path::new("/Applications/Custom/OwO Speak.app/Contents/MacOS/owo-speak");
    assert_eq!(
        resolve_app_bundle(None, Some(exe)),
        PathBuf::from("/Applications/Custom/OwO Speak.app")
    );
    let flag = Path::new("/var/empty/Other.app");
    assert_eq!(resolve_app_bundle(Some(flag), Some(exe)), flag);
}

#[test]
fn doctor_bundle_falls_back_to_the_installed_app_outside_a_bundle() {
    let installed = PathBuf::from("/Applications/OwO Speak.app");
    for exe in [
        Some(Path::new("/opt/owo/target/release/owo-speak")),
        Some(Path::new("/opt/owo/Contents/MacOS/owo-speak")),
        Some(Path::new("/owo-speak")),
        None,
    ] {
        assert_eq!(resolve_app_bundle(None, exe), installed, "{exe:?}");
    }
}

#[test]
fn apple_fn_doctor_check_warns_only_for_a_conflicted_fn_trigger() {
    let conflicted = FnConflictStatus::ShowEmojiAndSymbols;
    assert_eq!(
        apple_fn_doctor_check(TriggerKey::Fn, conflicted).status,
        "warn"
    );
    assert_eq!(
        apple_fn_doctor_check(TriggerKey::Fn, FnConflictStatus::None).status,
        "ok"
    );
    for trigger in [TriggerKey::RightOption, TriggerKey::CommandO] {
        let check = apple_fn_doctor_check(trigger, conflicted);
        assert_eq!(check.status, "ok");
        assert!(check.detail.contains("not used"), "{}", check.detail);
    }
}

#[test]
fn private_dir_check_fails_when_the_listing_is_unreadable() -> Result<(), Box<dyn std::error::Error>>
{
    use std::os::unix::fs::PermissionsExt;

    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("owo-doctor-unlistable-{}", std::process::id()));
    match fs::remove_dir_all(&dir) {
        Err(err) if err.kind() != ErrorKind::NotFound => return Err(err.into()),
        _ => {}
    }
    fs::create_dir_all(&dir)?;
    let _cleanup = AclDirCleanup(dir.clone());
    fs::set_permissions(&dir, fs::Permissions::from_mode(PRIVATE_DIR_MODE))?;
    let status = std::process::Command::new("/bin/chmod")
        .arg("+a")
        .arg("everyone deny list")
        .arg(&dir)
        .status()?;
    assert!(status.success(), "chmod +a failed: {status}");

    let check = inspect_private_dir_perms("store_dir", &dir);
    assert_eq!(check.status, "fail", "{}", check.detail);
    Ok(())
}

/// Strips the ACLs from the test dir and removes it, even when the test fails.
struct AclDirCleanup(PathBuf);

impl Drop for AclDirCleanup {
    fn drop(&mut self) {
        match std::process::Command::new("/bin/chmod")
            .arg("-N")
            .arg(&self.0)
            .status()
        {
            Ok(status) if status.success() => {}
            Ok(status) => eprintln!("test cleanup: chmod -N {}: {status}", self.0.display()),
            Err(err) => eprintln!("test cleanup: chmod -N {}: {err}", self.0.display()),
        }
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!("test cleanup: removing {} failed: {err}", self.0.display());
        }
    }
}

/// Builds `<target>/owo-doctor-models-<label>-<pid>/` with one `m.mlmodelc` bundle.
fn model_fixture(label: &str) -> std::io::Result<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target")
        .join(format!("owo-doctor-models-{label}-{}", std::process::id()));
    if root.exists() {
        fs::remove_dir_all(&root)?;
    }
    fs::create_dir_all(root.join("m.mlmodelc/sub"))?;
    fs::write(root.join("m.mlmodelc/weight.bin"), b"abc")?;
    fs::write(root.join("m.mlmodelc/sub/a.txt"), b"hello")?;
    Ok(root)
}

/// Golden tree hash of [`model_fixture`]'s bundle under `owo-fetch`'s `hash_directory_tree`
/// scheme, computed independently with Python `hashlib`.
const FIXTURE_TREE_SHA256: &str =
    "465c5cd826c441b3220863d05d3fe0b9c1450b473b325e79555041fb419f5450";

/// A one-model `models.toml` pinning `m.mlmodelc` (required) to `extracted_sha256`, plus an
/// optional `gone` bundle that is never installed when `optional_extra`.
fn manifest_for(extracted_sha256: &str, optional_extra: bool) -> String {
    let mut toml = format!(
        "[[models]]\nid = \"m\"\nformat = \"mlmodelc\"\nsha256 = \"x\"\n\
         extracted_sha256 = \"{extracted_sha256}\"\noptional = false\n"
    );
    if optional_extra {
        toml.push_str(
            "[[models]]\nid = \"gone\"\nformat = \"mlx_bundle\"\nsha256 = \"x\"\n\
             extracted_sha256 = \"y\"\noptional = true\n",
        );
    }
    toml
}

#[test]
fn model_digests_reports_ok_for_a_bundle_matching_its_pinned_tree_hash() -> std::io::Result<()> {
    let root = model_fixture("ok")?;
    let checks = inspect_installed_models(&root, &manifest_for(FIXTURE_TREE_SHA256, false));
    fs::remove_dir_all(&root)?;
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].status, "ok", "{}", checks[0].detail);
    assert!(
        checks[0].detail.starts_with("m: OK"),
        "{}",
        checks[0].detail
    );
    Ok(())
}

#[test]
fn model_digests_reports_mismatch_for_a_tampered_bundle() -> std::io::Result<()> {
    let root = model_fixture("mismatch")?;
    fs::write(root.join("m.mlmodelc/sub/a.txt"), b"hellO")?;
    let checks = inspect_installed_models(&root, &manifest_for(FIXTURE_TREE_SHA256, false));
    fs::remove_dir_all(&root)?;
    assert_eq!(checks[0].status, "fail");
    assert!(
        checks[0].detail.contains("MISMATCH"),
        "{}",
        checks[0].detail
    );
    Ok(())
}

#[test]
fn model_digests_reports_missing_required_as_warn_and_optional_as_info() -> std::io::Result<()> {
    let root = model_fixture("missing")?;
    fs::remove_dir_all(root.join("m.mlmodelc"))?;
    let checks = inspect_installed_models(&root, &manifest_for(FIXTURE_TREE_SHA256, true));
    fs::remove_dir_all(&root)?;
    let statuses: Vec<_> = checks.iter().map(|c| c.status.as_str()).collect();
    assert_eq!(statuses, ["warn", "info"]);
    assert!(checks.iter().all(|c| c.detail.contains("not installed")));
    Ok(())
}

#[test]
fn model_digests_fails_on_a_symlink_inside_a_bundle() -> std::io::Result<()> {
    let root = model_fixture("symlink")?;
    std::os::unix::fs::symlink("weight.bin", root.join("m.mlmodelc/link"))?;
    let checks = inspect_installed_models(&root, &manifest_for(FIXTURE_TREE_SHA256, false));
    fs::remove_dir_all(&root)?;
    assert_eq!(checks[0].status, "fail");
    assert!(checks[0].detail.contains("symlink"), "{}", checks[0].detail);
    Ok(())
}

#[test]
fn model_digests_fails_on_a_top_level_symlink_or_unknown_format() -> std::io::Result<()> {
    let root = model_fixture("toplink")?;
    fs::rename(root.join("m.mlmodelc"), root.join("real"))?;
    std::os::unix::fs::symlink("real", root.join("m.mlmodelc"))?;
    let linked = inspect_installed_models(&root, &manifest_for(FIXTURE_TREE_SHA256, false));
    let unknown = inspect_installed_models(
        &root,
        &manifest_for(FIXTURE_TREE_SHA256, false).replace("mlmodelc", "onnx"),
    );
    fs::remove_dir_all(&root)?;
    assert_eq!(linked[0].status, "fail");
    assert!(linked[0].detail.contains("symlink"), "{}", linked[0].detail);
    assert_eq!(unknown[0].status, "fail");
    assert!(
        unknown[0].detail.contains("unknown model format"),
        "{}",
        unknown[0].detail
    );
    Ok(())
}

#[test]
fn embedded_owo_fetch_manifest_parses() {
    assert!(
        toml::from_str::<PinnedManifest>(PINNED_MODELS_TOML).is_ok_and(|m| !m.models.is_empty())
    );
}

#[test]
fn doctor_reports_diarizer_backend_fallback_and_ready_bundle() -> AppResult<()> {
    let raw_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("owo-doctor-diarizer-{}", std::process::id()));
    if raw_root.exists() {
        fs::remove_dir_all(&raw_root).map_err(|source| AppError::Io {
            context: "clean diarizer doctor fixture",
            source,
        })?;
    }
    let raw_models_dir = raw_root.join("models");
    fs::create_dir_all(&raw_models_dir).map_err(|source| AppError::Io {
        context: "create diarizer doctor models dir",
        source,
    })?;
    let root = fs::canonicalize(&raw_root).map_err(|source| AppError::Io {
        context: "canonicalize diarizer doctor root",
        source,
    })?;
    let models_dir = root.join("models");

    struct NoopClipboard;
    impl ClipboardCopier for NoopClipboard {
        fn copy_text(&self, _text: &str) -> AppResult<()> {
            Ok(())
        }
    }

    let env = AppEnv {
        paths: AppPaths {
            store_dir: root.join("transcripts"),
            vocab_dir: root.join("vocab"),
            config_path: root.join("speak.toml"),
            control_socket_path: root.join("control.sock"),
            app_support_dir: root.clone(),
            models_dir: models_dir.clone(),
        },
        key_provider: owo_core::InMemoryKeyProvider::new(),
        feedback_key_provider: owo_core::InMemoryKeyProvider::new(),
        clipboard: NoopClipboard,
        fixture_asr: None,
    };
    let live = DoctorBackendStatus {
        asr: "parakeet-tdt".to_owned(),
        asr_fallback_reason: None,
        cleanup: "deterministic".to_owned(),
        cleanup_fallback_reason: None,
        lora_adapter: None,
    };

    let report_missing = build_doctor_report(&env, None, Some(&live))?;
    let diarizer_missing = report_missing
        .checks
        .iter()
        .find(|c| c.name == "diarizer_backend")
        .ok_or_else(|| AppError::Config {
            context: "doctor diarizer check",
            message: "missing diarizer_backend row".to_owned(),
        })?;
    assert_eq!(diarizer_missing.status, "info");
    assert!(diarizer_missing.detail.contains("fallback=others"));

    let bundle = models_dir.join(format!(
        "{}.mlmodelc",
        owo_meeting::DEFAULT_DIARIZER_MODEL_ID
    ));
    fs::create_dir_all(&bundle).map_err(|source| AppError::Io {
        context: "create diarizer mlmodelc bundle",
        source,
    })?;
    fs::write(bundle.join("coremldata.bin"), b"compiled-coreml-diarizer").map_err(|source| {
        AppError::Io {
            context: "write diarizer coremldata",
            source,
        }
    })?;

    let report_ready = build_doctor_report(&env, None, Some(&live))?;
    let diarizer_ready = report_ready
        .checks
        .iter()
        .find(|c| c.name == "diarizer_backend")
        .ok_or_else(|| AppError::Config {
            context: "doctor diarizer check",
            message: "missing diarizer_backend row".to_owned(),
        })?;
    assert_eq!(diarizer_ready.status, "ok");
    assert!(diarizer_ready.detail.contains("ready model="));

    fs::remove_dir_all(&root).map_err(|source| AppError::Io {
        context: "remove diarizer doctor fixture",
        source,
    })?;
    Ok(())
}

#[test]
fn save_speak_config_enforces_schema_version_0600_0700_and_roundtrips()
-> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::fs::PermissionsExt;

    let target_dir = fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target"))?;
    let root = target_dir.join(format!("owo-save-config-{}", std::process::id()));
    match fs::remove_dir_all(&root) {
        Err(err) if err.kind() != ErrorKind::NotFound => return Err(err.into()),
        _ => {}
    }
    let cfg_dir = root.join("owo");
    fs::create_dir_all(&cfg_dir)?;
    fs::set_permissions(&cfg_dir, fs::Permissions::from_mode(0o755))?;
    let cfg_path = cfg_dir.join("speak.toml");
    fs::write(&cfg_path, "mux_control_socket_enabled = false\n")?;
    fs::set_permissions(&cfg_path, fs::Permissions::from_mode(0o644))?;

    let mut cfg = SpeakConfig::default();
    cfg.meetings.control_socket_enabled = false;
    cfg.audio.vad_aggressiveness = 3;
    cfg.public_glossary = vec!["OwO".to_owned(), "CoreML".to_owned()];

    let written = save_speak_config(&cfg_path, &cfg)?;
    let dir_mode = fs::symlink_metadata(&cfg_dir)?.permissions().mode() & 0o7777;
    let file_mode = fs::symlink_metadata(&written)?.permissions().mode() & 0o7777;
    assert_eq!(dir_mode, PRIVATE_DIR_MODE);
    assert_eq!(file_mode, PRIVATE_FILE_MODE);

    let raw = fs::read_to_string(&written)?;
    assert!(
        raw.contains("schema_version = 1"),
        "missing schema_version = 1:\n{raw}"
    );
    let loaded = load_speak_config(&cfg_path)?;
    assert_eq!(loaded, cfg);

    let invalid = SpeakConfig {
        schema_version: 0,
        ..SpeakConfig::default()
    };
    assert!(save_speak_config(&cfg_path, &invalid).is_err());

    fs::write(
        &cfg_path,
        "schema_version = 1\nmux_control_socket_enabled = false\n",
    )?;
    fs::set_permissions(&cfg_path, fs::Permissions::from_mode(PRIVATE_FILE_MODE))?;
    let loaded_alias = load_speak_config(&cfg_path)?;
    assert_eq!(loaded_alias.schema_version, 1);
    assert!(!loaded_alias.meetings.control_socket_enabled);
    let rewritten = save_speak_config(&cfg_path, &loaded_alias)?;
    let rewritten_raw = fs::read_to_string(&rewritten)?;
    assert!(rewritten_raw.contains("schema_version = 1"));
    assert_eq!(
        fs::symlink_metadata(&rewritten)?.permissions().mode() & 0o7777,
        PRIVATE_FILE_MODE
    );
    let reloaded_alias = load_speak_config(&cfg_path)?;
    assert!(!reloaded_alias.meetings.control_socket_enabled);

    fs::remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn internal_keychain_purge_parses_strictly_and_deletes_only_targeted_key()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::cli::parse_args;
    use owo_core::{
        DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT, DEFAULT_KEYCHAIN_ACCOUNT, InMemoryKeyProvider,
    };

    let parsed_tr = parse_args([
        "internal-keychain-purge",
        "--account",
        DEFAULT_KEYCHAIN_ACCOUNT,
        "--yes",
    ])?;
    assert_eq!(
        parsed_tr,
        CliCommand::InternalKeychainPurge {
            target: KeychainPurgeTarget::Transcript,
            yes: true,
        }
    );

    let parsed_fb = parse_args([
        "internal-keychain-purge",
        "--account",
        DEFAULT_FEEDBACK_KEYCHAIN_ACCOUNT,
        "--yes",
    ])?;
    assert_eq!(
        parsed_fb,
        CliCommand::InternalKeychainPurge {
            target: KeychainPurgeTarget::Feedback,
            yes: true,
        }
    );

    assert!(parse_args(["internal-keychain-purge"]).is_err());
    assert!(
        parse_args([
            "internal-keychain-purge",
            "--account",
            "arbitrary-other-key",
            "--yes",
        ])
        .is_err()
    );
    assert!(
        parse_args([
            "internal-keychain-purge",
            "--account",
            DEFAULT_KEYCHAIN_ACCOUNT,
            "--bogus",
        ])
        .is_err()
    );

    #[derive(Clone)]
    struct SharedKey(Arc<InMemoryKeyProvider>);
    impl KeyProvider for SharedKey {
        fn get_or_create_key(&self) -> owo_core::OwoResult<owo_core::MasterKey> {
            self.0.get_or_create_key()
        }
        fn load_key(&self) -> owo_core::OwoResult<Option<owo_core::MasterKey>> {
            self.0.load_key()
        }
        fn delete_key(&self) -> owo_core::OwoResult<()> {
            self.0.delete_key()
        }
    }

    struct NoopClipboard;
    impl ClipboardCopier for NoopClipboard {
        fn copy_text(&self, _text: &str) -> AppResult<()> {
            Ok(())
        }
    }

    let mut env = AppEnv {
        paths: AppPaths {
            store_dir: PathBuf::from("/nonexistent/store"),
            vocab_dir: PathBuf::from("/nonexistent/vocab"),
            config_path: PathBuf::from("/nonexistent/speak.toml"),
            control_socket_path: PathBuf::from("/nonexistent/control.sock"),
            app_support_dir: PathBuf::from("/nonexistent/speak"),
            models_dir: PathBuf::from("/nonexistent/models"),
        },
        key_provider: SharedKey(Arc::new(InMemoryKeyProvider::new())),
        feedback_key_provider: SharedKey(Arc::new(InMemoryKeyProvider::new())),
        clipboard: NoopClipboard,
        fixture_asr: None,
    };

    let _ = env.key_provider.get_or_create_key()?;
    let _ = env.feedback_key_provider.get_or_create_key()?;

    let missing_yes = dispatch_command(
        CliCommand::InternalKeychainPurge {
            target: KeychainPurgeTarget::Transcript,
            yes: false,
        },
        &mut env,
    );
    assert!(missing_yes.is_err());
    assert!(env.key_provider.load_key()?.is_some());

    let out_tr = dispatch_command(parsed_tr, &mut env)?;
    assert!(out_tr.contains("transcript vault"));
    assert!(env.key_provider.load_key()?.is_none());
    assert!(env.feedback_key_provider.load_key()?.is_some());

    let out_fb = dispatch_command(parsed_fb, &mut env)?;
    assert!(out_fb.contains("feedback vault"));
    assert!(env.feedback_key_provider.load_key()?.is_none());

    let idempotent = dispatch_command(
        CliCommand::InternalKeychainPurge {
            target: KeychainPurgeTarget::Transcript,
            yes: true,
        },
        &mut env,
    )?;
    assert!(idempotent.contains("transcript vault"));
    Ok(())
}
