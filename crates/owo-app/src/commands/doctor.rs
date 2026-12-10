use super::*;

/// Doctor row for `AppleFnUsageType`: WARNs only when `trigger` is `Fn` and macOS claims the Globe key.
pub(super) fn apple_fn_doctor_check(
    trigger: TriggerKey,
    conflict: FnConflictStatus,
) -> DoctorCheck {
    let (status, detail) = match (trigger, conflict) {
        (TriggerKey::Fn, FnConflictStatus::None) => {
            ("ok", "AppleFnUsageType = 0 (no Fn key conflict)".to_owned())
        }
        (TriggerKey::Fn, other) => (
            "warn",
            format!(
                "AppleFnUsageType conflict ({other:?}): set System Settings -> Keyboard -> Press 🌐 key to Do Nothing"
            ),
        ),
        (other, _) => (
            "ok",
            format!("Globe/Fn key not used (dictation trigger is {other:?})"),
        ),
    };
    DoctorCheck {
        name: "apple_fn_usage_type".to_owned(),
        status: status.to_owned(),
        detail,
    }
}

/// Executes all local `owo-speak doctor` checks, in this order: platform, macOS version (>= 15),
/// `RLIMIT_CORE == 0`, TCC (Accessibility; Audio Capture is info only, as it has no preflight
/// API), `AppleFnUsageType`, a read-only Keychain key probe, `0700`/`0600` store and vocab dirs,
/// the `control.sock` default-on/opt-out status, the XPC bundle, one `model_digests` row per pinned model
/// plus a warning for a legacy models dir, then the active ASR and cleanup backends.
///
/// A backend running on a fallback is a `warn` row naming the reason; a live backend of
/// `unavailable` (nothing opened) is `fail`. `healthy` is false when any row is `fail`. An
/// unreadable `speak.toml` is a `fail` row and the rest is checked with the defaults. Setting
/// `RLIMIT_CORE = 0` is a side effect of the check. Never returns `Err`.
///
/// `live` is the backend status `owo-core.xpc` already reported (from `owo-ui`); when given, the
/// backend rows echo it instead of probing bundles and loading the cleanup model in-process.
pub fn build_doctor_report<K, C>(
    env: &AppEnv<K, C>,
    bundle_override: Option<&Path>,
    live: Option<&DoctorBackendStatus>,
) -> AppResult<DoctorReport>
where
    K: KeyProvider,
    C: ClipboardCopier,
{
    let mut checks = Vec::new();

    checks.push(DoctorCheck {
        name: "platform_arch".to_owned(),
        status: "ok".to_owned(),
        detail: "aarch64-apple-darwin (Apple Silicon M-series)".to_owned(),
    });

    let os_version = read_macos_version();
    let os_major = os_version
        .split('.')
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    checks.push(DoctorCheck {
        name: "macos_version".to_owned(),
        status: if os_major >= 15 { "ok" } else { "fail" }.to_owned(),
        detail: format!("macOS {os_version} (requires >= 15.0)"),
    });

    let core_disabled = disable_core_dumps().is_ok();
    checks.push(DoctorCheck {
        name: "rlimit_core_zero".to_owned(),
        status: if core_disabled { "ok" } else { "fail" }.to_owned(),
        detail: if core_disabled {
            "RLIMIT_CORE = 0 active".to_owned()
        } else {
            "failed to set RLIMIT_CORE = 0".to_owned()
        },
    });

    let ax = accessibility_status();
    let ax_status = match ax {
        AccessibilityStatus::Trusted => ("ok", "kTCCServiceAccessibility granted"),
        AccessibilityStatus::NotTrusted => (
            "warn",
            "kTCCServiceAccessibility not granted (required for cursor injection & Fn hotkey)",
        ),
        AccessibilityStatus::TapUnavailable => (
            "warn",
            "kTCCServiceAccessibility stale (CGEventTap unavailable; re-toggle in System Settings)",
        ),
    };
    checks.push(DoctorCheck {
        name: "tcc_accessibility".to_owned(),
        status: ax_status.0.to_owned(),
        detail: ax_status.1.to_owned(),
    });
    checks.push(DoctorCheck {
        name: "tcc_audio_capture".to_owned(),
        status: "info".to_owned(),
        detail: "kTCCServiceAudioCapture has no public macOS preflight API; verified at meeting tap start (zero Screen Recording)".to_owned(),
    });

    let cfg = match load_speak_config(&env.paths.config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            checks.push(DoctorCheck {
                name: "speak_config".to_owned(),
                status: "fail".to_owned(),
                detail: format!("speak.toml unreadable, checking with defaults: {err}"),
            });
            SpeakConfig::default()
        }
    };
    let trigger =
        resolve_trigger_with_override(std::env::var("OWO_SPEAK_TRIGGER").ok().as_deref(), &cfg);
    checks.push(apple_fn_doctor_check(trigger, check_fn_conflict(trigger)));

    match env.key_provider.load_key() {
        Ok(Some(_)) => checks.push(DoctorCheck {
            name: "keychain_master_key".to_owned(),
            status: "ok".to_owned(),
            detail: "256-bit AEAD master key present (WhenUnlockedThisDeviceOnly)".to_owned(),
        }),
        Ok(None) => checks.push(DoctorCheck {
            name: "keychain_master_key".to_owned(),
            status: "info".to_owned(),
            detail: "master key will be generated on first encrypted transcript save".to_owned(),
        }),
        Err(err) => checks.push(DoctorCheck {
            name: "keychain_master_key".to_owned(),
            status: "warn".to_owned(),
            detail: format!("key provider check returned: {err}"),
        }),
    }

    checks.push(inspect_private_dir_perms(
        "store_dir_permissions",
        &env.paths.store_dir,
    ));
    checks.push(inspect_private_dir_perms(
        "vocab_dir_permissions",
        &env.paths.vocab_dir,
    ));

    let sock_exists = env.paths.control_socket_path.exists();
    let (sock_status, sock_detail) = if !cfg.meetings.control_socket_enabled && !sock_exists {
        (
            "ok",
            "control.sock disabled in speak.toml and absent on disk".to_owned(),
        )
    } else if cfg.meetings.control_socket_enabled {
        (
            "ok",
            format!("control.sock enabled (default-on; exists={sock_exists})"),
        )
    } else {
        (
            "warn",
            format!(
                "control.sock exists at {} while disabled in speak.toml",
                env.paths.control_socket_path.display()
            ),
        )
    };
    checks.push(DoctorCheck {
        name: "control_socket".to_owned(),
        status: sock_status.to_owned(),
        detail: sock_detail,
    });

    let running_exe = std::env::current_exe().and_then(fs::canonicalize).ok();
    let bundle = resolve_app_bundle(bundle_override, running_exe.as_deref());
    let xpc_plist = bundle
        .join("Contents/XPCServices/dev.constdecimalserrno.owo-speak.core.xpc/Contents/Info.plist");
    if xpc_plist.is_file() {
        checks.push(DoctorCheck {
            name: "xpc_service_bundle".to_owned(),
            status: "ok".to_owned(),
            detail: format!("embedded XPC bundle verified at {}", xpc_plist.display()),
        });
    } else {
        checks.push(DoctorCheck {
            name: "xpc_service_bundle".to_owned(),
            status: "info".to_owned(),
            detail: format!(
                "no app bundle at {} (install OwO Speak.app or pass `--bundle <path>`)",
                bundle.display()
            ),
        });
    }

    checks.extend(inspect_installed_models(
        &env.paths.models_dir,
        PINNED_MODELS_TOML,
    ));
    let legacy_models_dir = env.paths.app_support_dir.join("models");
    if legacy_models_dir != env.paths.models_dir && legacy_models_dir.is_dir() {
        checks.push(DoctorCheck {
            name: "legacy_models_dir".to_owned(),
            status: "warn".to_owned(),
            detail: format!(
                "models in {} are ignored (sandboxed owo-core.xpc cannot read them); move them into {}",
                legacy_models_dir.display(),
                env.paths.models_dir.display()
            ),
        });
    }

    let backends = match live {
        Some(live) => {
            checks.extend(live_backend_checks(live));
            live.clone()
        }
        None => {
            let env_asr = std::env::var("OWO_SPEAK_ASR_MODEL").ok();
            let preferred_asr_model =
                crate::live_app::resolve_asr_model_id(env_asr.as_deref(), &cfg);
            let asr_probe = crate::live_app::probe_live_asr_backend(
                Some(&env.paths.models_dir),
                Some(preferred_asr_model.as_str()),
            );
            let asr_label = asr_probe.flavor.label().to_owned();
            let asr_check = match (&asr_probe.bundle_path, &asr_probe.fallback_reason) {
                (Some(bundle), None) => DoctorCheck {
                    name: "asr_backend".to_owned(),
                    status: "ok".to_owned(),
                    detail: format!("active={asr_label} (bundle={})", bundle.display()),
                },
                (_, Some(reason)) => DoctorCheck {
                    name: "asr_backend".to_owned(),
                    status: "warn".to_owned(),
                    detail: format!("FALLBACK active={asr_label} ({reason})"),
                },
                (None, None) => DoctorCheck {
                    name: "asr_backend".to_owned(),
                    status: "info".to_owned(),
                    detail: format!("active={asr_label}"),
                },
            };
            checks.push(asr_check);

            let cleanup_res = resolve_live_cleanup_backend(
                Some(&env.paths.models_dir),
                cfg.runtime.dictation.cleanup_provider,
                cfg.cleanup.model.as_str(),
                cfg.runtime.lora_adapter_path.as_deref(),
            );
            let cleanup_label = cleanup_res.label.to_owned();
            let lora_display = cleanup_res
                .lora_adapter
                .as_ref()
                .map(|p| p.display().to_string());
            let cleanup_check = if cleanup_label == "qwen3-metal" {
                DoctorCheck {
                    name: "cleanup_backend".to_owned(),
                    status: "ok".to_owned(),
                    detail: match (&cleanup_res.model_dir, &lora_display) {
                        (Some(dir), Some(lora)) => {
                            format!(
                                "active={cleanup_label} (model={}, lora={lora})",
                                dir.display()
                            )
                        }
                        (Some(dir), None) => {
                            format!("active={cleanup_label} (model={})", dir.display())
                        }
                        _ => format!("active={cleanup_label}"),
                    },
                }
            } else if cfg.runtime.dictation.cleanup_provider == CleanupProvider::Deterministic {
                DoctorCheck {
                    name: "cleanup_backend".to_owned(),
                    status: "ok".to_owned(),
                    detail: format!("active={cleanup_label} (configured via speak.toml)"),
                }
            } else {
                let reason = cleanup_res
                    .fallback_reason
                    .as_deref()
                    .unwrap_or("qwen3-metal unavailable");
                DoctorCheck {
                    name: "cleanup_backend".to_owned(),
                    status: "warn".to_owned(),
                    detail: format!("FALLBACK active={cleanup_label} ({reason})"),
                }
            };
            checks.push(cleanup_check);

            DoctorBackendStatus {
                asr: asr_label,
                asr_fallback_reason: asr_probe.fallback_reason,
                cleanup: cleanup_label,
                cleanup_fallback_reason: cleanup_res.fallback_reason,
                lora_adapter: lora_display,
            }
        }
    };

    let diarizer_probe = owo_meeting::probe_diarizer_bundle(
        Some(&env.paths.models_dir),
        owo_meeting::DEFAULT_DIARIZER_MODEL_ID,
    );
    let diarizer_check = if let Some(bundle) = &diarizer_probe.bundle_path {
        DoctorCheck {
            name: "diarizer_backend".to_owned(),
            status: "ok".to_owned(),
            detail: format!(
                "ready model={} (bundle={})",
                diarizer_probe.model_id,
                bundle.display()
            ),
        }
    } else {
        let reason = diarizer_probe
            .fallback_reason
            .as_deref()
            .unwrap_or("optional diarizer bundle not installed; degrades gracefully to Others");
        DoctorCheck {
            name: "diarizer_backend".to_owned(),
            status: "info".to_owned(),
            detail: format!("fallback=others ({reason})"),
        }
    };
    checks.push(diarizer_check);

    let healthy = !checks.iter().any(|c| c.status == "fail");
    Ok(DoctorReport {
        healthy,
        backends,
        checks,
    })
}

/// `asr_backend` / `cleanup_backend` checks for an already-known backend status.
///
/// A fallback is `warn`; an active backend of `unavailable` is `fail`, since nothing opened and
/// dictation can't run.
pub(super) fn live_backend_checks(live: &DoctorBackendStatus) -> [DoctorCheck; 2] {
    let check = |name: &str, active: &str, reason: &Option<String>, extra: String| DoctorCheck {
        name: name.to_owned(),
        status: match (active, reason) {
            ("unavailable", _) => "fail",
            (_, Some(_)) => "warn",
            (_, None) => "ok",
        }
        .to_owned(),
        detail: match reason {
            Some(reason) => format!("FALLBACK active={active} ({reason})"),
            None => format!("active={active}{extra}"),
        },
    };
    let lora = live
        .lora_adapter
        .as_ref()
        .map(|l| format!(" (lora={l})"))
        .unwrap_or_default();
    [
        check(
            "asr_backend",
            &live.asr,
            &live.asr_fallback_reason,
            String::new(),
        ),
        check(
            "cleanup_backend",
            &live.cleanup,
            &live.cleanup_fallback_reason,
            lora,
        ),
    ]
}

/// Doctor row `name` for a private dir: `ok` when `dir` is `0700` and every regular file
/// directly inside is `0600`, `fail` for a symlink or any other mode, `info` when it does not
/// exist yet, `warn` when it cannot be inspected. An unreadable listing or entry is `fail`; an
/// entry that vanished mid-scan is skipped.
pub(super) fn inspect_private_dir_perms(name: &str, dir: &Path) -> DoctorCheck {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return DoctorCheck {
                    name: name.to_owned(),
                    status: "fail".to_owned(),
                    detail: format!("{} is a symlink (forbidden)", dir.display()),
                };
            }
            let mode = meta.mode() & 0o7777;
            if mode == PRIVATE_DIR_MODE {
                let listing = fs::read_dir(dir).and_then(|read_dir| {
                    read_dir
                        .filter_map(|entry| {
                            let path = match entry {
                                Ok(entry) => entry.path(),
                                Err(err) => return Some(Err(err)),
                            };
                            match fs::symlink_metadata(&path) {
                                Ok(fmeta) => Some(Ok((path, fmeta))),
                                Err(err) if err.kind() == ErrorKind::NotFound => None,
                                Err(err) => Some(Err(err)),
                            }
                        })
                        .collect::<std::io::Result<Vec<_>>>()
                });
                let entries = match listing {
                    Ok(entries) => entries,
                    Err(err) => {
                        return DoctorCheck {
                            name: name.to_owned(),
                            status: "fail".to_owned(),
                            detail: format!("cannot list {}: {err}", dir.display()),
                        };
                    }
                };
                for (path, fmeta) in entries {
                    if fmeta.is_file() && (fmeta.mode() & 0o7777) != PRIVATE_FILE_MODE {
                        return DoctorCheck {
                            name: name.to_owned(),
                            status: "fail".to_owned(),
                            detail: format!(
                                "{} has mode {:04o} (expected 0600)",
                                path.display(),
                                fmeta.mode() & 0o7777
                            ),
                        };
                    }
                }
                DoctorCheck {
                    name: name.to_owned(),
                    status: "ok".to_owned(),
                    detail: format!("{} is 0700 (files 0600)", dir.display()),
                }
            } else {
                DoctorCheck {
                    name: name.to_owned(),
                    status: "fail".to_owned(),
                    detail: format!("{} has mode {mode:04o} (expected 0700)", dir.display()),
                }
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => DoctorCheck {
            name: name.to_owned(),
            status: "info".to_owned(),
            detail: format!("{} not created yet (will initialize 0700)", dir.display()),
        },
        Err(err) => DoctorCheck {
            name: name.to_owned(),
            status: "warn".to_owned(),
            detail: format!("cannot inspect {}: {err}", dir.display()),
        },
    }
}

/// `owo-fetch`'s pinned model manifest, read as data so `owo-app` never links `owo-fetch`'s transport.
pub(super) const PINNED_MODELS_TOML: &str = include_str!("../../../owo-fetch/models.toml");

/// The parts of `owo-fetch`'s `models.toml` the doctor reads; unknown keys are ignored.
#[derive(Deserialize)]
pub(super) struct PinnedManifest {
    /// Every pinned model, in manifest order; the doctor emits one row per entry.
    pub(super) models: Vec<PinnedModel>,
}

/// One pinned model from `models.toml`.
#[derive(Deserialize)]
pub(super) struct PinnedModel {
    /// Model id; also the stem of its installed name.
    pub(super) id: String,
    /// Install format (`mlmodelc`, `mlx_bundle`, `safetensors` or `gguf`).
    pub(super) format: String,
    /// SHA-256 of the downloaded artifact; the expected digest when there is no extracted one.
    pub(super) sha256: String,
    /// Tree hash of the extracted bundle, for formats installed as a directory.
    pub(super) extracted_sha256: Option<String>,
    /// A missing optional model is `info`; a missing required one is `warn`.
    pub(super) optional: bool,
}

impl PinnedModel {
    /// Mirrors `owo-fetch`'s `ModelEntry::installed_name`; `None` for a format it would reject.
    pub(super) fn installed_name(&self) -> Option<String> {
        match self.format.as_str() {
            "mlmodelc" => Some(format!("{}.mlmodelc", self.id)),
            "mlx_bundle" => Some(self.id.clone()),
            "safetensors" => Some(format!("{}.safetensors", self.id)),
            "gguf" => Some(format!("{}.gguf", self.id)),
            _ => None,
        }
    }
}

/// One `model_digests` doctor row per model in `manifest_toml`, checked against `models_dir`.
///
/// A row is `ok` when the installed bundle or file hashes to its pinned digest, `fail` on a
/// mismatch, a symlink or special file, a hash or inspect error, or an unknown format, and
/// `warn` (required) or `info` (optional) when not installed. A missing `models_dir` is one
/// `info` row; an unparseable manifest is one `fail` row.
pub(super) fn inspect_installed_models(models_dir: &Path, manifest_toml: &str) -> Vec<DoctorCheck> {
    let check = |status: &str, detail: String| DoctorCheck {
        name: "model_digests".to_owned(),
        status: status.to_owned(),
        detail,
    };
    if !models_dir.is_dir() {
        return vec![check(
            "info",
            format!(
                "no local models in {} (install via isolated `owo-fetch`)",
                models_dir.display()
            ),
        )];
    }
    let manifest = match toml::from_str::<PinnedManifest>(manifest_toml) {
        Ok(m) => m,
        Err(err) => {
            return vec![check(
                "fail",
                format!("embedded models.toml unreadable: {err}"),
            )];
        }
    };
    manifest
        .models
        .iter()
        .map(|model| {
            let Some(name) = model.installed_name() else {
                return check(
                    "fail",
                    format!("{}: unknown model format `{}`", model.id, model.format),
                );
            };
            let path = models_dir.join(name);
            let expected = model.extracted_sha256.as_deref().unwrap_or(&model.sha256);
            match fs::symlink_metadata(&path) {
                Err(err) if err.kind() == ErrorKind::NotFound => check(
                    if model.optional { "info" } else { "warn" },
                    format!(
                        "{}: not installed ({})",
                        model.id,
                        if model.optional {
                            "optional"
                        } else {
                            "required"
                        }
                    ),
                ),
                Err(err) => check("fail", format!("{}: cannot inspect: {err}", model.id)),
                Ok(meta) => {
                    let hashed = if meta.is_dir() {
                        hash_model_tree(&path)
                    } else if meta.is_file() {
                        hash_model_file(&path)
                    } else {
                        Err(std::io::Error::other(
                            "symlink or special file, not a model",
                        ))
                    };
                    match hashed {
                        Ok(actual) if actual == expected => {
                            check("ok", format!("{}: OK ({expected})", model.id))
                        }
                        Ok(actual) => check(
                            "fail",
                            format!("{}: MISMATCH (expected {expected}, got {actual})", model.id),
                        ),
                        Err(err) => check("fail", format!("{}: cannot hash: {err}", model.id)),
                    }
                }
            }
        })
        .collect()
}

/// Same fingerprint as `owo-fetch`'s `hash_directory_tree`: files sorted by POSIX relative path,
/// each fed as `F\0<rel>\0<len u64 LE>` then its bytes. Symlinks and special files are errors.
pub(super) fn hash_model_tree(root: &Path) -> std::io::Result<String> {
    let mut files = Vec::new();
    collect_model_files(root, String::new(), &mut files)?;
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut hasher = Sha256::new();
    for (rel, abs) in files {
        let mut file = open_nofollow(&abs)?;
        hasher.update(b"F\0");
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(file.metadata()?.len().to_le_bytes());
        stream_into(&mut file, &mut hasher)?;
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Plain SHA-256 of a single-file model (`safetensors` / `gguf`).
pub(super) fn hash_model_file(path: &Path) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    stream_into(&mut open_nofollow(path)?, &mut hasher)?;
    Ok(hex_lower(&hasher.finalize()))
}

/// Appends every regular file under `dir` to `out` as (`/`-joined path relative to the bundle
/// root, absolute path), prefixing `rel`. Fails on a symlink or special file, or a read error.
pub(super) fn collect_model_files(
    dir: &Path,
    rel: String,
    out: &mut Vec<(String, PathBuf)>,
) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let child_rel = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_model_files(&entry.path(), child_rel, out)?;
        } else if kind.is_file() {
            out.push((child_rel, entry.path()));
        } else {
            return Err(std::io::Error::other(format!(
                "symlink or special file `{child_rel}` inside model bundle"
            )));
        }
    }
    Ok(())
}

/// Opens `path` read-only with `O_NOFOLLOW`, so a symlink swapped in after the type check fails
/// to open rather than being hashed.
pub(super) fn open_nofollow(path: &Path) -> std::io::Result<fs::File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

/// Feeds the rest of `file` into `hasher` in 64 KiB reads, without loading it whole.
/// Fails on a read error.
pub(super) fn stream_into(file: &mut fs::File, hasher: &mut Sha256) -> std::io::Result<()> {
    let mut buf = [0_u8; 65_536];
    loop {
        match file.read(&mut buf)? {
            0 => return Ok(()),
            n => hasher.update(&buf[..n]),
        }
    }
}

/// Lower-case hex encoding of `bytes`.
pub(super) fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `sw_vers -productVersion`, trimmed, or `"unknown"` when it fails or prints nothing.
pub(super) fn read_macos_version() -> String {
    Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Plain-text `owo-speak doctor` output: a backends line, one `[STATUS] name: detail` line per
/// check, then the overall verdict.
pub(super) fn render_doctor_text(report: &DoctorReport) -> String {
    let mut out = String::from("OwO Speak Doctor\n");
    out.push_str(&format!(
        "  Backends: asr={}, cleanup={}{}\n",
        report.backends.asr,
        report.backends.cleanup,
        report
            .backends
            .lora_adapter
            .as_deref()
            .map(|p| format!(", lora={p}"))
            .unwrap_or_default()
    ));
    for check in &report.checks {
        out.push_str(&format!(
            "  [{}] {}: {}\n",
            check.status.to_uppercase(),
            check.name,
            check.detail
        ));
    }
    out.push_str(if report.healthy {
        "Overall: HEALTHY\n"
    } else {
        "Overall: ISSUES DETECTED\n"
    });
    out
}

/// `owo-speak models`: points at `owo-fetch`, since the core has no network access. `subcommand`
/// (default `help`) is echoed as an `owo-fetch` flag; nothing is run.
pub(super) fn render_models_guidance(subcommand: Option<&str>) -> String {
    let sub = subcommand.unwrap_or("help");
    format!(
        "OwO Speak core (`owo-speak` and `OwO Speak.app`) has ZERO network capability by design.\n\
         Use the isolated, ephemeral, zero-TCC `owo-fetch` binary for model downloads or air-gapped imports:\n\
           owo-fetch --{sub}\n\
           owo-fetch --list\n\
           owo-fetch --download parakeet-tdt-0.6b-v2\n\
           owo-fetch --download qwen3-1.7b\n\
           owo-fetch --import <local-archive-path> --id <model-id>\n"
    )
}

/// The `.app` doctor inspects: `--bundle`, else the bundle `exe` runs from
/// (`<name>.app/Contents/MacOS/<bin>`), else `/Applications/OwO Speak.app`.
pub(super) fn resolve_app_bundle(bundle_override: Option<&Path>, exe: Option<&Path>) -> PathBuf {
    let enclosing_app = || {
        let macos = exe?.parent()?;
        let contents = macos.parent()?;
        let app = contents.parent()?;
        (macos.file_name()? == "MacOS"
            && contents.file_name()? == "Contents"
            && app.extension()? == "app")
            .then(|| app.to_path_buf())
    };
    bundle_override
        .map(Path::to_path_buf)
        .or_else(enclosing_app)
        .unwrap_or_else(|| PathBuf::from("/Applications/OwO Speak.app"))
}
