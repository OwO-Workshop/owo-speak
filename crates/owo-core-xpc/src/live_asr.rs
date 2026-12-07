//! Live local ASR discovery and opening for `owo-core.xpc`: CoreML ANE Parakeet TDT from the
//! container models dir, else Apple on-device Speech.

use std::path::{Path, PathBuf};

use owo_asr::{
    AppleSpeechBackend, AppleSpeechConfig, ApprovedModelRoot, AsrBackend, AsrError, AsrRequest,
    AsrResult, AsrTranscript, CoreMlParakeetBackend, CoreMlParakeetConfig, ModelBundleLimits,
    parse_parakeet_vocab_json, validate_mlmodelc_bundle,
};

use crate::error::{XpcCoreError, XpcCoreResult};

/// Selected local ASR runtime flavor discovered at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveAsrFlavor {
    /// CoreML ANE Parakeet TDT `.mlmodelc` bundle installed locally.
    CoreMlParakeetAne,
    /// Apple on-device Speech (`DictationTranscriber` on macOS 26+ / on-device `SFSpeechRecognizer` on macOS 15+).
    AppleOnDeviceSpeech,
    /// No usable ASR (`owo-core.xpc` unreachable, or neither backend opened inside it).
    Unavailable,
}

impl LiveAsrFlavor {
    /// Human-readable backend identifier for diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CoreMlParakeetAne => "coreml-parakeet-ane",
            Self::AppleOnDeviceSpeech => "apple-on-device-speech",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Non-destructive probe result for local CoreML ANE Parakeet discovery & bundle validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveAsrProbe {
    /// Selected local ASR flavor (`CoreMlParakeetAne` when validated bundles exist, else `AppleOnDeviceSpeech`).
    pub flavor: LiveAsrFlavor,
    /// Canonical or discovered bundle directory when `CoreMlParakeetAne` is ready.
    pub bundle_path: Option<PathBuf>,
    /// Explicit discovery/validation failure reason when falling back to Apple on-device Speech.
    pub fallback_reason: Option<String>,
}

/// Maps `models_dir` to the strictest matching [`ApprovedModelRoot`] accepted by
/// `owo_asr::validate_mlmodelc_bundle` (`com.apple.aned.read-only`), avoiding `AppBundle`
/// rejections on `~/Library/...` and custom `OWO_SPEAK_MODELS_DIR` paths.
#[must_use]
pub fn approved_model_root_for(dir: &Path) -> ApprovedModelRoot {
    use std::ffi::OsStr;
    use std::path::Component;

    let has_app_bundle = dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name.to_string_lossy().ends_with(".app")));
    let has_contents = dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Contents")));
    if has_app_bundle && has_contents {
        return ApprovedModelRoot::AppBundle(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Group Containers")))
    {
        return ApprovedModelRoot::AppGroupContainer(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Library")))
    {
        return ApprovedModelRoot::XpcContainerLibrary(dir.to_path_buf());
    }

    if dir
        .components()
        .any(|c| matches!(c, Component::Normal(name) if name == OsStr::new("Documents")))
    {
        return ApprovedModelRoot::XpcContainerDocuments(dir.to_path_buf());
    }

    ApprovedModelRoot::SecurityScopedDirectory(dir.to_path_buf())
}

/// Upstream FluidAudio token table shipped next to the four Parakeet `.mlmodelc` bundles.
const PARAKEET_VOCAB_FILE: &str = "parakeet_vocab.json";

/// Last path component of a bundle path for error messages (empty if not UTF-8).
fn rel_file_name(rel: &Path) -> &str {
    rel.file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
}

/// Discovers and validates a local CoreML ANE Parakeet TDT `.mlmodelc` layout under `models_dir`,
/// supporting BOTH:
/// - flat layout (`<models_dir>/{Preprocessor,Encoder,Decoder,JointDecision}.mlmodelc` + `parakeet_vocab.json`), and
/// - nested layout (`<models_dir>/parakeet-tdt-0.6b-v{2,3}.mlmodelc/` holding the same files, plus optional `preferred_model_id`).
///
/// This is the upstream FluidInference CoreML export layout, shipped unmodified by `owo-fetch`.
///
/// Returns `Ok(None)` when no Parakeet bundle is installed, `Ok(Some(cfg))` when all required
/// bundles pass [`validate_mlmodelc_bundle`], or `Err(reason)` when a partial/corrupt/unapproved
/// bundle is detected (never silently swallowed).
pub fn discover_coreml_parakeet_config(
    models_dir: &Path,
    preferred_model_id: Option<&str>,
) -> Result<Option<CoreMlParakeetConfig>, String> {
    if !models_dir.is_dir() {
        return Ok(None);
    }

    let mut prefixes: Vec<PathBuf> = Vec::new();
    let mut push_unique = |rel: PathBuf| {
        if !prefixes.contains(&rel) {
            prefixes.push(rel);
        }
    };

    if let Some(raw_id) = preferred_model_id {
        let trimmed = raw_id.trim();
        let normalized = match trimmed.to_ascii_lowercase().as_str() {
            "v2" => "parakeet-tdt-0.6b-v2",
            "v3" => "parakeet-tdt-0.6b-v3",
            _ => trimmed,
        };
        if !normalized.is_empty()
            && !normalized.contains(['/', '\\'])
            && normalized != ".."
            && normalized != "."
        {
            if normalized.ends_with(".mlmodelc") {
                push_unique(PathBuf::from(normalized));
            } else {
                push_unique(PathBuf::from(format!("{normalized}.mlmodelc")));
                push_unique(PathBuf::from(normalized));
            }
        }
    }
    push_unique(PathBuf::new());
    push_unique(PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc"));
    push_unique(PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc"));

    let mut first_error: Option<String> = None;
    let limits = ModelBundleLimits::default();

    for prefix in prefixes {
        let base_dir = if prefix.as_os_str().is_empty() {
            models_dir.to_path_buf()
        } else {
            models_dir.join(&prefix)
        };
        if !base_dir.is_dir() {
            continue;
        }

        let pre_rel = prefix.join("Preprocessor.mlmodelc");
        let enc_rel = prefix.join("Encoder.mlmodelc");
        let dec_rel = prefix.join("Decoder.mlmodelc");
        let joint_rel = prefix.join("JointDecision.mlmodelc");
        let vocab_path = base_dir.join(PARAKEET_VOCAB_FILE);

        let required = [&pre_rel, &enc_rel, &dec_rel, &joint_rel]
            .map(|rel| (rel_file_name(rel), models_dir.join(rel).is_dir()));
        let vocab_exists = vocab_path.is_file();

        if !vocab_exists && required.iter().all(|(_, present)| !present) {
            if !prefix.as_os_str().is_empty() && first_error.is_none() {
                first_error = Some(format!(
                    "Parakeet bundle directory `{}` is missing Preprocessor, Encoder, Decoder and JointDecision .mlmodelc and {PARAKEET_VOCAB_FILE}",
                    base_dir.display()
                ));
            }
            continue;
        }

        let missing: Vec<&str> = required
            .iter()
            .filter(|(_, present)| !present)
            .map(|(name, _)| *name)
            .chain((!vocab_exists).then_some(PARAKEET_VOCAB_FILE))
            .collect();
        if !missing.is_empty() {
            if first_error.is_none() {
                first_error = Some(format!(
                    "incomplete CoreML Parakeet layout in `{}` (missing: {})",
                    base_dir.display(),
                    missing.join(", ")
                ));
            }
            continue;
        }

        let vocab = match std::fs::read_to_string(&vocab_path)
            .map_err(|err| err.to_string())
            .and_then(|text| parse_parakeet_vocab_json(&text).map_err(|err| err.to_string()))
        {
            Ok(vocab) => vocab,
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(format!(
                        "invalid Parakeet vocab `{}`: {err}",
                        vocab_path.display()
                    ));
                }
                continue;
            }
        };

        let approved_root = approved_model_root_for(models_dir);
        let cfg =
            CoreMlParakeetConfig::new(approved_root, pre_rel, enc_rel, dec_rel, joint_rel, vocab);

        if let Err(err) = validate_coreml_parakeet_config(&cfg, &limits) {
            if first_error.is_none() {
                first_error = Some(format!(
                    "CoreML Parakeet validation failed in `{}`: {err}",
                    base_dir.display()
                ));
            }
            continue;
        }

        return Ok(Some(cfg));
    }

    if let Some(reason) = first_error {
        return Err(reason);
    }
    Ok(None)
}

/// Checks `cfg`'s own invariants, then that each of the four model bundles (preprocessor,
/// encoder, decoder, joint) is a valid `.mlmodelc` under the approved root within `limits`.
///
/// Fails with a message naming the first bad bundle.
fn validate_coreml_parakeet_config(
    cfg: &CoreMlParakeetConfig,
    limits: &ModelBundleLimits,
) -> Result<(), String> {
    cfg.validate().map_err(|err| err.to_string())?;
    for rel in [
        &cfg.preprocessor_rel,
        &cfg.encoder_rel,
        &cfg.decoder_rel,
        &cfg.joint_rel,
    ] {
        validate_mlmodelc_bundle(&cfg.approved_root, rel, limits)
            .map_err(|err| format!("{}: {err}", rel_file_name(rel)))?;
    }
    Ok(())
}

/// Probes whether local CoreML ANE Parakeet TDT bundles are installed and structurally valid,
/// returning explicit diagnostics whenever falling back to `apple-on-device-speech`.
#[must_use]
pub fn probe_live_asr_backend(
    models_dir: Option<&Path>,
    preferred_model_id: Option<&str>,
) -> LiveAsrProbe {
    let Some(dir) = models_dir else {
        return LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some("no local models directory configured or discovered".to_owned()),
        };
    };

    if !dir.is_dir() {
        return LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(format!(
                "models directory `{}` does not exist",
                dir.display()
            )),
        };
    }

    match discover_coreml_parakeet_config(dir, preferred_model_id) {
        Ok(Some(cfg)) => {
            let bundle_dir = cfg
                .preprocessor_rel
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| dir.to_path_buf(), |p| dir.join(p));
            LiveAsrProbe {
                flavor: LiveAsrFlavor::CoreMlParakeetAne,
                bundle_path: Some(bundle_dir),
                fallback_reason: None,
            }
        }
        Ok(None) => LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(format!(
                "no CoreML Parakeet TDT .mlmodelc bundle found in `{}`",
                dir.display()
            )),
        },
        Err(reason) => LiveAsrProbe {
            flavor: LiveAsrFlavor::AppleOnDeviceSpeech,
            bundle_path: None,
            fallback_reason: Some(reason),
        },
    }
}

/// Resolves the best available 100% local ASR backend for `preferred_model_id` with zero cloud
/// calls: CoreML ANE Parakeet TDT if installed locally (flat or nested), else Apple on-device
/// Speech. Logs and returns any CoreML ANE discovery, validation, or load error instead of
/// swallowing it silently.
pub fn open_live_asr_backend_for_model(
    models_dir: Option<&Path>,
    preferred_model_id: Option<&str>,
) -> XpcCoreResult<(Box<dyn AsrBackend>, LiveAsrFlavor, Option<String>)> {
    let fallback_reason = if let Some(dir) = models_dir {
        match try_open_coreml_parakeet(dir, preferred_model_id) {
            Ok(Some(backend)) => {
                return Ok((backend, LiveAsrFlavor::CoreMlParakeetAne, None));
            }
            Ok(None) => Some(format!(
                "no CoreML Parakeet TDT .mlmodelc bundle found in `{}`",
                dir.display()
            )),
            Err(reason) => {
                eprintln!(
                    "owo-speak: CoreML ANE Parakeet unavailable ({reason}); falling back to apple-on-device-speech"
                );
                Some(reason)
            }
        }
    } else {
        Some("no local models directory configured or discovered".to_owned())
    };

    let apple = AppleSpeechBackend::open(AppleSpeechConfig::default()).map_err(|err| {
        XpcCoreError::Asr(AsrError::BackendUnavailable {
            backend: "live-asr",
            reason: format!(
                "no local ASR backend available (no Parakeet bundle in the models dir and Apple on-device Speech failed): {err}"
            ),
        })
    })?;
    Ok((
        Box::new(apple),
        LiveAsrFlavor::AppleOnDeviceSpeech,
        fallback_reason,
    ))
}

/// Opens the CoreML ANE Parakeet backend from `models_dir`.
///
/// Returns `Ok(None)` when no Parakeet bundle is installed. Fails with a message when one is
/// found but invalid or fails to load.
fn try_open_coreml_parakeet(
    models_dir: &Path,
    preferred_model_id: Option<&str>,
) -> Result<Option<Box<dyn AsrBackend>>, String> {
    let Some(cfg) = discover_coreml_parakeet_config(models_dir, preferred_model_id)? else {
        return Ok(None);
    };
    let backend = CoreMlParakeetBackend::open(cfg)
        .map_err(|err| format!("CoreML ANE Parakeet load failed: {err}"))?;
    Ok(Some(Box::new(backend)))
}

/// Owned `Box<dyn AsrBackend>` usable where a sized [`AsrBackend`] type is required.
pub struct LiveAsrBox(pub Box<dyn AsrBackend>);

impl AsrBackend for LiveAsrBox {
    fn transcribe_segment(&mut self, request: &AsrRequest) -> AsrResult<AsrTranscript> {
        self.0.transcribe_segment(request)
    }

    fn supports_hotwords(&self) -> bool {
        self.0.supports_hotwords()
    }

    fn backend_name(&self) -> &'static str {
        self.0.backend_name()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(label: &str) -> Result<Self, String> {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "owo-speak-live-asr-test-{label}-{}-{n}",
                std::process::id()
            ));
            if dir.exists() {
                std::fs::remove_dir_all(&dir).map_err(|err| err.to_string())?;
            }
            std::fs::create_dir_all(&dir).map_err(|err| err.to_string())?;
            Ok(Self(dir))
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.0)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!("test cleanup failed for {}: {err}", self.0.display());
            }
        }
    }

    fn populate_stub_parakeet_bundle(target_dir: &Path) -> Result<(), String> {
        for name in ["Preprocessor", "Encoder", "Decoder", "JointDecision"] {
            let dir = target_dir.join(format!("{name}.mlmodelc"));
            std::fs::create_dir_all(dir.join("weights")).map_err(|err| err.to_string())?;
            std::fs::write(dir.join("coremldata.bin"), b"coreml-program")
                .map_err(|err| err.to_string())?;
            std::fs::write(dir.join("weights/weight.bin"), b"coreml-weights")
                .map_err(|err| err.to_string())?;
        }
        let vocab = (0..1_024)
            .map(|id| format!("\"{id}\": \"▁w{id}\""))
            .collect::<Vec<_>>()
            .join(", ");
        std::fs::write(
            target_dir.join("parakeet_vocab.json"),
            format!("{{{vocab}}}"),
        )
        .map_err(|err| err.to_string())?;
        Ok(())
    }

    #[test]
    fn selects_v2_or_v3_explicitly_and_defaults_to_v2_when_both_exist() -> Result<(), String> {
        let root = TestDir::new("v2-v3-select")?;
        let models_dir = root.0.join("Library/Application Support/owo-speak/models");
        populate_stub_parakeet_bundle(&models_dir.join("parakeet-tdt-0.6b-v2.mlmodelc"))?;
        populate_stub_parakeet_bundle(&models_dir.join("parakeet-tdt-0.6b-v3.mlmodelc"))?;

        let v3_full = discover_coreml_parakeet_config(&models_dir, Some("parakeet-tdt-0.6b-v3"))?
            .ok_or("expected v3 config for full id")?;
        assert_eq!(
            v3_full.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc/Encoder.mlmodelc")
        );

        let v3_short = discover_coreml_parakeet_config(&models_dir, Some("v3"))?
            .ok_or("expected v3 config for shorthand")?;
        assert_eq!(
            v3_short.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v3.mlmodelc/Encoder.mlmodelc")
        );

        let v2_full = discover_coreml_parakeet_config(&models_dir, Some("parakeet-tdt-0.6b-v2"))?
            .ok_or("expected v2 config for full id")?;
        assert_eq!(
            v2_full.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc/Encoder.mlmodelc")
        );

        let v2_short = discover_coreml_parakeet_config(&models_dir, Some("v2"))?
            .ok_or("expected v2 config for shorthand")?;
        assert_eq!(
            v2_short.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc/Encoder.mlmodelc")
        );

        let default_none = discover_coreml_parakeet_config(&models_dir, None)?
            .ok_or("expected default v2 config for None")?;
        assert_eq!(
            default_none.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc/Encoder.mlmodelc")
        );

        let default_ane =
            discover_coreml_parakeet_config(&models_dir, Some("parakeet-tdt-0.6b-ane"))?
                .ok_or("expected default v2 config for parakeet-tdt-0.6b-ane")?;
        assert_eq!(
            default_ane.encoder_rel,
            PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc/Encoder.mlmodelc")
        );

        for traversal in ["../v3", "..", "/etc"] {
            let safe_fallback = discover_coreml_parakeet_config(&models_dir, Some(traversal))?
                .ok_or_else(|| format!("expected safe v2 fallback for `{traversal}`"))?;
            assert_eq!(
                safe_fallback.encoder_rel,
                PathBuf::from("parakeet-tdt-0.6b-v2.mlmodelc/Encoder.mlmodelc")
            );
        }
        Ok(())
    }
}
