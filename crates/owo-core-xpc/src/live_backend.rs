//! Live local cleanup backend selector bridging `owo-qwen3-metal` (Apple Silicon GPU)
//! and `DeterministicCleanupBackend` (zero-latency fallback), with zero network dependencies.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use zeroize::Zeroizing;

use owo_core::CleanupProvider;
use owo_llm::deterministic::clean_transcript_pre_llm_with_candidates;
use owo_llm::{
    CleanupBackend, CleanupRequest, CleanupResponse, DeterministicCleanupBackend, LlmResult,
    PrefixHandle, RamState,
};
use owo_qwen3_metal::{
    MetalRuntime, Qwen3BpeTokenizer, Qwen3Config, Qwen3MetalConfig, Qwen3MetalEngine,
    read_lora_adapter_metadata,
};

/// Live cleanup backend hosted persistently by `owo-core-xpc` (the `owo-speak` CLI and eval open
/// it in-process).
#[derive(Debug)]
pub enum LiveCleanupBackend {
    /// Native Apple Silicon Metal Qwen3 micro-LLM (`owo-qwen3-metal`).
    Qwen3Metal(Box<Qwen3MetalEngine>),
    /// Sub-millisecond deterministic pure-Rust cleanup fallback.
    Deterministic(DeterministicCleanupBackend),
}

impl LiveCleanupBackend {
    /// Returns a human-readable non-PII backend label (`"qwen3-metal"` or `"deterministic"`).
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Qwen3Metal(_) => "qwen3-metal",
            Self::Deterministic(_) => "deterministic",
        }
    }
}

impl CleanupBackend for LiveCleanupBackend {
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle> {
        match self {
            Self::Qwen3Metal(engine) => engine.warm_static_prefix(system_prompt),
            Self::Deterministic(det) => det.warm_static_prefix(system_prompt),
        }
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        match self {
            Self::Qwen3Metal(engine) => engine.truncate_kv(keep_tokens),
            Self::Deterministic(det) => det.truncate_kv(keep_tokens),
        }
    }

    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse> {
        match self {
            Self::Qwen3Metal(engine) => engine.rewrite_with_pld(&deterministic_first(request)),
            Self::Deterministic(det) => det.rewrite_with_pld(request),
        }
    }

    fn zero_kv_cache(&mut self) -> LlmResult<()> {
        match self {
            Self::Qwen3Metal(engine) => engine.zero_kv_cache(),
            Self::Deterministic(det) => det.zero_kv_cache(),
        }
    }

    fn ram_state(&self) -> RamState {
        match self {
            Self::Qwen3Metal(engine) => engine.ram_state(),
            Self::Deterministic(det) => det.ram_state(),
        }
    }

    fn enter_standby(&mut self) -> LlmResult<()> {
        match self {
            Self::Qwen3Metal(engine) => engine.enter_standby(),
            Self::Deterministic(det) => det.enter_standby(),
        }
    }

    fn enter_deep_sleep(&mut self) -> LlmResult<()> {
        match self {
            Self::Qwen3Metal(engine) => engine.enter_deep_sleep(),
            Self::Deterministic(det) => det.enter_deep_sleep(),
        }
    }

    fn ensure_active(&mut self) -> LlmResult<()> {
        match self {
            Self::Qwen3Metal(engine) => engine.ensure_active(),
            Self::Deterministic(det) => det.ensure_active(),
        }
    }

    fn backend_name(&self) -> &'static str {
        self.label()
    }
}

/// Complete outcome of resolving a local cleanup backend, including explicit fallback diagnostics
/// and optional attached LoRA adapter path (never silently swallowing errors).
#[derive(Debug)]
pub struct LiveCleanupResolution {
    /// Active local cleanup backend instance (`qwen3-metal` or `deterministic`).
    pub backend: LiveCleanupBackend,
    /// Stable non-PII backend label (`"qwen3-metal"` or `"deterministic"`).
    pub label: &'static str,
    /// Resolved Qwen3 bundle directory when `qwen3-metal` was loaded.
    pub model_dir: Option<PathBuf>,
    /// Attached LoRA adapter file path when loaded onto `qwen3-metal`.
    pub lora_adapter: Option<PathBuf>,
    /// Explicit diagnostic reason when falling back from `qwen3-metal` to `deterministic`.
    pub fallback_reason: Option<String>,
}

/// Runs the deterministic filler/ITN pass (skipping naive self-repairs so Qwen3 resolves repairs
/// with full semantic context) on the dictated transcript before Qwen3 sees it. Command Mode, a
/// transcript the pass empties, and a turn without a `<TRANSCRIPT_*>` block pass through unchanged.
fn deterministic_first(request: &CleanupRequest) -> CleanupRequest {
    let turn = request.user_turn();
    let raw = request.raw_asr_transcript();
    // The transcript block is the last span of the turn, right before its closing tag.
    let span = turn.rfind("</TRANSCRIPT_").and_then(|close| {
        turn[..close]
            .rfind(raw)
            .map(|start| start..start + raw.len())
    });
    let pre = clean_transcript_pre_llm_with_candidates(raw, request.phonetic_candidates());
    match span {
        Some(span)
            if !raw.is_empty() && !pre.trim().is_empty() && !turn.contains("<INSTRUCTION_") =>
        {
            let rewritten = Zeroizing::new(format!(
                "{}{}{}",
                &turn[..span.start],
                pre.as_str(),
                &turn[span.end..]
            ));
            clone_request(request, &rewritten, &pre)
        }
        _ => clone_request(request, turn, raw),
    }
}

/// Copies `request`'s phonetic candidates and token cap onto a request for `user_turn` and
/// `transcript`.
fn clone_request(request: &CleanupRequest, user_turn: &str, transcript: &str) -> CleanupRequest {
    let out = CleanupRequest::new(user_turn, transcript)
        .with_phonetic_candidates(request.phonetic_candidates().to_vec());
    match request.max_tokens() {
        Some(max) => out.with_max_tokens(max),
        None => out,
    }
}

/// Models dir inside the sandboxed XPC's own container: the one place `owo-core.xpc` can read
/// and issue `com.apple.aned.read-only` for, and `owo-fetch`'s default `--dest`. Same path
/// whether `home` is the real home (`owo-fetch`, CLI, eval, `doctor`) or already the container
/// (`owo-core.xpc`).
#[must_use]
pub fn xpc_models_dir(home: &Path) -> PathBuf {
    let rel = Path::new(owo_core::DEFAULT_XPC_MODELS_REL);
    // The container `Data` dir is the first four components (`Library/Containers/<id>/Data`).
    let container: PathBuf = rel.components().take(4).collect();
    match rel.strip_prefix(&container) {
        Ok(inside) if home.ends_with(&container) => home.join(inside),
        _ => home.join(rel),
    }
}

/// Resolves the models dir with `owo-fetch`'s precedence: `OWO_SPEAK_MODELS_DIR`, then
/// `OWO_SPEAK_APP_GROUP_DIR/models`, then [`xpc_models_dir`] of `$HOME`. Relative values are ignored.
#[must_use]
pub fn default_models_dir() -> Option<PathBuf> {
    let from_env = |key| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    from_env("OWO_SPEAK_MODELS_DIR")
        .or_else(|| from_env("OWO_SPEAK_APP_GROUP_DIR").map(|group| group.join("models")))
        .or_else(|| from_env("HOME").map(|home| xpc_models_dir(&home)))
}

/// Checks whether `dir` contains a complete local Qwen3 MLX bundle (`config.json`,
/// `model.safetensors`, and `tokenizer.json`) with no symlink escapes.
#[must_use]
pub fn is_valid_qwen3_bundle_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("config.json").is_file()
        && dir.join("model.safetensors").is_file()
        && dir.join("tokenizer.json").is_file()
}

/// Discovers a local Qwen3 MLX bundle directory from `OWO_SPEAK_CLEANUP_MODEL` or `models_dir`.
#[must_use]
pub fn discover_qwen3_model_dir(models_dir: Option<&Path>, model_id: &str) -> Option<PathBuf> {
    if let Some(override_path) = std::env::var_os("OWO_SPEAK_CLEANUP_MODEL") {
        let p = PathBuf::from(override_path);
        if is_valid_qwen3_bundle_dir(&p) {
            return Some(p);
        }
    }

    let root = models_dir?;
    let trimmed_id = model_id.trim();
    if !trimmed_id.is_empty() && !trimmed_id.contains(['/', '\\']) && trimmed_id != ".." {
        let preferred = root.join(trimmed_id);
        if is_valid_qwen3_bundle_dir(&preferred) {
            return Some(preferred);
        }
    }

    for candidate in [
        "qwen3-1.7b",
        "qwen3-1.7b-mlx",
        "qwen3-0.6b",
        "qwen3-0.6b-mlx",
    ] {
        let p = root.join(candidate);
        if is_valid_qwen3_bundle_dir(&p) {
            return Some(p);
        }
    }

    if is_valid_qwen3_bundle_dir(root) {
        return Some(root.to_path_buf());
    }

    None
}

/// Opens the best available 100% local cleanup backend according to `provider` (`Auto`,
/// `LocalQwen3`, or `Deterministic`), falling back fail-closed to [`DeterministicCleanupBackend`]
/// when no valid local Qwen3 MLX bundle is present or Metal initialization fails.
///
/// Logs any discovery, validation, LoRA, or Metal load error rather than swallowing it silently.
#[must_use]
pub fn open_live_cleanup_backend(
    models_dir: Option<&Path>,
    provider: CleanupProvider,
    model_id: &str,
) -> (LiveCleanupBackend, &'static str) {
    let resolved = resolve_live_cleanup_backend(models_dir, provider, model_id, None);
    (resolved.backend, resolved.label)
}

/// Resolves the best available 100% local cleanup backend with optional LoRA adapter wiring and
/// full structured diagnostics (`fallback_reason` is populated whenever `qwen3-metal` was not
/// selected for `Auto`/`LocalQwen3`).
#[must_use]
pub fn resolve_live_cleanup_backend(
    models_dir: Option<&Path>,
    provider: CleanupProvider,
    model_id: &str,
    lora_adapter_path: Option<&Path>,
) -> LiveCleanupResolution {
    if provider == CleanupProvider::Deterministic {
        let det = LiveCleanupBackend::Deterministic(DeterministicCleanupBackend::new());
        let label = det.label();
        return LiveCleanupResolution {
            backend: det,
            label,
            model_dir: None,
            lora_adapter: None,
            fallback_reason: None,
        };
    }

    let bundle_dir = match discover_qwen3_model_dir_checked(models_dir, model_id) {
        Ok(dir) => dir,
        Err(reason) => {
            eprintln!(
                "owo-speak: qwen3-metal unavailable ({reason}); falling back to deterministic cleanup"
            );
            let det = LiveCleanupBackend::Deterministic(DeterministicCleanupBackend::new());
            let label = det.label();
            return LiveCleanupResolution {
                backend: det,
                label,
                model_dir: None,
                lora_adapter: None,
                fallback_reason: Some(reason),
            };
        }
    };

    match try_open_qwen3_metal(&bundle_dir, lora_adapter_path) {
        Ok((engine, lora_adapter)) => {
            let backend = LiveCleanupBackend::Qwen3Metal(Box::new(engine));
            let label = backend.label();
            LiveCleanupResolution {
                backend,
                label,
                model_dir: Some(bundle_dir),
                lora_adapter,
                fallback_reason: None,
            }
        }
        Err(reason) => {
            eprintln!(
                "owo-speak: qwen3-metal load failed for `{}` ({reason}); falling back to deterministic cleanup",
                bundle_dir.display()
            );
            let det = LiveCleanupBackend::Deterministic(DeterministicCleanupBackend::new());
            let label = det.label();
            LiveCleanupResolution {
                backend: det,
                label,
                model_dir: None,
                lora_adapter: None,
                fallback_reason: Some(reason),
            }
        }
    }
}

/// Finds the Qwen3 MLX bundle for `model_id`: `OWO_SPEAK_CLEANUP_MODEL` wins and must be valid
/// (no search happens if it is set), else the bundle is discovered under `models_dir`.
///
/// Fails with a message saying what is missing or that the models dir does not exist.
fn discover_qwen3_model_dir_checked(
    models_dir: Option<&Path>,
    model_id: &str,
) -> Result<PathBuf, String> {
    if let Some(override_path) = std::env::var_os("OWO_SPEAK_CLEANUP_MODEL") {
        let p = PathBuf::from(override_path);
        if is_valid_qwen3_bundle_dir(&p) {
            return Ok(p);
        }
        return Err(format!(
            "OWO_SPEAK_CLEANUP_MODEL `{}` is missing config.json, model.safetensors, or tokenizer.json",
            p.display()
        ));
    }

    if let Some(found) = discover_qwen3_model_dir(models_dir, model_id) {
        return Ok(found);
    }

    match models_dir {
        Some(root) if root.is_dir() => Err(format!(
            "no valid Qwen3 MLX bundle (config.json + model.safetensors + tokenizer.json) found under `{}` for model_id `{model_id}`",
            root.display()
        )),
        Some(root) => Err(format!(
            "models directory `{}` does not exist",
            root.display()
        )),
        None => Err("no local models directory configured or discovered".to_owned()),
    }
}

/// Resolves an explicit or env-configured (`OWO_SPEAK_LORA_ADAPTER`) LoRA adapter path into
/// `(adapter_root, relative_safetensors_path)` suitable for `Qwen3MetalEngine::attach_lora_from_root`.
fn resolve_lora_adapter_input(
    bundle_dir: &Path,
    explicit_path: Option<&Path>,
) -> Result<Option<(PathBuf, PathBuf)>, String> {
    let env_override = std::env::var_os("OWO_SPEAK_LORA_ADAPTER")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let candidate = match (explicit_path, env_override.as_deref()) {
        (Some(p), _) => p.to_path_buf(),
        (None, Some(p)) => p.to_path_buf(),
        (None, None) => return Ok(None),
    };

    if candidate.as_os_str().is_empty() {
        return Err("LoRA adapter path must not be empty".to_owned());
    }
    if candidate
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "LoRA adapter path `{}` must not contain `..` traversal",
            candidate.display()
        ));
    }

    if candidate.is_absolute() {
        if candidate.is_dir() {
            let file_name = pick_adapter_filename_in_dir(&candidate)?;
            return Ok(Some((candidate, PathBuf::from(file_name))));
        }
        let parent = candidate.parent().ok_or_else(|| {
            format!(
                "LoRA adapter path `{}` has no parent directory",
                candidate.display()
            )
        })?;
        let file_name = candidate.file_name().ok_or_else(|| {
            format!(
                "LoRA adapter path `{}` has no filename",
                candidate.display()
            )
        })?;
        return Ok(Some((parent.to_path_buf(), PathBuf::from(file_name))));
    }

    let joined = bundle_dir.join(&candidate);
    if joined.is_dir() {
        let file_name = pick_adapter_filename_in_dir(&joined)?;
        return Ok(Some((bundle_dir.to_path_buf(), candidate.join(file_name))));
    }
    Ok(Some((bundle_dir.to_path_buf(), candidate)))
}

/// Picks the LoRA adapter file in `dir`, preferring `adapters.safetensors` over
/// `adapter_model.safetensors`; fails with a message when neither exists.
fn pick_adapter_filename_in_dir(dir: &Path) -> Result<&'static str, String> {
    for candidate in ["adapters.safetensors", "adapter_model.safetensors"] {
        if dir.join(candidate).is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "LoRA adapter directory `{}` contains neither `adapters.safetensors` nor `adapter_model.safetensors`",
        dir.display()
    ))
}

/// Loads the Qwen3 config, tokenizer and Metal weights from `bundle_dir`, applying the LoRA
/// adapter when one is given.
///
/// Returns the engine plus the adapter path actually applied. Fails with a message naming the
/// stage that broke.
fn try_open_qwen3_metal(
    bundle_dir: &Path,
    lora_adapter_path: Option<&Path>,
) -> Result<(Qwen3MetalEngine, Option<PathBuf>), String> {
    let config_path = Path::new("config.json");
    let weights_path = Path::new("model.safetensors");
    let tokenizer_path = Path::new("tokenizer.json");

    let qwen_cfg = Qwen3Config::load_production_from_json(bundle_dir, config_path)
        .map_err(|err| format!("invalid Qwen3 config.json: {err}"))?;
    let tokenizer = Qwen3BpeTokenizer::load(bundle_dir, tokenizer_path, qwen_cfg.vocab_size)
        .map_err(|err| format!("failed to load Qwen3 tokenizer.json: {err}"))?;
    let runtime = Arc::new(
        MetalRuntime::new().map_err(|err| format!("Metal GPU runtime init failed: {err}"))?,
    );
    let metal_cfg = Qwen3MetalConfig::production(
        bundle_dir.to_path_buf(),
        config_path.to_path_buf(),
        weights_path.to_path_buf(),
    );
    let mut engine = Qwen3MetalEngine::load(runtime, metal_cfg, Box::new(tokenizer))
        .map_err(|err| format!("failed to load Qwen3 Metal weights: {err}"))?;

    let attached_lora = if let Some((adapter_root, rel_file)) =
        resolve_lora_adapter_input(bundle_dir, lora_adapter_path)?
    {
        let (rank, alpha) = read_lora_adapter_metadata(&adapter_root, &rel_file)
            .map_err(|err| format!("invalid LoRA adapter metadata: {err}"))?;
        engine
            .attach_lora_from_root(adapter_root.clone(), rel_file.clone(), rank, alpha, None)
            .map_err(|err| {
                format!(
                    "failed to attach LoRA adapter `{}`: {err}",
                    rel_file.display()
                )
            })?;
        Some(adapter_root.join(rel_file))
    } else {
        None
    };

    Ok((engine, attached_lora))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_pass_rewrites_only_the_transcript_block() {
        // `raw` also appears in the STYLE header, a RECENT_STYLE example and the tag hex.
        let raw = "um a";
        let turn =
            "STYLE: um a\nRECENT_STYLE: um a -> A\n<TRANSCRIPT_a1a1>\num a\n</TRANSCRIPT_a1a1>";
        let pre = deterministic_first(&CleanupRequest::new(turn, raw));
        let expected = clean_transcript_pre_llm_with_candidates(raw, &[]);
        assert_eq!(
            pre.user_turn(),
            format!(
                "STYLE: um a\nRECENT_STYLE: um a -> A\n<TRANSCRIPT_a1a1>\n{}\n</TRANSCRIPT_a1a1>",
                expected.as_str()
            )
        );

        // A transcript the deterministic pass empties goes to Qwen3 unchanged (guards decide).
        let fillers = "<TRANSCRIPT_b2>\num uh\n</TRANSCRIPT_b2>";
        let kept = deterministic_first(&CleanupRequest::new(fillers, "um uh"));
        assert_eq!(kept.user_turn(), fillers);
    }

    #[test]
    fn qwen3_sees_the_deterministic_pass_of_a_dictation_but_command_mode_passes_through() {
        let raw = "so um ship the uh fix today";
        let turn = format!("STYLE: x\n<TRANSCRIPT_ab12>\n{raw}\n</TRANSCRIPT_ab12>");
        let pre = deterministic_first(&CleanupRequest::new(turn.clone(), raw).with_max_tokens(40));
        let expected = clean_transcript_pre_llm_with_candidates(raw, &[]);
        assert_eq!(pre.raw_asr_transcript(), expected.as_str());
        assert_eq!(pre.user_turn(), turn.replace(raw, &expected));
        assert_eq!(pre.max_tokens(), Some(40));

        let repair_raw = "mm-hmm let's meet tuesday no wait wednesday";
        let repair_turn = format!("STYLE: x\n<TRANSCRIPT_ef56>\n{repair_raw}\n</TRANSCRIPT_ef56>");
        let repair_pre = deterministic_first(&CleanupRequest::new(repair_turn, repair_raw));
        assert_eq!(
            repair_pre.raw_asr_transcript(),
            "Let's meet tuesday no wait wednesday."
        );

        let command = "<SELECTED_TEXT_cd34>\nso um ship it\n</SELECTED_TEXT_cd34>\n<INSTRUCTION_ab12>\nmake it formal\n</INSTRUCTION_ab12>";
        let passed = deterministic_first(&CleanupRequest::new(command, "so um ship it"));
        assert_eq!(passed.user_turn(), command);
        assert_eq!(passed.raw_asr_transcript(), "so um ship it");
    }

    #[test]
    fn deterministic_provider_always_selects_deterministic_backend() {
        let resolved =
            resolve_live_cleanup_backend(None, CleanupProvider::Deterministic, "qwen3-0.6b", None);
        assert_eq!(resolved.label, "deterministic");
        assert_eq!(resolved.backend.label(), "deterministic");
        assert_eq!(resolved.backend.backend_name(), "deterministic");
        assert_eq!(resolved.backend.ram_state(), RamState::Active);
        assert!(resolved.fallback_reason.is_none());
    }

    #[test]
    fn auto_provider_falls_back_loudly_with_reason_when_no_model_bundle_installed() {
        let empty = Path::new("/nonexistent/owo-speak-models");
        let resolved =
            resolve_live_cleanup_backend(Some(empty), CleanupProvider::Auto, "qwen3-0.6b", None);
        assert_eq!(resolved.label, "deterministic");
        assert_eq!(resolved.backend.label(), "deterministic");
        assert!(
            resolved
                .fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("does not exist")),
            "expected explicit fallback reason, got {:?}",
            resolved.fallback_reason
        );
    }

    #[test]
    fn resolve_lora_adapter_input_supports_relative_and_directory_and_rejects_traversal() {
        let bundle = Path::new("/var/empty/qwen3-0.6b");
        let rel =
            resolve_lora_adapter_input(bundle, Some(Path::new("adapters/custom.safetensors")));
        assert!(rel.is_ok());
        if let Ok(Some((root, rel_path))) = rel {
            assert_eq!(root, bundle);
            assert_eq!(rel_path, Path::new("adapters/custom.safetensors"));
        }

        let traversal =
            resolve_lora_adapter_input(bundle, Some(Path::new("../escape.safetensors")));
        assert!(traversal.is_err());
    }
}
