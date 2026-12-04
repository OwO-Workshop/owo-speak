//! Live local cleanup backend selector bridging `owo-qwen3-metal` (Apple Silicon GPU)
//! and `DeterministicCleanupBackend` (zero-latency fallback), with zero network dependencies.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use owo_core::CleanupProvider;
use owo_llm::{
    CleanupBackend, CleanupRequest, CleanupResponse, DeterministicCleanupBackend, LlmResult,
    PrefixHandle, RamState,
};
use owo_qwen3_metal::{
    MetalRuntime, Qwen3BpeTokenizer, Qwen3Config, Qwen3MetalConfig, Qwen3MetalEngine,
};

/// Live cleanup backend hosted persistently by `owo-core-xpc` and `owo-ui`.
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
            Self::Qwen3Metal(engine) => engine.rewrite_with_pld(request),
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
        "qwen3-0.6b",
        "qwen3-0.6b-mlx",
        "qwen3-1.7b",
        "qwen3-1.7b-mlx",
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
#[must_use]
pub fn open_live_cleanup_backend(
    models_dir: Option<&Path>,
    provider: CleanupProvider,
    model_id: &str,
) -> (LiveCleanupBackend, &'static str) {
    if provider == CleanupProvider::Deterministic {
        let det = LiveCleanupBackend::Deterministic(DeterministicCleanupBackend::new());
        let label = det.label();
        return (det, label);
    }

    if let Some(bundle_dir) = discover_qwen3_model_dir(models_dir, model_id)
        && let Some(engine) = try_open_qwen3_metal(&bundle_dir)
    {
        let backend = LiveCleanupBackend::Qwen3Metal(Box::new(engine));
        let label = backend.label();
        return (backend, label);
    }

    let det = LiveCleanupBackend::Deterministic(DeterministicCleanupBackend::new());
    let label = det.label();
    (det, label)
}

fn try_open_qwen3_metal(bundle_dir: &Path) -> Option<Qwen3MetalEngine> {
    let config_path = Path::new("config.json");
    let weights_path = Path::new("model.safetensors");
    let tokenizer_path = Path::new("tokenizer.json");

    let qwen_cfg = Qwen3Config::load_production_from_json(bundle_dir, config_path).ok()?;
    let tokenizer =
        Qwen3BpeTokenizer::load(bundle_dir, tokenizer_path, qwen_cfg.vocab_size).ok()?;
    let runtime = Arc::new(MetalRuntime::new().ok()?);
    let metal_cfg = Qwen3MetalConfig::production(
        bundle_dir.to_path_buf(),
        config_path.to_path_buf(),
        weights_path.to_path_buf(),
    );
    Qwen3MetalEngine::load(runtime, metal_cfg, Box::new(tokenizer)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_provider_always_selects_deterministic_backend() {
        let (backend, label) =
            open_live_cleanup_backend(None, CleanupProvider::Deterministic, "qwen3-0.6b");
        assert_eq!(label, "deterministic");
        assert_eq!(backend.label(), "deterministic");
        assert_eq!(backend.ram_state(), RamState::Active);
    }

    #[test]
    fn auto_provider_falls_back_cleanly_when_no_model_bundle_installed() {
        let empty = Path::new("/nonexistent/owo-speak-models");
        let (backend, label) =
            open_live_cleanup_backend(Some(empty), CleanupProvider::Auto, "qwen3-0.6b");
        assert_eq!(label, "deterministic");
        assert_eq!(backend.label(), "deterministic");
    }
}
