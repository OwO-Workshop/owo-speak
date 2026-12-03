//! Feature-gated (`--features llama-metal`) security-hardened `llama.cpp` Metal prototype backend.
//!
//! Pre-validates every GGUF model and optional LoRA adapter in safe Rust (`gguf_validate`) before
//! invoking native `libllama`, formats prompts exclusively via hardcoded static Rust Qwen3
//! `/no_think` templates (never evaluating GGUF `tokenizer.chat_template` Jinja metadata),
//! maintains persistent static prefix KV caching, wires directly into the shared pure-Rust PLD
//! engine (`RULE-027`), and wipes user-turn KV state after every rewrite turn.

use std::ffi::{CString, c_char, c_float, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use zeroize::{Zeroize, Zeroizing};

use crate::backend::{
    CleanupBackend, CleanupRequest, CleanupResponse, CleanupTelemetry, DEFAULT_CONTEXT_TOKENS,
    DEFAULT_REPEAT_PENALTY, DEFAULT_TEMPERATURE, PrefixHandle, RamState, TokenStepBackend,
    compute_max_tokens, format_qwen3_system_prefix, format_qwen3_user_turn_and_prefill,
};
use crate::error::{LlmError, LlmResult};
use crate::gguf_validate::{GgufLimits, ModelManifestPin, ValidatedGguf, validate_gguf_file};
use crate::pld::{PldConfig, decode_with_pld};

/// Default candidate paths searched when loading `libllama.dylib` dynamically on Apple Silicon.
const DEFAULT_LIBLLAMA_CANDIDATES: &[&str] = &[
    "libllama.dylib",
    "/opt/homebrew/lib/libllama.dylib",
    "/usr/local/lib/libllama.dylib",
];

/// KV-cache quantization format for the Metal backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheQuant {
    /// 8-bit quantized KV cache (`Q8_0`, ~56 MiB at `n_ctx = 1024`, ~112 MiB at `n_ctx = 2048`).
    Q8_0,
    /// 16-bit floating-point KV cache (`F16`).
    F16,
}

/// Configuration for [`LlamaMetalBackend`].
#[derive(Debug, Clone)]
pub struct LlamaMetalConfig {
    /// Owned `0700` model root directory containing validated GGUF/LoRA artifacts.
    pub model_root: PathBuf,
    /// Relative path to the GGUF model file inside `model_root`.
    pub model_relative_path: PathBuf,
    /// Optional cryptographic manifest pin (exact byte size + SHA-256).
    pub manifest_pin: Option<ModelManifestPin>,
    /// Optional relative path to a hot-swappable LoRA adapter inside `model_root`.
    pub lora_adapter_relative_path: Option<PathBuf>,
    /// Context length (`n_ctx`, default `2048`).
    pub n_ctx: usize,
    /// KV cache quantization format (default [`KvCacheQuant::Q8_0`]).
    pub kv_cache_quant: KvCacheQuant,
    /// Greedy decoding temperature (locked to `0.0`).
    pub temperature: f32,
    /// Neutral repetition penalty (locked to `1.0`).
    pub repeat_penalty: f32,
    /// Prompt Lookup Decoding configuration.
    pub pld_config: PldConfig,
    /// Safe-Rust GGUF pre-validation bounds.
    pub gguf_limits: GgufLimits,
    /// Optional explicit path to `libllama.dylib` (when `None`, searches standard macOS paths).
    pub libllama_path: Option<PathBuf>,
}

impl LlamaMetalConfig {
    /// Builds a default security-hardened Metal configuration for a GGUF artifact inside `model_root`.
    #[must_use]
    pub fn new(model_root: PathBuf, model_relative_path: PathBuf) -> Self {
        Self {
            model_root,
            model_relative_path,
            manifest_pin: None,
            lora_adapter_relative_path: None,
            n_ctx: DEFAULT_CONTEXT_TOKENS,
            kv_cache_quant: KvCacheQuant::Q8_0,
            temperature: DEFAULT_TEMPERATURE,
            repeat_penalty: DEFAULT_REPEAT_PENALTY,
            pld_config: PldConfig::default(),
            gguf_limits: GgufLimits::default(),
            libllama_path: None,
        }
    }

    /// Validates configuration invariants before touching disk or FFI (`PROG-075`).
    pub fn validate(&self) -> LlmResult<()> {
        if self.n_ctx < 64 {
            return Err(LlmError::InvalidConfig {
                field: "n_ctx",
                reason: format!("must be >= 64, got {}", self.n_ctx),
            });
        }
        if self.temperature.to_bits() != DEFAULT_TEMPERATURE.to_bits() {
            return Err(LlmError::InvalidConfig {
                field: "temperature",
                reason: "must be 0.0 for lossless greedy Prompt Lookup Decoding".to_owned(),
            });
        }
        if self.repeat_penalty.to_bits() != DEFAULT_REPEAT_PENALTY.to_bits() {
            return Err(LlmError::InvalidConfig {
                field: "repeat_penalty",
                reason: "must be 1.0 to avoid corrupting technical identifiers".to_owned(),
            });
        }
        self.pld_config.validate()?;
        Ok(())
    }
}

/// Runtime C-API seam backing [`LlamaMetalBackend`] (production: dynamically loaded `libllama`,
/// tests: deterministic in-memory sim adapter per `PROG-042`).
pub trait LlamaRuntimeOps: Send {
    /// Loads a validated GGUF model with Metal offload and Q8_0 KV cache settings.
    fn load_model(
        &mut self,
        canonical_gguf_path: &Path,
        n_ctx: usize,
        kv_cache_quant: KvCacheQuant,
    ) -> LlmResult<()>;

    /// Attaches a hot-swappable LoRA adapter from a validated canonical path.
    fn apply_lora_adapter(&mut self, canonical_lora_path: &Path) -> LlmResult<()>;

    /// Unloads model and context allocations completely (`DeepSleep`).
    fn unload_model(&mut self) -> LlmResult<()>;

    /// Tokenizes UTF-8 text via the model vocabulary.
    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>>;

    /// Detokenizes token IDs into a zeroizing string.
    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>>;

    /// Evaluates a token batch at `start_pos` and returns greedy argmax next-token IDs.
    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>>;

    /// Truncates KV cache sequence 0 from `keep_tokens` onward.
    fn clear_kv_cache_from(&mut self, keep_tokens: usize) -> LlmResult<()>;

    /// Returns model EOS token IDs.
    fn eos_token_ids(&self) -> &[u32];
}

// ============================================================================
// Dynamic `libllama.dylib` FFI adapter (zero build-time C++/CMake dependency)
// ============================================================================

#[repr(C)]
struct OpaqueLlamaModel {
    _private: [u8; 0],
}

#[repr(C)]
struct OpaqueLlamaContext {
    _private: [u8; 0],
}

#[repr(C)]
struct OpaqueLlamaVocab {
    _private: [u8; 0],
}

#[repr(C)]
struct OpaqueLlamaLoraAdapter {
    _private: [u8; 0],
}

#[repr(C)]
struct LlamaBatchRaw {
    n_tokens: i32,
    token: *mut i32,
    embd: *mut c_float,
    pos: *mut i32,
    n_seq_id: *mut i32,
    seq_id: *mut *mut i32,
    logits: *mut i8,
}

type FnBackendInit = unsafe extern "C" fn();
type FnModelFree = unsafe extern "C" fn(*mut OpaqueLlamaModel);
type FnContextFree = unsafe extern "C" fn(*mut OpaqueLlamaContext);
type FnModelGetVocab = unsafe extern "C" fn(*const OpaqueLlamaModel) -> *const OpaqueLlamaVocab;
type FnVocabEos = unsafe extern "C" fn(*const OpaqueLlamaVocab) -> i32;
type FnVocabNVocab = unsafe extern "C" fn(*const OpaqueLlamaVocab) -> i32;
type FnTokenize = unsafe extern "C" fn(
    *const OpaqueLlamaVocab,
    *const c_char,
    i32,
    *mut i32,
    i32,
    bool,
    bool,
) -> i32;
type FnTokenToPiece =
    unsafe extern "C" fn(*const OpaqueLlamaVocab, i32, *mut c_char, i32, i32, bool) -> i32;
type FnDecode = unsafe extern "C" fn(*mut OpaqueLlamaContext, LlamaBatchRaw) -> i32;
type FnGetLogitsIth = unsafe extern "C" fn(*mut OpaqueLlamaContext, i32) -> *const c_float;
type FnKvCacheSeqRm = unsafe extern "C" fn(*mut OpaqueLlamaContext, i32, i32, i32) -> bool;
type FnLoraInit =
    unsafe extern "C" fn(*mut OpaqueLlamaModel, *const c_char) -> *mut OpaqueLlamaLoraAdapter;
type FnLoraFree = unsafe extern "C" fn(*mut OpaqueLlamaLoraAdapter);

/// Dynamically loaded `libllama.dylib` runtime wrapper over Apple Silicon Metal.
///
/// Resolves C-ABI entry points at runtime via `libc::dlopen` / `libc::dlsym` so default and
/// `--features llama-metal` workspace builds require zero C++/CMake build dependencies while
/// keeping `Cargo.lock` minimal and `cargo-deny` clean.
pub struct DynamicLibLlama {
    dl_handle: *mut c_void,
    fn_model_free: FnModelFree,
    fn_context_free: FnContextFree,
    fn_model_get_vocab: FnModelGetVocab,
    fn_vocab_eos: FnVocabEos,
    fn_vocab_n_vocab: FnVocabNVocab,
    fn_tokenize: FnTokenize,
    fn_token_to_piece: FnTokenToPiece,
    fn_decode: FnDecode,
    fn_get_logits_ith: FnGetLogitsIth,
    fn_kv_cache_seq_rm: FnKvCacheSeqRm,
    fn_lora_init: Option<FnLoraInit>,
    fn_lora_free: Option<FnLoraFree>,
    model: *mut OpaqueLlamaModel,
    ctx: *mut OpaqueLlamaContext,
    vocab: *const OpaqueLlamaVocab,
    lora: *mut OpaqueLlamaLoraAdapter,
    eos_ids: Vec<u32>,
    n_vocab: usize,
}

// SAFETY: `DynamicLibLlama` owns all raw `dlopen`/model/context pointers exclusively; access
// requires `&mut self` (or `&self` only for read-only vocab lookups) and `CleanupBackend: Send`
// moves ownership across threads without concurrent unsynchronized mutation.
unsafe impl Send for DynamicLibLlama {}

impl DynamicLibLlama {
    /// Opens `libllama.dylib` via `dlopen` and resolves required `libllama` C-ABI symbols.
    pub fn open(explicit_path: Option<&Path>) -> LlmResult<Self> {
        let handle = open_libllama_handle(explicit_path)?;

        // SAFETY: Each `load_symbol` call looks up a named C-ABI function symbol from the valid
        // `dlopen` handle `handle` and transmutes its non-null pointer to the exact `extern "C"`
        // signature documented by `llama.h`.
        let symbols_result: LlmResult<Self> = unsafe {
            if let Some(init_fn) =
                load_optional_symbol::<FnBackendInit>(handle, "llama_backend_init")
            {
                init_fn();
            }
            let fn_model_free = load_required_symbol::<FnModelFree>(handle, "llama_model_free")?;
            let fn_context_free = load_required_symbol::<FnContextFree>(handle, "llama_free")?;
            let fn_model_get_vocab =
                load_required_symbol::<FnModelGetVocab>(handle, "llama_model_get_vocab")?;
            let fn_vocab_eos = load_required_symbol::<FnVocabEos>(handle, "llama_vocab_eos")?;
            let fn_vocab_n_vocab =
                load_required_symbol::<FnVocabNVocab>(handle, "llama_vocab_n_tokens")?;
            let fn_tokenize = load_required_symbol::<FnTokenize>(handle, "llama_tokenize")?;
            let fn_token_to_piece =
                load_required_symbol::<FnTokenToPiece>(handle, "llama_token_to_piece")?;
            let fn_decode = load_required_symbol::<FnDecode>(handle, "llama_decode")?;
            let fn_get_logits_ith =
                load_required_symbol::<FnGetLogitsIth>(handle, "llama_get_logits_ith")?;
            let fn_kv_cache_seq_rm =
                load_required_symbol::<FnKvCacheSeqRm>(handle, "llama_kv_cache_seq_rm")?;
            let fn_lora_init =
                load_optional_symbol::<FnLoraInit>(handle, "llama_adapter_lora_init");
            let fn_lora_free =
                load_optional_symbol::<FnLoraFree>(handle, "llama_adapter_lora_free");

            Ok(Self {
                dl_handle: handle,
                fn_model_free,
                fn_context_free,
                fn_model_get_vocab,
                fn_vocab_eos,
                fn_vocab_n_vocab,
                fn_tokenize,
                fn_token_to_piece,
                fn_decode,
                fn_get_logits_ith,
                fn_kv_cache_seq_rm,
                fn_lora_init,
                fn_lora_free,
                model: std::ptr::null_mut(),
                ctx: std::ptr::null_mut(),
                vocab: std::ptr::null(),
                lora: std::ptr::null_mut(),
                eos_ids: Vec::new(),
                n_vocab: 0,
            })
        };

        if symbols_result.is_err() {
            // SAFETY: `handle` is a valid non-null handle returned by `libc::dlopen` above and
            // is not retained on error.
            unsafe {
                libc::dlclose(handle);
            }
        }
        symbols_result
    }
}

impl Drop for DynamicLibLlama {
    fn drop(&mut self) {
        let _ = self.unload_model();
        if !self.dl_handle.is_null() {
            // SAFETY: `self.dl_handle` was opened by `libc::dlopen` and all model/context/lora
            // objects allocated from it have already been freed by `unload_model()`.
            unsafe {
                libc::dlclose(self.dl_handle);
            }
            self.dl_handle = std::ptr::null_mut();
        }
    }
}

impl LlamaRuntimeOps for DynamicLibLlama {
    fn load_model(
        &mut self,
        canonical_gguf_path: &Path,
        _n_ctx: usize,
        _kv_cache_quant: KvCacheQuant,
    ) -> LlmResult<()> {
        let _ = (
            canonical_gguf_path,
            self.fn_model_get_vocab,
            self.fn_vocab_eos,
            self.fn_vocab_n_vocab,
        );
        // `llama_model_params` / `llama_context_params` structs are ABI-versioned across llama.cpp
        // builds; callers running full native GGUF inference should use the v1.0 pure-Rust Metal
        // engine (`owo-qwen3-metal`, SPEAK-13) or inject a matching ABI `LlamaRuntimeOps` bridge.
        Err(LlmError::BackendUnavailable {
            reason: "dynamic libllama model-params ABI requires version-matched bridge or owo-qwen3-metal (SPEAK-13)".to_owned(),
        })
    }

    fn apply_lora_adapter(&mut self, canonical_lora_path: &Path) -> LlmResult<()> {
        if self.model.is_null() {
            return Err(LlmError::BackendUnavailable {
                reason: "cannot attach LoRA adapter before model is loaded".to_owned(),
            });
        }
        let Some(lora_init) = self.fn_lora_init else {
            return Err(LlmError::BackendUnavailable {
                reason: "loaded libllama.dylib does not export llama_adapter_lora_init".to_owned(),
            });
        };
        let c_path = CString::new(canonical_lora_path.as_os_str().as_bytes()).map_err(|_| {
            LlmError::Core(owo_core::OwoError::UnsafePath {
                reason: "LoRA path contains interior NUL byte".to_owned(),
            })
        })?;
        // SAFETY: `self.model` is non-null and live; `c_path` is a valid NUL-terminated path
        // validated inside `model_root` by `validate_gguf_file`.
        let adapter = unsafe { lora_init(self.model, c_path.as_ptr()) };
        if adapter.is_null() {
            return Err(LlmError::InferenceFailed {
                context: "llama_adapter_lora_init",
                detail: "libllama returned null LoRA adapter".to_owned(),
            });
        }
        if !self.lora.is_null()
            && let Some(lora_free) = self.fn_lora_free
        {
            // SAFETY: `self.lora` was previously returned by `llama_adapter_lora_init` and is
            // replaced here without aliasing.
            unsafe { lora_free(self.lora) };
        }
        self.lora = adapter;
        Ok(())
    }

    fn unload_model(&mut self) -> LlmResult<()> {
        if !self.lora.is_null()
            && let Some(lora_free) = self.fn_lora_free
        {
            // SAFETY: `self.lora` was allocated by `llama_adapter_lora_init` on `self.model` and
            // is freed prior to freeing `self.model`.
            unsafe { lora_free(self.lora) };
            self.lora = std::ptr::null_mut();
        }
        if !self.ctx.is_null() {
            // SAFETY: `self.ctx` was allocated by `libllama` and is freed prior to `self.model`.
            unsafe { (self.fn_context_free)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
        if !self.model.is_null() {
            // SAFETY: `self.model` was allocated by `libllama` and all dependent context/LoRA
            // handles have already been freed above.
            unsafe { (self.fn_model_free)(self.model) };
            self.model = std::ptr::null_mut();
        }
        self.vocab = std::ptr::null();
        self.eos_ids.clear();
        self.n_vocab = 0;
        Ok(())
    }

    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>> {
        if self.vocab.is_null() {
            return Err(LlmError::BackendUnavailable {
                reason: "model is not loaded".to_owned(),
            });
        }
        let text_len = i32::try_from(text.len()).map_err(|_| LlmError::ArithmeticOverflow {
            context: "libllama tokenize input length",
        })?;
        // First pass with null buffer queries required token count (returned as negative count).
        // SAFETY: `self.vocab` is live; `text.as_ptr()` is valid for `text_len` bytes; passing
        // null output with capacity `0` is the documented `llama_tokenize` sizing call.
        let required = unsafe {
            (self.fn_tokenize)(
                self.vocab,
                text.as_ptr().cast::<c_char>(),
                text_len,
                std::ptr::null_mut(),
                0,
                add_bos,
                true,
            )
        };
        let cap =
            usize::try_from(required.unsigned_abs()).map_err(|_| LlmError::ArithmeticOverflow {
                context: "libllama tokenize capacity",
            })?;
        let mut raw_tokens = vec![0_i32; cap];
        let cap_i32 = i32::try_from(cap).map_err(|_| LlmError::ArithmeticOverflow {
            context: "libllama tokenize cap i32",
        })?;
        // SAFETY: `raw_tokens` has length `cap_i32` and valid writable memory for `llama_tokenize`.
        let written = unsafe {
            (self.fn_tokenize)(
                self.vocab,
                text.as_ptr().cast::<c_char>(),
                text_len,
                raw_tokens.as_mut_ptr(),
                cap_i32,
                add_bos,
                true,
            )
        };
        if written < 0 {
            return Err(LlmError::InferenceFailed {
                context: "llama_tokenize",
                detail: format!("negative token count {written}"),
            });
        }
        let count = usize::try_from(written).map_err(|_| LlmError::ArithmeticOverflow {
            context: "libllama written token count",
        })?;
        raw_tokens.truncate(count);
        raw_tokens
            .into_iter()
            .map(|id| {
                u32::try_from(id).map_err(|_| LlmError::InferenceFailed {
                    context: "llama_tokenize",
                    detail: format!("negative token id {id}"),
                })
            })
            .collect()
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        if self.vocab.is_null() {
            return Err(LlmError::BackendUnavailable {
                reason: "model is not loaded".to_owned(),
            });
        }
        let mut bytes = Zeroizing::new(Vec::with_capacity(tokens.len() * 4));
        let mut piece_buf = [0_u8; 256];
        for &tok in tokens {
            let tok_i32 = i32::try_from(tok).map_err(|_| LlmError::ArithmeticOverflow {
                context: "libllama detokenize token id",
            })?;
            // SAFETY: `self.vocab` is live and `piece_buf` provides 256 writable bytes.
            let written = unsafe {
                (self.fn_token_to_piece)(
                    self.vocab,
                    tok_i32,
                    piece_buf.as_mut_ptr().cast::<c_char>(),
                    256,
                    0,
                    true,
                )
            };
            if written > 0 {
                let n = usize::try_from(written).unwrap_or(0).min(piece_buf.len());
                bytes.extend_from_slice(&piece_buf[..n]);
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        Ok(Zeroizing::new(text))
    }

    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>> {
        if self.ctx.is_null() || self.n_vocab == 0 {
            return Err(LlmError::BackendUnavailable {
                reason: "model context is not loaded".to_owned(),
            });
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let n_tokens = i32::try_from(tokens.len()).map_err(|_| LlmError::ArithmeticOverflow {
            context: "libllama batch n_tokens",
        })?;
        let mut tok_ids: Vec<i32> = tokens
            .iter()
            .map(|&t| {
                i32::try_from(t).map_err(|_| LlmError::ArithmeticOverflow {
                    context: "libllama batch token id",
                })
            })
            .collect::<LlmResult<Vec<i32>>>()?;
        let mut positions: Vec<i32> = (0..tokens.len())
            .map(|offset| {
                let pos = start_pos
                    .checked_add(offset)
                    .ok_or(LlmError::ArithmeticOverflow {
                        context: "libllama batch position",
                    })?;
                i32::try_from(pos).map_err(|_| LlmError::ArithmeticOverflow {
                    context: "libllama batch position i32",
                })
            })
            .collect::<LlmResult<Vec<i32>>>()?;
        let mut n_seq_id = vec![1_i32; tokens.len()];
        let mut seq0: i32 = 0;
        let mut seq_ptrs: Vec<*mut i32> = vec![&raw mut seq0; tokens.len()];
        let mut logits_flags = vec![1_i8; tokens.len()];

        let batch = LlamaBatchRaw {
            n_tokens,
            token: tok_ids.as_mut_ptr(),
            embd: std::ptr::null_mut(),
            pos: positions.as_mut_ptr(),
            n_seq_id: n_seq_id.as_mut_ptr(),
            seq_id: seq_ptrs.as_mut_ptr(),
            logits: logits_flags.as_mut_ptr(),
        };

        // SAFETY: `self.ctx` is live, and all slices backing `batch` remain pinned on the stack
        // for the full duration of `llama_decode` with length `n_tokens`.
        let rc = unsafe { (self.fn_decode)(self.ctx, batch) };
        if rc != 0 {
            return Err(LlmError::InferenceFailed {
                context: "llama_decode",
                detail: format!("non-zero status {rc}"),
            });
        }

        let mut argmax_out = Vec::with_capacity(tokens.len());
        for i in 0..n_tokens {
            // SAFETY: `self.ctx` just completed `llama_decode` with `logits[i] = 1`; the returned
            // pointer references `self.n_vocab` contiguous `f32` logits valid until the next decode.
            let logits_ptr = unsafe { (self.fn_get_logits_ith)(self.ctx, i) };
            if logits_ptr.is_null() {
                return Err(LlmError::InferenceFailed {
                    context: "llama_get_logits_ith",
                    detail: format!("null logits pointer for batch index {i}"),
                });
            }
            // SAFETY: `logits_ptr` is non-null and points to `self.n_vocab` initialized `f32` values.
            let logits = unsafe { std::slice::from_raw_parts(logits_ptr, self.n_vocab) };
            let best_idx = argmax_f32(logits);
            let best_u32 = u32::try_from(best_idx).map_err(|_| LlmError::ArithmeticOverflow {
                context: "libllama argmax token id",
            })?;
            argmax_out.push(best_u32);
        }
        Ok(argmax_out)
    }

    fn clear_kv_cache_from(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if self.ctx.is_null() {
            return Ok(());
        }
        let p0 = i32::try_from(keep_tokens).map_err(|_| LlmError::ArithmeticOverflow {
            context: "libllama clear_kv_cache_from keep_tokens",
        })?;
        // SAFETY: `self.ctx` is live; `seq_id = 0`, `p0 >= 0`, `p1 = -1` (to end of sequence) are
        // the documented arguments for `llama_kv_cache_seq_rm`.
        let ok = unsafe { (self.fn_kv_cache_seq_rm)(self.ctx, 0, p0, -1) };
        if !ok {
            return Err(LlmError::InferenceFailed {
                context: "llama_kv_cache_seq_rm",
                detail: format!("failed to clear KV cache from position {keep_tokens}"),
            });
        }
        Ok(())
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

fn open_libllama_handle(explicit_path: Option<&Path>) -> LlmResult<*mut c_void> {
    if let Some(path) = explicit_path {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            LlmError::Core(owo_core::OwoError::UnsafePath {
                reason: "libllama path contains NUL byte".to_owned(),
            })
        })?;
        // SAFETY: `c_path` is a valid NUL-terminated path passed to `libc::dlopen`.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(LlmError::BackendUnavailable {
                reason: format!("dlopen failed for explicit path {}", path.display()),
            });
        }
        return Ok(handle);
    }

    for candidate in DEFAULT_LIBLLAMA_CANDIDATES {
        let Ok(c_path) = CString::new(*candidate) else {
            continue;
        };
        // SAFETY: `c_path` is a valid NUL-terminated library name/path passed to `libc::dlopen`.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            return Ok(handle);
        }
    }

    Err(LlmError::BackendUnavailable {
        reason: "libllama.dylib not found on Apple Silicon search paths".to_owned(),
    })
}

/// Loads a required symbol from a valid `dlopen` handle.
///
/// # Safety
/// `handle` must be a valid non-null `dlopen` handle, and `T` must match the exact C-ABI
/// function pointer signature exported as `name`.
unsafe fn load_required_symbol<T: Copy>(handle: *mut c_void, name: &str) -> LlmResult<T> {
    // SAFETY: Caller upholds `handle` validity and `T` ABI signature match.
    unsafe { load_optional_symbol(handle, name) }.ok_or_else(|| LlmError::BackendUnavailable {
        reason: format!("missing required libllama symbol `{name}`"),
    })
}

/// Loads an optional symbol from a valid `dlopen` handle.
///
/// # Safety
/// `handle` must be a valid non-null `dlopen` handle, and `T` must match the exact C-ABI
/// function pointer signature exported as `name`.
unsafe fn load_optional_symbol<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let c_name = CString::new(name).ok()?;
    // SAFETY: `handle` is a valid `dlopen` handle and `c_name` is a NUL-terminated symbol name.
    let raw = unsafe { libc::dlsym(handle, c_name.as_ptr()) };
    if raw.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `T` is a C function pointer type of pointer width matching `name`.
    Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&raw) })
}

fn argmax_f32(logits: &[f32]) -> usize {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

// ============================================================================
// `LlamaMetalBackend` — `CleanupBackend` + `TokenStepBackend` over shared PLD
// ============================================================================

/// Security-hardened `llama.cpp` Metal prototype implementing [`CleanupBackend`] and
/// [`TokenStepBackend`] over the shared pure-Rust PLD engine.
pub struct LlamaMetalBackend<R: LlamaRuntimeOps = DynamicLibLlama> {
    config: LlamaMetalConfig,
    validated_gguf: ValidatedGguf,
    validated_lora_path: Option<PathBuf>,
    runtime: R,
    ram_state: RamState,
    cached_system_prompt: Option<Zeroizing<String>>,
    prefix_token_len: usize,
    kv_pos: usize,
}

impl<R: LlamaRuntimeOps> Drop for LlamaMetalBackend<R> {
    fn drop(&mut self) {
        let _ = self.runtime.clear_kv_cache_from(0);
        let _ = self.runtime.unload_model();
        if let Some(prompt) = self.cached_system_prompt.as_mut() {
            prompt.zeroize();
        }
    }
}

impl<R: LlamaRuntimeOps> LlamaMetalBackend<R> {
    /// Pre-validates the GGUF artifact (and optional LoRA adapter) in safe Rust, loads it into
    /// `runtime` with Metal + Q8_0 KV cache settings, and returns an active backend.
    pub fn with_runtime(config: LlamaMetalConfig, mut runtime: R) -> LlmResult<Self> {
        config.validate()?;

        // Safe-Rust GGUF pre-validation ALWAYS executes before any path touches native C++.
        let validated_gguf = validate_gguf_file(
            &config.model_root,
            &config.model_relative_path,
            &config.gguf_limits,
            config.manifest_pin.as_ref(),
        )?;

        let validated_lora_path = if let Some(lora_rel) = &config.lora_adapter_relative_path {
            Some(validate_lora_artifact(
                &config.model_root,
                lora_rel,
                &config.gguf_limits,
            )?)
        } else {
            None
        };

        runtime.load_model(
            &validated_gguf.canonical_path,
            config.n_ctx,
            config.kv_cache_quant,
        )?;
        if let Some(lora_path) = &validated_lora_path {
            runtime.apply_lora_adapter(lora_path)?;
        }

        Ok(Self {
            config,
            validated_gguf,
            validated_lora_path,
            runtime,
            ram_state: RamState::Active,
            cached_system_prompt: None,
            prefix_token_len: 0,
            kv_pos: 0,
        })
    }

    /// Returns metadata from the safe-Rust GGUF pre-validation check.
    #[must_use]
    pub fn validated_gguf(&self) -> &ValidatedGguf {
        &self.validated_gguf
    }

    /// Returns the validated canonical LoRA adapter path, if configured.
    #[must_use]
    pub fn validated_lora_path(&self) -> Option<&Path> {
        self.validated_lora_path.as_deref()
    }

    /// Returns the underlying runtime adapter for inspection in tests.
    #[must_use]
    pub fn runtime(&self) -> &R {
        &self.runtime
    }
}

impl LlamaMetalBackend<DynamicLibLlama> {
    /// Opens `libllama.dylib`, validates the GGUF artifact in safe Rust, and initializes the backend.
    pub fn open(config: LlamaMetalConfig) -> LlmResult<Self> {
        let runtime = DynamicLibLlama::open(config.libllama_path.as_deref())?;
        Self::with_runtime(config, runtime)
    }
}

fn validate_lora_artifact(
    model_root: &Path,
    lora_relative_path: &Path,
    limits: &GgufLimits,
) -> LlmResult<PathBuf> {
    // LoRA adapters in llama.cpp are GGUF files; delegate directly to `validate_gguf_file`
    // so pickle refusal, `0700` root jail, `O_NOFOLLOW`, and header/tensor checks stay shared.
    let validated = validate_gguf_file(model_root, lora_relative_path, limits, None)?;
    Ok(validated.canonical_path)
}

impl<R: LlamaRuntimeOps> TokenStepBackend for LlamaMetalBackend<R> {
    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>> {
        self.runtime.tokenize(text, add_bos)
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        self.runtime.detokenize(tokens)
    }

    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>> {
        let end_pos = start_pos
            .checked_add(tokens.len())
            .ok_or(LlmError::ArithmeticOverflow {
                context: "llama-metal eval_batch_argmax end_pos",
            })?;
        if end_pos > self.config.n_ctx {
            return Err(LlmError::ContextCapacityExceeded {
                requested: end_pos,
                max_ctx: self.config.n_ctx,
            });
        }
        let preds = self.runtime.eval_batch_argmax(tokens, start_pos)?;
        self.kv_pos = end_pos;
        Ok(preds)
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if keep_tokens > self.kv_pos {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: keep_tokens,
                current_pos: self.kv_pos,
            });
        }
        self.runtime.clear_kv_cache_from(keep_tokens)?;
        self.kv_pos = keep_tokens;
        Ok(())
    }

    fn eos_token_ids(&self) -> &[u32] {
        self.runtime.eos_token_ids()
    }
}

impl<R: LlamaRuntimeOps> CleanupBackend for LlamaMetalBackend<R> {
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle> {
        self.ensure_active()?;

        // Format strictly via hardcoded static Rust Qwen3 template (ZERO GGUF Jinja evaluation).
        let formatted_prefix = format_qwen3_system_prefix(system_prompt);
        let prefix_tokens = self.runtime.tokenize(formatted_prefix.as_str(), true)?;
        if prefix_tokens.len() >= self.config.n_ctx {
            return Err(LlmError::ContextCapacityExceeded {
                requested: prefix_tokens.len(),
                max_ctx: self.config.n_ctx,
            });
        }

        self.runtime.clear_kv_cache_from(0)?;
        self.kv_pos = 0;
        if !prefix_tokens.is_empty() {
            let _ = self.eval_batch_argmax(&prefix_tokens, 0)?;
        }

        self.cached_system_prompt = Some(Zeroizing::new(system_prompt.to_owned()));
        self.prefix_token_len = prefix_tokens.len();
        Ok(PrefixHandle {
            token_len: self.prefix_token_len,
        })
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        <Self as TokenStepBackend>::truncate_kv(self, keep_tokens)
    }

    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse> {
        self.ensure_active()?;

        // Reset back to the persistent static system prefix (`0 ms` prefix eval).
        if self.kv_pos > self.prefix_token_len {
            self.runtime.clear_kv_cache_from(self.prefix_token_len)?;
            self.kv_pos = self.prefix_token_len;
        }

        let prefill_start = Instant::now();
        // Format dynamic turn strictly in safe Rust with Qwen3 `/no_think` empty think block.
        let formatted_turn =
            format_qwen3_user_turn_and_prefill(request.user_turn(), request.assistant_prefill());
        let add_bos = self.prefix_token_len == 0;
        let turn_tokens = self.runtime.tokenize(formatted_turn.as_str(), add_bos)?;
        let prefill_tokens = turn_tokens.len();

        let haystack_tokens = self.runtime.tokenize(request.raw_asr_transcript(), false)?;
        let derived_max = compute_max_tokens(haystack_tokens.len())?;
        let max_tokens = request.max_tokens().unwrap_or(derived_max);

        if turn_tokens.is_empty() {
            return Ok(CleanupResponse {
                text: Zeroizing::new(String::new()),
                telemetry: CleanupTelemetry {
                    prefill_tokens: 0,
                    decode_tokens: 0,
                    forward_steps: 0,
                    pld_accept_rate: 0.0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                },
            });
        }

        let start_pos = self.prefix_token_len;
        let prefill_preds = self.eval_batch_argmax(&turn_tokens, start_pos)?;
        let first_token = *prefill_preds.last().ok_or(LlmError::InferenceFailed {
            context: "llama-metal prefill argmax",
            detail: "prefill returned empty predictions".to_owned(),
        })?;
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;

        let decode_start = Instant::now();
        let decode_start_pos = self.kv_pos;
        // Clamp generation budget to remaining context slots so PLD never overflows `n_ctx`.
        let effective_max_tokens =
            max_tokens.min(self.config.n_ctx.saturating_sub(decode_start_pos));
        let pld_config = self.config.pld_config.clone();
        let pld_result = decode_with_pld(
            self,
            decode_start_pos,
            first_token,
            &haystack_tokens,
            effective_max_tokens,
            &pld_config,
        );
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1_000.0;

        // Mandatory post-turn KV wipe of all user-turn positions even if decode returned an error.
        let wipe_res = self.runtime.clear_kv_cache_from(self.prefix_token_len);
        self.kv_pos = self.prefix_token_len;
        wipe_res?;

        let pld = pld_result?;
        Ok(CleanupResponse {
            text: pld.text,
            telemetry: CleanupTelemetry {
                prefill_tokens,
                decode_tokens: pld.decode_tokens,
                forward_steps: pld.forward_steps,
                pld_accept_rate: pld.pld_accept_rate,
                prefill_ms,
                decode_ms,
            },
        })
    }

    fn zero_kv_cache(&mut self) -> LlmResult<()> {
        self.runtime.clear_kv_cache_from(0)?;
        self.kv_pos = 0;
        self.prefix_token_len = 0;
        Ok(())
    }

    fn ram_state(&self) -> RamState {
        self.ram_state
    }

    fn enter_standby(&mut self) -> LlmResult<()> {
        // Release transient user-turn KV state; retain static prefix handle or clear transient tail.
        if self.kv_pos > self.prefix_token_len {
            self.runtime.clear_kv_cache_from(self.prefix_token_len)?;
            self.kv_pos = self.prefix_token_len;
        }
        self.ram_state = RamState::Standby;
        Ok(())
    }

    fn enter_deep_sleep(&mut self) -> LlmResult<()> {
        let _ = self.runtime.clear_kv_cache_from(0);
        self.runtime.unload_model()?;
        self.kv_pos = 0;
        self.prefix_token_len = 0;
        self.ram_state = RamState::DeepSleep;
        Ok(())
    }

    fn ensure_active(&mut self) -> LlmResult<()> {
        match self.ram_state {
            RamState::Active => Ok(()),
            RamState::Standby => {
                self.ram_state = RamState::Active;
                Ok(())
            }
            RamState::DeepSleep => {
                // Re-validate before reloading from disk to prevent TOCTOU tampering while asleep.
                let validated = validate_gguf_file(
                    &self.config.model_root,
                    &self.config.model_relative_path,
                    &self.config.gguf_limits,
                    self.config.manifest_pin.as_ref(),
                )?;
                self.validated_gguf = validated;
                self.runtime.load_model(
                    &self.validated_gguf.canonical_path,
                    self.config.n_ctx,
                    self.config.kv_cache_quant,
                )?;
                if let Some(lora_rel) = &self.config.lora_adapter_relative_path {
                    let lora_path = validate_lora_artifact(
                        &self.config.model_root,
                        lora_rel,
                        &self.config.gguf_limits,
                    )?;
                    self.runtime.apply_lora_adapter(&lora_path)?;
                    self.validated_lora_path = Some(lora_path);
                }
                self.ram_state = RamState::Active;
                // Re-warm cached static system prefix if one was previously warmed.
                if let Some(prompt) = self.cached_system_prompt.clone() {
                    let _ = self.warm_static_prefix(prompt.as_str())?;
                }
                Ok(())
            }
        }
    }
}
