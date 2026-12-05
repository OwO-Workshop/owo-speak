//! Safe Qwen3 `config.json` validation, MLX-layout 4-bit/8-bit `safetensors` + FP16 LoRA loader,
//! and 16 KB page-aligned zero-copy `mmap` -> single `MTLBuffer` owner with in-flight GPU drain.

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLPurgeableState, MTLResource, MTLResourceOptions};
use owo_core::validate_safe_subpath;
use owo_llm::{APPLE_SILICON_PAGE_SIZE, ModelManifestPin, reject_pickle_extension};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{MetalEngineError, MetalResult};
use crate::fp16::convert_bf16_bytes_to_f16_in_place;
use crate::metal_runtime::InFlightCommandTracker;

/// Canonical Qwen3 layer count (`28` for both `0.6B` and `1.7B`).
pub const QWEN3_NUM_HIDDEN_LAYERS: usize = 28;
/// Canonical Qwen3 query attention head count (`16`).
pub const QWEN3_NUM_ATTENTION_HEADS: usize = 16;
/// Canonical Qwen3 key/value head count (`8`, 2:1 GQA).
pub const QWEN3_NUM_KEY_VALUE_HEADS: usize = 8;
/// Canonical Qwen3 per-head dimension (`128`).
pub const QWEN3_HEAD_DIM: usize = 128;
/// Canonical Qwen3 RMSNorm epsilon (`1e-6`).
pub const QWEN3_RMS_NORM_EPS: f32 = 1e-6;
/// Canonical Qwen3 NeoX RoPE base frequency (`1_000_000.0`).
pub const QWEN3_ROPE_THETA: f32 = 1_000_000.0;
/// Canonical Qwen3 vocabulary size (`151,936`).
pub const QWEN3_VOCAB_SIZE: usize = 151_936;
/// Canonical `Qwen3-0.6B` hidden size (`1024`; note `q_proj` outputs `2048 = 2 * H`).
pub const QWEN3_0_6B_HIDDEN_SIZE: usize = 1024;
/// Canonical `Qwen3-0.6B` SwiGLU intermediate size (`3072`).
pub const QWEN3_0_6B_INTERMEDIATE_SIZE: usize = 3072;
/// Canonical `Qwen3-1.7B` hidden size (`2048`; `q_proj` outputs `2048 = H`).
pub const QWEN3_1_7B_HIDDEN_SIZE: usize = 2048;
/// Canonical `Qwen3-1.7B` SwiGLU intermediate size (`6144`).
pub const QWEN3_1_7B_INTERMEDIATE_SIZE: usize = 6144;

/// Maximum `config.json` file size admitted (`1 MiB`).
pub const MAX_CONFIG_JSON_BYTES: u64 = 1024 * 1024;
/// Maximum `safetensors` header byte length admitted (`64 MiB`).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;
/// Supported LoRA adapter ranks (`r in {8, 16, 32}`).
pub const SUPPORTED_LORA_RANKS: &[usize] = &[8, 16, 32];
/// Additional pickle extensions banned beyond `owo_llm::BANNED_PICKLE_EXTENSIONS`.
const EXTRA_PICKLE_EXTENSIONS: &[&str] = &["pkl", "pickle"];
/// Streaming buffer size for bounded SHA-256 verification (`64 KiB`).
const HASH_BUF_BYTES: usize = 64 * 1024;

/// Quantization bit width for MLX-layout affine quantized weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantBits {
    /// 4-bit unsigned packed `u32` (8 weights per `u32`).
    Q4 = 4,
    /// 8-bit unsigned packed `u32` (4 weights per `u32`).
    Q8 = 8,
}

impl QuantBits {
    /// Returns the bit width (`4` or `8`).
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Q4 => 4,
            Self::Q8 => 8,
        }
    }

    /// Returns the number of quantized weights packed into each `u32` word (`8` or `4`).
    #[must_use]
    pub const fn pack_factor(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q8 => 4,
        }
    }
}

/// Optional `quantization` object inside MLX `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationSpec {
    /// Affine quantization group size (`32` or `64`).
    pub group_size: usize,
    /// Quantization bit width (`4` or `8`).
    pub bits: usize,
}

impl Default for QuantizationSpec {
    fn default() -> Self {
        Self {
            group_size: 64,
            bits: 4,
        }
    }
}

/// Validated Qwen3 Transformer architecture configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3Config {
    /// Number of Transformer decoder blocks (`28` in production).
    pub num_hidden_layers: usize,
    /// Model hidden dimension `H` (`1024` for 0.6B, `2048` for 1.7B).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension `I` (`3072` for 0.6B, `6144` for 1.7B).
    pub intermediate_size: usize,
    /// Number of query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV heads (`8`, 2:1 GQA).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Attention projection bias flag (`false` for Qwen3).
    #[serde(default)]
    pub attention_bias: bool,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// NeoX RoPE base frequency (`1_000_000.0`).
    pub rope_theta: f32,
    /// MLP activation (`"silu"`).
    pub hidden_act: String,
    /// Whether `embed_tokens` and `lm_head` share tied weights (`true` for Qwen3).
    pub tie_word_embeddings: bool,
    /// Vocabulary size (`151,936`).
    pub vocab_size: usize,
    /// Optional MLX quantization metadata (`group_size in {32, 64}`, `bits in {4, 8}`).
    #[serde(default, alias = "quantization_config")]
    pub quantization: Option<QuantizationSpec>,
}

impl Qwen3Config {
    /// Returns the exact canonical `Qwen3-0.6B` configuration (`H = 1024, q_proj = 2048 = 2*H`).
    #[must_use]
    pub fn qwen3_0_6b(group_size: usize, bits: QuantBits) -> Self {
        Self {
            num_hidden_layers: QWEN3_NUM_HIDDEN_LAYERS,
            hidden_size: QWEN3_0_6B_HIDDEN_SIZE,
            intermediate_size: QWEN3_0_6B_INTERMEDIATE_SIZE,
            num_attention_heads: QWEN3_NUM_ATTENTION_HEADS,
            num_key_value_heads: QWEN3_NUM_KEY_VALUE_HEADS,
            head_dim: QWEN3_HEAD_DIM,
            attention_bias: false,
            rms_norm_eps: QWEN3_RMS_NORM_EPS,
            rope_theta: QWEN3_ROPE_THETA,
            hidden_act: "silu".to_owned(),
            tie_word_embeddings: true,
            vocab_size: QWEN3_VOCAB_SIZE,
            quantization: Some(QuantizationSpec {
                group_size,
                bits: bits.as_u32() as usize,
            }),
        }
    }

    /// Returns the exact canonical `Qwen3-1.7B` configuration (`H = 2048, q_proj = 2048 = H`).
    #[must_use]
    pub fn qwen3_1_7b(group_size: usize, bits: QuantBits) -> Self {
        Self {
            num_hidden_layers: QWEN3_NUM_HIDDEN_LAYERS,
            hidden_size: QWEN3_1_7B_HIDDEN_SIZE,
            intermediate_size: QWEN3_1_7B_INTERMEDIATE_SIZE,
            num_attention_heads: QWEN3_NUM_ATTENTION_HEADS,
            num_key_value_heads: QWEN3_NUM_KEY_VALUE_HEADS,
            head_dim: QWEN3_HEAD_DIM,
            attention_bias: false,
            rms_norm_eps: QWEN3_RMS_NORM_EPS,
            rope_theta: QWEN3_ROPE_THETA,
            hidden_act: "silu".to_owned(),
            tie_word_embeddings: true,
            vocab_size: QWEN3_VOCAB_SIZE,
            quantization: Some(QuantizationSpec {
                group_size,
                bits: bits.as_u32() as usize,
            }),
        }
    }

    /// Explicit constructor for smaller synthetic Qwen3 test configurations (`num_hidden_layers >= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthetic_for_tests(
        num_hidden_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        head_dim: usize,
        vocab_size: usize,
        group_size: usize,
        bits: QuantBits,
    ) -> MetalResult<Self> {
        let cfg = Self {
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attention_bias: false,
            rms_norm_eps: QWEN3_RMS_NORM_EPS,
            rope_theta: QWEN3_ROPE_THETA,
            hidden_act: "silu".to_owned(),
            tie_word_embeddings: true,
            vocab_size,
            quantization: Some(QuantizationSpec {
                group_size,
                bits: bits.as_u32() as usize,
            }),
        };
        cfg.validate_geometry()?;
        Ok(cfg)
    }

    /// Loads and validates a production Qwen3 `config.json` strictly inside `model_root`.
    pub fn load_production_from_json(
        model_root: &Path,
        relative_config_path: &Path,
    ) -> MetalResult<Self> {
        let cfg = Self::load_unchecked_json(model_root, relative_config_path)?;
        cfg.validate_production_qwen3()?;
        Ok(cfg)
    }

    /// Loads a `config.json` inside `model_root` and validates structural geometry (allows synthetic
    /// layer/dimension sizes when explicitly requested by tests).
    pub fn load_from_json_with_geometry_check(
        model_root: &Path,
        relative_config_path: &Path,
    ) -> MetalResult<Self> {
        let cfg = Self::load_unchecked_json(model_root, relative_config_path)?;
        cfg.validate_geometry()?;
        Ok(cfg)
    }

    fn load_unchecked_json(model_root: &Path, relative_config_path: &Path) -> MetalResult<Self> {
        let canonical = validate_safe_subpath(model_root, relative_config_path)?;
        let file = open_regular_readonly(&canonical, "open config.json")?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat config.json",
            source,
        })?;
        if meta.len() > MAX_CONFIG_JSON_BYTES {
            return Err(MetalEngineError::InvalidConfig {
                field: "config.json",
                reason: format!(
                    "config.json size {} exceeds limit {}",
                    meta.len(),
                    MAX_CONFIG_JSON_BYTES
                ),
            });
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.take(MAX_CONFIG_JSON_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|source| MetalEngineError::Io {
                context: "read config.json",
                source,
            })?;
        let parse_err = |err: serde_json::Error| MetalEngineError::InvalidConfig {
            field: "config.json",
            reason: format!("JSON parse failed: {err}"),
        };
        let mut value: serde_json::Value = serde_json::from_slice(&bytes).map_err(parse_err)?;
        // mlx-lm writes both `quantization` and its alias `quantization_config`; keep the former.
        if let Some(obj) = value.as_object_mut()
            && obj.contains_key("quantization")
        {
            obj.remove("quantization_config");
        }
        serde_json::from_value(value).map_err(parse_err)
    }

    /// Output dimension of `q_proj` (`num_attention_heads * head_dim`; `2048 = 2*H` on Qwen3-0.6B).
    #[must_use]
    pub const fn q_proj_out_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Output dimension of `k_proj` and `v_proj` (`num_key_value_heads * head_dim`).
    #[must_use]
    pub const fn kv_proj_out_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Returns the configured quantization group size (`32` or `64`, defaulting to `64`).
    #[must_use]
    pub fn group_size(&self) -> usize {
        self.quantization.map_or(64, |q| q.group_size)
    }

    /// Validates all structural invariants shared by production and synthetic Qwen3 configs.
    pub fn validate_geometry(&self) -> MetalResult<()> {
        if self.num_hidden_layers == 0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_hidden_layers",
                reason: "must be >= 1".to_owned(),
            });
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_attention_heads",
                reason: "attention and KV head counts must be >= 1".to_owned(),
            });
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_attention_heads",
                reason: format!(
                    "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.head_dim < 2 || !self.head_dim.is_multiple_of(2) || self.head_dim > 128 {
            return Err(MetalEngineError::InvalidConfig {
                field: "head_dim",
                reason: format!("must be even and in 2..=128, got {}", self.head_dim),
            });
        }
        if self.attention_bias {
            return Err(MetalEngineError::InvalidConfig {
                field: "attention_bias",
                reason: "Qwen3 requires attention_bias == false".to_owned(),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "rms_norm_eps",
                reason: format!("must be positive and finite, got {}", self.rms_norm_eps),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "rope_theta",
                reason: format!("must be positive and finite, got {}", self.rope_theta),
            });
        }
        if self.hidden_act != "silu" {
            return Err(MetalEngineError::InvalidConfig {
                field: "hidden_act",
                reason: format!("expected \"silu\", got \"{}\"", self.hidden_act),
            });
        }
        if !self.tie_word_embeddings {
            return Err(MetalEngineError::InvalidConfig {
                field: "tie_word_embeddings",
                reason: "Qwen3-0.6B/1.7B requires tie_word_embeddings == true".to_owned(),
            });
        }
        if self.vocab_size == 0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "vocab_size",
                reason: "must be >= 1".to_owned(),
            });
        }
        let group_size = self.group_size();
        if group_size != 32 && group_size != 64 {
            return Err(MetalEngineError::InvalidConfig {
                field: "quantization.group_size",
                reason: format!("must be 32 or 64, got {group_size}"),
            });
        }
        if let Some(q) = self.quantization
            && q.bits != 4
            && q.bits != 8
        {
            return Err(MetalEngineError::InvalidConfig {
                field: "quantization.bits",
                reason: format!("must be 4 or 8, got {}", q.bits),
            });
        }
        let q_out = self.num_attention_heads.checked_mul(self.head_dim).ok_or(
            MetalEngineError::ArithmeticOverflow {
                context: "q_proj_out_dim",
            },
        )?;
        let kv_out = self.num_key_value_heads.checked_mul(self.head_dim).ok_or(
            MetalEngineError::ArithmeticOverflow {
                context: "kv_proj_out_dim",
            },
        )?;
        for (name, dim) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("q_proj_out_dim", q_out),
            ("kv_proj_out_dim", kv_out),
        ] {
            if dim == 0 || !dim.is_multiple_of(group_size) {
                return Err(MetalEngineError::InvalidConfig {
                    field: name,
                    reason: format!(
                        "{name} ({dim}) must be a non-zero multiple of group_size ({group_size})"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Enforces exact production `Qwen3-0.6B` or `Qwen3-1.7B` architectural constants.
    pub fn validate_production_qwen3(&self) -> MetalResult<()> {
        self.validate_geometry()?;
        if self.num_hidden_layers != QWEN3_NUM_HIDDEN_LAYERS {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_hidden_layers",
                reason: format!(
                    "expected {QWEN3_NUM_HIDDEN_LAYERS}, got {}",
                    self.num_hidden_layers
                ),
            });
        }
        if self.num_attention_heads != QWEN3_NUM_ATTENTION_HEADS {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_attention_heads",
                reason: format!(
                    "expected {QWEN3_NUM_ATTENTION_HEADS}, got {}",
                    self.num_attention_heads
                ),
            });
        }
        if self.num_key_value_heads != QWEN3_NUM_KEY_VALUE_HEADS {
            return Err(MetalEngineError::InvalidConfig {
                field: "num_key_value_heads",
                reason: format!(
                    "expected {QWEN3_NUM_KEY_VALUE_HEADS}, got {}",
                    self.num_key_value_heads
                ),
            });
        }
        if self.head_dim != QWEN3_HEAD_DIM {
            return Err(MetalEngineError::InvalidConfig {
                field: "head_dim",
                reason: format!("expected {QWEN3_HEAD_DIM}, got {}", self.head_dim),
            });
        }
        if (self.rms_norm_eps - QWEN3_RMS_NORM_EPS).abs() > 1e-9 {
            return Err(MetalEngineError::InvalidConfig {
                field: "rms_norm_eps",
                reason: format!("expected {QWEN3_RMS_NORM_EPS}, got {}", self.rms_norm_eps),
            });
        }
        if (self.rope_theta - QWEN3_ROPE_THETA).abs() > 1e-3 {
            return Err(MetalEngineError::InvalidConfig {
                field: "rope_theta",
                reason: format!("expected {QWEN3_ROPE_THETA}, got {}", self.rope_theta),
            });
        }
        if self.vocab_size != QWEN3_VOCAB_SIZE {
            return Err(MetalEngineError::InvalidConfig {
                field: "vocab_size",
                reason: format!("expected {QWEN3_VOCAB_SIZE}, got {}", self.vocab_size),
            });
        }
        let is_0_6b = self.hidden_size == QWEN3_0_6B_HIDDEN_SIZE
            && self.intermediate_size == QWEN3_0_6B_INTERMEDIATE_SIZE;
        let is_1_7b = self.hidden_size == QWEN3_1_7B_HIDDEN_SIZE
            && self.intermediate_size == QWEN3_1_7B_INTERMEDIATE_SIZE;
        if !is_0_6b && !is_1_7b {
            return Err(MetalEngineError::InvalidConfig {
                field: "hidden_size/intermediate_size",
                reason: format!(
                    "expected Qwen3-0.6B (1024/3072) or Qwen3-1.7B (2048/6144), got ({}/{})",
                    self.hidden_size, self.intermediate_size
                ),
            });
        }
        Ok(())
    }
}

/// Rejects Python pickle model extensions (`.pt`, `.pth`, `.bin`, `.ckpt`, `.pkl`, `.pickle`).
pub fn reject_banned_weight_extension(path: &Path) -> MetalResult<()> {
    reject_pickle_extension(path)?;
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let lower = ext.to_ascii_lowercase();
        if EXTRA_PICKLE_EXTENSIONS.contains(&lower.as_str()) {
            return Err(MetalEngineError::PickleFormatBanned {
                path: path.to_path_buf(),
                extension: lower,
            });
        }
    }
    Ok(())
}

/// Rounds `len` up to the nearest Apple Silicon `16,384`-byte (`vm_page_size`) multiple using
/// checked arithmetic (`PROG-072`).
pub fn align_up_to_apple_page(len: usize) -> MetalResult<usize> {
    if len == 0 {
        return Err(MetalEngineError::InvalidWeights {
            context: "align_up_to_apple_page",
            detail: "weight file must be non-empty".to_owned(),
        });
    }
    let mask = APPLE_SILICON_PAGE_SIZE - 1;
    let rounded = len
        .checked_add(mask)
        .ok_or(MetalEngineError::ArithmeticOverflow {
            context: "align_up_to_apple_page",
        })?
        & !mask;
    Ok(rounded)
}

/// Opens a regular file read-only without following a final symlink (`O_NOFOLLOW`).
fn open_regular_readonly(path: &Path, context: &'static str) -> MetalResult<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|source| MetalEngineError::Io { context, source })?;
    let meta = file
        .metadata()
        .map_err(|source| MetalEngineError::Io { context, source })?;
    if !meta.is_file() {
        return Err(MetalEngineError::InvalidWeights {
            context,
            detail: format!("path `{}` is not a regular file", path.display()),
        });
    }
    Ok(file)
}

/// Verifies optional pinned byte length and SHA-256 digest before mapping untrusted weights.
fn verify_manifest_pin(path: &Path, file_len: u64, pin: &ModelManifestPin) -> MetalResult<()> {
    pin.validate()?;
    if file_len != pin.expected_bytes {
        return Err(owo_llm::LlmError::ModelSizeMismatch {
            expected: pin.expected_bytes,
            actual: file_len,
        }
        .into());
    }
    let file = open_regular_readonly(path, "sha256 open")?;
    let mut reader = BufReader::with_capacity(HASH_BUF_BYTES, file);
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; HASH_BUF_BYTES];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|source| MetalEngineError::Io {
                context: "sha256 read",
                source,
            })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let actual_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if actual_hex != pin.expected_sha256_hex {
        return Err(owo_llm::LlmError::ModelSha256Mismatch {
            expected: pin.expected_sha256_hex.clone(),
            actual: actual_hex,
        }
        .into());
    }
    Ok(())
}

/// Validated byte span of a `Dtype::BF16` tensor inside a `safetensors` payload that must be
/// converted in place to `F16` on a private Copy-on-Write mapping before GPU dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bf16Span {
    offset: usize,
    byte_len: usize,
}

/// Validated 2D FP16 tensor span stored in `mlx-lm` transposed layout (`[src_rows, src_cols]`)
/// that must be transposed in place to `[src_cols, src_rows]` on a private Copy-on-Write mapping
/// before Metal dispatch (leaving the on-disk `.safetensors` file untouched).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TransposeF16Span {
    offset: usize,
    src_rows: usize,
    src_cols: usize,
}

/// Detected tensor shape convention for a loaded LoRA adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraWeightLayout {
    /// Standard PEFT row-major layout (`lora_a: [rank, in_dim]`, `lora_b: [out_dim, rank]`).
    Peft,
    /// `mlx-lm` transposed layout (`lora_a: [in_dim, rank]`, `lora_b: [rank, out_dim]`), transposed
    /// on private COW pages at load time to match PEFT Metal kernel layout.
    MlxTransposed,
}

/// RAII owner of a read-only 16 KB page-aligned `mmap(MAP_PRIVATE)` mapping.
pub struct MmapOwner {
    ptr: NonNull<u8>,
    aligned_len: usize,
    file_len: usize,
}

// SAFETY: The mapping is read-only (`PROT_READ`, `MAP_PRIVATE`) and immutable for its lifetime.
unsafe impl Send for MmapOwner {}
// SAFETY: Concurrent reads of an immutable `PROT_READ` mapping are data-race free.
unsafe impl Sync for MmapOwner {}

impl MmapOwner {
    /// Maps `file` read-only with length rounded up to Apple Silicon's 16 KB `vm_page_size`.
    pub fn map_readonly(file: &File, file_len: usize) -> MetalResult<Self> {
        let aligned_len = align_up_to_apple_page(file_len)?;
        // SAFETY: `fd` is an open, valid regular file descriptor; `addr = NULL` lets the kernel
        // choose a 16 KB page-aligned address; `aligned_len` is a non-zero multiple of
        // `vm_page_size` (16,384 B); `PROT_READ | MAP_PRIVATE` creates an immutable private mapping
        // whose final partial page is zero-filled by XNU.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MetalEngineError::Io {
                context: "mmap(PROT_READ, MAP_PRIVATE)",
                source: std::io::Error::last_os_error(),
            });
        }
        let ptr =
            NonNull::new(raw.cast::<u8>()).ok_or(MetalEngineError::BufferAllocationFailed {
                context: "mmap returned null",
                bytes: aligned_len,
            })?;
        if !(ptr.as_ptr() as usize).is_multiple_of(APPLE_SILICON_PAGE_SIZE) {
            // SAFETY: `raw` came directly from `mmap(..., aligned_len, ...)` above.
            let _ = unsafe { libc::munmap(raw, aligned_len) };
            return Err(MetalEngineError::BufferAllocationFailed {
                context: "mmap not 16 KB page-aligned",
                bytes: aligned_len,
            });
        }
        Ok(Self {
            ptr,
            aligned_len,
            file_len,
        })
    }

    /// Maps a `safetensors` file like [`Self::map_readonly`]; when its header leaves the tensor
    /// payload off 4-byte alignment (upstream `mlx-community/Qwen3-1.7B-4bit`), copies it into
    /// anonymous memory with the JSON header space-padded so the payload starts 16-byte aligned.
    // shortcut: the realigned copy is anonymous memory, so standby `MADV_DONTNEED` cannot drop it
    // like clean file pages; ship pre-aligned weights if standby RAM for 1.7B matters.
    fn map_safetensors_payload_aligned(file: &File, file_len: usize) -> MetalResult<Self> {
        let readonly = Self::map_readonly(file, file_len)?;
        let data_base = parse_safetensors_data_offset(readonly.as_file_bytes())?;
        if data_base.is_multiple_of(4) {
            return Ok(readonly);
        }
        let pad = 16 - data_base % 16;
        let new_len = file_len
            .checked_add(pad)
            .ok_or(MetalEngineError::ArithmeticOverflow {
                context: "realigned safetensors length",
            })?;
        let padded_header_len = u64::try_from(data_base - 8 + pad).map_err(|_| {
            MetalEngineError::ArithmeticOverflow {
                context: "realigned safetensors header length",
            }
        })?;
        let aligned_len = align_up_to_apple_page(new_len)?;
        // SAFETY: anonymous private mapping (`fd = -1`) of a non-zero 16 KB page multiple; the
        // kernel picks a page-aligned address.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MetalEngineError::Io {
                context: "mmap(MAP_ANON) for realigned safetensors",
                source: std::io::Error::last_os_error(),
            });
        }
        let ptr =
            NonNull::new(raw.cast::<u8>()).ok_or(MetalEngineError::BufferAllocationFailed {
                context: "mmap MAP_ANON returned null",
                bytes: aligned_len,
            })?;
        let owner = Self {
            ptr,
            aligned_len,
            file_len: new_len,
        };
        let src = readonly.as_file_bytes();
        // SAFETY: `owner` exclusively owns this writable anonymous region `[0..new_len]` and no
        // `MTLBuffer` or other reference to it exists yet.
        let dst = unsafe { std::slice::from_raw_parts_mut(owner.ptr.as_ptr(), new_len) };
        dst[..8].copy_from_slice(&padded_header_len.to_le_bytes());
        dst[8..data_base].copy_from_slice(&src[8..data_base]);
        dst[data_base..data_base + pad].fill(b' ');
        dst[data_base + pad..].copy_from_slice(&src[data_base..]);
        owner.into_cow_transformed(&[], &[])
    }

    /// Maps `file` Copy-on-Write (`MAP_PRIVATE`), converts validated `BF16` spans to `F16`,
    /// transposes validated `mlx-lm` 2D FP16 spans in place (preserving exact byte offsets and
    /// leaving disk files immutable), then restores `PROT_READ`.
    fn map_private_cow_transform(
        file: &File,
        file_len: usize,
        bf16_spans: &[Bf16Span],
        transpose_spans: &[TransposeF16Span],
    ) -> MetalResult<Self> {
        Self::map_readonly(file, file_len)?.into_cow_transformed(bf16_spans, transpose_spans)
    }

    /// Makes this private mapping writable (Copy-on-Write for file-backed pages), converts
    /// validated `BF16` spans to `F16`, transposes validated FP16 spans, then restores `PROT_READ`.
    fn into_cow_transformed(
        self,
        bf16_spans: &[Bf16Span],
        transpose_spans: &[TransposeF16Span],
    ) -> MetalResult<Self> {
        let owner = self;
        // SAFETY: `owner.ptr` is 16 KB page-aligned and `owner.aligned_len` spans exactly this
        // `MAP_PRIVATE` mapping, so writes stay private and never reach the file on disk.
        let rc = unsafe {
            libc::mprotect(
                owner.ptr.as_ptr().cast::<c_void>(),
                owner.aligned_len,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if rc != 0 {
            return Err(MetalEngineError::Io {
                context: "mprotect(PROT_READ|PROT_WRITE) for COW weight transform",
                source: std::io::Error::last_os_error(),
            });
        }

        // SAFETY: `owner` exclusively owns this writable `MAP_PRIVATE` region `[0..file_len]`
        // and no `MTLBuffer` or external reference exists yet.
        let mutable_bytes =
            unsafe { std::slice::from_raw_parts_mut(owner.ptr.as_ptr(), owner.file_len) };
        for span in bf16_spans {
            let end = span.offset.checked_add(span.byte_len).ok_or(
                MetalEngineError::ArithmeticOverflow {
                    context: "bf16 span end",
                },
            )?;
            if end > mutable_bytes.len() {
                return Err(MetalEngineError::InvalidWeights {
                    context: "bf16 conversion bounds",
                    detail: format!(
                        "BF16 span [{}, {end}) exceeds file length {}",
                        span.offset,
                        mutable_bytes.len()
                    ),
                });
            }
            if !convert_bf16_bytes_to_f16_in_place(&mut mutable_bytes[span.offset..end]) {
                return Err(MetalEngineError::InvalidWeights {
                    context: "bf16 conversion alignment",
                    detail: format!("BF16 span length {} is not even", span.byte_len),
                });
            }
        }

        for span in transpose_spans {
            let elem_count = span.src_rows.checked_mul(span.src_cols).ok_or(
                MetalEngineError::ArithmeticOverflow {
                    context: "lora transpose element count",
                },
            )?;
            let byte_len =
                elem_count
                    .checked_mul(2)
                    .ok_or(MetalEngineError::ArithmeticOverflow {
                        context: "lora transpose byte length",
                    })?;
            let end =
                span.offset
                    .checked_add(byte_len)
                    .ok_or(MetalEngineError::ArithmeticOverflow {
                        context: "lora transpose span end",
                    })?;
            if end > mutable_bytes.len() {
                return Err(MetalEngineError::InvalidWeights {
                    context: "lora transpose bounds",
                    detail: format!(
                        "transpose span [{}, {end}) exceeds file length {}",
                        span.offset,
                        mutable_bytes.len()
                    ),
                });
            }
            transpose_f16_bytes_in_place(
                &mut mutable_bytes[span.offset..end],
                span.src_rows,
                span.src_cols,
            )?;
        }

        // SAFETY: `owner.ptr` is 16 KB page-aligned and `owner.aligned_len` spans this private
        // mapping exclusively; downgrading to `PROT_READ` restores immutable read-only invariants.
        let rc = unsafe {
            libc::mprotect(
                owner.ptr.as_ptr().cast::<c_void>(),
                owner.aligned_len,
                libc::PROT_READ,
            )
        };
        if rc != 0 {
            return Err(MetalEngineError::Io {
                context: "mprotect(PROT_READ) after COW weight transform",
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(owner)
    }

    /// Returns the base non-null pointer (`16,384`-byte aligned).
    #[must_use]
    pub fn as_non_null(&self) -> NonNull<u8> {
        self.ptr
    }

    /// Returns the 16 KB-aligned mapping byte length.
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.aligned_len
    }

    /// Returns the actual underlying file length in bytes (`<= aligned_len`).
    #[must_use]
    pub fn file_len(&self) -> usize {
        self.file_len
    }

    /// Borrows the exact file bytes `[0..file_len]` as an immutable slice.
    #[must_use]
    pub fn as_file_bytes(&self) -> &[u8] {
        // SAFETY: `[self.ptr, self.ptr + self.file_len)` lies strictly within the live read-only
        // `mmap` region of `self.aligned_len >= self.file_len` bytes, tied to `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.file_len) }
    }

    /// Advises XNU via `madvise(MADV_DONTNEED)` that all 16 KB pages may be reclaimed cleanly
    /// without swap (used during `RamState::Standby`); a realigned anonymous copy is only hinted.
    pub fn advise_dontneed(&self) -> MetalResult<()> {
        // SAFETY: `self.ptr` is 16 KB page-aligned and `self.aligned_len` is an exact multiple of
        // 16 KB spanning exclusively this private read-only mapping, so `MADV_DONTNEED` cannot
        // touch adjacent allocations.
        let rc = unsafe {
            libc::madvise(
                self.ptr.as_ptr().cast::<c_void>(),
                self.aligned_len,
                libc::MADV_DONTNEED,
            )
        };
        if rc != 0 {
            return Err(MetalEngineError::Io {
                context: "madvise(MADV_DONTNEED)",
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(())
    }
}

impl Drop for MmapOwner {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.aligned_len` came directly from `libc::mmap` in
        // `MmapOwner::map_readonly` or `map_safetensors_payload_aligned`. Callers (specifically `MappedWeightBuffer::drop`) guarantee
        // every referencing `MTLBuffer` and in-flight GPU command buffer has finished before
        // `MmapOwner` is dropped.
        let _ = unsafe { libc::munmap(self.ptr.as_ptr().cast::<c_void>(), self.aligned_len) };
    }
}

/// Owns a single 16 KB page-aligned `mmap` weight file wrapped zero-copy into one
/// `MTLResourceStorageModeShared` `MTLBuffer`, with an in-flight GPU command drain guard in `Drop`.
///
/// Field drop order is strictly enforced in [`Drop::drop`]:
/// 1. Wait for all in-flight `MTLCommandBuffer`s via `in_flight.drain_all()`
/// 2. Release the `MTLBuffer` (`self.metal_buffer.take()`)
/// 3. Unmap the virtual address range when `self.mmap_owner` drops
pub struct MappedWeightBuffer {
    metal_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    mmap_owner: MmapOwner,
    in_flight: Arc<InFlightCommandTracker>,
    canonical_path: PathBuf,
}

// SAFETY: `MTLBuffer` is a thread-safe reference-counted handle over an immutable `PROT_READ`
// `mmap` region; `InFlightCommandTracker` is `Send + Sync`.
unsafe impl Send for MappedWeightBuffer {}
// SAFETY: Concurrent read-only GPU/CPU access to immutable mapped weights is race-free.
unsafe impl Sync for MappedWeightBuffer {}

impl MappedWeightBuffer {
    /// Maps `canonical_path` read-only with 16 KB page alignment and wraps the entire mapping
    /// zero-copy in a single `StorageModeShared` `MTLBuffer`.
    pub fn map_file(
        device: &ProtocolObject<dyn MTLDevice>,
        in_flight: Arc<InFlightCommandTracker>,
        canonical_path: PathBuf,
    ) -> MetalResult<Self> {
        let file = open_regular_readonly(&canonical_path, "open safetensors weight file")?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat safetensors weight file",
            source,
        })?;
        let file_len =
            usize::try_from(meta.len()).map_err(|_| MetalEngineError::ArithmeticOverflow {
                context: "weight file length to usize",
            })?;
        let mmap_owner = MmapOwner::map_readonly(&file, file_len)?;
        Self::from_mmap(device, in_flight, canonical_path, mmap_owner)
    }

    /// Wraps an already-validated 16 KB page-aligned read-only [`MmapOwner`] zero-copy into one
    /// `StorageModeShared` `MTLBuffer`.
    pub fn from_mmap(
        device: &ProtocolObject<dyn MTLDevice>,
        in_flight: Arc<InFlightCommandTracker>,
        canonical_path: PathBuf,
        mmap_owner: MmapOwner,
    ) -> MetalResult<Self> {
        // SAFETY:
        // - `mmap_owner.as_non_null()` is valid, readable, and strictly 16,384-byte aligned.
        // - `mmap_owner.aligned_len()` is a non-zero multiple of Apple Silicon's 16,384-byte
        //   `vm_page_size` covering the entire mapping.
        // - `deallocator = None` is sound because `MappedWeightBuffer` owns both `metal_buffer`
        //   and `mmap_owner` and its `Drop` implementation drains all in-flight command buffers
        //   and drops `metal_buffer` strictly before `mmap_owner` calls `munmap`.
        let metal_buffer = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                mmap_owner.as_non_null().cast::<c_void>(),
                mmap_owner.aligned_len(),
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or(MetalEngineError::BufferAllocationFailed {
            context: "newBufferWithBytesNoCopy",
            bytes: mmap_owner.aligned_len(),
        })?;

        Ok(Self {
            metal_buffer: Some(metal_buffer),
            mmap_owner,
            in_flight,
            canonical_path,
        })
    }

    /// Returns the single zero-copy `MTLBuffer` backing the entire weight file.
    pub fn mtl_buffer(&self) -> MetalResult<&ProtocolObject<dyn MTLBuffer>> {
        self.metal_buffer
            .as_deref()
            .ok_or(MetalEngineError::BufferAllocationFailed {
                context: "mapped weight buffer released",
                bytes: 0,
            })
    }

    /// Returns the immutable file bytes `[0..file_len]` from the same mapping.
    #[must_use]
    pub fn as_file_bytes(&self) -> &[u8] {
        self.mmap_owner.as_file_bytes()
    }

    /// Returns the 16 KB page-aligned byte length of the `MTLBuffer` / `mmap`.
    #[must_use]
    pub fn aligned_len(&self) -> usize {
        self.mmap_owner.aligned_len()
    }

    /// Returns the raw underlying file length in bytes.
    #[must_use]
    pub fn file_len(&self) -> usize {
        self.mmap_owner.file_len()
    }

    /// Returns the canonical file path on disk.
    #[must_use]
    pub fn canonical_path(&self) -> &Path {
        &self.canonical_path
    }

    /// Transitions the mapped weight buffer into `Standby`: drains in-flight GPU work, invokes
    /// 16 KB-aligned `madvise(MADV_DONTNEED)`, and sets Metal purgeability to `Volatile`.
    pub fn enter_standby(&self) -> MetalResult<MTLPurgeableState> {
        let _ = self.in_flight.drain_all();
        self.mmap_owner.advise_dontneed()?;
        let buf = self.mtl_buffer()?;
        Ok(buf.setPurgeableState(MTLPurgeableState::Volatile))
    }

    /// Marks the mapped weight buffer `NonVolatile` when returning to `Active`. Returns `true`
    /// if the buffer contents remain intact (`!= MTLPurgeableState::Empty`).
    pub fn mark_active(&self) -> MetalResult<bool> {
        let buf = self.mtl_buffer()?;
        let prev = buf.setPurgeableState(MTLPurgeableState::NonVolatile);
        Ok(prev != MTLPurgeableState::Empty)
    }
}

impl Drop for MappedWeightBuffer {
    fn drop(&mut self) {
        // 1. Drain EVERY in-flight GPU command buffer before touching Metal/mmap resources.
        let _ = self.in_flight.drain_all();
        // 2. Release the `MTLBuffer` BEFORE `self.mmap_owner` runs `munmap`.
        drop(self.metal_buffer.take());
        // 3. `self.mmap_owner` drops automatically immediately after this body.
    }
}

/// Byte offsets and dimensions for a single MLX-layout affine quantized tensor inside the
/// single zero-copy weight `MTLBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedTensorRef {
    /// Byte offset of packed `u32` weights (`4`-byte aligned).
    pub weight_offset: usize,
    /// Byte offset of FP16 per-group scales (`2`-byte aligned).
    pub scales_offset: usize,
    /// Byte offset of FP16 per-group biases (`2`-byte aligned).
    pub biases_offset: usize,
    /// Output features `N` (number of rows).
    pub out_dim: usize,
    /// Input features `K` (unpacked columns).
    pub in_dim: usize,
    /// Affine group size (`32` or `64`).
    pub group_size: usize,
    /// Quantization bit width (`4` or `8`).
    pub bits: QuantBits,
}

/// Byte offset and element count for a 1D or 2D FP16 tensor inside the zero-copy `MTLBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp16TensorRef {
    /// Byte offset inside the mapped `MTLBuffer` (`2`-byte aligned).
    pub offset: usize,
    /// Total number of FP16 elements.
    pub num_elems: usize,
}

/// All validated weight tensor references for a single Qwen3 Transformer decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerWeightRefs {
    /// Pre-attention RMSNorm weights `[H]`.
    pub input_layernorm: Fp16TensorRef,
    /// Post-attention RMSNorm weights `[H]`.
    pub post_attention_layernorm: Fp16TensorRef,
    /// Query projection `[q_proj_out, H]`.
    pub q_proj: QuantizedTensorRef,
    /// Key projection `[kv_proj_out, H]`.
    pub k_proj: QuantizedTensorRef,
    /// Value projection `[kv_proj_out, H]`.
    pub v_proj: QuantizedTensorRef,
    /// Output projection `[H, q_proj_out]`.
    pub o_proj: QuantizedTensorRef,
    /// Per-head query RMSNorm weights `[head_dim]` (applied before RoPE).
    pub q_norm: Fp16TensorRef,
    /// Per-head key RMSNorm weights `[head_dim]` (applied before RoPE).
    pub k_norm: Fp16TensorRef,
    /// SwiGLU gate projection `[I, H]`.
    pub gate_proj: QuantizedTensorRef,
    /// SwiGLU up projection `[I, H]`.
    pub up_proj: QuantizedTensorRef,
    /// SwiGLU down projection `[H, I]`.
    pub down_proj: QuantizedTensorRef,
}

/// Fully validated, zero-copy `mmap`-backed Qwen3 model weights ready for single-encoder Metal
/// inference.
pub struct LoadedQwen3Weights {
    /// Validated model architecture configuration.
    pub config: Qwen3Config,
    /// Single 16 KB page-aligned zero-copy `MTLBuffer` + `mmap` owner.
    pub buffer: MappedWeightBuffer,
    /// Tied `embed_tokens` / `lm_head` quantized tensor `[vocab_size, H]`.
    pub embed_tokens: QuantizedTensorRef,
    /// Final model RMSNorm weights `[H]`.
    pub final_norm: Fp16TensorRef,
    /// Per-layer weight references (`len == config.num_hidden_layers`).
    pub layers: Vec<LayerWeightRefs>,
}

/// Target linear projection for a hot-swappable FP16 LoRA adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraProjection {
    /// Self-attention `q_proj`.
    Q,
    /// Self-attention `k_proj`.
    K,
    /// Self-attention `v_proj`.
    V,
    /// Self-attention `o_proj`.
    O,
    /// MLP `gate_proj`.
    Gate,
    /// MLP `up_proj`.
    Up,
    /// MLP `down_proj`.
    Down,
}

/// Validated FP16 LoRA `(A, B)` pair inside the adapter's zero-copy `MTLBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraProjectionRef {
    /// FP16 `lora_a` tensor `[rank, in_dim]`.
    pub lora_a: Fp16TensorRef,
    /// FP16 `lora_b` tensor `[out_dim, rank]`.
    pub lora_b: Fp16TensorRef,
    /// LoRA rank `r in {8, 16, 32}`.
    pub rank: usize,
    /// Input dimension `K`.
    pub in_dim: usize,
    /// Output dimension `N`.
    pub out_dim: usize,
}

/// Optional per-projection LoRA deltas for one Qwen3 layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoraLayerRefs {
    /// Optional LoRA on `q_proj`.
    pub q_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `k_proj`.
    pub k_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `v_proj`.
    pub v_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `o_proj`.
    pub o_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `gate_proj`.
    pub gate_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `up_proj`.
    pub up_proj: Option<LoraProjectionRef>,
    /// Optional LoRA on `down_proj`.
    pub down_proj: Option<LoraProjectionRef>,
}

impl LoraLayerRefs {
    /// Looks up the optional LoRA adapter attached to `proj`.
    #[must_use]
    pub const fn get(&self, proj: LoraProjection) -> Option<LoraProjectionRef> {
        match proj {
            LoraProjection::Q => self.q_proj,
            LoraProjection::K => self.k_proj,
            LoraProjection::V => self.v_proj,
            LoraProjection::O => self.o_proj,
            LoraProjection::Gate => self.gate_proj,
            LoraProjection::Up => self.up_proj,
            LoraProjection::Down => self.down_proj,
        }
    }
}

/// Validated hot-swappable FP16 PEFT/MLX LoRA adapter backed by its own 16 KB zero-copy `MTLBuffer`.
pub struct LoraAdapterWeights {
    /// Single 16 KB page-aligned zero-copy `MTLBuffer` + `mmap` owner for adapter tensors.
    pub buffer: MappedWeightBuffer,
    /// Adapter rank (`8`, `16`, or `32`).
    pub rank: usize,
    /// Adapter scaling numerator `alpha` (effective scale is `alpha / rank as f32`).
    pub alpha: f32,
    /// Per-layer projection refs (`len == config.num_hidden_layers`).
    pub layers: Vec<LoraLayerRefs>,
}

impl LoraAdapterWeights {
    /// Returns the effective LoRA scale `alpha / rank`.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Loads and validates an FP16 PEFT/MLX LoRA `safetensors` file inside `model_root`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: &ProtocolObject<dyn MTLDevice>,
        in_flight: Arc<InFlightCommandTracker>,
        model_root: &Path,
        relative_adapter_path: &Path,
        config: &Qwen3Config,
        rank: usize,
        alpha: f32,
        manifest_pin: Option<&ModelManifestPin>,
    ) -> MetalResult<Self> {
        if !SUPPORTED_LORA_RANKS.contains(&rank) {
            return Err(MetalEngineError::InvalidConfig {
                field: "lora_rank",
                reason: format!("must be one of {SUPPORTED_LORA_RANKS:?}, got {rank}"),
            });
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "lora_alpha",
                reason: format!("must be positive and finite, got {alpha}"),
            });
        }
        reject_banned_weight_extension(relative_adapter_path)?;
        let canonical = validate_safe_subpath(model_root, relative_adapter_path)?;
        if let Some(pin) = manifest_pin {
            let meta = std::fs::metadata(&canonical).map_err(|source| MetalEngineError::Io {
                context: "stat lora adapter",
                source,
            })?;
            verify_manifest_pin(&canonical, meta.len(), pin)?;
        }

        let file = open_regular_readonly(&canonical, "open lora safetensors")?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat lora safetensors",
            source,
        })?;
        let file_len =
            usize::try_from(meta.len()).map_err(|_| MetalEngineError::ArithmeticOverflow {
                context: "lora file length to usize",
            })?;
        let mut mmap_owner = MmapOwner::map_readonly(&file, file_len)?;
        let mut bf16_spans = Vec::new();
        let mut transpose_spans = Vec::new();
        let layers = {
            let bytes = mmap_owner.as_file_bytes();
            let data_base = parse_safetensors_data_offset(bytes)?;
            let st = SafeTensors::deserialize(bytes).map_err(|err| {
                MetalEngineError::InvalidWeights {
                    context: "deserialize lora safetensors",
                    detail: err.to_string(),
                }
            })?;

            let h = config.hidden_size;
            let i_dim = config.intermediate_size;
            let q_out = config.q_proj_out_dim();
            let kv_out = config.kv_proj_out_dim();

            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for layer_idx in 0..config.num_hidden_layers {
                let prefix = format!("model.layers.{layer_idx}");
                let layer = LoraLayerRefs {
                    q_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.self_attn.q_proj"),
                        rank,
                        h,
                        q_out,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    k_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.self_attn.k_proj"),
                        rank,
                        h,
                        kv_out,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    v_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.self_attn.v_proj"),
                        rank,
                        h,
                        kv_out,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    o_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.self_attn.o_proj"),
                        rank,
                        q_out,
                        h,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    gate_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.mlp.gate_proj"),
                        rank,
                        h,
                        i_dim,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    up_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.mlp.up_proj"),
                        rank,
                        h,
                        i_dim,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                    down_proj: parse_optional_lora_pair(
                        &st,
                        bytes,
                        data_base,
                        &format!("{prefix}.mlp.down_proj"),
                        rank,
                        i_dim,
                        h,
                        &mut bf16_spans,
                        &mut transpose_spans,
                    )?,
                };
                layers.push(layer);
            }
            layers
        };

        if !bf16_spans.is_empty() || !transpose_spans.is_empty() {
            mmap_owner = MmapOwner::map_private_cow_transform(
                &file,
                file_len,
                &bf16_spans,
                &transpose_spans,
            )?;
        }
        let buffer = MappedWeightBuffer::from_mmap(device, in_flight, canonical, mmap_owner)?;

        Ok(Self {
            buffer,
            rank,
            alpha,
            layers,
        })
    }
}

impl LoadedQwen3Weights {
    /// Validates paths, optional SHA-256 manifest pin, `config`, and MLX 4-bit/8-bit
    /// `safetensors` schema, then maps the file zero-copy into one 16 KB-aligned `MTLBuffer`.
    pub fn load(
        device: &ProtocolObject<dyn MTLDevice>,
        in_flight: Arc<InFlightCommandTracker>,
        model_root: &Path,
        relative_weights_path: &Path,
        config: Qwen3Config,
        manifest_pin: Option<&ModelManifestPin>,
    ) -> MetalResult<Self> {
        config.validate_geometry()?;
        reject_banned_weight_extension(relative_weights_path)?;
        let canonical = validate_safe_subpath(model_root, relative_weights_path)?;

        if let Some(pin) = manifest_pin {
            let meta = std::fs::metadata(&canonical).map_err(|source| MetalEngineError::Io {
                context: "stat model safetensors",
                source,
            })?;
            verify_manifest_pin(&canonical, meta.len(), pin)?;
        }

        let file = open_regular_readonly(&canonical, "open safetensors weight file")?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat safetensors weight file",
            source,
        })?;
        let file_len =
            usize::try_from(meta.len()).map_err(|_| MetalEngineError::ArithmeticOverflow {
                context: "weight file length to usize",
            })?;
        let mut mmap_owner = MmapOwner::map_safetensors_payload_aligned(&file, file_len)?;
        let mut bf16_spans = Vec::new();
        let (embed_tokens, final_norm, layers) = {
            let bytes = mmap_owner.as_file_bytes();
            let data_base = parse_safetensors_data_offset(bytes)?;
            let st = SafeTensors::deserialize(bytes).map_err(|err| {
                MetalEngineError::InvalidWeights {
                    context: "deserialize model safetensors",
                    detail: err.to_string(),
                }
            })?;

            let h = config.hidden_size;
            let i_dim = config.intermediate_size;
            let q_out = config.q_proj_out_dim();
            let kv_out = config.kv_proj_out_dim();
            let d = config.head_dim;
            let g = config.group_size();

            let embed_tokens = parse_quantized_tensor(
                &st,
                bytes,
                data_base,
                "model.embed_tokens",
                config.vocab_size,
                h,
                g,
                &mut bf16_spans,
            )?;
            let final_norm = parse_fp16_1d(
                &st,
                bytes,
                data_base,
                "model.norm.weight",
                h,
                &mut bf16_spans,
            )?;

            let mut layers = Vec::with_capacity(config.num_hidden_layers);
            for layer_idx in 0..config.num_hidden_layers {
                let p = format!("model.layers.{layer_idx}");
                let layer = LayerWeightRefs {
                    input_layernorm: parse_fp16_1d(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.input_layernorm.weight"),
                        h,
                        &mut bf16_spans,
                    )?,
                    post_attention_layernorm: parse_fp16_1d(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.post_attention_layernorm.weight"),
                        h,
                        &mut bf16_spans,
                    )?,
                    q_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.q_proj"),
                        q_out,
                        h,
                        g,
                        &mut bf16_spans,
                    )?,
                    k_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.k_proj"),
                        kv_out,
                        h,
                        g,
                        &mut bf16_spans,
                    )?,
                    v_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.v_proj"),
                        kv_out,
                        h,
                        g,
                        &mut bf16_spans,
                    )?,
                    o_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.o_proj"),
                        h,
                        q_out,
                        g,
                        &mut bf16_spans,
                    )?,
                    q_norm: parse_fp16_1d(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.q_norm.weight"),
                        d,
                        &mut bf16_spans,
                    )?,
                    k_norm: parse_fp16_1d(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.self_attn.k_norm.weight"),
                        d,
                        &mut bf16_spans,
                    )?,
                    gate_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.mlp.gate_proj"),
                        i_dim,
                        h,
                        g,
                        &mut bf16_spans,
                    )?,
                    up_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.mlp.up_proj"),
                        i_dim,
                        h,
                        g,
                        &mut bf16_spans,
                    )?,
                    down_proj: parse_quantized_tensor(
                        &st,
                        bytes,
                        data_base,
                        &format!("{p}.mlp.down_proj"),
                        h,
                        i_dim,
                        g,
                        &mut bf16_spans,
                    )?,
                };
                layers.push(layer);
            }
            (embed_tokens, final_norm, layers)
        };

        if !bf16_spans.is_empty() {
            mmap_owner = mmap_owner.into_cow_transformed(&bf16_spans, &[])?;
        }
        let buffer = MappedWeightBuffer::from_mmap(device, in_flight, canonical, mmap_owner)?;

        Ok(Self {
            config,
            buffer,
            embed_tokens,
            final_norm,
            layers,
        })
    }
}

/// Validates the 8-byte `safetensors` header length prefix before deserialization and returns the
/// starting byte offset of tensor payload data (`8 + header_len`).
fn parse_safetensors_data_offset(bytes: &[u8]) -> MetalResult<usize> {
    if bytes.len() < 8 {
        return Err(MetalEngineError::InvalidWeights {
            context: "safetensors header length",
            detail: format!("file too small ({} bytes < 8)", bytes.len()),
        });
    }
    let mut len_bytes = [0_u8; 8];
    len_bytes.copy_from_slice(&bytes[..8]);
    let header_len_u64 = u64::from_le_bytes(len_bytes);
    let header_len =
        usize::try_from(header_len_u64).map_err(|_| MetalEngineError::InvalidWeights {
            context: "safetensors header length",
            detail: "header length exceeds usize".to_owned(),
        })?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(MetalEngineError::InvalidWeights {
            context: "safetensors header length",
            detail: format!(
                "header length {header_len} outside bounds 1..={MAX_SAFETENSORS_HEADER_BYTES}"
            ),
        });
    }
    let data_base = header_len
        .checked_add(8)
        .ok_or(MetalEngineError::ArithmeticOverflow {
            context: "safetensors data_base",
        })?;
    if data_base > bytes.len() {
        return Err(MetalEngineError::InvalidWeights {
            context: "safetensors header length",
            detail: format!("header end {data_base} exceeds file length {}", bytes.len()),
        });
    }
    Ok(data_base)
}

/// Computes the exact byte offset of `tensor_data` within the mapped file `file_bytes`, verifying
/// bounds and Metal alignment (`required_align`).
fn tensor_file_offset(
    file_bytes: &[u8],
    data_base: usize,
    tensor_data: &[u8],
    tensor_name: &str,
    required_align: usize,
) -> MetalResult<usize> {
    let base_addr = file_bytes.as_ptr() as usize;
    let tensor_addr = tensor_data.as_ptr() as usize;
    let offset =
        tensor_addr
            .checked_sub(base_addr)
            .ok_or_else(|| MetalEngineError::InvalidWeights {
                context: "tensor pointer offset",
                detail: format!("tensor `{tensor_name}` points before mapped file base"),
            })?;
    let end =
        offset
            .checked_add(tensor_data.len())
            .ok_or(MetalEngineError::ArithmeticOverflow {
                context: "tensor end offset",
            })?;
    if offset < data_base || end > file_bytes.len() {
        return Err(MetalEngineError::InvalidWeights {
            context: "tensor byte bounds",
            detail: format!(
                "tensor `{tensor_name}` range [{offset}..{end}) outside data region [{data_base}..{})",
                file_bytes.len()
            ),
        });
    }
    if !offset.is_multiple_of(required_align) {
        return Err(MetalEngineError::MisalignedTensor {
            tensor: tensor_name.to_owned(),
            offset,
            required_align,
        });
    }
    Ok(offset)
}

fn parse_fp16_1d(
    st: &SafeTensors<'_>,
    file_bytes: &[u8],
    data_base: usize,
    name: &str,
    expected_len: usize,
    bf16_spans: &mut Vec<Bf16Span>,
) -> MetalResult<Fp16TensorRef> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalEngineError::InvalidWeights {
            context: "missing FP16 tensor",
            detail: format!("required tensor `{name}` not found"),
        })?;
    let dtype = view.dtype();
    if dtype != Dtype::F16 && dtype != Dtype::BF16 {
        return Err(MetalEngineError::InvalidWeights {
            context: "FP16 tensor dtype",
            detail: format!("tensor `{name}` expected F16 or BF16, got {dtype:?}"),
        });
    }
    if view.shape() != [expected_len] {
        return Err(MetalEngineError::InvalidWeights {
            context: "FP16 tensor shape",
            detail: format!(
                "tensor `{name}` expected [{expected_len}], got {:?}",
                view.shape()
            ),
        });
    }
    let offset = tensor_file_offset(file_bytes, data_base, view.data(), name, 2)?;
    if dtype == Dtype::BF16 {
        bf16_spans.push(Bf16Span {
            offset,
            byte_len: view.data().len(),
        });
    }
    Ok(Fp16TensorRef {
        offset,
        num_elems: expected_len,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_quantized_tensor(
    st: &SafeTensors<'_>,
    file_bytes: &[u8],
    data_base: usize,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
    bf16_spans: &mut Vec<Bf16Span>,
) -> MetalResult<QuantizedTensorRef> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scales");
    let b_name = format!("{prefix}.biases");

    let w_view = st
        .tensor(&w_name)
        .map_err(|_| MetalEngineError::InvalidWeights {
            context: "missing quantized weight",
            detail: format!("required tensor `{w_name}` not found"),
        })?;
    let s_view = st
        .tensor(&s_name)
        .map_err(|_| MetalEngineError::InvalidWeights {
            context: "missing quantized scales",
            detail: format!("required tensor `{s_name}` not found"),
        })?;
    let b_view = st
        .tensor(&b_name)
        .map_err(|_| MetalEngineError::InvalidWeights {
            context: "missing quantized biases",
            detail: format!("required tensor `{b_name}` not found"),
        })?;

    if w_view.dtype() != Dtype::U32 {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized weight dtype",
            detail: format!("tensor `{w_name}` expected U32, got {:?}", w_view.dtype()),
        });
    }
    if s_view.dtype() != Dtype::F16 && s_view.dtype() != Dtype::BF16 {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized scales dtype",
            detail: format!(
                "tensor `{s_name}` expected F16 or BF16, got {:?}",
                s_view.dtype()
            ),
        });
    }
    if b_view.dtype() != Dtype::F16 && b_view.dtype() != Dtype::BF16 {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized biases dtype",
            detail: format!(
                "tensor `{b_name}` expected F16 or BF16, got {:?}",
                b_view.dtype()
            ),
        });
    }

    let q4_words = in_dim / QuantBits::Q4.pack_factor();
    let q8_words = in_dim / QuantBits::Q8.pack_factor();
    let bits = if w_view.shape() == [out_dim, q4_words] {
        QuantBits::Q4
    } else if w_view.shape() == [out_dim, q8_words] {
        QuantBits::Q8
    } else {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized weight shape",
            detail: format!(
                "tensor `{w_name}` expected [{out_dim}, {q4_words}] (Q4) or [{out_dim}, {q8_words}] (Q8), got {:?}",
                w_view.shape()
            ),
        });
    };

    let groups = in_dim / group_size;
    if s_view.shape() != [out_dim, groups] {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized scales shape",
            detail: format!(
                "tensor `{s_name}` expected [{out_dim}, {groups}], got {:?}",
                s_view.shape()
            ),
        });
    }
    if b_view.shape() != [out_dim, groups] {
        return Err(MetalEngineError::InvalidWeights {
            context: "quantized biases shape",
            detail: format!(
                "tensor `{b_name}` expected [{out_dim}, {groups}], got {:?}",
                b_view.shape()
            ),
        });
    }

    let weight_offset = tensor_file_offset(file_bytes, data_base, w_view.data(), &w_name, 4)?;
    let scales_offset = tensor_file_offset(file_bytes, data_base, s_view.data(), &s_name, 2)?;
    let biases_offset = tensor_file_offset(file_bytes, data_base, b_view.data(), &b_name, 2)?;
    if s_view.dtype() == Dtype::BF16 {
        bf16_spans.push(Bf16Span {
            offset: scales_offset,
            byte_len: s_view.data().len(),
        });
    }
    if b_view.dtype() == Dtype::BF16 {
        bf16_spans.push(Bf16Span {
            offset: biases_offset,
            byte_len: b_view.data().len(),
        });
    }

    Ok(QuantizedTensorRef {
        weight_offset,
        scales_offset,
        biases_offset,
        out_dim,
        in_dim,
        group_size,
        bits,
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_optional_lora_pair(
    st: &SafeTensors<'_>,
    file_bytes: &[u8],
    data_base: usize,
    prefix: &str,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    bf16_spans: &mut Vec<Bf16Span>,
    transpose_spans: &mut Vec<TransposeF16Span>,
) -> MetalResult<Option<LoraProjectionRef>> {
    let a_name = format!("{prefix}.lora_a");
    let b_name = format!("{prefix}.lora_b");
    let has_a = st.tensor(&a_name).is_ok();
    let has_b = st.tensor(&b_name).is_ok();
    if !has_a && !has_b {
        return Ok(None);
    }
    if has_a != has_b {
        return Err(MetalEngineError::InvalidWeights {
            context: "incomplete LoRA pair",
            detail: format!("both `{a_name}` and `{b_name}` must be present together"),
        });
    }

    let a_view = st
        .tensor(&a_name)
        .map_err(|err| MetalEngineError::InvalidWeights {
            context: "lora_a lookup",
            detail: err.to_string(),
        })?;
    let b_view = st
        .tensor(&b_name)
        .map_err(|err| MetalEngineError::InvalidWeights {
            context: "lora_b lookup",
            detail: err.to_string(),
        })?;

    let a_ok = a_view.dtype() == Dtype::F16 || a_view.dtype() == Dtype::BF16;
    let b_ok = b_view.dtype() == Dtype::F16 || b_view.dtype() == Dtype::BF16;
    if !a_ok || !b_ok {
        return Err(MetalEngineError::InvalidWeights {
            context: "LoRA dtype",
            detail: format!(
                "LoRA `{prefix}` requires F16 or BF16 tensors, got A={:?} B={:?}",
                a_view.dtype(),
                b_view.dtype()
            ),
        });
    }

    // Auto-detect PEFT `[rank, in_dim]` / `[out_dim, rank]` vs `mlx-lm` `[in_dim, rank]` / `[rank, out_dim]`.
    let a_is_peft = a_view.shape() == [rank, in_dim];
    let b_is_peft = b_view.shape() == [out_dim, rank];
    let a_is_mlx = a_view.shape() == [in_dim, rank];
    let b_is_mlx = b_view.shape() == [rank, out_dim];

    let layout = if a_is_peft && b_is_peft {
        LoraWeightLayout::Peft
    } else if a_is_mlx && b_is_mlx {
        LoraWeightLayout::MlxTransposed
    } else {
        return Err(MetalEngineError::InvalidWeights {
            context: "LoRA tensor shape",
            detail: format!(
                "LoRA `{prefix}` expected PEFT (A=[{rank}, {in_dim}], B=[{out_dim}, {rank}]) or mlx-lm (A=[{in_dim}, {rank}], B=[{rank}, {out_dim}]), got A={:?}, B={:?}",
                a_view.shape(),
                b_view.shape()
            ),
        });
    };

    let a_offset = tensor_file_offset(file_bytes, data_base, a_view.data(), &a_name, 2)?;
    let b_offset = tensor_file_offset(file_bytes, data_base, b_view.data(), &b_name, 2)?;
    if a_view.dtype() == Dtype::BF16 {
        bf16_spans.push(Bf16Span {
            offset: a_offset,
            byte_len: a_view.data().len(),
        });
    }
    if b_view.dtype() == Dtype::BF16 {
        bf16_spans.push(Bf16Span {
            offset: b_offset,
            byte_len: b_view.data().len(),
        });
    }
    if layout == LoraWeightLayout::MlxTransposed {
        transpose_spans.push(TransposeF16Span {
            offset: a_offset,
            src_rows: in_dim,
            src_cols: rank,
        });
        transpose_spans.push(TransposeF16Span {
            offset: b_offset,
            src_rows: rank,
            src_cols: out_dim,
        });
    }

    Ok(Some(LoraProjectionRef {
        lora_a: Fp16TensorRef {
            offset: a_offset,
            num_elems: rank * in_dim,
        },
        lora_b: Fp16TensorRef {
            offset: b_offset,
            num_elems: out_dim * rank,
        },
        rank,
        in_dim,
        out_dim,
    }))
}

/// Transposes a row-major `[src_rows, src_cols]` matrix of 2-byte FP16 elements in place into
/// `[src_cols, src_rows]` layout.
fn transpose_f16_bytes_in_place(
    bytes: &mut [u8],
    src_rows: usize,
    src_cols: usize,
) -> MetalResult<()> {
    let expected = src_rows
        .checked_mul(src_cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or(MetalEngineError::ArithmeticOverflow {
            context: "transpose_f16_bytes_in_place size",
        })?;
    if bytes.len() != expected {
        return Err(MetalEngineError::InvalidWeights {
            context: "lora transpose byte length",
            detail: format!(
                "expected {expected} bytes for [{src_rows}, {src_cols}], got {}",
                bytes.len()
            ),
        });
    }
    let mut dst = vec![0_u8; expected];
    for r in 0..src_rows {
        for c in 0..src_cols {
            let src_idx = (r * src_cols + c) * 2;
            let dst_idx = (c * src_rows + r) * 2;
            dst[dst_idx] = bytes[src_idx];
            dst[dst_idx + 1] = bytes[src_idx + 1];
        }
    }
    bytes.copy_from_slice(&dst);
    Ok(())
}

/// Resolves `(rank, alpha)` for a LoRA adapter `.safetensors` file under `adapter_root`:
/// 1. Reads optional sibling `adapter_config.json` supporting `mlx-lm` (`lora_parameters.{rank,scale}`),
///    PEFT (`{r, lora_alpha}`), and flat (`{rank, alpha|scale}`) schemas.
/// 2. Falls back to inferring `rank` from the first `*.lora_a` tensor shape in the safetensors header
///    with default `alpha = rank as f32`.
pub fn read_lora_adapter_metadata(
    adapter_root: &Path,
    relative_adapter_path: &Path,
) -> MetalResult<(usize, f32)> {
    #[derive(Deserialize)]
    struct MlxLoraParams {
        rank: Option<usize>,
        scale: Option<f32>,
        alpha: Option<f32>,
    }

    #[derive(Deserialize)]
    struct AdapterConfigJson {
        #[serde(alias = "r")]
        rank: Option<usize>,
        #[serde(alias = "lora_alpha")]
        alpha: Option<f32>,
        scale: Option<f32>,
        lora_parameters: Option<MlxLoraParams>,
    }

    reject_banned_weight_extension(relative_adapter_path)?;
    let canonical = validate_safe_subpath(adapter_root, relative_adapter_path)?;

    let sibling_rel = match relative_adapter_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("adapter_config.json"),
        _ => PathBuf::from("adapter_config.json"),
    };
    if let Ok(cfg_canonical) = validate_safe_subpath(adapter_root, &sibling_rel)
        && cfg_canonical.is_file()
    {
        let file = open_regular_readonly(&cfg_canonical, "open adapter_config.json")?;
        let meta = file.metadata().map_err(|source| MetalEngineError::Io {
            context: "stat adapter_config.json",
            source,
        })?;
        if meta.len() > MAX_CONFIG_JSON_BYTES {
            return Err(MetalEngineError::InvalidConfig {
                field: "adapter_config.json",
                reason: format!(
                    "adapter_config.json size {} exceeds limit {}",
                    meta.len(),
                    MAX_CONFIG_JSON_BYTES
                ),
            });
        }
        let mut raw = Vec::with_capacity(meta.len() as usize);
        file.take(MAX_CONFIG_JSON_BYTES + 1)
            .read_to_end(&mut raw)
            .map_err(|source| MetalEngineError::Io {
                context: "read adapter_config.json",
                source,
            })?;
        let parsed: AdapterConfigJson =
            serde_json::from_slice(&raw).map_err(|err| MetalEngineError::InvalidConfig {
                field: "adapter_config.json",
                reason: format!("JSON parse failed: {err}"),
            })?;
        let rank = parsed
            .lora_parameters
            .as_ref()
            .and_then(|p| p.rank)
            .or(parsed.rank);
        if let Some(rank) = rank {
            if !SUPPORTED_LORA_RANKS.contains(&rank) {
                return Err(MetalEngineError::InvalidConfig {
                    field: "lora_rank",
                    reason: format!("must be one of {SUPPORTED_LORA_RANKS:?}, got {rank}"),
                });
            }
            let alpha = if let Some(a) = parsed
                .lora_parameters
                .as_ref()
                .and_then(|p| p.alpha)
                .or(parsed.alpha)
            {
                a
            } else if let Some(scale) = parsed
                .lora_parameters
                .as_ref()
                .and_then(|p| p.scale)
                .or(parsed.scale)
            {
                // `mlx-lm` stores effective `scale = alpha / rank` directly in `lora_parameters.scale`.
                scale * (rank as f32)
            } else {
                rank as f32
            };
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(MetalEngineError::InvalidConfig {
                    field: "lora_alpha",
                    reason: format!("must be positive and finite, got {alpha}"),
                });
            }
            return Ok((rank, alpha));
        }
    }

    // Infer rank from the first `*.lora_a` tensor in the safetensors header.
    let file = open_regular_readonly(&canonical, "open lora safetensors for metadata")?;
    let meta = file.metadata().map_err(|source| MetalEngineError::Io {
        context: "stat lora safetensors for metadata",
        source,
    })?;
    let file_len =
        usize::try_from(meta.len()).map_err(|_| MetalEngineError::ArithmeticOverflow {
            context: "lora file length to usize",
        })?;
    let mmap_owner = MmapOwner::map_readonly(&file, file_len)?;
    let bytes = mmap_owner.as_file_bytes();
    let _ = parse_safetensors_data_offset(bytes)?;
    let st = SafeTensors::deserialize(bytes).map_err(|err| MetalEngineError::InvalidWeights {
        context: "deserialize lora safetensors for metadata",
        detail: err.to_string(),
    })?;
    for (name, view) in st.tensors() {
        if name.ends_with(".lora_a") && view.shape().len() == 2 {
            let inferred_rank = view.shape()[0].min(view.shape()[1]);
            if SUPPORTED_LORA_RANKS.contains(&inferred_rank) {
                return Ok((inferred_rank, inferred_rank as f32));
            }
            return Err(MetalEngineError::InvalidConfig {
                field: "lora_rank",
                reason: format!(
                    "inferred rank {inferred_rank} from `{name}` shape {:?} not in {SUPPORTED_LORA_RANKS:?}",
                    view.shape()
                ),
            });
        }
    }

    Err(MetalEngineError::InvalidWeights {
        context: "lora metadata inference",
        detail: "no `*.lora_a` 2D tensor found in LoRA safetensors archive".to_owned(),
    })
}
