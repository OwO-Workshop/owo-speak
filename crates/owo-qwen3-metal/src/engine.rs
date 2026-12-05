//! Single-command-buffer, single-encoder Qwen3 Metal inference engine implementing
//! `owo_llm::TokenStepBackend` and `owo_llm::CleanupBackend`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLPurgeableState};
use owo_llm::{
    CleanupBackend, CleanupRequest, CleanupResponse, CleanupTelemetry, DEFAULT_CONTEXT_TOKENS,
    LlmError, LlmResult, ModelManifestPin, PldConfig, PrefixHandle, RamState, TokenStepBackend,
    compute_max_tokens, decode_with_pld, format_qwen3_system_prefix,
    format_qwen3_user_turn_and_prefill,
};
use zeroize::Zeroizing;

use crate::error::{MetalEngineError, MetalResult};
use crate::fp16::f16_bits_slice_to_f32;
use crate::metal_runtime::{
    ArgmaxPair, ArgmaxStage1Params, ArgmaxStage2Params, EmbedParams, KvZeroParams, LoraParams,
    MetalRuntime, QkNormRopeKvParams, QuantMatParams, RmsNormParams, SdpaDecodeParams,
    SdpaPrefillParams, SharedBuffer, SwiGluParams, bind_buffer, bind_bytes, div_ceil_usize,
    end_encoding, mtl_size,
};
use crate::weights::{
    LoadedQwen3Weights, LoraAdapterWeights, LoraProjection, LoraProjectionRef, QuantBits,
    QuantizedTensorRef, Qwen3Config,
};

/// Maximum supported LoRA rank for pre-allocated scratch buffers (`r in {8, 16, 32}`).
const MAX_LORA_RANK: usize = 32;
/// Context length threshold above which `sdpa_decode_gqa` switches to 2-pass split-K.
const SDPA_SPLITK_THRESHOLD: usize = 256;
/// Maximum split-K partitions used for long-context decode SDPA (`n_ctx <= 2048`).
const MAX_SDPA_SPLITS: usize = 16;
/// Maximum parallel vocabulary chunks in `argmax_stage1` (fits within 1 threadgroup of stage 2).
const MAX_ARGMAX_CHUNKS: usize = 256;
/// Default maximum tokens per single-encoder chunk (`<= 64` keeps scratch RAM minimal).
pub const DEFAULT_MAX_BATCH: usize = 64;

/// Narrow tokenizer seam decoupling `owo-qwen3-metal` from any C++ tokenizer runtime.
pub trait Qwen3Tokenizer: Send + Sync {
    /// Encodes UTF-8 text into model token IDs strictly `< vocab_size`.
    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>>;

    /// Decodes token IDs into a zeroizing UTF-8 string.
    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>>;

    /// Returns all EOS token IDs terminating generation immediately.
    fn eos_token_ids(&self) -> &[u32];
}

/// Pure-Rust deterministic byte-level tokenizer suitable for unit/integration tests and fallback
/// smoke runs with zero external tokenizer dependencies.
#[derive(Debug, Clone)]
pub struct ByteFallbackTokenizer {
    vocab_size: usize,
    eos_ids: Vec<u32>,
}

impl ByteFallbackTokenizer {
    /// Creates a byte-level tokenizer mapped modulo `vocab_size` with explicit `eos_ids`.
    pub fn new(vocab_size: usize, eos_ids: Vec<u32>) -> MetalResult<Self> {
        if vocab_size == 0 {
            return Err(MetalEngineError::InvalidConfig {
                field: "vocab_size",
                reason: "tokenizer vocab_size must be >= 1".to_owned(),
            });
        }
        Ok(Self {
            vocab_size,
            eos_ids,
        })
    }
}

impl Qwen3Tokenizer for ByteFallbackTokenizer {
    fn tokenize(&self, text: &str, _add_bos: bool) -> LlmResult<Vec<u32>> {
        let modulo = self.vocab_size as u32;
        Ok(text.bytes().map(|b| u32::from(b) % modulo).collect())
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter(|t| !self.eos_ids.contains(t))
            .map(|&t| (t & 0xFF) as u8)
            .collect();
        Ok(Zeroizing::new(String::from_utf8_lossy(&bytes).into_owned()))
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }
}

/// Controls how many output rows of final RMSNorm + tied `lm_head` + argmax are evaluated in a
/// single-encoder forward chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    /// Populate the KV cache only; skip final RMSNorm, tied `lm_head`, and argmax completely.
    None,
    /// Evaluate final RMSNorm, tied `lm_head`, and argmax for the final token row (`m - 1`) only.
    LastRowOnly,
    /// Evaluate final RMSNorm, tied `lm_head`, and argmax for all `M` token rows (PLD verify /
    /// parity tests).
    AllRows,
}

/// Dispatch telemetry captured from the most recent forward step for single-encoder verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepDispatchStats {
    /// Number of `MTLCommandBuffer`s committed in the step (always `1` for `M <= max_batch`).
    pub command_buffers: usize,
    /// Number of `MTLComputeCommandEncoder`s created in the step (always `1` for `M <= max_batch`).
    pub encoders: usize,
    /// Total compute kernel dispatches encoded into that single encoder.
    pub dispatches: usize,
    /// Number of tokens processed in the step (`M`).
    pub batch_m: usize,
    /// Active KV sequence length after the step (`start_pos + M`).
    pub seq_len: usize,
}

/// Configuration for [`Qwen3MetalEngine`].
#[derive(Debug, Clone)]
pub struct Qwen3MetalConfig {
    /// Owned `0700` directory holding `config.json`, `model.safetensors`, and optional LoRA files.
    pub model_root: PathBuf,
    /// Relative path to `config.json` inside `model_root` (optional when `explicit_config` is set).
    pub config_relative_path: PathBuf,
    /// Relative path to the MLX-layout `safetensors` weight file inside `model_root`.
    pub weights_relative_path: PathBuf,
    /// Optional explicit [`Qwen3Config`] (used for synthetic test configs or pre-validated configs).
    pub explicit_config: Option<Qwen3Config>,
    /// Enforce strict production `Qwen3-0.6B`/`1.7B` constants when loading `config.json`.
    pub require_production_config: bool,
    /// Optional cryptographic manifest pin (exact byte size + SHA-256) for the base weights.
    pub manifest_pin: Option<ModelManifestPin>,
    /// Context length (`n_ctx <= 2048`, default `2048`).
    pub max_ctx: usize,
    /// Maximum tokens processed per single-encoder forward chunk (default `64`).
    pub max_batch: usize,
    /// Prompt Lookup Decoding parameters shared with `owo-llm`.
    pub pld_config: PldConfig,
}

impl Qwen3MetalConfig {
    /// Builds a production-hardened configuration for a Qwen3 model directory.
    #[must_use]
    pub fn production(
        model_root: PathBuf,
        config_relative_path: PathBuf,
        weights_relative_path: PathBuf,
    ) -> Self {
        Self {
            model_root,
            config_relative_path,
            weights_relative_path,
            explicit_config: None,
            require_production_config: true,
            manifest_pin: None,
            max_ctx: DEFAULT_CONTEXT_TOKENS,
            max_batch: DEFAULT_MAX_BATCH,
            pld_config: PldConfig::default(),
        }
    }

    /// Builds a configuration for a synthetic test model inside `model_root`.
    #[must_use]
    pub fn synthetic(
        model_root: PathBuf,
        weights_relative_path: PathBuf,
        config: Qwen3Config,
        max_ctx: usize,
    ) -> Self {
        Self {
            model_root,
            config_relative_path: PathBuf::from("config.json"),
            weights_relative_path,
            explicit_config: Some(config),
            require_production_config: false,
            manifest_pin: None,
            max_ctx,
            max_batch: DEFAULT_MAX_BATCH.min(max_ctx.max(1)),
            pld_config: PldConfig::default(),
        }
    }

    /// Validates configuration bounds before touching disk or Metal (`PROG-075`).
    pub fn validate(&self) -> MetalResult<()> {
        if self.max_ctx == 0 || self.max_ctx > DEFAULT_CONTEXT_TOKENS {
            return Err(MetalEngineError::InvalidConfig {
                field: "max_ctx",
                reason: format!(
                    "must be in 1..={DEFAULT_CONTEXT_TOKENS}, got {}",
                    self.max_ctx
                ),
            });
        }
        if self.max_batch == 0 || self.max_batch > self.max_ctx {
            return Err(MetalEngineError::InvalidConfig {
                field: "max_batch",
                reason: format!("must be in 1..={}, got {}", self.max_ctx, self.max_batch),
            });
        }
        self.pld_config.validate()?;
        Ok(())
    }
}

/// Pre-allocated fixed `StorageModeShared` activation scratch and contiguous FP16 KV cache.
struct ScratchAndKvBuffers {
    token_ids: SharedBuffer<u32>,
    hidden: SharedBuffer<u16>,
    norm_buf: SharedBuffer<u16>,
    q_buf: SharedBuffer<u16>,
    k_buf: SharedBuffer<u16>,
    v_buf: SharedBuffer<u16>,
    attn_out: SharedBuffer<u16>,
    proj_out: SharedBuffer<u16>,
    gate_buf: SharedBuffer<u16>,
    up_buf: SharedBuffer<u16>,
    ffn_out: SharedBuffer<u16>,
    lora_tmp: SharedBuffer<f32>,
    sdpa_partials: SharedBuffer<f32>,
    logits_buf: SharedBuffer<u16>,
    argmax_partials: SharedBuffer<ArgmaxPair>,
    argmax_out: SharedBuffer<ArgmaxPair>,
    k_cache: SharedBuffer<u16>,
    v_cache: SharedBuffer<u16>,
    argmax_chunks: usize,
    layer_kv_bytes: usize,
}

impl ScratchAndKvBuffers {
    fn allocate(
        runtime: &MetalRuntime,
        config: &Qwen3Config,
        max_ctx: usize,
        max_batch: usize,
    ) -> MetalResult<Self> {
        let h = config.hidden_size;
        let i_dim = config.intermediate_size;
        let q_out = config.q_proj_out_dim();
        let kv_out = config.kv_proj_out_dim();
        let d = config.head_dim;
        let v_size = config.vocab_size;

        let argmax_chunks = div_ceil_usize(v_size, 256).clamp(1, MAX_ARGMAX_CHUNKS);
        let layer_kv_elems =
            max_ctx
                .checked_mul(kv_out)
                .ok_or(MetalEngineError::ArithmeticOverflow {
                    context: "layer_kv_elems",
                })?;
        let total_kv_elems = layer_kv_elems.checked_mul(config.num_hidden_layers).ok_or(
            MetalEngineError::ArithmeticOverflow {
                context: "total_kv_elems",
            },
        )?;
        let layer_kv_bytes =
            layer_kv_elems
                .checked_mul(2)
                .ok_or(MetalEngineError::ArithmeticOverflow {
                    context: "layer_kv_bytes",
                })?;

        let sdpa_partial_elems = config
            .num_attention_heads
            .checked_mul(MAX_SDPA_SPLITS)
            .and_then(|n| n.checked_mul(d + 2))
            .ok_or(MetalEngineError::ArithmeticOverflow {
                context: "sdpa_partial_elems",
            })?;

        Ok(Self {
            token_ids: runtime.alloc_shared(max_batch, "token_ids")?,
            hidden: runtime.alloc_shared(max_batch * h, "hidden")?,
            norm_buf: runtime.alloc_shared(max_batch * h, "norm_buf")?,
            q_buf: runtime.alloc_shared(max_batch * q_out, "q_buf")?,
            k_buf: runtime.alloc_shared(max_batch * kv_out, "k_buf")?,
            v_buf: runtime.alloc_shared(max_batch * kv_out, "v_buf")?,
            attn_out: runtime.alloc_shared(max_batch * q_out, "attn_out")?,
            proj_out: runtime.alloc_shared(max_batch * h, "proj_out")?,
            gate_buf: runtime.alloc_shared(max_batch * i_dim, "gate_buf")?,
            up_buf: runtime.alloc_shared(max_batch * i_dim, "up_buf")?,
            ffn_out: runtime.alloc_shared(max_batch * h, "ffn_out")?,
            lora_tmp: runtime.alloc_shared(max_batch * MAX_LORA_RANK, "lora_tmp")?,
            sdpa_partials: runtime.alloc_shared(sdpa_partial_elems, "sdpa_partials")?,
            logits_buf: runtime.alloc_shared(max_batch * v_size, "logits_buf")?,
            argmax_partials: runtime.alloc_shared(max_batch * argmax_chunks, "argmax_partials")?,
            argmax_out: runtime.alloc_shared(max_batch, "argmax_out")?,
            k_cache: runtime.alloc_shared(total_kv_elems, "k_cache")?,
            v_cache: runtime.alloc_shared(total_kv_elems, "v_cache")?,
            argmax_chunks,
            layer_kv_bytes,
        })
    }

    fn set_all_purgeable(&self, state: MTLPurgeableState) -> bool {
        let mut all_intact = true;
        all_intact &= self.token_ids.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.hidden.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.norm_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.q_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.k_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.v_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.attn_out.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.proj_out.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.gate_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.up_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.ffn_out.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.lora_tmp.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.sdpa_partials.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.logits_buf.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.argmax_partials.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.argmax_out.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.k_cache.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact &= self.v_cache.set_purgeable_state(state) != MTLPurgeableState::Empty;
        all_intact
    }
}

/// Active GPU resources dropped cleanly on `RamState::DeepSleep`.
struct ActiveGpuState {
    weights: LoadedQwen3Weights,
    lora: Option<LoraAdapterWeights>,
    scratch: ScratchAndKvBuffers,
}

/// Pure-Rust + custom MSL 3.2 Qwen3 Metal inference engine implementing both
/// [`TokenStepBackend`] and [`CleanupBackend`].
pub struct Qwen3MetalEngine {
    runtime: Arc<MetalRuntime>,
    config: Qwen3MetalConfig,
    model_config: Qwen3Config,
    tokenizer: Box<dyn Qwen3Tokenizer>,
    active: Option<ActiveGpuState>,
    lora_reload_spec: Option<(PathBuf, PathBuf, usize, f32, Option<ModelManifestPin>)>,
    ram_state: RamState,
    static_prefix_len: usize,
    kv_pos: usize,
    high_water_kv_pos: usize,
    last_step_stats: StepDispatchStats,
}

impl std::fmt::Debug for Qwen3MetalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen3MetalEngine")
            .field("ram_state", &self.ram_state)
            .field("static_prefix_len", &self.static_prefix_len)
            .field("kv_pos", &self.kv_pos)
            .field("last_step_stats", &self.last_step_stats)
            .finish()
    }
}

impl Qwen3MetalEngine {
    /// Initializes the Metal runtime, validates & zero-copy maps the model weights, pre-allocates
    /// all scratch and KV cache buffers, and starts in [`RamState::Active`].
    pub fn load(
        runtime: Arc<MetalRuntime>,
        config: Qwen3MetalConfig,
        tokenizer: Box<dyn Qwen3Tokenizer>,
    ) -> MetalResult<Self> {
        config.validate()?;
        let model_config = resolve_model_config(&config)?;
        let active = build_active_state(&runtime, &config, &model_config, None)?;

        Ok(Self {
            runtime,
            config,
            model_config,
            tokenizer,
            active: Some(active),
            lora_reload_spec: None,
            ram_state: RamState::Active,
            static_prefix_len: 0,
            kv_pos: 0,
            high_water_kv_pos: 0,
            last_step_stats: StepDispatchStats::default(),
        })
    }

    /// Returns the validated [`Qwen3Config`] for the loaded model.
    #[must_use]
    pub fn model_config(&self) -> &Qwen3Config {
        &self.model_config
    }

    /// Returns the underlying [`MetalRuntime`].
    #[must_use]
    pub fn runtime(&self) -> &Arc<MetalRuntime> {
        &self.runtime
    }

    /// Returns dispatch counts from the most recent single-encoder forward chunk.
    #[must_use]
    pub fn last_step_stats(&self) -> StepDispatchStats {
        self.last_step_stats
    }

    /// Returns the active KV cache cursor position.
    #[must_use]
    pub fn current_kv_pos(&self) -> usize {
        self.kv_pos
    }

    /// Returns the cached static system-prompt prefix length in tokens.
    #[must_use]
    pub fn static_prefix_len(&self) -> usize {
        self.static_prefix_len
    }

    /// Hot-swaps an FP16/BF16 PEFT or `mlx-lm` LoRA adapter (`r in {8, 16, 32}`) stored inside
    /// `self.config.model_root` onto the live engine without reloading base weights.
    pub fn attach_lora(
        &mut self,
        relative_adapter_path: PathBuf,
        rank: usize,
        alpha: f32,
        manifest_pin: Option<ModelManifestPin>,
    ) -> MetalResult<()> {
        let root = self.config.model_root.clone();
        self.attach_lora_from_root(root, relative_adapter_path, rank, alpha, manifest_pin)
    }

    /// Hot-swaps an FP16/BF16 PEFT or `mlx-lm` LoRA adapter (`r in {8, 16, 32}`) validated inside
    /// `adapter_root` onto the live engine without reloading base weights.
    pub fn attach_lora_from_root(
        &mut self,
        adapter_root: PathBuf,
        relative_adapter_path: PathBuf,
        rank: usize,
        alpha: f32,
        manifest_pin: Option<ModelManifestPin>,
    ) -> MetalResult<()> {
        let _ = self.active_ref()?;
        let adapter = LoraAdapterWeights::load(
            self.runtime.device(),
            self.runtime.in_flight_tracker(),
            &adapter_root,
            &relative_adapter_path,
            &self.model_config,
            rank,
            alpha,
            manifest_pin.as_ref(),
        )?;
        self.active_mut()?.lora = Some(adapter);
        self.lora_reload_spec = Some((
            adapter_root,
            relative_adapter_path,
            rank,
            alpha,
            manifest_pin,
        ));
        Ok(())
    }

    /// Detaches any currently attached hot-swap LoRA adapter cleanly.
    pub fn detach_lora(&mut self) {
        if let Some(active) = self.active.as_mut() {
            active.lora = None;
        }
        self.lora_reload_spec = None;
    }

    /// Executes a single-command-buffer, single-encoder forward pass for `tokens` (`1..=max_batch`)
    /// starting at `start_pos` and returns both full `[M, vocab_size]` FP32 logits and on-GPU
    /// argmax token IDs (used for numerical parity verification against the safe Rust FP32 reference).
    pub fn forward_batch_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> MetalResult<(Vec<f32>, Vec<u32>)> {
        let pairs = self.run_single_encoder_chunk(tokens, start_pos, LogitsMode::AllRows)?;
        let active = self.active_ref()?;
        let v_size = self.model_config.vocab_size;
        let count = tokens.len() * v_size;
        let logits_f32 = f16_bits_slice_to_f32(&active.scratch.logits_buf.as_slice()[..count]);
        let argmax_ids = pairs.into_iter().map(|p| p.token_id).collect();
        Ok((logits_f32, argmax_ids))
    }

    /// Prefills `tokens` starting at `start_pos`, skipping tied `lm_head`/argmax on intermediate
    /// chunks ([`LogitsMode::None`]) and evaluating only the final token row
    /// ([`LogitsMode::LastRowOnly`]) on the final chunk.
    pub fn eval_prefill_last_argmax(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> MetalResult<Option<u32>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let max_batch = self.config.max_batch;
        let total_chunks = tokens.len().div_ceil(max_batch);
        let mut pos = start_pos;
        let mut last_token = None;

        for (chunk_idx, chunk) in tokens.chunks(max_batch).enumerate() {
            let mode = if chunk_idx + 1 == total_chunks {
                LogitsMode::LastRowOnly
            } else {
                LogitsMode::None
            };
            let pairs = self.run_single_encoder_chunk(chunk, pos, mode)?;
            if let Some(pair) = pairs.last() {
                last_token = Some(pair.token_id);
            }
            pos = pos
                .checked_add(chunk.len())
                .ok_or(MetalEngineError::ArithmeticOverflow {
                    context: "eval_prefill_last_argmax pos",
                })?;
        }
        Ok(last_token)
    }

    /// Prefills `tokens` into the KV cache starting at `start_pos` without dispatching final
    /// RMSNorm, tied `lm_head`, or argmax ([`LogitsMode::None`]).
    pub fn eval_prefill_kv_only(&mut self, tokens: &[u32], start_pos: usize) -> MetalResult<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let max_batch = self.config.max_batch;
        let mut pos = start_pos;
        for chunk in tokens.chunks(max_batch) {
            let _ = self.run_single_encoder_chunk(chunk, pos, LogitsMode::None)?;
            pos = pos
                .checked_add(chunk.len())
                .ok_or(MetalEngineError::ArithmeticOverflow {
                    context: "eval_prefill_kv_only pos",
                })?;
        }
        Ok(())
    }

    /// Explicitly dispatches the GPU `kv_zero_range` kernel across `[start_pos, end_pos)` for all
    /// layers in both K and V caches, writing `0x00` bytes on GPU.
    pub fn zero_kv_range(&mut self, start_pos: usize, end_pos: usize) -> MetalResult<()> {
        if end_pos <= start_pos {
            return Ok(());
        }
        if end_pos > self.config.max_ctx {
            return Err(MetalEngineError::ContextCapacityExceeded {
                requested: end_pos,
                max_ctx: self.config.max_ctx,
            });
        }
        let active = self.active_ref()?;
        let cmd_buf = self.runtime.new_command_buffer("kv_zero_range")?;
        let encoder = MetalRuntime::new_compute_encoder(&cmd_buf, "kv_zero_range")?;

        let params = KvZeroParams {
            num_layers: self.model_config.num_hidden_layers as u32,
            max_ctx: self.config.max_ctx as u32,
            n_kv_heads: self.model_config.num_key_value_heads as u32,
            head_dim: self.model_config.head_dim as u32,
            start_pos: start_pos as u32,
            end_pos: end_pos as u32,
        };
        let total = self.model_config.num_hidden_layers
            * (end_pos - start_pos)
            * self.model_config.kv_proj_out_dim();

        encoder.setComputePipelineState(&self.runtime.pipelines().kv_zero_range);
        bind_buffer(&encoder, active.scratch.k_cache.mtl_buffer(), 0, 0);
        bind_buffer(&encoder, active.scratch.v_cache.mtl_buffer(), 0, 1);
        bind_bytes(&encoder, &params, 2);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(div_ceil_usize(total, 256), 1, 1),
            mtl_size(256, 1, 1),
        );
        end_encoding(&encoder);
        self.runtime.commit_and_wait(cmd_buf, "kv_zero_range")
    }

    /// Reads raw bytes of the shared K and V cache buffers for a given `(layer, pos_range)` so
    /// privacy tests can verify 100% `0x00` bytes after `zero_kv_cache()`.
    pub fn read_kv_slot_bytes(
        &self,
        layer: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> MetalResult<(Vec<u8>, Vec<u8>)> {
        let active = self.active_ref()?;
        if layer >= self.model_config.num_hidden_layers
            || end_pos > self.config.max_ctx
            || start_pos > end_pos
        {
            return Err(MetalEngineError::ContextCapacityExceeded {
                requested: end_pos,
                max_ctx: self.config.max_ctx,
            });
        }
        let per_pos_bytes = self.model_config.kv_proj_out_dim() * 2;
        let layer_base = layer * active.scratch.layer_kv_bytes;
        let byte_start = layer_base + start_pos * per_pos_bytes;
        let byte_end = layer_base + end_pos * per_pos_bytes;
        Ok((
            active.scratch.k_cache.as_bytes()[byte_start..byte_end].to_vec(),
            active.scratch.v_cache.as_bytes()[byte_start..byte_end].to_vec(),
        ))
    }

    fn active_ref(&self) -> MetalResult<&ActiveGpuState> {
        if self.ram_state != RamState::Active {
            return Err(MetalEngineError::EngineNotActive {
                state: self.ram_state,
            });
        }
        self.active
            .as_ref()
            .ok_or(MetalEngineError::EngineNotActive {
                state: self.ram_state,
            })
    }

    fn active_mut(&mut self) -> MetalResult<&mut ActiveGpuState> {
        if self.ram_state != RamState::Active {
            return Err(MetalEngineError::EngineNotActive {
                state: self.ram_state,
            });
        }
        self.active
            .as_mut()
            .ok_or(MetalEngineError::EngineNotActive {
                state: self.ram_state,
            })
    }

    /// Encodes all Transformer layers plus optional final norm + tied `lm_head` + 2-stage on-GPU
    /// argmax (controlled by `logits_mode`) into **one** `MTLCommandBuffer` and **one**
    /// `MTLComputeCommandEncoder`.
    fn run_single_encoder_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        logits_mode: LogitsMode,
    ) -> MetalResult<Vec<ArgmaxPair>> {
        let m = tokens.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > self.config.max_batch {
            return Err(MetalEngineError::InvalidConfig {
                field: "batch_m",
                reason: format!("chunk size {m} exceeds max_batch {}", self.config.max_batch),
            });
        }
        let end_pos = start_pos
            .checked_add(m)
            .ok_or(MetalEngineError::ArithmeticOverflow {
                context: "forward end_pos",
            })?;
        if end_pos > self.config.max_ctx {
            return Err(MetalEngineError::ContextCapacityExceeded {
                requested: end_pos,
                max_ctx: self.config.max_ctx,
            });
        }

        let vocab_size = self.model_config.vocab_size;
        for &tok in tokens {
            if (tok as usize) >= vocab_size {
                return Err(MetalEngineError::TokenOutOfBounds {
                    token_id: tok,
                    vocab_size,
                });
            }
        }

        {
            let active = self.active_mut()?;
            active.scratch.token_ids.as_mut_slice()[..m].copy_from_slice(tokens);
        }

        let active = self.active_ref()?;
        let weights = &active.weights;
        let weight_buf = weights.buffer.mtl_buffer()?;
        let lora_buf = match active.lora.as_ref() {
            Some(adapter) => Some((adapter, adapter.buffer.mtl_buffer()?)),
            None => None,
        };
        let scratch = &active.scratch;
        let pipelines = self.runtime.pipelines();
        let cfg = &self.model_config;

        let h = cfg.hidden_size;
        let i_dim = cfg.intermediate_size;
        let d = cfg.head_dim;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let eps = cfg.rms_norm_eps;
        let rope_theta = cfg.rope_theta;
        let attn_scale = 1.0 / (d as f32).sqrt();

        let cmd_buf = self.runtime.new_command_buffer("qwen3_forward")?;
        let encoder = MetalRuntime::new_compute_encoder(&cmd_buf, "qwen3_forward")?;
        let mut dispatches: usize = 0;

        // 1. Tied quantized embedding gather: token_ids [M] -> hidden [M, H]
        {
            let params = EmbedParams {
                m: m as u32,
                hidden_size: h as u32,
                group_size: weights.embed_tokens.group_size as u32,
                bits: weights.embed_tokens.bits.as_u32(),
                vocab_size: vocab_size as u32,
            };
            encoder.setComputePipelineState(&pipelines.embed_gather);
            bind_buffer(&encoder, scratch.token_ids.mtl_buffer(), 0, 0);
            bind_buffer(&encoder, weight_buf, weights.embed_tokens.weight_offset, 1);
            bind_buffer(&encoder, weight_buf, weights.embed_tokens.scales_offset, 2);
            bind_buffer(&encoder, weight_buf, weights.embed_tokens.biases_offset, 3);
            bind_buffer(&encoder, scratch.hidden.mtl_buffer(), 0, 4);
            bind_bytes(&encoder, &params, 5);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(div_ceil_usize(h, 64), m, 1),
                mtl_size(64, 1, 1),
            );
            dispatches += 1;
        }

        // 2. All Transformer decoder layers in one encoder.
        for (layer_idx, layer) in weights.layers.iter().enumerate() {
            // 2a. Pre-attention RMSNorm (layer 0) or fused residual-add + RMSNorm (layer > 0)
            let rms_params = RmsNormParams {
                m: m as u32,
                hidden_size: h as u32,
                eps,
            };
            if layer_idx == 0 {
                encoder.setComputePipelineState(&pipelines.rms_norm);
                bind_buffer(&encoder, scratch.hidden.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, weight_buf, layer.input_layernorm.offset, 1);
                bind_buffer(&encoder, scratch.norm_buf.mtl_buffer(), 0, 2);
                bind_bytes(&encoder, &rms_params, 3);
            } else {
                encoder.setComputePipelineState(&pipelines.add_rms_norm);
                bind_buffer(&encoder, scratch.hidden.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.ffn_out.mtl_buffer(), 0, 1);
                bind_buffer(&encoder, weight_buf, layer.input_layernorm.offset, 2);
                bind_buffer(&encoder, scratch.norm_buf.mtl_buffer(), 0, 3);
                bind_bytes(&encoder, &rms_params, 4);
            }
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(mtl_size(m, 1, 1), mtl_size(256, 1, 1));
            dispatches += 1;

            // 2b. Q, K, V projections (+ optional hot-swap LoRA)
            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &layer.q_proj,
                scratch.q_buf.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::Q,
                scratch.norm_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.q_buf.mtl_buffer(),
                m,
            );

            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &layer.k_proj,
                scratch.k_buf.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::K,
                scratch.norm_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.k_buf.mtl_buffer(),
                m,
            );

            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &layer.v_proj,
                scratch.v_buf.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::V,
                scratch.norm_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.v_buf.mtl_buffer(),
                m,
            );

            // 2c. 3-way fused QK-Norm -> NeoX RoPE -> contiguous KV cache write
            let layer_kv_off = layer_idx * scratch.layer_kv_bytes;
            {
                let qk_params = QkNormRopeKvParams {
                    m: m as u32,
                    n_q_heads: n_q as u32,
                    n_kv_heads: n_kv as u32,
                    head_dim: d as u32,
                    start_pos: start_pos as u32,
                    max_ctx: self.config.max_ctx as u32,
                    eps,
                    rope_theta,
                };
                encoder.setComputePipelineState(&pipelines.qk_norm_rope_kv_write);
                bind_buffer(&encoder, scratch.q_buf.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.k_buf.mtl_buffer(), 0, 1);
                bind_buffer(&encoder, scratch.v_buf.mtl_buffer(), 0, 2);
                bind_buffer(&encoder, weight_buf, layer.q_norm.offset, 3);
                bind_buffer(&encoder, weight_buf, layer.k_norm.offset, 4);
                bind_buffer(&encoder, scratch.k_cache.mtl_buffer(), layer_kv_off, 5);
                bind_buffer(&encoder, scratch.v_cache.mtl_buffer(), layer_kv_off, 6);
                bind_bytes(&encoder, &qk_params, 7);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(n_q + n_kv, m, 1),
                    mtl_size(32, 1, 1),
                );
                dispatches += 1;
            }

            // 2d. Grouped-Query Attention (decode M = 1 or causal prefill/PLD M >= 2)
            if m == 1 {
                let seq_len = end_pos;
                if seq_len <= SDPA_SPLITK_THRESHOLD {
                    let sdpa_params = SdpaDecodeParams {
                        n_q_heads: n_q as u32,
                        n_kv_heads: n_kv as u32,
                        head_dim: d as u32,
                        seq_len: seq_len as u32,
                        num_splits: 1,
                        scale: attn_scale,
                    };
                    encoder.setComputePipelineState(&pipelines.sdpa_decode_gqa);
                    bind_buffer(&encoder, scratch.q_buf.mtl_buffer(), 0, 0);
                    bind_buffer(&encoder, scratch.k_cache.mtl_buffer(), layer_kv_off, 1);
                    bind_buffer(&encoder, scratch.v_cache.mtl_buffer(), layer_kv_off, 2);
                    bind_buffer(&encoder, scratch.attn_out.mtl_buffer(), 0, 3);
                    bind_bytes(&encoder, &sdpa_params, 4);
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(n_q, 1, 1),
                        mtl_size(128, 1, 1),
                    );
                    dispatches += 1;
                } else {
                    let num_splits = div_ceil_usize(seq_len, 128).clamp(2, MAX_SDPA_SPLITS);
                    let sdpa_params = SdpaDecodeParams {
                        n_q_heads: n_q as u32,
                        n_kv_heads: n_kv as u32,
                        head_dim: d as u32,
                        seq_len: seq_len as u32,
                        num_splits: num_splits as u32,
                        scale: attn_scale,
                    };
                    encoder.setComputePipelineState(&pipelines.sdpa_decode_gqa_splitk);
                    bind_buffer(&encoder, scratch.q_buf.mtl_buffer(), 0, 0);
                    bind_buffer(&encoder, scratch.k_cache.mtl_buffer(), layer_kv_off, 1);
                    bind_buffer(&encoder, scratch.v_cache.mtl_buffer(), layer_kv_off, 2);
                    bind_buffer(&encoder, scratch.sdpa_partials.mtl_buffer(), 0, 3);
                    bind_bytes(&encoder, &sdpa_params, 4);
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(n_q, num_splits, 1),
                        mtl_size(32, 1, 1),
                    );

                    encoder.setComputePipelineState(&pipelines.sdpa_decode_gqa_reduce);
                    bind_buffer(&encoder, scratch.sdpa_partials.mtl_buffer(), 0, 0);
                    bind_buffer(&encoder, scratch.attn_out.mtl_buffer(), 0, 1);
                    bind_bytes(&encoder, &sdpa_params, 2);
                    encoder.dispatchThreadgroups_threadsPerThreadgroup(
                        mtl_size(n_q, 1, 1),
                        mtl_size(32, 1, 1),
                    );
                    dispatches += 2;
                }
            } else {
                let sdpa_params = SdpaPrefillParams {
                    m: m as u32,
                    n_q_heads: n_q as u32,
                    n_kv_heads: n_kv as u32,
                    head_dim: d as u32,
                    start_pos: start_pos as u32,
                    scale: attn_scale,
                };
                encoder.setComputePipelineState(&pipelines.sdpa_prefill_gqa);
                bind_buffer(&encoder, scratch.q_buf.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.k_cache.mtl_buffer(), layer_kv_off, 1);
                bind_buffer(&encoder, scratch.v_cache.mtl_buffer(), layer_kv_off, 2);
                bind_buffer(&encoder, scratch.attn_out.mtl_buffer(), 0, 3);
                bind_bytes(&encoder, &sdpa_params, 4);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(n_q, div_ceil_usize(m, 4), 1),
                    mtl_size(128, 1, 1),
                );
                dispatches += 1;
            }

            // 2e. Output projection (+ optional LoRA) -> proj_out [M, H]
            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.attn_out.mtl_buffer(),
                weight_buf,
                &layer.o_proj,
                scratch.proj_out.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::O,
                scratch.attn_out.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.proj_out.mtl_buffer(),
                m,
            );

            // 2f. Fused residual add + post-attention RMSNorm
            encoder.setComputePipelineState(&pipelines.add_rms_norm);
            bind_buffer(&encoder, scratch.hidden.mtl_buffer(), 0, 0);
            bind_buffer(&encoder, scratch.proj_out.mtl_buffer(), 0, 1);
            bind_buffer(
                &encoder,
                weight_buf,
                layer.post_attention_layernorm.offset,
                2,
            );
            bind_buffer(&encoder, scratch.norm_buf.mtl_buffer(), 0, 3);
            bind_bytes(&encoder, &rms_params, 4);
            encoder
                .dispatchThreadgroups_threadsPerThreadgroup(mtl_size(m, 1, 1), mtl_size(256, 1, 1));
            dispatches += 1;

            // 2g. SwiGLU MLP: gate_proj, up_proj, silu_mul, down_proj (+ optional LoRA)
            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &layer.gate_proj,
                scratch.gate_buf.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::Gate,
                scratch.norm_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.gate_buf.mtl_buffer(),
                m,
            );

            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &layer.up_proj,
                scratch.up_buf.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::Up,
                scratch.norm_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.up_buf.mtl_buffer(),
                m,
            );

            {
                let total_elems = m * i_dim;
                let swiglu_params = SwiGluParams {
                    total_elems: total_elems as u32,
                };
                encoder.setComputePipelineState(&pipelines.silu_mul);
                bind_buffer(&encoder, scratch.gate_buf.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.up_buf.mtl_buffer(), 0, 1);
                bind_buffer(&encoder, scratch.gate_buf.mtl_buffer(), 0, 2);
                bind_bytes(&encoder, &swiglu_params, 3);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(div_ceil_usize(total_elems, 256), 1, 1),
                    mtl_size(256, 1, 1),
                );
                dispatches += 1;
            }

            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.gate_buf.mtl_buffer(),
                weight_buf,
                &layer.down_proj,
                scratch.ffn_out.mtl_buffer(),
                m,
            );
            dispatches += 1;
            dispatches += encode_optional_lora(
                &encoder,
                pipelines,
                lora_buf,
                layer_idx,
                LoraProjection::Down,
                scratch.gate_buf.mtl_buffer(),
                scratch.lora_tmp.mtl_buffer(),
                scratch.ffn_out.mtl_buffer(),
                m,
            );
        }

        // 3-5. Optional final RMSNorm + tied `lm_head` + 2-stage on-GPU argmax.
        let out_m = match logits_mode {
            LogitsMode::None => 0,
            LogitsMode::LastRowOnly => 1,
            LogitsMode::AllRows => m,
        };
        if out_m > 0 {
            let row_byte_offset = match logits_mode {
                LogitsMode::LastRowOnly => (m - 1) * h * 2,
                LogitsMode::AllRows | LogitsMode::None => 0,
            };

            // 3. Final fused residual add + final RMSNorm
            {
                let rms_params = RmsNormParams {
                    m: out_m as u32,
                    hidden_size: h as u32,
                    eps,
                };
                encoder.setComputePipelineState(&pipelines.add_rms_norm);
                bind_buffer(&encoder, scratch.hidden.mtl_buffer(), row_byte_offset, 0);
                bind_buffer(&encoder, scratch.ffn_out.mtl_buffer(), row_byte_offset, 1);
                bind_buffer(&encoder, weight_buf, weights.final_norm.offset, 2);
                bind_buffer(&encoder, scratch.norm_buf.mtl_buffer(), 0, 3);
                bind_bytes(&encoder, &rms_params, 4);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(out_m, 1, 1),
                    mtl_size(256, 1, 1),
                );
                dispatches += 1;
            }

            // 4. Tied `lm_head` projection reusing `embed_tokens` quantized weights -> logits_buf [out_m, V]
            encode_quant_proj(
                &encoder,
                pipelines,
                scratch.norm_buf.mtl_buffer(),
                weight_buf,
                &weights.embed_tokens,
                scratch.logits_buf.mtl_buffer(),
                out_m,
            );
            dispatches += 1;

            // 5. 2-stage on-GPU argmax writing ONLY `out_m * 8` bytes to shared `argmax_out`.
            {
                let stage1 = ArgmaxStage1Params {
                    m: out_m as u32,
                    vocab_size: vocab_size as u32,
                    num_chunks: scratch.argmax_chunks as u32,
                };
                encoder.setComputePipelineState(&pipelines.argmax_stage1);
                bind_buffer(&encoder, scratch.logits_buf.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.argmax_partials.mtl_buffer(), 0, 1);
                bind_bytes(&encoder, &stage1, 2);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(scratch.argmax_chunks, out_m, 1),
                    mtl_size(256, 1, 1),
                );

                let stage2 = ArgmaxStage2Params {
                    m: out_m as u32,
                    num_chunks: scratch.argmax_chunks as u32,
                };
                encoder.setComputePipelineState(&pipelines.argmax_stage2);
                bind_buffer(&encoder, scratch.argmax_partials.mtl_buffer(), 0, 0);
                bind_buffer(&encoder, scratch.argmax_out.mtl_buffer(), 0, 1);
                bind_bytes(&encoder, &stage2, 2);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    mtl_size(out_m, 1, 1),
                    mtl_size(256, 1, 1),
                );
                dispatches += 2;
            }
        }

        end_encoding(&encoder);
        self.runtime.commit_and_wait(cmd_buf, "qwen3_forward")?;

        let results = if out_m > 0 {
            self.active_ref()?.scratch.argmax_out.as_slice()[..out_m].to_vec()
        } else {
            Vec::new()
        };
        self.kv_pos = end_pos;
        self.high_water_kv_pos = self.high_water_kv_pos.max(end_pos);
        self.last_step_stats = StepDispatchStats {
            command_buffers: 1,
            encoders: 1,
            dispatches,
            batch_m: m,
            seq_len: end_pos,
        };
        Ok(results)
    }
}

impl TokenStepBackend for Qwen3MetalEngine {
    fn tokenize(&self, text: &str, add_bos: bool) -> LlmResult<Vec<u32>> {
        self.tokenizer.tokenize(text, add_bos)
    }

    fn detokenize(&self, tokens: &[u32]) -> LlmResult<Zeroizing<String>> {
        self.tokenizer.detokenize(tokens)
    }

    fn eval_batch_argmax(&mut self, tokens: &[u32], start_pos: usize) -> LlmResult<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let max_batch = self.config.max_batch;
        let mut all_preds = Vec::with_capacity(tokens.len());
        let mut pos = start_pos;

        for chunk in tokens.chunks(max_batch) {
            let pairs = self.run_single_encoder_chunk(chunk, pos, LogitsMode::AllRows)?;
            all_preds.extend(pairs.into_iter().map(|p| p.token_id));
            pos = pos
                .checked_add(chunk.len())
                .ok_or(LlmError::ArithmeticOverflow {
                    context: "eval_batch_argmax pos",
                })?;
        }
        Ok(all_preds)
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        if keep_tokens > self.kv_pos {
            return Err(LlmError::KvCacheOutOfBounds {
                requested: keep_tokens,
                current_pos: self.kv_pos,
            });
        }
        // O(1) rollback: retain `high_water_kv_pos` so `zero_kv_cache()` wipes every dirty slot.
        self.kv_pos = keep_tokens;
        Ok(())
    }

    fn eos_token_ids(&self) -> &[u32] {
        self.tokenizer.eos_token_ids()
    }
}

impl CleanupBackend for Qwen3MetalEngine {
    fn warm_static_prefix(&mut self, system_prompt: &str) -> LlmResult<PrefixHandle> {
        self.ensure_active()?;
        let formatted = format_qwen3_system_prefix(system_prompt);
        let tokens = self.tokenize(formatted.as_str(), true)?;
        if tokens.len() >= self.config.max_ctx {
            return Err(LlmError::ContextCapacityExceeded {
                requested: tokens.len(),
                max_ctx: self.config.max_ctx,
            });
        }

        // Wipe entire KV range prior to warming a new static system prefix.
        let prev_high = self.high_water_kv_pos.max(self.kv_pos);
        if prev_high > 0 {
            self.zero_kv_range(0, prev_high)?;
        }
        self.static_prefix_len = 0;
        self.kv_pos = 0;
        self.high_water_kv_pos = 0;

        if !tokens.is_empty() {
            self.eval_prefill_kv_only(&tokens, 0)?;
        }
        self.static_prefix_len = tokens.len();
        Ok(PrefixHandle {
            token_len: self.static_prefix_len,
        })
    }

    fn truncate_kv(&mut self, keep_tokens: usize) -> LlmResult<()> {
        TokenStepBackend::truncate_kv(self, keep_tokens)
    }

    fn rewrite_with_pld(&mut self, request: &CleanupRequest) -> LlmResult<CleanupResponse> {
        if self.ram_state != RamState::Active {
            return Err(MetalEngineError::EngineNotActive {
                state: self.ram_state,
            }
            .into());
        }

        // Roll back to cached static prefix before dynamic prefill.
        self.kv_pos = self.static_prefix_len;

        let dynamic_prompt =
            format_qwen3_user_turn_and_prefill(request.user_turn(), request.assistant_prefill());
        let dynamic_tokens = self.tokenize(dynamic_prompt.as_str(), false)?;
        let haystack_tokens = self.tokenize(request.raw_asr_transcript(), false)?;

        if dynamic_tokens.is_empty() {
            return Err(LlmError::InvalidConfig {
                field: "user_turn",
                reason: "tokenized dynamic prompt is empty".to_owned(),
            });
        }

        let decode_start_pos = self
            .static_prefix_len
            .checked_add(dynamic_tokens.len())
            .ok_or(LlmError::ArithmeticOverflow {
                context: "qwen3 rewrite decode_start_pos",
            })?;
        if decode_start_pos > self.config.max_ctx {
            return Err(LlmError::ContextCapacityExceeded {
                requested: decode_start_pos,
                max_ctx: self.config.max_ctx,
            });
        }

        let max_tokens = match request.max_tokens() {
            Some(explicit) => explicit,
            None => compute_max_tokens(haystack_tokens.len().max(dynamic_tokens.len()))?,
        };
        let pld_config = self.config.pld_config.clone();
        let remaining_ctx = self.config.max_ctx.saturating_sub(decode_start_pos);
        let capped_max_tokens = max_tokens.min(remaining_ctx);

        // Run prefill + PLD decode, then ALWAYS wipe user-turn KV slots on GPU (even on error).
        let run_result: LlmResult<(f64, f64, owo_llm::PldOutput)> = (|| {
            let prefill_start = Instant::now();
            let first_token =
                self.eval_prefill_last_argmax(&dynamic_tokens, self.static_prefix_len)?;
            let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

            let Some(first_token) = first_token else {
                return Err(LlmError::InferenceFailed {
                    context: "qwen3 prefill",
                    detail: "prefill returned no argmax token".to_owned(),
                });
            };

            let decode_start = Instant::now();
            let pld_output = decode_with_pld(
                self,
                decode_start_pos,
                first_token,
                &haystack_tokens,
                capped_max_tokens,
                &pld_config,
            )?;
            let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
            Ok((prefill_ms, decode_ms, pld_output))
        })();

        // Always wipe user-turn KV slots on GPU after every turn (fail-closed privacy hygiene).
        let wipe_res = self.zero_kv_cache();
        let (prefill_ms, decode_ms, pld_output) = run_result?;
        wipe_res?;

        Ok(CleanupResponse {
            text: pld_output.text,
            telemetry: CleanupTelemetry {
                prefill_tokens: dynamic_tokens.len(),
                decode_tokens: pld_output.decode_tokens,
                forward_steps: pld_output.forward_steps,
                pld_accept_rate: pld_output.pld_accept_rate,
                prefill_ms,
                decode_ms,
            },
        })
    }

    fn zero_kv_cache(&mut self) -> LlmResult<()> {
        if self.active.is_none() {
            self.kv_pos = 0;
            self.high_water_kv_pos = 0;
            return Ok(());
        }
        let end = self.high_water_kv_pos.max(self.kv_pos);
        if end > self.static_prefix_len {
            self.zero_kv_range(self.static_prefix_len, end)?;
        }
        self.kv_pos = self.static_prefix_len;
        self.high_water_kv_pos = self.static_prefix_len;
        Ok(())
    }

    fn ram_state(&self) -> RamState {
        self.ram_state
    }

    fn enter_standby(&mut self) -> LlmResult<()> {
        match self.ram_state {
            RamState::DeepSleep | RamState::Standby => return Ok(()),
            RamState::Active => {}
        }
        self.zero_kv_cache()?;
        if let Some(active) = self.active.as_ref() {
            let _ = active.weights.buffer.enter_standby()?;
            if let Some(lora) = active.lora.as_ref() {
                let _ = lora.buffer.enter_standby()?;
            }
            let _ = active
                .scratch
                .set_all_purgeable(MTLPurgeableState::Volatile);
        }
        self.ram_state = RamState::Standby;
        Ok(())
    }

    fn enter_deep_sleep(&mut self) -> LlmResult<()> {
        if self.ram_state == RamState::DeepSleep {
            return Ok(());
        }
        // A failed wipe is reported, but the weights are still released: memory pressure wins.
        let zeroed = if self.ram_state == RamState::Active && self.high_water_kv_pos > 0 {
            self.zero_kv_range(0, self.high_water_kv_pos)
        } else {
            Ok(())
        };
        let _ = self.runtime.in_flight_tracker().drain_all();
        self.active = None;
        self.static_prefix_len = 0;
        self.kv_pos = 0;
        self.high_water_kv_pos = 0;
        self.ram_state = RamState::DeepSleep;
        zeroed?;
        Ok(())
    }

    fn ensure_active(&mut self) -> LlmResult<()> {
        match self.ram_state {
            RamState::Active => Ok(()),
            RamState::Standby => {
                let intact = if let Some(active) = self.active.as_ref() {
                    let weights_ok = active.weights.buffer.mark_active()?;
                    let lora_ok = match active.lora.as_ref() {
                        Some(lora) => lora.buffer.mark_active()?,
                        None => true,
                    };
                    let scratch_ok = active
                        .scratch
                        .set_all_purgeable(MTLPurgeableState::NonVolatile);
                    weights_ok && lora_ok && scratch_ok
                } else {
                    false
                };

                if !intact {
                    self.active = None;
                    let reloaded = build_active_state(
                        &self.runtime,
                        &self.config,
                        &self.model_config,
                        self.lora_reload_spec.as_ref(),
                    )?;
                    self.active = Some(reloaded);
                    self.static_prefix_len = 0;
                    self.kv_pos = 0;
                    self.high_water_kv_pos = 0;
                }
                self.ram_state = RamState::Active;
                Ok(())
            }
            RamState::DeepSleep => {
                let reloaded = build_active_state(
                    &self.runtime,
                    &self.config,
                    &self.model_config,
                    self.lora_reload_spec.as_ref(),
                )?;
                self.active = Some(reloaded);
                self.static_prefix_len = 0;
                self.kv_pos = 0;
                self.high_water_kv_pos = 0;
                self.ram_state = RamState::Active;
                Ok(())
            }
        }
    }

    fn backend_name(&self) -> &'static str {
        "qwen3-metal"
    }
}

fn resolve_model_config(config: &Qwen3MetalConfig) -> MetalResult<Qwen3Config> {
    if let Some(explicit) = config.explicit_config.as_ref() {
        if config.require_production_config {
            explicit.validate_production_qwen3()?;
        } else {
            explicit.validate_geometry()?;
        }
        return Ok(explicit.clone());
    }
    if config.require_production_config {
        Qwen3Config::load_production_from_json(&config.model_root, &config.config_relative_path)
    } else {
        Qwen3Config::load_from_json_with_geometry_check(
            &config.model_root,
            &config.config_relative_path,
        )
    }
}

fn build_active_state(
    runtime: &Arc<MetalRuntime>,
    config: &Qwen3MetalConfig,
    model_config: &Qwen3Config,
    lora_spec: Option<&(PathBuf, PathBuf, usize, f32, Option<ModelManifestPin>)>,
) -> MetalResult<ActiveGpuState> {
    let weights = LoadedQwen3Weights::load(
        runtime.device(),
        runtime.in_flight_tracker(),
        &config.model_root,
        &config.weights_relative_path,
        model_config.clone(),
        config.manifest_pin.as_ref(),
    )?;
    let lora = match lora_spec {
        Some((adapter_root, rel_path, rank, alpha, pin)) => Some(LoraAdapterWeights::load(
            runtime.device(),
            runtime.in_flight_tracker(),
            adapter_root,
            Path::new(rel_path),
            model_config,
            *rank,
            *alpha,
            pin.as_ref(),
        )?),
        None => None,
    };
    let scratch =
        ScratchAndKvBuffers::allocate(runtime, model_config, config.max_ctx, config.max_batch)?;
    Ok(ActiveGpuState {
        weights,
        lora,
        scratch,
    })
}

fn encode_quant_proj(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &crate::metal_runtime::KernelPipelines,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    weight_buf: &ProtocolObject<dyn MTLBuffer>,
    tensor: &QuantizedTensorRef,
    y_buf: &ProtocolObject<dyn MTLBuffer>,
    m: usize,
) {
    let params = QuantMatParams {
        m: m as u32,
        n: tensor.out_dim as u32,
        k: tensor.in_dim as u32,
        group_size: tensor.group_size as u32,
    };

    if m == 1 {
        let pipeline = match tensor.bits {
            QuantBits::Q4 => &pipelines.qmv_q4,
            QuantBits::Q8 => &pipelines.qmv_q8,
        };
        encoder.setComputePipelineState(pipeline);
        bind_buffer(encoder, x_buf, 0, 0);
        bind_buffer(encoder, weight_buf, tensor.weight_offset, 1);
        bind_buffer(encoder, weight_buf, tensor.scales_offset, 2);
        bind_buffer(encoder, weight_buf, tensor.biases_offset, 3);
        bind_buffer(encoder, y_buf, 0, 4);
        bind_bytes(encoder, &params, 5);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(div_ceil_usize(tensor.out_dim, 8), 1, 1),
            mtl_size(32, 2, 1),
        );
    } else {
        let pipeline = match tensor.bits {
            QuantBits::Q4 => &pipelines.qmm_q4,
            QuantBits::Q8 => &pipelines.qmm_q8,
        };
        encoder.setComputePipelineState(pipeline);
        bind_buffer(encoder, x_buf, 0, 0);
        bind_buffer(encoder, weight_buf, tensor.weight_offset, 1);
        bind_buffer(encoder, weight_buf, tensor.scales_offset, 2);
        bind_buffer(encoder, weight_buf, tensor.biases_offset, 3);
        bind_buffer(encoder, y_buf, 0, 4);
        bind_bytes(encoder, &params, 5);
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            mtl_size(
                div_ceil_usize(tensor.out_dim, crate::metal_runtime::QMM_TILE_N),
                div_ceil_usize(m, crate::metal_runtime::QMM_TILE_M),
                1,
            ),
            mtl_size(crate::metal_runtime::QMM_THREADS, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_optional_lora(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipelines: &crate::metal_runtime::KernelPipelines,
    lora_buf: Option<(&LoraAdapterWeights, &ProtocolObject<dyn MTLBuffer>)>,
    layer_idx: usize,
    proj: LoraProjection,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    tmp_buf: &ProtocolObject<dyn MTLBuffer>,
    y_buf: &ProtocolObject<dyn MTLBuffer>,
    m: usize,
) -> usize {
    let Some((adapter, adapter_mtl)) = lora_buf else {
        return 0;
    };
    let Some(pair): Option<LoraProjectionRef> =
        adapter.layers.get(layer_idx).and_then(|l| l.get(proj))
    else {
        return 0;
    };

    let params = LoraParams {
        m: m as u32,
        n: pair.out_dim as u32,
        k: pair.in_dim as u32,
        rank: pair.rank as u32,
        scale: adapter.scale(),
    };

    encoder.setComputePipelineState(&pipelines.lora_a_proj);
    bind_buffer(encoder, x_buf, 0, 0);
    bind_buffer(encoder, adapter_mtl, pair.lora_a.offset, 1);
    bind_buffer(encoder, tmp_buf, 0, 2);
    bind_bytes(encoder, &params, 3);
    encoder
        .dispatchThreadgroups_threadsPerThreadgroup(mtl_size(pair.rank, m, 1), mtl_size(64, 1, 1));

    encoder.setComputePipelineState(&pipelines.lora_b_add);
    bind_buffer(encoder, tmp_buf, 0, 0);
    bind_buffer(encoder, adapter_mtl, pair.lora_b.offset, 1);
    bind_buffer(encoder, y_buf, 0, 2);
    bind_bytes(encoder, &params, 3);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        mtl_size(div_ceil_usize(pair.out_dim, 64), m, 1),
        mtl_size(64, 1, 1),
    );
    2
}
