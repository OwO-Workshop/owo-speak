//! Pure-Rust (`objc2-metal`, `dispatch2`, `safetensors`) + custom MSL 3.2 inference engine for
//! `Qwen3-0.6B` and `Qwen3-1.7B` on Apple Silicon M-series Macs (`aarch64-apple-darwin`).
//!
//! Implements `owo_llm::CleanupBackend` and `owo_llm::TokenStepBackend` with zero C/C++
//! dependencies, zero networking crates, 16 KB page-aligned zero-copy `mmap` weight ownership,
//! single-command-buffer / single-encoder forward execution, explicit GPU KV-cache zeroing,
//! hot-swap FP16 LoRA adapters, and an in-tree safe Rust FP32 reference implementation.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("OwO Speak targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Single-encoder Qwen3 Metal inference engine and `CleanupBackend`/`TokenStepBackend` impls.
pub mod engine;
/// Typed domain errors and Xcode 26 `MetalToolchain` diagnostic helpers.
pub mod error;
/// Pure-Rust IEEE-754 binary16 (`fp16`) conversion utilities.
pub mod fp16;
/// Safe `objc2-metal` runtime, shader library loader, pipeline cache, and shared UMA buffers.
pub mod metal_runtime;
/// In-tree safe Rust FP32 reference kernels, full forward pass, and synthetic fixture generator.
pub mod reference;
/// Pure-Rust Qwen3 byte-level BPE tokenizer (`tokenizer.json`) with atomic special tokens.
pub mod tokenizer;
/// Strict Qwen3 `config.json` validator, MLX 4-bit/8-bit `safetensors` + LoRA loader, and 16 KB `mmap`.
pub mod weights;

pub use engine::{
    ByteFallbackTokenizer, DEFAULT_MAX_BATCH, LogitsMode, Qwen3MetalConfig, Qwen3MetalEngine,
    Qwen3Tokenizer, StepDispatchStats,
};
pub use error::{
    METAL_TOOLCHAIN_REMEDIATION, MetalEngineError, MetalResult, classify_metal_toolchain_stderr,
};
pub use fp16::{
    bf16_bits_to_f16_bits, bf16_bits_to_f32, convert_bf16_bytes_to_f16_in_place,
    f16_bits_slice_to_f32, f16_bits_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};
pub use metal_runtime::{
    ArgmaxPair, ArgmaxStage1Params, ArgmaxStage2Params, EmbedParams, InFlightCommandTracker,
    KernelPipelines, KvZeroParams, LibraryLoadMode, LoraParams, MetalRuntime, MetalZeroablePod,
    QkNormRopeKvParams, QuantMatParams, RmsNormParams, SdpaDecodeParams, SdpaPrefillParams,
    SharedBuffer, SwiGluParams,
};
pub use reference::{
    DeterministicRng, RefLayerWeights, RefLoraPair, RefQuantMatrix, RefQwen3Model,
    SyntheticModelFixture, ref_add_rms_norm, ref_argmax_rows, ref_embed_gather, ref_lora_ab_add,
    ref_qk_norm_rope_kv_write, ref_quant_matmul, ref_rms_norm, ref_sdpa_causal_gqa, ref_silu_mul,
    serialize_aligned_safetensors,
};
pub use tokenizer::{
    MAX_TOKENIZER_JSON_BYTES, QWEN3_ENDOFTEXT_ID, QWEN3_IM_END_ID, QWEN3_IM_START_ID,
    Qwen3BpeTokenizer,
};
pub use weights::{
    Fp16TensorRef, LayerWeightRefs, LoadedQwen3Weights, LoraAdapterWeights, LoraLayerRefs,
    LoraProjection, LoraProjectionRef, LoraWeightLayout, MAX_CONFIG_JSON_BYTES,
    MAX_SAFETENSORS_HEADER_BYTES, MappedWeightBuffer, MmapOwner, QWEN3_0_6B_HIDDEN_SIZE,
    QWEN3_0_6B_INTERMEDIATE_SIZE, QWEN3_1_7B_HIDDEN_SIZE, QWEN3_1_7B_INTERMEDIATE_SIZE,
    QWEN3_HEAD_DIM, QWEN3_NUM_ATTENTION_HEADS, QWEN3_NUM_HIDDEN_LAYERS, QWEN3_NUM_KEY_VALUE_HEADS,
    QWEN3_RMS_NORM_EPS, QWEN3_ROPE_THETA, QWEN3_VOCAB_SIZE, QuantBits, QuantizationSpec,
    QuantizedTensorRef, Qwen3Config, SUPPORTED_LORA_RANKS, align_up_to_apple_page,
    read_lora_adapter_metadata, reject_banned_weight_extension,
};
