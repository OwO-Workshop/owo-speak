//! Clean, readable in-tree safe Rust FP32 reference implementations for all 11 Qwen3 Metal
//! operations and the full multi-layer Transformer forward pass (`.owo-spec/policies/apple-silicon-performance.md` §6),
//! plus a deterministic synthetic MLX-layout 4-bit/8-bit `safetensors` + FP16 LoRA fixture generator.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use owo_core::{PRIVATE_FILE_MODE, ensure_private_dir};
use serde_json::json;

use crate::error::{MetalEngineError, MetalResult};
use crate::fp16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::weights::{LoraProjection, QuantBits, Qwen3Config};

/// In-memory quantized weight matrix matching MLX affine 4-bit/8-bit layout.
#[derive(Debug, Clone)]
pub struct RefQuantMatrix {
    /// Packed `u32` quantized words (`[out_dim, in_dim / pack_factor]`).
    pub weight: Vec<u32>,
    /// FP16 scale bits (`[out_dim, in_dim / group_size]`).
    pub scales: Vec<u16>,
    /// FP16 bias bits (`[out_dim, in_dim / group_size]`).
    pub biases: Vec<u16>,
    /// Number of output rows `N`.
    pub out_dim: usize,
    /// Number of input columns `K`.
    pub in_dim: usize,
    /// Affine group size (`32` or `64`).
    pub group_size: usize,
    /// Quantization bit width (`4` or `8`).
    pub bits: QuantBits,
}

impl RefQuantMatrix {
    /// Quantizes a row-major FP32 matrix `[out_dim, in_dim]` into MLX affine 4-bit or 8-bit format.
    ///
    /// Per group: bias is the minimum and scale spans min to max (a flat group gets
    /// `1 / max_q`), both rounded to FP16 before quantizing so dequant matches the GPU. Fails
    /// with [`MetalEngineError::InvalidConfig`] when `data` is not `out_dim * in_dim` long,
    /// `group_size` is not 32 or 64, or `in_dim` is not a multiple of it.
    pub fn quantize_from_f32(
        data: &[f32],
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        bits: QuantBits,
    ) -> MetalResult<Self> {
        if data.len() != out_dim * in_dim
            || (group_size != 32 && group_size != 64)
            || !in_dim.is_multiple_of(group_size)
        {
            return Err(MetalEngineError::InvalidConfig {
                field: "quantize_from_f32",
                reason: format!(
                    "invalid shape ({out_dim}x{in_dim}, len={}, group_size={group_size})",
                    data.len()
                ),
            });
        }
        let pack_factor = bits.pack_factor();
        let max_q = ((1_u32 << bits.as_u32()) - 1) as f32;
        let words_per_row = in_dim / pack_factor;
        let groups_per_row = in_dim / group_size;

        let mut weight = vec![0_u32; out_dim * words_per_row];
        let mut scales = vec![0_u16; out_dim * groups_per_row];
        let mut biases = vec![0_u16; out_dim * groups_per_row];

        for row in 0..out_dim {
            for g in 0..groups_per_row {
                let k_start = g * group_size;
                let slice = &data[row * in_dim + k_start..row * in_dim + k_start + group_size];
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                for &v in slice {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
                let span = max_v - min_v;
                let scale_raw = if span > 1e-8 {
                    span / max_q
                } else {
                    1.0 / max_q
                };
                let scale_h = f32_to_f16_bits(scale_raw);
                let bias_h = f32_to_f16_bits(min_v);
                scales[row * groups_per_row + g] = scale_h;
                biases[row * groups_per_row + g] = bias_h;

                let scale_f = f16_bits_to_f32(scale_h);
                let bias_f = f16_bits_to_f32(bias_h);
                let inv_scale = if scale_f.abs() > 1e-12 {
                    1.0 / scale_f
                } else {
                    0.0
                };

                for (local_k, &val) in slice.iter().enumerate().take(group_size) {
                    let k = k_start + local_k;
                    let q_float = ((val - bias_f) * inv_scale).round();
                    let q_int = q_float.clamp(0.0, max_q) as u32;
                    let word_idx = row * words_per_row + (k / pack_factor);
                    let shift = ((k % pack_factor) as u32) * bits.as_u32();
                    weight[word_idx] |= q_int << shift;
                }
            }
        }

        Ok(Self {
            weight,
            scales,
            biases,
            out_dim,
            in_dim,
            group_size,
            bits,
        })
    }

    /// Dequantizes element `(row, col)` using exact FP16 scale/bias and FP32 arithmetic.
    ///
    /// Panics when `(row, col)` is outside the matrix.
    #[must_use]
    pub fn dequant_elem(&self, row: usize, col: usize) -> f32 {
        let pack_factor = self.bits.pack_factor();
        let words_per_row = self.in_dim / pack_factor;
        let groups_per_row = self.in_dim / self.group_size;

        let packed = self.weight[row * words_per_row + (col / pack_factor)];
        let shift = ((col % pack_factor) as u32) * self.bits.as_u32();
        let mask = (1_u32 << self.bits.as_u32()) - 1;
        let q = ((packed >> shift) & mask) as f32;

        let g = col / self.group_size;
        let s = f16_bits_to_f32(self.scales[row * groups_per_row + g]);
        let b = f16_bits_to_f32(self.biases[row * groups_per_row + g]);
        q.mul_add(s, b)
    }
}

/// Safe Rust FP32 reference for Kernel 1 (`embed_gather`).
///
/// Returns `[M, in_dim]` dequantized embedding rows; a token id past the vocab leaves its row
/// zero.
#[must_use]
pub fn ref_embed_gather(token_ids: &[u32], embed: &RefQuantMatrix) -> Vec<f32> {
    let mut out = vec![0.0_f32; token_ids.len() * embed.in_dim];
    for (m, &tok) in token_ids.iter().enumerate() {
        let tok_idx = tok as usize;
        if tok_idx >= embed.out_dim {
            continue;
        }
        for col in 0..embed.in_dim {
            out[m * embed.in_dim + col] = embed.dequant_elem(tok_idx, col);
        }
    }
    out
}

/// Safe Rust FP32 reference for Kernel 2a (`rms_norm`).
///
/// Returns `x / rms(x) * weight` per row of `[m, hidden_size]`. Panics on short inputs.
#[must_use]
pub fn ref_rms_norm(x: &[f32], weight: &[f32], m: usize, hidden_size: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * hidden_size];
    for row in 0..m {
        let off = row * hidden_size;
        let sum_sq: f32 = x[off..off + hidden_size].iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (hidden_size as f32) + eps).sqrt();
        for col in 0..hidden_size {
            out[off + col] = x[off + col] * inv_rms * weight[col];
        }
    }
    out
}

/// Safe Rust FP32 reference for Kernel 2b (`add_rms_norm`).
/// Updates `residual` in-place (`residual += x`) and returns the normalized output.
#[must_use]
pub fn ref_add_rms_norm(
    residual: &mut [f32],
    x: &[f32],
    weight: &[f32],
    m: usize,
    hidden_size: usize,
    eps: f32,
) -> Vec<f32> {
    for (r, &v) in residual.iter_mut().zip(x.iter()) {
        *r += v;
    }
    ref_rms_norm(residual, weight, m, hidden_size, eps)
}

/// Safe Rust FP32 reference for Kernels 3, 4, and 5 (`qmv_q4`, `qmv_q8`, `qmm_q4`, `qmm_q8`).
///
/// Returns `x @ w^T`, `[m, out_dim]`, accumulating with fused multiply-add. Panics when `x` is
/// shorter than `m * in_dim`.
#[must_use]
pub fn ref_quant_matmul(x: &[f32], w: &RefQuantMatrix, m: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * w.out_dim];
    for row_m in 0..m {
        let x_row = &x[row_m * w.in_dim..(row_m + 1) * w.in_dim];
        for row_n in 0..w.out_dim {
            let mut acc = 0.0_f32;
            for (col, &x_val) in x_row.iter().enumerate().take(w.in_dim) {
                acc = x_val.mul_add(w.dequant_elem(row_n, col), acc);
            }
            out[row_m * w.out_dim + row_n] = acc;
        }
    }
    out
}

/// Safe Rust FP32 reference for Kernel 6 (`qk_norm_rope_kv_write`):
/// per-head RMSNorm BEFORE NeoX split-half RoPE `(i, i + D/2)` + contiguous KV cache write.
///
/// Rewrites `q` and `k` in place and writes rows `start_pos..start_pos + m` of the
/// `[max_ctx, n_kv_heads, head_dim]` caches (`v` copied as is). Panics past the caches' end.
#[allow(clippy::too_many_arguments)]
pub fn ref_qk_norm_rope_kv_write(
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    m: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
    eps: f32,
    rope_theta: f32,
) {
    let half_d = head_dim / 2;
    let log_theta = rope_theta.ln();

    for row in 0..m {
        let pos = start_pos + row;

        for h in 0..n_q_heads {
            let off = (row * n_q_heads + h) * head_dim;
            let sum_sq: f32 = q[off..off + head_dim].iter().map(|&val| val * val).sum();
            let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + eps).sqrt();
            for i in 0..half_d {
                let x0 = q[off + i] * inv_rms * q_norm_w[i];
                let x1 = q[off + i + half_d] * inv_rms * q_norm_w[i + half_d];
                let inv_freq = (-((2 * i) as f32) / (head_dim as f32) * log_theta).exp();
                let angle = (pos as f32) * inv_freq;
                let (s, c) = angle.sin_cos();
                q[off + i] = x0 * c - x1 * s;
                q[off + i + half_d] = x1 * c + x0 * s;
            }
        }

        for kv_h in 0..n_kv_heads {
            let in_off = (row * n_kv_heads + kv_h) * head_dim;
            let sum_sq: f32 = k[in_off..in_off + head_dim]
                .iter()
                .map(|&val| val * val)
                .sum();
            let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + eps).sqrt();
            let cache_off = (pos * n_kv_heads + kv_h) * head_dim;
            for i in 0..half_d {
                let x0 = k[in_off + i] * inv_rms * k_norm_w[i];
                let x1 = k[in_off + i + half_d] * inv_rms * k_norm_w[i + half_d];
                let inv_freq = (-((2 * i) as f32) / (head_dim as f32) * log_theta).exp();
                let angle = (pos as f32) * inv_freq;
                let (s, c) = angle.sin_cos();
                let r0 = x0 * c - x1 * s;
                let r1 = x1 * c + x0 * s;
                k[in_off + i] = r0;
                k[in_off + i + half_d] = r1;
                k_cache[cache_off + i] = r0;
                k_cache[cache_off + i + half_d] = r1;
                v_cache[cache_off + i] = v[in_off + i];
                v_cache[cache_off + i + half_d] = v[in_off + i + half_d];
            }
        }
    }
}

/// Safe Rust FP32 reference for Kernels 7 & 8 (`sdpa_decode_gqa` and `sdpa_prefill_gqa`).
/// Enforces exact offset causal mask `j <= start_pos + i` for every query `i in 0..m`.
///
/// Query head `h` reads KV head `h / (n_q_heads / n_kv_heads)`. Returns `[m, n_q_heads,
/// head_dim]` with a max-subtracted softmax.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn ref_sdpa_causal_gqa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    m: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa_ratio = n_q_heads / n_kv_heads;
    let mut out = vec![0.0_f32; m * n_q_heads * head_dim];

    for row in 0..m {
        let max_j = start_pos + row;
        for q_h in 0..n_q_heads {
            let kv_h = q_h / gqa_ratio;
            let q_off = (row * n_q_heads + q_h) * head_dim;

            let mut scores = Vec::with_capacity(max_j + 1);
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..=max_j {
                let kv_off = (j * n_kv_heads + kv_h) * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot = q[q_off + d].mul_add(k_cache[kv_off + d], dot);
                }
                let s = dot * scale;
                max_score = max_score.max(s);
                scores.push(s);
            }

            let mut denom = 0.0_f32;
            let mut weights = Vec::with_capacity(scores.len());
            for s in scores {
                let p = (s - max_score).exp();
                denom += p;
                weights.push(p);
            }

            let out_off = (row * n_q_heads + q_h) * head_dim;
            for (j, &p) in weights.iter().enumerate() {
                let w = p / denom;
                let kv_off = (j * n_kv_heads + kv_h) * head_dim;
                for d in 0..head_dim {
                    out[out_off + d] = w.mul_add(v_cache[kv_off + d], out[out_off + d]);
                }
            }
        }
    }

    out
}

/// Safe Rust FP32 reference for Kernel 9 (`silu_mul`).
///
/// Returns `silu(gate) * up` element-wise, as long as the shorter input.
#[must_use]
pub fn ref_silu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect()
}

/// Safe Rust FP32 reference for Kernel 10 (`lora_ab_add`): `y += (alpha / r) * (x @ A^T) @ B^T`.
///
/// `scale` is the `alpha / r` factor; `x` is `[m, k]`, `A` `[rank, k]`, `B` `[n, rank]`, `y`
/// `[m, n]`. Panics on short inputs.
#[allow(clippy::too_many_arguments)]
pub fn ref_lora_ab_add(
    x: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    y: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    rank: usize,
    scale: f32,
) {
    let mut tmp = vec![0.0_f32; m * rank];
    for row in 0..m {
        for r_idx in 0..rank {
            let mut acc = 0.0_f32;
            for col in 0..k {
                acc = x[row * k + col].mul_add(lora_a[r_idx * k + col], acc);
            }
            tmp[row * rank + r_idx] = acc;
        }
    }
    for row in 0..m {
        for col_n in 0..n {
            let mut acc = 0.0_f32;
            for r_idx in 0..rank {
                acc = tmp[row * rank + r_idx].mul_add(lora_b[col_n * rank + r_idx], acc);
            }
            y[row * n + col_n] = scale.mul_add(acc, y[row * n + col_n]);
        }
    }
}

/// Safe Rust FP32 reference for Kernel 11 (`argmax_2stage`), breaking ties by lowest token ID.
///
/// Returns `(token_id, logit)` per row; an all-NaN row gives `(u32::MAX, -inf)`.
#[must_use]
pub fn ref_argmax_rows(logits: &[f32], m: usize, vocab_size: usize) -> Vec<(u32, f32)> {
    let mut out = Vec::with_capacity(m);
    for row in 0..m {
        let slice = &logits[row * vocab_size..(row + 1) * vocab_size];
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = u32::MAX;
        for (idx, &val) in slice.iter().enumerate() {
            let idx_u32 = idx as u32;
            if val > best_val || (val == best_val && idx_u32 < best_idx) {
                best_val = val;
                best_idx = idx_u32;
            }
        }
        out.push((best_idx, best_val));
    }
    out
}

/// In-memory reference LoRA pair (`lora_a` `[r, K]`, `lora_b` `[N, r]`).
#[derive(Debug, Clone)]
pub struct RefLoraPair {
    /// FP16-rounded `lora_a` values `[rank, in_dim]`.
    pub lora_a: Vec<f32>,
    /// FP16-rounded `lora_b` values `[out_dim, rank]`.
    pub lora_b: Vec<f32>,
    /// Rank `r`.
    pub rank: usize,
    /// Input dimension `K`.
    pub in_dim: usize,
    /// Output dimension `N`.
    pub out_dim: usize,
}

/// In-memory reference weights for one Qwen3 layer.
#[derive(Debug, Clone)]
pub struct RefLayerWeights {
    /// Input layernorm `[H]`.
    pub input_layernorm: Vec<f32>,
    /// Post-attention layernorm `[H]`.
    pub post_attention_layernorm: Vec<f32>,
    /// Query projection `[q_out, H]`.
    pub q_proj: RefQuantMatrix,
    /// Key projection `[kv_out, H]`.
    pub k_proj: RefQuantMatrix,
    /// Value projection `[kv_out, H]`.
    pub v_proj: RefQuantMatrix,
    /// Output projection `[H, q_out]`.
    pub o_proj: RefQuantMatrix,
    /// Per-head Q-Norm `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Per-head K-Norm `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// Gate projection `[I, H]`.
    pub gate_proj: RefQuantMatrix,
    /// Up projection `[I, H]`.
    pub up_proj: RefQuantMatrix,
    /// Down projection `[H, I]`.
    pub down_proj: RefQuantMatrix,
}

/// In-memory reference Qwen3 model + mutable FP32 KV cache for bit-for-bit verification.
#[derive(Debug, Clone)]
pub struct RefQwen3Model {
    /// Architecture config.
    pub config: Qwen3Config,
    /// Tied `embed_tokens` / `lm_head`.
    pub embed_tokens: RefQuantMatrix,
    /// Final RMSNorm `[H]`.
    pub final_norm: Vec<f32>,
    /// Layer weights.
    pub layers: Vec<RefLayerWeights>,
    /// LoRA scale `alpha / rank`; `0.0` with no adapter.
    pub lora_scale: f32,
    /// Per layer, the LoRA pair for each adapted projection, keyed by name (`"q_proj"`,
    /// `"gate_proj"`, ...); empty maps with no adapter.
    pub lora: Vec<BTreeMap<&'static str, RefLoraPair>>,
    /// Reference K cache `[L][max_ctx * n_kv * head_dim]`.
    pub k_cache: Vec<Vec<f32>>,
    /// Reference V cache `[L][max_ctx * n_kv * head_dim]`.
    pub v_cache: Vec<Vec<f32>>,
    /// Maximum context length.
    pub max_ctx: usize,
}

impl RefQwen3Model {
    /// Clears the reference FP32 KV cache to all zeros.
    pub fn reset_kv(&mut self) {
        for layer_k in &mut self.k_cache {
            layer_k.fill(0.0);
        }
        for layer_v in &mut self.v_cache {
            layer_v.fill(0.0);
        }
    }

    /// Executes the full multi-layer Qwen3 forward pass in safe Rust FP32 for `tokens` starting
    /// at KV position `start_pos`, returning `[M, vocab_size]` logits.
    ///
    /// Writes KV rows `start_pos..start_pos + M` in every layer, like the engine. Panics past
    /// `max_ctx`.
    pub fn forward_logits(&mut self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        let m = tokens.len();
        let h = self.config.hidden_size;
        let q_out = self.config.q_proj_out_dim();
        let kv_out = self.config.kv_proj_out_dim();
        let i_dim = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let theta = self.config.rope_theta;

        let mut hidden = ref_embed_gather(tokens, &self.embed_tokens);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let normed = ref_rms_norm(&hidden, &layer.input_layernorm, m, h, eps);

            let mut q = ref_quant_matmul(&normed, &layer.q_proj, m);
            let mut k = ref_quant_matmul(&normed, &layer.k_proj, m);
            let mut v = ref_quant_matmul(&normed, &layer.v_proj, m);

            if let Some(lora_map) = self.lora.get(layer_idx) {
                if let Some(p) = lora_map.get("q_proj") {
                    ref_lora_ab_add(
                        &normed,
                        &p.lora_a,
                        &p.lora_b,
                        &mut q,
                        m,
                        q_out,
                        h,
                        p.rank,
                        self.lora_scale,
                    );
                }
                if let Some(p) = lora_map.get("k_proj") {
                    ref_lora_ab_add(
                        &normed,
                        &p.lora_a,
                        &p.lora_b,
                        &mut k,
                        m,
                        kv_out,
                        h,
                        p.rank,
                        self.lora_scale,
                    );
                }
                if let Some(p) = lora_map.get("v_proj") {
                    ref_lora_ab_add(
                        &normed,
                        &p.lora_a,
                        &p.lora_b,
                        &mut v,
                        m,
                        kv_out,
                        h,
                        p.rank,
                        self.lora_scale,
                    );
                }
            }

            ref_qk_norm_rope_kv_write(
                &mut q,
                &mut k,
                &v,
                &layer.q_norm,
                &layer.k_norm,
                &mut self.k_cache[layer_idx],
                &mut self.v_cache[layer_idx],
                m,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
                start_pos,
                eps,
                theta,
            );

            let attn_out = ref_sdpa_causal_gqa(
                &q,
                &self.k_cache[layer_idx],
                &self.v_cache[layer_idx],
                m,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
                start_pos,
            );

            let mut o_out = ref_quant_matmul(&attn_out, &layer.o_proj, m);
            if let Some(p) = self.lora.get(layer_idx).and_then(|lm| lm.get("o_proj")) {
                ref_lora_ab_add(
                    &attn_out,
                    &p.lora_a,
                    &p.lora_b,
                    &mut o_out,
                    m,
                    h,
                    q_out,
                    p.rank,
                    self.lora_scale,
                );
            }

            let post_norm = ref_add_rms_norm(
                &mut hidden,
                &o_out,
                &layer.post_attention_layernorm,
                m,
                h,
                eps,
            );

            let mut gate = ref_quant_matmul(&post_norm, &layer.gate_proj, m);
            let mut up = ref_quant_matmul(&post_norm, &layer.up_proj, m);
            if let Some(lora_map) = self.lora.get(layer_idx) {
                if let Some(p) = lora_map.get("gate_proj") {
                    ref_lora_ab_add(
                        &post_norm,
                        &p.lora_a,
                        &p.lora_b,
                        &mut gate,
                        m,
                        i_dim,
                        h,
                        p.rank,
                        self.lora_scale,
                    );
                }
                if let Some(p) = lora_map.get("up_proj") {
                    ref_lora_ab_add(
                        &post_norm,
                        &p.lora_a,
                        &p.lora_b,
                        &mut up,
                        m,
                        i_dim,
                        h,
                        p.rank,
                        self.lora_scale,
                    );
                }
            }

            let swiglu = ref_silu_mul(&gate, &up);
            let mut down = ref_quant_matmul(&swiglu, &layer.down_proj, m);
            if let Some(p) = self.lora.get(layer_idx).and_then(|lm| lm.get("down_proj")) {
                ref_lora_ab_add(
                    &swiglu,
                    &p.lora_a,
                    &p.lora_b,
                    &mut down,
                    m,
                    h,
                    i_dim,
                    p.rank,
                    self.lora_scale,
                );
            }

            for (r, &d_val) in hidden.iter_mut().zip(down.iter()) {
                *r += d_val;
            }
        }

        let final_normed = ref_rms_norm(&hidden, &self.final_norm, m, h, eps);
        ref_quant_matmul(&final_normed, &self.embed_tokens, m)
    }
}

/// Deterministic xorshift64* PRNG for reproducible synthetic weights and parity inputs.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    /// xorshift state; never 0, or the generator would emit 0 forever.
    state: u64,
}

impl DeterministicRng {
    /// Creates a deterministic PRNG seeded with `seed` (remaps `0` to a fixed non-zero constant).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// Returns the next pseudorandom `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Returns a uniform `f32` in `[-bound, bound)`, from the top 24 bits of the next `u64`.
    pub fn next_f32_range(&mut self, bound: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        (u * 2.0 - 1.0) * bound
    }

    /// Generates `len` values in `[-bound, bound)` rounded through IEEE-754 FP16.
    ///
    /// FP16 rounding makes the values exactly what the FP16 weights on disk hold.
    pub fn gen_f16_rounded_vec(&mut self, len: usize, bound: f32) -> Vec<f32> {
        (0..len)
            .map(|_| f16_bits_to_f32(f32_to_f16_bits(self.next_f32_range(bound))))
            .collect()
    }
}

/// Serializes a map of named tensors into a valid, gap-free `safetensors` binary whose JSON
/// header is space-padded so `(8 + header_len)` is 16-byte aligned. Orders 8-byte dtypes, then
/// 4-byte (`U32`, `F32`), then 2-byte (`F16`), then the rest, so every tensor is naturally
/// aligned for Metal with zero padding gaps.
///
/// Each entry is `(name, dtype, shape, raw little-endian bytes)`; sizes are not checked
/// against shapes. Fails with [`MetalEngineError::ArithmeticOverflow`] when the payload size
/// overflows, or [`MetalEngineError::InvalidWeights`] when the header cannot be serialized.
pub fn serialize_aligned_safetensors(
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> MetalResult<Vec<u8>> {
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&idx| match tensors[idx].1 {
        "U64" | "I64" | "F64" => 0_u8,
        "U32" | "I32" | "F32" => 1_u8,
        "U16" | "I16" | "F16" | "BF16" => 2_u8,
        _ => 3_u8,
    });

    let mut header_map = serde_json::Map::new();
    let mut payload_len: usize = 0;
    let mut starts = Vec::with_capacity(tensors.len());

    for &idx in &order {
        let (name, dtype, shape, raw_bytes) = &tensors[idx];
        let start = payload_len;
        let end =
            start
                .checked_add(raw_bytes.len())
                .ok_or(MetalEngineError::ArithmeticOverflow {
                    context: "safetensors tensor end",
                })?;
        header_map.insert(
            (*name).to_owned(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        starts.push((idx, start));
        payload_len = end;
    }

    let mut header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).map_err(|err| {
            MetalEngineError::InvalidWeights {
                context: "serialize safetensors header",
                detail: err.to_string(),
            }
        })?;
    while !(8 + header_bytes.len()).is_multiple_of(16) {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    let data_base = out.len();
    out.resize(data_base + payload_len, 0_u8);

    for (idx, start) in starts {
        let raw_bytes = &tensors[idx].3;
        out[data_base + start..data_base + start + raw_bytes.len()].copy_from_slice(raw_bytes);
    }
    Ok(out)
}

/// Writes `bytes` into `path` with `0600` permissions inside an owned `0700` directory.
///
/// Creates or truncates the file; the mode applies only when creating. Fails with
/// [`MetalEngineError::Io`] on an open or write error.
fn write_private_file(path: &Path, bytes: &[u8]) -> MetalResult<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(PRIVATE_FILE_MODE)
        .open(path)
        .map_err(|source| MetalEngineError::Io {
            context: "write synthetic fixture file",
            source,
        })?;
    file.write_all(bytes)
        .map_err(|source| MetalEngineError::Io {
            context: "write synthetic fixture bytes",
            source,
        })?;
    Ok(())
}

/// Complete deterministic synthetic Qwen3 model fixture stored in an owned `0700` directory,
/// paired with its exact safe Rust FP32 reference model.
pub struct SyntheticModelFixture {
    /// Owned `0700` root directory holding `config.json`, `model.safetensors`, and optional LoRA.
    pub model_root: PathBuf,
    /// Relative path to `config.json`.
    pub config_rel: PathBuf,
    /// Relative path to `model.safetensors`.
    pub weights_rel: PathBuf,
    /// Optional relative path to `lora.safetensors`.
    pub lora_rel: Option<PathBuf>,
    /// Optional LoRA `(rank, alpha)`.
    pub lora_spec: Option<(usize, f32)>,
    /// Exact safe Rust FP32 reference model mirroring the serialized quantized weights.
    pub reference: RefQwen3Model,
}

impl SyntheticModelFixture {
    /// Generates a deterministic synthetic MLX-layout Qwen3 model (`config.json` + `model.safetensors`,
    /// plus optional FP16 LoRA `lora.safetensors`) inside `model_root` (`0700`).
    ///
    /// The same `seed` always gives the same files and reference. `lora_spec` is `(rank, alpha,
    /// projections)`, adapting those projections in every layer. Files are `0600`. Fails when
    /// `config` fails its geometry check, the dir cannot be made private, a matrix cannot be
    /// quantized, or a file cannot be written.
    pub fn generate(
        model_root: &Path,
        config: Qwen3Config,
        embed_bits: QuantBits,
        layer_bits: QuantBits,
        max_ctx: usize,
        lora_spec: Option<(usize, f32, &[LoraProjection])>,
        seed: u64,
    ) -> MetalResult<Self> {
        config.validate_geometry()?;
        ensure_private_dir(model_root)?;

        let mut rng = DeterministicRng::new(seed);
        let h = config.hidden_size;
        let i_dim = config.intermediate_size;
        let q_out = config.q_proj_out_dim();
        let kv_out = config.kv_proj_out_dim();
        let d = config.head_dim;
        let g = config.group_size();

        let scale_h = 0.65_f32 / (h as f32).sqrt();
        let scale_q = 0.65_f32 / (q_out as f32).sqrt();
        let scale_i = 0.65_f32 / (i_dim as f32).sqrt();
        let scale_embed = 1.5_f32 / (h as f32).sqrt();
        let embed_f32 = rng.gen_f16_rounded_vec(config.vocab_size * h, scale_embed);
        let embed_tokens =
            RefQuantMatrix::quantize_from_f32(&embed_f32, config.vocab_size, h, g, embed_bits)?;
        let final_norm: Vec<f32> = (0..h)
            .map(|_| f16_bits_to_f32(f32_to_f16_bits(1.0 + rng.next_f32_range(0.05))))
            .collect();

        let mut ref_layers = Vec::with_capacity(config.num_hidden_layers);
        let mut owned_names: Vec<String> = Vec::new();
        let mut owned_meta: Vec<(&'static str, Vec<usize>, Vec<u8>)> = Vec::new();

        push_quant_tensors(
            &mut owned_names,
            &mut owned_meta,
            "model.embed_tokens",
            &embed_tokens,
        );
        push_fp16_1d(
            &mut owned_names,
            &mut owned_meta,
            "model.norm.weight",
            &final_norm,
        );

        for layer_idx in 0..config.num_hidden_layers {
            let p = format!("model.layers.{layer_idx}");
            let input_ln: Vec<f32> = (0..h)
                .map(|_| f16_bits_to_f32(f32_to_f16_bits(1.0 + rng.next_f32_range(0.05))))
                .collect();
            let post_ln: Vec<f32> = (0..h)
                .map(|_| f16_bits_to_f32(f32_to_f16_bits(1.0 + rng.next_f32_range(0.05))))
                .collect();
            let q_norm: Vec<f32> = (0..d)
                .map(|_| f16_bits_to_f32(f32_to_f16_bits(1.0 + rng.next_f32_range(0.05))))
                .collect();
            let k_norm: Vec<f32> = (0..d)
                .map(|_| f16_bits_to_f32(f32_to_f16_bits(1.0 + rng.next_f32_range(0.05))))
                .collect();

            let q_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(q_out * h, scale_h),
                q_out,
                h,
                g,
                layer_bits,
            )?;
            let k_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(kv_out * h, scale_h),
                kv_out,
                h,
                g,
                layer_bits,
            )?;
            let v_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(kv_out * h, scale_h),
                kv_out,
                h,
                g,
                layer_bits,
            )?;
            let o_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(h * q_out, scale_q),
                h,
                q_out,
                g,
                layer_bits,
            )?;
            let gate_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(i_dim * h, scale_h),
                i_dim,
                h,
                g,
                layer_bits,
            )?;
            let up_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(i_dim * h, scale_h),
                i_dim,
                h,
                g,
                layer_bits,
            )?;
            let down_proj = RefQuantMatrix::quantize_from_f32(
                &rng.gen_f16_rounded_vec(h * i_dim, scale_i),
                h,
                i_dim,
                g,
                layer_bits,
            )?;

            push_fp16_1d(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.input_layernorm.weight"),
                &input_ln,
            );
            push_fp16_1d(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.post_attention_layernorm.weight"),
                &post_ln,
            );
            push_fp16_1d(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.q_norm.weight"),
                &q_norm,
            );
            push_fp16_1d(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.k_norm.weight"),
                &k_norm,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.q_proj"),
                &q_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.k_proj"),
                &k_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.v_proj"),
                &v_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.self_attn.o_proj"),
                &o_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.mlp.gate_proj"),
                &gate_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.mlp.up_proj"),
                &up_proj,
            );
            push_quant_tensors(
                &mut owned_names,
                &mut owned_meta,
                &format!("{p}.mlp.down_proj"),
                &down_proj,
            );

            ref_layers.push(RefLayerWeights {
                input_layernorm: input_ln,
                post_attention_layernorm: post_ln,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        let tensor_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned_names
            .iter()
            .zip(owned_meta)
            .map(|(name, (dtype, shape, bytes))| (name.as_str(), dtype, shape, bytes))
            .collect();
        let st_bytes = serialize_aligned_safetensors(&tensor_refs)?;

        let config_rel = PathBuf::from("config.json");
        let weights_rel = PathBuf::from("model.safetensors");
        let cfg_bytes =
            serde_json::to_vec_pretty(&config).map_err(|err| MetalEngineError::InvalidConfig {
                field: "config.json",
                reason: err.to_string(),
            })?;
        write_private_file(&model_root.join(&config_rel), &cfg_bytes)?;
        write_private_file(&model_root.join(&weights_rel), &st_bytes)?;

        let mut ref_lora = vec![BTreeMap::new(); config.num_hidden_layers];
        let mut lora_scale = 0.0_f32;
        let mut lora_rel = None;
        let mut saved_lora_spec = None;

        if let Some((rank, alpha, projs)) = lora_spec {
            lora_scale = alpha / (rank as f32);
            let mut lora_names = Vec::new();
            let mut lora_meta = Vec::new();

            for (layer_idx, layer_map) in ref_lora.iter_mut().enumerate() {
                for &proj in projs {
                    let (subpath, key, in_d, out_d) = match proj {
                        LoraProjection::Q => ("self_attn.q_proj", "q_proj", h, q_out),
                        LoraProjection::K => ("self_attn.k_proj", "k_proj", h, kv_out),
                        LoraProjection::V => ("self_attn.v_proj", "v_proj", h, kv_out),
                        LoraProjection::O => ("self_attn.o_proj", "o_proj", q_out, h),
                        LoraProjection::Gate => ("mlp.gate_proj", "gate_proj", h, i_dim),
                        LoraProjection::Up => ("mlp.up_proj", "up_proj", h, i_dim),
                        LoraProjection::Down => ("mlp.down_proj", "down_proj", i_dim, h),
                    };
                    let lora_a = rng.gen_f16_rounded_vec(rank * in_d, 0.05);
                    let lora_b = rng.gen_f16_rounded_vec(out_d * rank, 0.05);

                    lora_names.push(format!("model.layers.{layer_idx}.{subpath}.lora_a"));
                    lora_meta.push(("F16", vec![rank, in_d], f32_to_f16_le_bytes(&lora_a)));
                    lora_names.push(format!("model.layers.{layer_idx}.{subpath}.lora_b"));
                    lora_meta.push(("F16", vec![out_d, rank], f32_to_f16_le_bytes(&lora_b)));

                    layer_map.insert(
                        key,
                        RefLoraPair {
                            lora_a,
                            lora_b,
                            rank,
                            in_dim: in_d,
                            out_dim: out_d,
                        },
                    );
                }
            }

            let lora_refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = lora_names
                .iter()
                .zip(lora_meta)
                .map(|(name, (dtype, shape, bytes))| (name.as_str(), dtype, shape, bytes))
                .collect();
            let lora_bytes = serialize_aligned_safetensors(&lora_refs)?;
            let rel = PathBuf::from("lora.safetensors");
            write_private_file(&model_root.join(&rel), &lora_bytes)?;
            lora_rel = Some(rel);
            saved_lora_spec = Some((rank, alpha));
        }

        let kv_per_layer = max_ctx * config.num_key_value_heads * config.head_dim;
        let reference = RefQwen3Model {
            config: config.clone(),
            embed_tokens,
            final_norm,
            layers: ref_layers,
            lora_scale,
            lora: ref_lora,
            k_cache: vec![vec![0.0_f32; kv_per_layer]; config.num_hidden_layers],
            v_cache: vec![vec![0.0_f32; kv_per_layer]; config.num_hidden_layers],
            max_ctx,
        };

        Ok(Self {
            model_root: model_root.to_path_buf(),
            config_rel,
            weights_rel,
            lora_rel,
            lora_spec: saved_lora_spec,
            reference,
        })
    }

    /// Removes the generated temporary fixture directory cleanly.
    ///
    /// A failure other than `NotFound` is logged to stderr, not returned.
    pub fn cleanup(&self) {
        if let Err(err) = fs::remove_dir_all(&self.model_root)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "owo-qwen3-metal: failed to remove fixture dir {}: {err}",
                self.model_root.display()
            );
        }
    }
}

/// Rounds each value to FP16 and returns the little-endian bytes.
fn f32_to_f16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Little-endian bytes of `vals`.
fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Little-endian bytes of `vals`.
fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Queues a 1-D `F16` tensor `name` holding `vals` for [`serialize_aligned_safetensors`].
fn push_fp16_1d(
    names: &mut Vec<String>,
    meta: &mut Vec<(&'static str, Vec<usize>, Vec<u8>)>,
    name: &str,
    vals: &[f32],
) {
    names.push(name.to_owned());
    meta.push(("F16", vec![vals.len()], f32_to_f16_le_bytes(vals)));
}

/// Queues the MLX triple for `mat` under `prefix`: `.weight` (`U32` packed), `.scales` and
/// `.biases` (`F16`).
fn push_quant_tensors(
    names: &mut Vec<String>,
    meta: &mut Vec<(&'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    mat: &RefQuantMatrix,
) {
    let words_per_row = mat.in_dim / mat.bits.pack_factor();
    let groups_per_row = mat.in_dim / mat.group_size;

    names.push(format!("{prefix}.weight"));
    meta.push((
        "U32",
        vec![mat.out_dim, words_per_row],
        u32_to_le_bytes(&mat.weight),
    ));

    names.push(format!("{prefix}.scales"));
    meta.push((
        "F16",
        vec![mat.out_dim, groups_per_row],
        u16_to_le_bytes(&mat.scales),
    ));

    names.push(format!("{prefix}.biases"));
    meta.push((
        "F16",
        vec![mat.out_dim, groups_per_row],
        u16_to_le_bytes(&mat.biases),
    ));
}
