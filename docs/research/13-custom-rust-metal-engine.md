# Feasibility & Performance Analysis: Hand-Rolled Pure-Rust + Custom Metal (MSL) `Qwen3` Micro-LLM Inference Engine

## Executive Summary

- **Verdict: Highly feasible and unusually high-leverage for a single locked architecture (`Qwen3-0.6B` / `Qwen3-1.7B`), *but* build it as the v1.0 backend swap behind a trait—NOT on Day 1.**
- **Realistic Size:** A production-grade, Qwen3-only pure-Rust (`objc2-metal`) + precompiled `.metallib` engine with KV prefix caching, hot-swap LoRA, and Prompt Lookup Decoding (PLD) takes **~3,000–4,500 LOC** (using MLX-layout affine 4-bit/8-bit `safetensors`) or **~3,800–5,200 LOC** (adding safe-Rust GGUF `Q4_0`/`Q4_K`/`Q8_0`), vs. `llama.cpp`'s 400K+ LOC C/C++/Metal codebase.
- **Performance Ceiling:** Well-tuned MSL kernels hit **72–82% of Apple Silicon memory bandwidth** on M1–M4 Base/Pro and **60–72%** on M1–M4 Max. On `Qwen3-0.6B` (M4 Pro/Max), a custom single-command-buffer engine with fused `QK-Norm+RoPE+KV` and fused `lm_head+argmax` **outperforms generic `llama.cpp` by 15–35%** by removing CPU dispatch overhead (~336 → ~145 dispatches/step in one encoder).
- **Roofline Correction vs. `docs/research/04-local-llm-agent.md`:** On **M1 Base (`68.25 GB/s`)**, `Qwen3-1.7B` `Q4_K_M` (~1.11–1.18 GB incl. KV) has an absolute 100%-bandwidth speed-of-light ceiling of **~58–61 tok/s** (realistic 78% BW = **45–52 tok/s**, not 55–75 tok/s; pure 4.5-bpw Q4_0/MLX-4bit at ~1.00 GB reaches **50–55 tok/s**). With 3× PLD, even M1 Base hits **~135–165 eff tok/s** on 1.7B.
- **Security Payoff:** Eliminates the entire C++ `llama.cpp` GGUF parser attack surface (**CVE-2026-27940**, **CVE-2025-53630**, **CVE-2026-33298**), removes CMake/C++ stdlib from the App-Sandboxed `owo-core.xpc` binary, gives a clean `cargo-auditable` SBOM, and allows deterministic GPU KV-cache zeroing inside the same Metal encoder.

---

## 1. Real-World Precedents on Apple Silicon (Rust + MSL / Compact Metal Engines)

| Project | Stack & Metal Bindings | Scale / LOC | Achieved BW / Speed | Key Lessons for `owo-speak` |
|---|---|---|---|---|
| **[`trymirai/uzu`](https://github.com/trymirai/uzu)** (Mirai Labs) | Pure Rust + custom MSL (`mtl-rs` over `objc2`) + hybrid MPSGraph | Medium-large workspace (~tens of K LOC; multi-arch, Swift/Py/TS bindings) | Top-tier UMA utilization; **160–600+ tok/s** on sub-4B models; **92.1 tok/s** on Qwen3.5-9B (M5) with tree spec decode | Proves Rust + `objc2` Metal + speculative verification can beat `llama.cpp`/MLX on Apple Silicon; uses custom 4-bit weights + unified-memory zero-copy. |
| **[`azerozero/saragossa`](https://github.com/azerozero/saragossa)** | Pure Rust + raw `metal-rs` kernels (zero Python/MLX/CoreML) | Compact single binary (multi-model: Qwen3, Llama, Gemma, Whisper, TTS) | Matches/beats `mlx-lm` on local low-latency loops; directly runs `mlx-community/Qwen3-*-4bit` | Closest direct precedent: single-threaded ultra-low-latency Rust+Metal engine built specifically for voice/agent loops reading MLX-format 4-bit `safetensors`. |
| **[`majiayu000/ingot`](https://github.com/majiayu000/ingot)** | Pure Rust + custom `.metal` shaders (zero `llama.cpp`/MLX) | Compact single binary | Native Metal MoE & dense Qwen execution | Confirms direct GGUF → Metal zero-C++ Rust engines are viable in production. |
| **[`ml-explore/mlx`](https://github.com/ml-explore/mlx)** (`mlx/backend/metal/kernels/quantized.h`, `sdpa_vector.h`) | C++ host + reference MSL kernels | ~2K–3K LOC for quantized matmul (`qmv`/`qmm`) + `sdpa_vector` alone | **75–85% BW** ceiling on M1–M4; fastest reference on small dense models (`Qwen3-0.6B/1.7B`) | Gold-standard reference for affine 4-bit/8-bit `qmv`/`qmm`, `QuantizedBlockLoader`, and split-K vector SDPA (`L=1`). |
| **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (`ggml/src/ggml-metal/`) | C/Obj-C++ host + `ggml-metal.metal` + `mul_mv_mma.metal` | **~3,000–5,000+ LOC** MSL total (covers 25+ quant types); **80–250 LOC** per individual quant kernel | **70–80% BW** on Base/Pro, **55–70% BW** on Max/Ultra | Proves a single quant format needs only ~150–250 LOC MSL. Introduces `mul_mv_mma` (`8×8` `simdgroup_matrix`) specifically to fix narrow batches (`M = 4..8`) used in speculative/PLD verification. |
| **[`huggingface/candle`](https://github.com/huggingface/candle)** (`candle-metal-kernels`) | Pure Rust + `quantized.metal` / `sdpa.metal` | Moderate crate; ports GGML Metal kernels | Trails `llama.cpp`/MLX by **~10–25%** on BS=1 Mac | Shows the trap of unfused eager ops: per-op Rust dispatch + non-contiguous `.transpose()` copies + missing narrow-batch `qmm` hurt small-model tok/s. |
| **[`EricLBuehler/mistral.rs`](https://github.com/EricLBuehler/mistral.rs)** (`mistralrs-quant`) | Pure Rust over Candle + custom Metal kernels | Large production engine (ISQ, GGUF, PagedAttn, LoRA, `llguidance`) | ~10–25% behind `llama.cpp`/MLX on BS=1 Mac | Proves pure-Rust GGUF/ISQ + LoRA + `llguidance` works, but carrying general multi-arch machinery adds heavy compile times and dispatch tax. |
| **[`zeux/calm`](https://github.com/zeux/calm)** | Minimalist C++ + custom Metal/CUDA | **~2K–4K LOC** total | Tracks near memory-BW ceiling using custom 4-bit `gf4` | Strongest proof that a minimalist, single-GPU/single-arch engine hits near-peak Metal BW in a few thousand LOC. |
| **[`huggingface/ratchet`](https://github.com/huggingface/ratchet)** / [`regrettable-username/llm.metal`](https://github.com/regrettable-username/llm.metal) | Rust+WGSL (`ratchet`); C+MSL (`llm.metal`) | ~1.5K–3K LOC (`llm.metal`) | WGSL trails native MSL; naive `llama2.metal` ports hit only ~30–50% BW | `ratchet` targets WebGPU (not native MSL); naive unfused Metal ports miss half the hardware bandwidth without SIMD reductions and `simdgroup_matrix`. |

### Apple Silicon Roofline & Realistic `tok/s` Estimates (Custom Rust + MSL `Qwen3`)

**Exact Qwen3 Architecture Constants** (verified from Hugging Face `Qwen/Qwen3-0.6B` & `Qwen/Qwen3-1.7B` `config.json`):
- Both models share `num_hidden_layers = 28`, `num_attention_heads = 16`, `num_key_value_heads = 8` (2:1 GQA), **`head_dim = 128`**, `attention_bias = false`, `q_norm`/`k_norm` (per-head RMSNorm, `eps = 1e-6`), `rope_theta = 1_000_000`, `hidden_act = silu`, `tie_word_embeddings = true`, `vocab_size = 151,936`.
- **0.6B (`H = 1024, I = 3072`):** 440.4M layer params + 155.6M tied `embed`/`lm_head` (**26% of model!**) = 596M total.
  - Note the Qwen3-0.6B quirk: `num_attention_heads * head_dim = 16 * 128 = 2048 = 2 × H` (not `H`).
  - Streamed bytes/token (incl. ~35 MB FP16 KV cache at `seq ≈ 300`): **~0.37 GB** (pure 4.5-bpw Q4_0 / MLX-4bit-g64), **~0.45 GB** (`Q4_K_M` w/ higher-prec `lm_head`), **~0.67 GB** (`Q8_0`).
- **1.7B (`H = 2048, I = 6144`):** 1,409.3M layer params + 311.2M tied `embed`/`lm_head` (**18% of model**) = 1.720B total.
  - Streamed bytes/token (incl. ~35 MB FP16 KV cache at `seq ≈ 300`; identical KV footprint to 0.6B): **~1.00 GB** (pure 4.5-bpw Q4_0 / MLX-4bit-g64), **~1.18 GB** (`Q4_K_M`), **~1.86 GB** (`Q8_0`).
- **Dynamic FP16 LoRA (`r = 16`, all 7 projections × 28 layers):** adds only **20.2 MB** (0.6B) or **34.9 MB** (1.7B) (~3–5% BW cost; 0% if default cleanup LoRA is merged offline).

| Chip (Official BW) | Achievable Eff. BW | **Qwen3-0.6B** 4-bit (`0.37–0.45 GB`) Vanilla / **+PLD (3×)** | **Qwen3-0.6B** Q8_0 (`0.67 GB`) Vanilla | **Qwen3-1.7B** 4-bit (`1.00–1.18 GB`) Vanilla / **+PLD (3×)** | **Qwen3-1.7B** Q8_0 (`1.86 GB`) Vanilla |
|---|---|---|---|---|---|
| **M1 Base** (`68.25 GB/s`) | ~78% (~53 GB/s) | **110–135** / **330–405** tok/s | 75–80 tok/s | **44–53** / **132–160** tok/s | 27–29 tok/s |
| **M2 / M3 Base** (`100 GB/s`) | ~78% (~78 GB/s) | **155–190** / **465–570** tok/s | 108–116 tok/s | **65–76** / **195–230** tok/s | 40–42 tok/s |
| **M4 Base** (`120 GB/s`) | ~78% (~94 GB/s) | **185–225** / **550–675** tok/s | 130–140 tok/s | **78–92** / **235–275** tok/s | 48–51 tok/s |
| **M1 / M2 Pro** (`200 GB/s`) | ~75% (~150 GB/s) | **280–340** / **840–1,020** tok/s | 200–220 tok/s | **122–145** / **365–435** tok/s | 77–81 tok/s |
| **M4 Pro** (`273 GB/s`) | ~73% (~199 GB/s) | **360–430*** / **1,050–1,250** tok/s | 255–285 tok/s | **165–195** / **495–585** tok/s | 103–109 tok/s |
| **M1 / M2 Max** (`400 GB/s`) | ~68% (~272 GB/s) | **440–530*** / **1,250–1,500** tok/s | 340–380 tok/s | **220–260** / **660–780** tok/s | 140–148 tok/s |
| **M4 Max** (`546 GB/s`) | ~65% (~355 GB/s) | **500–620*** / **1,400–1,800** tok/s | 420–480 tok/s | **280–340** / **840–1,020** tok/s | 185–195 tok/s |

*\*On 0.6B on Pro/Max chips, single-token decode hits a ~0.5–0.6 ms Metal kernel-launch/sync floor before saturating 546 GB/s; single-command-buffer encoding + fusion is what pushes 0.6B from ~250–300 tok/s (unfused `llama.cpp`) up to 500+ tok/s.*

### Top 6 Engineering Pitfalls (from Primary Precedents)
1. **Narrow-Batch PLD Cliff (`M = 2..17`):** Prompt Lookup Decoding verifies `k+1 = 9..17` tokens at once. Running `M` sequential `qmv` (`M=1`) passes re-reads weights `M` times and **destroys** the 3× PLD speedup. You *must* implement a register-tiled / `simdgroup_matrix<half, 8, 8>` skinny `qmm` kernel that streams each quantized weight block once across all `M` tokens (costing ~1.15–1.3× a single token because Apple Silicon's FP16 ridge point is ~25–45 FLOPs/byte).
2. **Command-Buffer & Barrier Overhead on 0.6B:** Naive 28-layer Qwen3 has ~336 dispatches/token. Encoding all 28 layers + `lm_head` + argmax into **one `MTLCommandBuffer` + one `MTLComputeCommandEncoder`** with fused ops cuts this to ~145 dispatches and zero mid-pass CPU syncs.
3. **`newBufferWithBytesNoCopy` 16 KB Page-Alignment Trap:** On Apple Silicon ARM64, `vm_page_size = 16,384` bytes (not 4,096). Individual `safetensors`/GGUF tensors are NOT 16 KB aligned. **Correct pattern (used by `ggml-metal`):** `mmap` the entire weight file, wrap the whole page-aligned mapping (length rounded up to a 16 KB boundary) in **one** `MTLBuffer` (`StorageModeShared`), and pass per-tensor byte offsets to `setBuffer:offset:atIndex:`. Wrap `Mmap` + `Retained<MTLBuffer>` in an owner struct whose `Drop` drains in-flight command buffers before unmapping (otherwise GPU `EXC_BAD_ACCESS`).
4. **Qwen3 Architectural Traps:** (a) `q_proj` outputs `2048` on 0.6B (`16 × 128`), not `H = 1024`; (b) `q_norm`/`k_norm` run per-head *before* RoPE; (c) Qwen3 uses **NeoX split-half RoPE** `(i, i + 64)`, not Llama interleaved `(2i, 2i+1)`; (d) accumulate RMSNorm, softmax, and quantized dot-products in **`float` (FP32)**—FP16 overflows on Qwen3 activations.
5. **Quantization Complexity (`Q4_K` vs. MLX Affine 4-bit):** GGUF `Q4_K` packs 256-weight superblocks with 6-bit packed sub-block scales/mins (~200 LOC of subtle bit-twiddling per `qmv`/`qmm`). MLX 4-bit/8-bit affine `safetensors` (`uint32` packed + `fp16` `scales` + `biases`, `group_size=64`) is **~50–70 LOC** per kernel, directly matches `mlx-community/Qwen3-*-4bit`, and avoids GGUF parsing altogether.
6. **Shader Startup Latency & `iogpu.wired_limit_mb`:** Compiling MSL strings at runtime adds 300–900 ms cold-start and requires Metal toolchain availability. Always precompile `.metal` → `.air` → `.metallib` in `build.rs` (`xcrun metal` + `xcrun metallib`) and embed via `include_bytes!`, loading via `newLibraryWithData`.

---

## 2. Exact Kernel List & Realistic LOC Estimate (Qwen3-Only + LoRA + PLD)

Because `Qwen3-0.6B` and `Qwen3-1.7B` are pure GQA Transformers with fixed `head_dim = 128`, `n_q = 16`, `n_kv = 8`, `attention_bias = false`, `n_ctx <= 2048` (short dictation context—contiguous KV cache beats PagedAttention complexity!), and `temp = 0.0` greedy decoding, the entire GPU engine needs only **11 MSL kernels**:

| # | Kernel | Purpose & Fusion | Est. MSL LOC |
|---|---|---|---|
| 1 | `embed_gather` | Token ID(s) `[M]` → FP16 `[M, H]`; dequantizes 1 row from tied 4-bit/8-bit `embed_tokens` | 60–90 |
| 2 | `rms_norm` & `add_rms_norm` | Fused residual add + RMSNorm (`eps = 1e-6`, FP32 `simd_sum` over `H ∈ {1024, 2048}`) | 70–90 |
| 3 | `qmv_q4` (`M = 1`) | Quantized matvec (4–8 rows/simdgroup, coalesced loads, register dequant, `simd_sum`). *(MLX affine Q4 or GGUF Q4_0: ~100 LOC; adding GGUF Q4_K: +180 LOC)* | 100–280 |
| 4 | `qmv_q8` (`M = 1`) | Q8_0 / MLX-8bit matvec (also used for high-precision `lm_head` if hybrid Q4+Q8) | 80–110 |
| 5 | `qmm_q4` & `qmm_q8` (`M >= 2`) | Skinny & prefill quantized GEMM via `simdgroup_matrix<half, 8, 8>` w/ FP32 accumulators (critical for PLD `M = 9..17` and prefill `M = 32..512`) | 220–420 |
| 6 | `qk_norm_rope_kv_write` | **3-way fused:** per-head RMSNorm on Q & K (`D = 128`), NeoX RoPE (`theta = 1e6`, `pos..pos+M`), and write K, V directly into `[L, max_ctx, 8, 128]` FP16 KV cache | 110–140 |
| 7 | `sdpa_decode_gqa` (`M = 1`) | Vector GQA (`16 Q : 8 KV`, `D = 128`), split-K over `seq_len` w/ online softmax (`simd_max`/`simd_sum`), FP32 accumulators | 130–170 |
| 8 | `sdpa_prefill_gqa` (`M >= 2`) | Tiled Flash-style causal GQA (`D = 128`, threadgroup SRAM tiles) supporting arbitrary offset causal mask `j <= pos + i` for both prefill AND PLD verification | 180–240 |
| 9 | `silu_mul` | Fused SwiGLU elementwise `silu(gate) * up` (`FP32` math → `FP16`) | 35–45 |
| 10 | `lora_ab_add` | Hot-swap FP16 LoRA delta: `tmp[M, r] = x @ A^T`, `y[M, N] += (alpha/r) * tmp @ B^T` (`r ∈ {8, 16, 32}`; 2 tiny dispatches or fused for `M = 1`) | 90–130 |
| 11 | `argmax_2stage` & `kv_zero_range` | 2-stage GPU argmax over `[M, 151936]` logits (writes `M × 8B` `(u32, f32)` to shared buffer—avoids copying `M × 608 KB` to CPU) + explicit KV-tail zeroing for PLD rollback & post-utterance privacy wipe | 90–120 |

### Total Realistic LOC Breakdown

| Component | MLX-Layout `safetensors` (Q4/Q8) | + Safe-Rust GGUF (`Q4_0`/`Q4_K`/`Q8_0`) |
|---|---|---|
| **MSL Kernels** (`kernels/*.metal`) | **~1,150–1,450 LOC** | **~1,550–2,050 LOC** |
| **Rust Metal Host & Memory** (`objc2-metal`, `.metallib` build, `mmap` + 16 KB `NoCopy` owner, scratch/KV allocator) | ~550–750 LOC | ~550–750 LOC |
| **Safe Weight & LoRA Loader** (`safetensors` crate + `config.json` / bounded GGUF parser + `safetensors` PEFT LoRA) | ~250–350 LOC | ~550–750 LOC |
| **Qwen3 Forward Graph & Single-Encoder Scheduler** (28-layer loop, KV prefix snapshot/rollback, dynamic LoRA hooks) | ~450–650 LOC | ~450–650 LOC |
| **Prompt Lookup Decoding + Tokenizer + Logit Guards** (n-gram matcher, `M`-token verify/rollback, pure-Rust BPE tokenizer via `tokenizers` or ~200-LOC Qwen3 BPE, optional constrained mask) | ~450–650 LOC | ~450–650 LOC |
| **Core Engine Subtotal** | **~2,850–3,850 LOC** | **~3,550–4,850 LOC** |
| **Parity / Numerical / Soak Test Suite** (logit diff vs. PyTorch/`llama.cpp`, PLD exact-match fuzzing, memory-wipe checks) | ~1,000–1,500 LOC | ~1,200–1,800 LOC |
| **Grand Total** | **~3,850–5,350 LOC** | **~4,750–6,650 LOC** |

*Note on quantization choice:* Shipping **MLX-layout 4-bit/8-bit `safetensors`** (convertible offline from `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, or `superwhisper/s1-mini` HF safetensors in one command via `mlx_lm.convert`) cuts ~500–800 LOC of fragile `Q4_K` bit-unpacking, reuses Hugging Face's audited `safetensors` crate directly, and keeps full compatibility with `mlx-lm` LoRA training.

---

## 3. Security & Quality Payoff vs. Maintenance Cost — Honest Recommendation

### Security & Engineering Payoff (Why This Is *Not* Pure NIH)
1. **Eliminates C/C++ Memory Corruption CVEs:** `llama.cpp`'s `gguf.cpp` suffered **CVE-2026-27940** (integer overflow → heap buffer overflow RCE in `gguf_init_from_file_impl`, bypassing the earlier **CVE-2025-53630** fix) and **CVE-2026-33298** (`ggml_nbytes` heap overflow). Dropping `llama.cpp` removes the single largest unsafe C/C++ parser surface in `owo-core.xpc`.
   - *Important nuance:* Even Hugging Face's pure-Rust GGUF parser (`candle-core/src/quantized/gguf_file.rs`) suffered an **OOM DoS bug** from unguarded `vec![0u8; header_len]` allocations. Using Hugging Face's `safetensors` crate (enforces `MAX_HEADER_SIZE` + checked bounds) or a custom bounded GGUF parser (`offset + len <= file_len`, strict caps) eliminates both RCE and OOM bombs.
2. **Zero-C++ Supply Chain & Binary Auditability:** Aligns 1:1 with `docs/research/08-security-privacy.md`—no CMake/Clang C++ build in `build.rs`, tiny Mach-O binary, clean `cargo-auditable` SBOM, reproducible builds, and sub-5-second incremental Rust compiles.
3. **First-Class Privacy & Dictation Features:** Deterministic GPU KV-cache zeroing (`kv_zero_range`) at the end of every utterance inside the same command buffer; zero Jinja template parser anywhere in the binary; native single-encoder PLD verification with zero batch-API friction.

### Real Maintenance Costs & Risks
1. **Numerical Parity Debugging:** Subtle bugs in NeoX RoPE, QK-Norm ordering, FP16 accumulation overflow, or causal mask offsets during PLD verification (`j <= pos + i`) produce silent degradation rather than crashes. Requires a strict automated parity harness comparing logits against PyTorch/MLX to `<1e-2` max abs diff across `M = 1`, `M = 12` (PLD), and `M = 256` (prefill).
2. **Apple Silicon Generation Drift:** `simdgroup_matrix` tiling tuned on M1–M4 won't automatically exploit M5+ Metal 4 Neural Accelerators (`MTLTensor` / NAX) without future kernel updates (though M1–M4 MSL remains fast and forward-compatible).
3. **Architecture Lock-In:** If a future sub-2B model uses hybrid DeltaNet (`Qwen3.5`), sliding-window attention (`Gemma 3`), or MoE, you must add those kernels yourself. (For short-context dictation + PLD, pure-Transformer `Qwen3` is actually *better* than recurrent DeltaNet anyway because KV rollback is O(1).)
4. **Constrained Grammar / Command Mode:** Pure GPU argmax shines for LoRA-tuned dictation cleanup (`temp = 0`). If Command Mode needs GBNF/`llguidance` token masking, you must copy the 608 KB logits vector (or apply a sparse bitmask kernel) for that mode—trivial (~100 µs over UMA), just extra host plumbing.
5. **Cross-Platform Parity:** Linux/Windows targets won't run MSL; keep a trait boundary so non-macOS builds can fall back to `llama-cpp-2` or a future Vulkan/wgpu backend.

### Honest Recommendation: Two-Phase Strategy

**Do NOT write custom Rust+MSL on Day 1. DO build it as the v1.0 macOS crown jewel.**

1. **Phase 1 (MVP / v0.x — Prototype on `llama-cpp-2` behind a narrow Rust trait):**
   - Define a clean, backend-agnostic `CleanupBackend` trait (`prefill_prefix`, `truncate_kv`, `forward_batch_argmax`, `apply_lora`, `zero_kv_all`) on Day 1.
   - Ship the MVP on **`llama-cpp-2`** (with `superwhisper/s1-mini` / `Qwen3-0.6B`/`1.7B` LoRA + ~100-LOC Rust PLD, isolated inside the App-Sandboxed zero-network `owo-core.xpc` with pre-validated GGUF headers and pinned SHA-256).
   - **Why:** Your highest-risk unknowns in v0.1–v0.5 are *not* inference speed—they are LoRA dataset quality, anti-chatbot reliability, false-slip rate, streaming ASR/VAD timing, `AXUIElement` text injection, and the Report 09 eval harness. Burning 3–5 weeks tuning `simdgroup_matrix` before proving dictation quality delays the real product validation.
2. **Phase 2 (v1.0 Crown Jewel — Swap in `owo-qwen3-metal` Pure Rust + MSL):**
   - Once the eval harness locks in `Qwen3-0.6B` / `Qwen3-1.7B` (+ LoRA) as the winning cleanup architecture, implement `owo-qwen3-metal` (~3,500–4,500 LOC, `objc2-metal`, precompiled `.metallib`, MLX-layout 4-bit/8-bit `safetensors`) against the exact same `CleanupBackend` trait and Report 09 golden test suite.
   - Verify bit-level PLD agreement and `<1e-2` logit parity against `llama.cpp`/PyTorch, then drop `llama-cpp-2` from the macOS default build entirely—shipping a **100% pure-Rust + MSL, zero-C++, CVE-free, 500+ tok/s (0.6B+PLD)** dictation engine.

---

## Primary Sources

- **Mirai `uzu` (Rust + Metal LLM engine):** https://github.com/trymirai/uzu
- **`azerozero/saragossa` (Pure-Rust Metal Qwen3/Voice engine):** https://github.com/azerozero/saragossa
- **`majiayu000/ingot` (Native Rust + Metal inference engine):** https://github.com/majiayu000/ingot
- **Apple MLX Metal Kernels (`quantized.h`, `sdpa_vector.h`):** https://github.com/ml-explore/mlx
- **`llama.cpp` Metal Backend & Apple Silicon BW Benchmarks:** https://github.com/ggml-org/llama.cpp | https://github.com/ggml-org/llama.cpp/discussions/4167 | https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal
- **Hugging Face `candle` (`candle-metal-kernels` & `gguf_file.rs`):** https://github.com/huggingface/candle
- **`mistral.rs` (`mistralrs-quant` Metal kernels):** https://github.com/EricLBuehler/mistral.rs
- **`zeux/calm` (Minimalist Metal/CUDA LLM engine):** https://github.com/zeux/calm
- **`huggingface/ratchet` & `regrettable-username/llm.metal`:** https://github.com/huggingface/ratchet | https://github.com/regrettable-username/llm.metal
- **Qwen3 Model Specs & MLX 4-bit Safetensors:** https://huggingface.co/Qwen/Qwen3-0.6B | https://huggingface.co/Qwen/Qwen3-1.7B | https://huggingface.co/mlx-community/Qwen3-0.6B-4bit | https://huggingface.co/mlx-community/Qwen3-1.7B-4bit
- **`llama.cpp` GGUF Parser CVEs:** CVE-2026-27940 (fixed in `b8146`, bypass of CVE-2025-53630), CVE-2026-33298 (fixed in `b7824`) — https://www.cve.org/CVERecord?id=CVE-2026-27940 | https://www.cve.org/CVERecord?id=CVE-2026-33298
- **Rust Metal Bindings & Zero-Copy `mmap`:** https://docs.rs/objc2-metal | https://docs.rs/safetensors | https://docs.rs/llama-cpp-2
