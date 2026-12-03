# Hand-Rolled Metal Shaders & Apple Silicon GPU Features in Rust (`objc2-metal`) for Local Dictation + Micro-LLM

---

## 1. What’s New in Metal 4 / macOS 26 (Tahoe) for ML Inference

Metal 4 (WWDC 2025, macOS 26 Tahoe) introduces a parallel `MTL4*` explicit API alongside legacy Metal 3 types, bringing first-class GPU-timeline ML execution and native tensor primitives into MSL.

### Core API & ML Primitives
* **`MTLTensor` & Buffer Aliasing:** First-class multi-dimensional array resource (`MTLTensor`, `MTLTensorDescriptor`, `MTLTensorExtents`) supporting ML data types (`fp16`, `bf16`, `int8`, block-scaled quantized layouts). Crucially, an existing `MTLBuffer` can zero-copy back a tensor via `MTLBuffer::makeTensor(descriptor:offset:)` (offset must be `0` for `machineLearning` usage, or 128-byte aligned for specialized tensor data types).
* **`MTL4CommandBuffer` + `MTL4CommandAllocator` + `MTL4ArgumentTable`:** Decouples command recording from queues via explicit allocators (enabling parallel multi-threaded encoding), removes automatic hazard tracking in favor of explicit barriers and `MTLResidencySet`, and replaces piecemeal resource binding with `MTL4ArgumentTable`.
* **Unified `MTL4ComputeCommandEncoder`:** Consolidates legacy compute, blit, and acceleration-structure encoders into one pass surface, eliminating encoder-switch overhead between copies/fills and compute dispatches.
* **`MTL4MachineLearningCommandEncoder`:** Executes Core ML models (ahead-of-time compiled to Metal ML packages via `metal-package-builder`) directly inside a GPU command buffer alongside compute/render passes—zero CPU round-trips between custom compute pre/post-processing and ML inference.
* **Shader ML & Metal Performance Primitives (MPP):** New MSL 4.0 headers (`<metal_tensor>`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`) introduce:
  * `tensor<device T, dextents<int, N>>`, `tensor_inline`, `tensor_handle`, and zero-overhead `.slice(...)` views.
  * `cooperative_tensor`: transient register-resident tensor fragments distributed across a SIMD group or threadgroup (no device/threadgroup memory round-trips for fused epilogues like bias/SwiGLU/dequant).
  * `mpp::tensor_ops::matmul2d<desc, execution_simdgroup>`: hardware-scheduled tile GEMM/MMA directly inside custom compute shaders.

### Hardware Generational Reality Check (M1–M4 vs. M5)
| GPU Family | Silicon | Metal 4 API (macOS 26+) | Dedicated GPU Neural Accelerators | `mpp::tensor_ops::matmul2d` Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `MTLGPUFamilyApple7` | M1 / Pro / Max / Ultra | Supported | **No** | Falls back / software-emulated paths; prefer `simdgroup_matrix` / `simd_sum` |
| `MTLGPUFamilyApple8` | M2 / Pro / Max / Ultra | Supported | **No** | Falls back / software-emulated paths; prefer `simdgroup_matrix` / `simd_sum` |
| `MTLGPUFamilyApple9` | M3 & M4 / Pro / Max | Supported | **No** (Dynamic Caching, improved ALUs) | Runs on shader cores; some low-precision formats emulated |
| `MTLGPUFamilyApple10` | M5 / Pro / Max / Ultra | Supported | **Yes** (per-GPU-core matrix/neural units) | Native hardware Neural Accelerator execution |

**Architectural takeaway:** Because M1–M4 (`Apple7`–`Apple9`) lack M5’s per-core GPU Neural Accelerators—and macOS 15 users do not have Metal 4—**Metal 3.2 (`-std=metal3.2`) with hand-rolled MSL compute kernels (`simd_sum` + `simdgroup_matrix`) must be the primary baseline**, with an optional runtime-gated Metal 4 / `mpp::tensor_ops` fast path when running on macOS 26+ and `Apple10` (M5+).

### `MPSGraph` vs. `MTL4MachineLearningCommandEncoder` / MPP vs. Custom MSL
| Dimension | `MPSGraph` | `MTL4MachineLearningCommandEncoder` / MPP | Hand-Rolled MSL (`objc2-metal`) |
| :--- | :--- | :--- | :--- |
| **Batch=1 Decode Latency** | **Poor** — graph compilation/interpreter & scheduling overhead hurts tok/s on micro-LLMs | **Good** — direct GPU timeline, low CPU dispatch overhead | **Best** — single command buffer per token, minimal dispatch jitter |
| **Custom Quantization (Q4_0 / Q4_K / Q8_0 / 4-bit affine)** | **Rigid** — limited to built-in types/palettization | **Moderate** — supports standard/MX quantized multi-plane tensors, not arbitrary GGUF layouts | **Full control** — bit-unpacking & dequantization directly in registers |
| **Kernel Fusion** | Automatic for standard ops, opaque | `cooperative_tensor` enables fused epilogues in MPP | **Total control** — fuse RMSNorm+residual, RoPE+KV-write, Q-GEMV+SwiGLU |
| **Prefill (GEMM, $N \ge 32$)** | Good | **Excellent** (especially on M5 `Apple10` Neural Accelerators) | Excellent with tiled `simdgroup_matrix` |
| **macOS Floor** | macOS 11+ | macOS 26 (Tahoe) only | macOS 15+ (Metal 3.2) / macOS 13+ |

Both `llama.cpp` and Apple’s `MLX` avoid `MPSGraph` for autoregressive decode for these exact reasons, relying on hand-written Metal kernels (with `MLX` adopting Metal 4 `tensor_ops` specifically to exploit M5 Neural Accelerators).

---

## 2. Zero-Copy Unified Memory (`MTLResourceStorageModeShared`)

Apple Silicon’s Unified Memory Architecture (UMA) places CPU, GPU, and ANE on the same physical LPDDR5/5X DRAM, eliminating PCIe copies—but **framework boundaries still copy unless you explicitly share backing allocations**.

### A. Rust CPU $\leftrightarrow$ Metal GPU (Audio Rings, Token Buffers, Weights)
* **Preferred pattern (Metal-allocated, Rust-viewed):** Allocate via `device.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)` and borrow `buffer.contents()` as a typed Rust slice (`&[T]` / `&mut [T]`). Avoids page-alignment and deallocator-block FFI boilerplate completely.
* **Wrapping existing Rust/mmap memory (`newBufferWithBytesNoCopy`):** Required when `mmap`-ing quantized model weight files straight into GPU address space.
  * **Hard alignment rule:** Base pointer **and** byte length must be aligned to `vm_page_size` = **16,384 bytes (16 KB)** on Apple Silicon (`posix_memalign` / `Layout::from_size_align(len, 16384)` / page-aligned `mmap`).
  * Pass `MTLResourceOptions::StorageModeShared` (optionally OR’d with `HazardTrackingModeUntracked` if managing barriers explicitly).
  * Always supply a safe deallocator block (or ensure the owning Rust `Mmap` strictly outlives the `MTLBuffer` if passing a `None` deallocator).

### B. CoreML / ANE $\leftrightarrow$ Metal GPU $\leftrightarrow$ Rust CPU (`IOSurface`)
When running an ASR encoder (e.g., Whisper/Parakeet/Moonshine) on CoreML/ANE and feeding embeddings/logits to Rust or Metal:
1. **Allocate an `IOSurface`-backed `CVPixelBuffer`** (with `kCVPixelBufferIOSurfacePropertiesKey` and format matching tensor dtype, e.g., `kCVPixelFormatType_OneComponent16Half` for `Float16`). Use `CVPixelBufferPool` to recycle surfaces with zero per-utterance allocation churn.
2. **CoreML Zero-Copy Input:** Wrap the `CVPixelBuffer` directly via `MLMultiArray(pixelBuffer:shape:)` (last dimension = pixel buffer width; product of leading dims = height).
3. **CoreML Zero-Copy Output:** Supply pre-allocated `IOSurface`-backed `CVPixelBuffer` or `MLMultiArray` objects in `MLPredictionOptions.outputBackings` so ANE writes directly into your shared physical pages.
   * **Gotcha:** Do **not** lock the `CVPixelBuffer` base address or access `.dataPointer` before `prediction(from:options:)` runs, or CoreML will fall back to an internal copy.
4. **Expose the same `IOSurface` to Metal:**
   * For 2D texture access: `device.newTextureWithDescriptor_iosurface_plane(...)`.
   * For raw buffer compute access: obtain `IOSurfaceGetBaseAddress(surface)` (page-aligned by kernel) and wrap via `newBufferWithBytesNoCopy_length_options_deallocator` with `MTLResourceStorageModeShared`.
   * On Metal 4 (macOS 26+), alias the resulting `MTLBuffer` to an `MTLTensor` via `makeTensor(descriptor:offset:0)`.

### C. Coherency & Synchronization
UMA is cache-coherent at synchronization boundaries, **not** lock-free concurrent:
* **GPU $\leftrightarrow$ CPU:** Synchronize via `MTLCommandBuffer` completion handlers or `MTLSharedEvent` (avoid `waitUntilCompleted` spinning the main/UI thread).
* **ANE (`IOSurface`) $\leftrightarrow$ CPU:** Bracket CPU reads/writes with `IOSurfaceLock` / `IOSurfaceUnlock` (using `kIOSurfaceLockReadOnly` for reads) so kernel cache maintenance/coherency completes after ANE writes.
* **ANE $\leftrightarrow$ GPU:** Wait for CoreML prediction completion before committing the downstream Metal command buffer that reads the shared `IOSurface`.

---

## 3. High-ROI vs. Low-ROI Custom MSL Shaders (M1–M4+ Dictation + Micro-LLM)

### Bandwidth Math (Why Custom MSL Matters for Batch=1 Micro-LLM)
| Chip Tier | M1 | M2 | M3 | M4 | M5 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base** | 68 GB/s | 100 GB/s | 100 GB/s | 120 GB/s | 153 GB/s |
| **Pro** | 200 GB/s | 200 GB/s | 150 GB/s | 273 GB/s | 307 GB/s |
| **Max** | 400 GB/s | 400 GB/s | 400 GB/s | 546 GB/s | 614 GB/s |

At batch=1 decode, every token streams the entire weight matrix from DRAM (GEMV). A 0.5B–1.5B Q4 micro-LLM (~350 MB–950 MB of weights) has a hard bandwidth ceiling of ~70–190 tok/s on base M1 and ~125–340 tok/s on base M4. At 75–85% achieved bandwidth utilization, **a 50-token dictation cleanup takes ~150–400 ms total**—only achievable if weights stay quantized in DRAM and intermediate activation round-trips are fused away.

### High-ROI Custom MSL Shaders (Hand-Roll These)

1. **Quantized GEMV (`Q4_0` / `Q4_K` / `Q8_0` or 4-bit Affine `group_size=32/64`) for Batch=1 Decode**
   * *Why:* Purely bandwidth-bound; dequantizing to FP16 in DRAM wastes 4× bandwidth.
   * *Design pattern (from `llama.cpp` `ggml-metal` & `MLX` `quantized.h`):* Unpack 4-bit nibbles + per-block FP16 scale/bias **in registers**, multiply-accumulate against cached FP16/FP32 activation vector, and reduce horizontally via hardware **`simd_sum`** across 32-thread SIMD groups. Follow `ggml-metal-impl.h` tiling (`N_R0_Q4_0 = 4` output rows per simdgroup, `N_SG_Q4_0 = 2` simdgroups per threadgroup) or MLX’s `affine_qmv_fast`.
   * *Bonus fusion:* Fuse Gate + Up projections (sharing the input activation read from L1/threadgroup memory) + SwiGLU (`silu(gate) * up`) into a single dispatch.

2. **Fused Decode Micro-Ops (RMSNorm + Residual, RoPE + KV-Cache Append, Argmax/Top-P Sampling)**
   * *Why:* Individually tiny compute ops that would otherwise burn 5–10 extra command-encoder dispatches and DRAM round-trips per transformer layer.
   * *Design:* Single-threadgroup `simd_sum` variance reduction for RMSNorm (fusing incoming residual add); fused Q/K RoPE rotation that writes K/V directly into the pre-allocated ring/paged KV cache buffer; on-GPU greedy/top-k sampling so only a single `u32` token ID crosses back to Rust CPU (eliminating 150k-vocab FP16 logit transfers).

3. **Decode FlashAttention / GQA Vector Kernel (`sdpa_vector`)**
   * *Why:* Avoids materializing $[H, L]$ attention score matrices in DRAM and handles Grouped-Query Attention (GQA) efficiently.
   * *Design (modeled on `MLX` `sdpa_vector.h` & `ggml-metal` `kernel_flash_attn_ext`):* Single-pass online softmax (`simd_max` + `simd_sum`) in registers over KV cache for typical dictation lengths ($L \le 1024$), with a 2-pass split-K reduction fallback if context grows long. Supports FP16 or Q8_0 KV cache.

4. **GPU-Side Prompt Lookup Decoding (PLD) Batch Verification ($K = 4\text{–}8$)**
   * *Why:* Dictation post-processing (punctuation, capitalization, filler removal, glossary substitution) is the **ideal** workload for parameter-free Prompt Lookup Decoding—70–90% of output tokens are verbatim n-gram spans from the ASR transcript in the prompt.
   * *Physics:* Because M-series GPUs are memory-bandwidth bound up to arithmetic intensity ~16–32 FLOP/byte, verifying $K = 4\text{–}8$ candidate tokens in one forward pass streams the weights **once**, costing nearly the same wall-clock time as 1 token (effective **2.5×–5× decode speedup** with zero draft-model RAM).
   * *Design:* Implement a multi-row quantized matmul kernel (`batch = 2..8`, e.g., `llama.cpp`’s `mul_mv_mma` few-row `simdgroup_matrix` path or batched `qmv` loading weight blocks once and dotting against $K$ activation columns in registers) + a tiny on-GPU verification kernel comparing draft token IDs against argmax/rejection criteria and rolling back the KV-cache cursor in a single pass.

5. **120Hz ProMotion Floating Waveform Pill Shader (`CAMetalLayer` + `CAMetalDisplayLink`)**
   * *Why:* Pure CoreAnimation/SwiftUI animations drop frames or burn 10–15% CPU redrawing smooth 120Hz audio waveforms.
   * *Design:* A ~60-line fragment shader drawing an analytic SDF rounded pill + anti-aliased multi-bar/bezier waveform + subtle glow, reading a tiny lock-free `MTLResourceStorageModeShared` buffer of 32–64 smoothed RMS/band magnitudes written by the audio thread. Driven by **`CAMetalDisplayLink`** (macOS 14+, native ProMotion VRR pacing). GPU cost: <0.1 ms/frame.

### Low-ROI / Do NOT Hand-Roll in MSL (Use Accelerate / ANE Instead)

| Workload | Better Backend | Why MSL Is Low-ROI Here |
| :--- | :--- | :--- |
| **Streaming 16 kHz STFT / Mel-Spectrogram** (25 ms window, 10 ms hop, 512-pt FFT) | **Accelerate `vDSP`** (`vDSP_fft_zrip` / `vDSP_DFT_zrop_Execute` + `vDSP_mmul` Mel filterbank) | Executes in **<0.1–0.5 ms** entirely in CPU L1/L2 cache with nanosecond call latency. Metal’s command-queue submission floor (~0.1–1.5 ms) + macOS GPU clock-ramping jitter makes GPU *slower* for 10 ms streaming frames. Only move to GPU for huge offline batch transcription. |
| **ASR Acoustic Encoder** (Whisper / Parakeet / Moonshine Conformer) | **CoreML / ANE** (via `IOSurface`-backed `MLMultiArray`) | Compute-bound dense convolutions/attention over fixed-shape audio chunks are ANE’s ideal workload (1–3 W power draw), keeping the GPU 100% free for the micro-LLM and 120Hz waveform UI. |
| **VAD / Resampling / Gain / Ring Buffer** | **Pure Rust + `vDSP`** on audio worker thread | Never dispatch GPU work from CoreAudio’s real-time IOProc callback; CPU SIMD takes microseconds deterministically. |
| **Large-Batch FP16 Prefill GEMM** ($M \ge 64$) | **`simdgroup_matrix` tiled GEMM** (or `mpp::tensor_ops::matmul2d` on M5+) | Don’t write naive scalar GEMM loops; reuse the standard 8×8 `simdgroup_matrix` tile pattern (MLX `steel/gemm` / `ggml-metal` `kernel_mul_mm`), and delegate to `matmul2d` on `Apple10`. |

---

## 4. Practical Rust + MSL Build Pipeline (Zero C++ Dependencies)

### Crate Stack (`Cargo.toml`)
```toml
[dependencies]
objc2 = "0.6"
objc2-foundation = { version = "0.3", features = ["NSString", "NSError", "NSData"] }
objc2-metal = { version = "0.3", features = [
    "std",
    "MTLDevice", "MTLLibrary", "MTLBuffer", "MTLCommandQueue",
    "MTLCommandBuffer", "MTLComputeCommandEncoder", "MTLComputePipeline",
    "MTLRenderCommandEncoder", "MTLRenderPipeline", "MTLResource",
    "MTLEvent", "MTLPixelFormat", "MTLTypes",
    # Optional macOS 26 / Metal 4 features (runtime-gated):
    "MTLTensor", "MTL4CommandBuffer", "MTL4CommandQueue",
    "MTL4CommandAllocator", "MTL4ComputeCommandEncoder",
] }
objc2-quartz-core = { version = "0.3", features = ["CAMetalLayer", "CAMetalDisplayLink"] }
objc2-io-surface = { version = "0.3" }
dispatch2 = "0.3"
```
*(Avoid the legacy unmaintained `metal` / `metal-rs` crate; `objc2-metal` v0.3+ already generates bindings for both Metal 3 and Metal 4 / `MTLTensor`.)*

### `build.rs`: `.metal` $\rightarrow$ `.air` $\rightarrow$ `.metallib`
* **Critical Xcode 26 / macOS 26 Gotcha (verified directly on this Mac mini):** Starting in Xcode 26, Apple unbundled the Metal compiler toolchain (~700 MB) from the base Xcode install. Running `xcrun -sdk macosx metal` fails with:
  > `error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain`
  `build.rs` should check exit status/stderr and print an explicit fix instruction (`xcodebuild -downloadComponent MetalToolchain`) for developer machines and CI runners.

```rust
// build.rs
use std::{env, fs, path::PathBuf, process::Command};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let profile = env::var("PROFILE").unwrap_or_default();
    let is_debug = profile == "debug";

    let shader_dir = PathBuf::from("shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());

    let mut air_files = Vec::new();
    for entry in fs::read_dir(&shader_dir)? {
        let path = entry?.path();
        println!("cargo:rerun-if-changed={}", path.display());
        if path.extension().and_then(|e| e.to_str()) != Some("metal") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let air = out_dir.join(format!("{stem}.air"));

        let mut cmd = Command::new("xcrun");
        cmd.args([
            "-sdk", "macosx", "metal",
            "-c",
            "-std=metal3.2",              // Baseline macOS 15+ (M1–M5); compile optional *_m4.metal with -std=metal4.0
            "-mmacosx-version-min=15.0",
            "-I", shader_dir.to_str().unwrap(),
        ]);
        if is_debug {
            // Embeds shader source for Xcode Metal GPU Frame Capture & Profiler
            cmd.args(["-gline-tables-only", "-frecord-sources"]);
        } else {
            cmd.arg("-O2");
        }
        let output = cmd.arg(&path).arg("-o").arg(&air).output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("missing Metal Toolchain") {
                return Err(format!(
                    "Metal compiler toolchain missing (Xcode 26+).\nRun: xcodebuild -downloadComponent MetalToolchain\n\n{stderr}"
                ).into());
            }
            return Err(format!("metal compile failed for {}:\n{stderr}", path.display()).into());
        }
        air_files.push(air);
    }

    let metallib = out_dir.join("shaders.metallib");
    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(&air_files)
        .arg("-o")
        .arg(&metallib)
        .status()?;
    if !status.success() {
        return Err("xcrun metallib linking failed".into());
    }
    Ok(())
}
```

### Embedding & Loading in Rust (`include_bytes!` + `dispatch2` + `objc2-metal`)
* Embed the compiled `.metallib` directly in the binary (zero external bundle files, ~0 ms startup vs. 10–50 ms runtime MSL source compilation):
  ```rust
  const METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
  ```
* Wrap `METALLIB_BYTES` into a `dispatch_data_t` (`dispatch2::DispatchData`) via `dispatch_data_create` (using a null/default destructor or no-op destructor for `&'static [u8]` to avoid copying) and load via `device.newLibraryWithData_error(&dispatch_data)`.
  * *Gotcha:* Passing a raw `.air` file instead of a linked `.metallib` fails with `MTLLibraryErrorDomain` code 1 ("Invalid library file").
  * *Dual-library pattern:* Embed both `shaders_m32.metallib` (`-std=metal3.2`) and an optional `shaders_m40.metallib` (`-std=metal4.0`, gated at build time if the SDK supports Metal 4.0) and pick the Metal 4 library only when `device.supportsFamily(MTLGPUFamily::Apple10)` is true on macOS 26+.

---

## Primary-Source URLs

### Apple Metal 4, MPP & Shading Language
* WWDC 2025 Session 205 — *Discover Metal 4*: https://developer.apple.com/videos/play/wwdc2025/205
* WWDC 2025 Session 262 — *Combine Metal 4 machine learning and graphics*: https://developer.apple.com/videos/play/wwdc2025/262
* Apple Docs — *Understanding the Metal 4 core API*: https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api
* Apple Docs — *Running inline ML operations in a shader with Metal 4*: https://developer.apple.com/documentation/metal/running-inline-ml-operations-in-a-shader-with-metal-4
* Apple Docs — *Metal Performance Primitives (MPP) Programming Guide (PDF)*: https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
* Apple Docs — `MTLTensor`: https://developer.apple.com/documentation/metal/mtltensor
* Apple Docs — `MTL4CommandBuffer`: https://developer.apple.com/documentation/metal/mtl4commandbuffer
* Apple Docs — `MTL4MachineLearningCommandEncoder`: https://developer.apple.com/documentation/metal/mtl4machinelearningcommandencoder
* Apple Docs — *Metal Shading Language Specification (PDF)*: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
* Apple Docs — *Metal Feature Set Tables (PDF)*: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf

### Unified Memory, CoreML Zero-Copy & ProMotion
* Apple Docs — `MTLDevice.makeBuffer(bytesNoCopy:length:options:deallocator:)`: https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:)
* Apple Docs — `MLMultiArray.init(pixelBuffer:shape:)`: https://developer.apple.com/documentation/coreml/mlmultiarray/init(pixelbuffer:shape:)
* Apple Docs — `MLPredictionOptions.outputBackings`: https://developer.apple.com/documentation/coreml/mlpredictionoptions/outputbackings
* Apple Docs — `CAMetalDisplayLink` (macOS 14+ ProMotion): https://developer.apple.com/documentation/quartzcore/cametaldisplaylink

### Reference Metal ML Kernels & Rust Bindings
* `ml-explore/mlx` Metal kernels (`quantized.h`, `sdpa_vector.h`, `rms_norm`, `steel/`): https://github.com/ml-explore/mlx/tree/main/mlx/backend/metal/kernels
* `ggml-org/llama.cpp` Metal backend (`ggml-metal`): https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal
* `objc2-metal` (Rust bindings, Metal 3 & Metal 4): https://docs.rs/objc2-metal/latest/objc2_metal/ and https://github.com/madsmtm/objc2
* `dispatch2` (`DispatchData` for `newLibraryWithData_error`): https://docs.rs/dispatch2/latest/dispatch2/struct.DispatchData.html
