# Apple Neural Engine (ANE) Execution on M-Series Apple Silicon (M1–M5, macOS 15–26) for Local Dictation + Micro-LLM

> **Verification Basis:** Direct inspection of local **macOS 26.6.2 (Build 25G83, Apple M4)** `MacOSX.sdk` headers (`CoreML.framework/Headers/*.h`), Seatbelt sandbox profiles (`/System/Library/Sandbox/Profiles/*.sb`), system ANE daemon/XPC entitlements (`codesign` / `plutil`), plus primary-source Apple Developer / `coremltools` docs, WWDC24/WWDC25 sessions, `FluidInference/FluidAudio`, `Anemll/Anemll` + `anemll-bench`, `dhruvvakharwala.dev` (Anemone), `maderix/ANE`, and `mechramc/Orion` (`arXiv:2603.06728`).

---

## 1. Official CoreML ANE Path (`MLProgram`, `MLComputeUnits`, `MLState`, Compression on M1–M5)

### 1.1 Runtime APIs & Compute Routing (`CoreML.framework` SDK Verified)
* **`MLProgram` Format (`mlprogram`):** Required for modern ANE optimizations (stateful execution, `per_grouped_channel` palettization, INT8 LUTs, multi-function models). Default when `minimum_deployment_target >= ct.target.macOS15` / `iOS18` (`coremltools`).
* **`MLComputeUnits.cpuAndNeuralEngine` (`= 3`, `MLModelConfiguration.h:21`, macOS 13.0+):** Restricts CoreML's planner to **CPU + ANE**, explicitly **excluding Metal GPU** so the GPU remains uncontended for Metal LLM decode and 120 Hz ProMotion UI.
  * **Critical Caveat:** `.cpuAndNeuralEngine` is a **placement boundary, not an ANE guarantee**. Unsupported ops, dynamic shapes, or non-aligned tensors silently demote subgraphs to CPU (`BNNS` / Accelerate), causing graph-partition overhead and memory spikes. Always audit pre-flight via **`MLComputePlan`** (`MLComputePlan.h:57`, macOS 14.4+) or **`anemll-profile`**.
* **Optimization & Multi-Function Controls (`MLOptimizationHints.h`, `MLSpecializationStrategy.h`, `MLModelAsset.h`):**
  * `optimizationHints.reshapeFrequency` (`.frequent` vs `.infrequent`, macOS 14.4+) and `optimizationHints.specializationStrategy = .fastPrediction` (`= 1`, macOS 15.0+) trade longer load-time specialization/cache disk space for minimal inference latency.
  * `MLModelConfiguration.functionName` + `MLModelAsset` (macOS 15.0+) lets e.g. `prefill` and `infer` functions share model weights and the same `MLState` handle.

### 1.2 `MLState` (macOS 15.0+, `MLState.h` & `MLModel+MLState.h`)
* **Mechanism:** PyTorch buffers (`register_buffer`) export via `ct.StateType` into MIL `read_state` + `slice_update` / `coreml_update_state` ops. Host Swift/ObjC allocates opaque buffers via `model.newState()` and passes the handle to `model.prediction(from: input, using: state)` (`MLModel+MLState.h:36-78`), updating KV caches or recurrent states **in-place inside the accelerator** rather than copying multi-MB tensors across the host boundary each step.
* **Measured Impact:** Apple ML Research (*On Device Llama 3.1 with Core ML*) reports **~13× generation speedup** at context 2048 on M1 Max compared to stateless I/O cache passing.
* **Hard Constraints & Sharp Edges (Verified in SDK Headers + `coremltools` issues):**
  1. **Strict Single-Writer Serialization (`MLState.h:38-40`, `MLModel+MLState.h:84`):** *"Each stateful prediction that uses the same `MLState` must be serialized. Otherwise, if two such predictions run concurrently, the behavior is undefined."* Clients cannot read/write state buffers while a prediction is in-flight.
  2. **Ephemeral Buffer Address (`MLState.h:49`):** Inside `state.withMultiArray(for:)`, *"The underlying state buffer's address can differ for each call; one shall not access the state buffer outside of the closure"*—preventing persistent raw pointer aliasing across Metal/Rust without explicit copy or non-stateful `IOSurface`-backed `outputBackings`.
  3. **Trace-Time Mutation Drop:** `torch.jit.trace` can silently drop in-place buffer assignments (`prim::SetAttr`), yielding a valid `.mlpackage` whose `coreml_update_state` binding is missing—causing state to silently reset to zeros every step. Python `coremltools` `MLModel.predict()` also requires explicit `MLState` management to mirror Swift behavior.
  4. **ANE Compiler & `slice_update` Fragility:** `MILCompilerForANE` / `E5RT` enforces static shapes, tensor rank `<= 5`, and trailing-axis alignment (multiples of 32 / 64-byte alignment). Symbolic dtype mismatches in `slice_update` inside `while` loops or unaligned dynamic shapes trigger silent CPU fallback or hard runtime failures (`ANEProgramProcessRequestDirect() failed`, `com.apple.appleneuralengine Code=8`, `E5RT: ANE inference operation failed`, `ANECCompile() FAILED`).
  5. **Host Round-Trip Ceiling:** Unlike custom Metal engines, CoreML `MLState` still returns control to CPU host code after **every token** for sampling/stopping checks—and for streaming RNN/audio transducers on CPU AMX/NEON, **`BNNSGraphContextMakeStreaming`** (`StateMode=Streaming`, macOS 15.0/15.4+) provides hard zero-heap-allocation ring-buffered state without ANE IPC/dispatch latency (~1–3 ms floor).

### 1.3 `coremltools` Compression & M1–M5 Hardware Reality
* **Crucial Microarchitectural Fact (`maderix` + `coremltools`):** M1–M3 ANEs are fundamentally **FP16** execution fabrics (INT8 weights are decompressed to FP16 before compute; Apple's advertised TOPS = `2×` FP16 throughput). Native **`int8-int8` (`W8A8`)** hardware acceleration on the ANE began with **A17 Pro / M4** (macOS 15+ / iOS 18+).
* **Compression Scheme × Hardware Matrix (`coremltools.optimize`):**

| Scheme | `coremltools` API & Granularity | Primary Target | M1–M3 ANE Behavior | M4–M5 ANE Behavior |
|---|---|---|---|---|
| **W4A16 (Linear INT4)** | `linear_quantize_weights(dtype="int4", granularity="per_block")` | **Metal GPU** | `per_block` unsupported on ANE -> **CPU fallback**; ANE requires `per_channel` (`per_cout`) or `per_tensor` | Same: block-wise INT4 targets GPU; `per_channel` decompresses to FP16 |
| **W4A16 (Palettization / LUT)** | `palettize_weights(n_bits=4, granularity="per_grouped_channel", group_size=8\|16)` (macOS 15+) | **ANE (Preferred for 4-bit)** | Supported (`per_tensor` on older targets; `per_grouped_channel` requires macOS 15+ runtime) | Supported; `group_size=8` or `16` balances accuracy vs LUT overhead |
| **W8A16 (Linear INT8)** | `linear_quantize_weights(dtype="int8", granularity="per_channel")` | **ANE / CPU** | Load/on-the-fly dequant to FP16 | Supported; better BW reduction than FP16 |
| **W8A8 (`A8W8`)** | `linear_quantize_activations` + `linear_quantize_weights` (`per_channel`) | **ANE (M4+ / A17 Pro+)** | Emulated / slower if fallback occurs | **Native INT8×INT8 ANE datapath** (largest ANE latency gain; avoid on CPU/GPU fallbacks) |
| **A8W4 (Joint Compression)** | `linear_quantize_activations` (INT8) + `palettize_weights` (4-bit) + `linear_quantize_weights(..., joint_compression=True)` (`INT8` LUT) | **ANE (M4+ / A17 Pro+)** | Not natively accelerated as INT8×INT8 | **Recommended ANE 4-bit recipe** for A17 Pro / M4+ (`coremltools` 8.x/9.x) |

* **Generational ANE Specs (`anemll-bench` + Apple Silicon + `maderix`):**
  * **M1:** 16-core ANE, 11 TOPS, **~61 GB/s** ANE BW (68 GB/s SoC; M1 Pro/Ultra ANE ~55 GB/s).
  * **M2:** 16-core ANE, 15.8 TOPS, **~60–62 GB/s** ANE BW (100–800 GB/s SoC).
  * **M3:** 16-core ANE, 18 TOPS, **~63 GB/s** ANE BW (M3 Ultra dual cluster: **120 GB/s**).
  * **M4:** 16-core ANE (`H16G`), 38 TOPS (= **19 TFLOPS FP16**, ~1.2 TFLOPS/core, **~32 MB on-chip SRAM**, ~2.8 W peak / ~6.6 TFLOPS/W, 0 W idle power-gating), **64 GB/s** (Base) / **126 GB/s** (Pro) / **119 GB/s** (Max) ANE BW.
  * **M5:** 16-core ANE (~50 TOPS) + **per-GPU-core Neural Accelerators** (`Apple10`, ~4× peak GPU AI compute vs M4; ~133 TOPS combined; Metal 4 `MTLTensor` / `MTL4MachineLearningCommandEncoder` / `mpp::tensor_ops::matmul2d` on macOS 26), **70 GB/s** (Base) / **150 GB/s** (Pro) / **148 GB/s** (Max) / **150 GB/s** (Ultra) ANE BW.

---

## 2. Unofficial / Direct ANE Access (`AppleNeuralEngine.framework`, `_ANEClient`, ANEMLL, Orion, `maderix/ANE`)

First, distinguish two fundamentally different stacks:
1. **ANEMLL (`Anemll/Anemll`) uses PUBLIC CoreML** (`coremltools` `.mlpackage`/`.mlmodelc` + `MLState` + LUT4/LUT6 + `--argmax` + chunked FFNs). It does **not** use private `_ANEClient` APIs.
2. **`maderix/ANE` & `mechramc/Orion` (`arXiv:2603.06728`) bypass CoreML** via `dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine")` + `NSClassFromString` / `objc_msgSend`, invoking private Objective-C classes (`_ANEClient`, `_ANEInMemoryModel`, `_ANEInMemoryModelDescriptor`, `_ANECompiler`, `_ANERequest`, `_ANEIOSurfaceObject`) and feeding raw MIL text + weight blobs + `IOSurface` buffers directly to `aned`/compiler services.
   * **What works (outside Sandbox, local CLI/research):** Unlocks ANE backpropagation/training (impossible in CoreML), fine-grained MIL graph control, **LoRA-as-IOSurface-input** without recompile, and Orion's **delta compilation** (unloading, patching on-disk weight blobs, reloading in ~494 ms vs ~4,200 ms full `ANECCompile()`, 8.5× faster; 170+ tok/s GPT-2 124M & 110M transformer training on M4 Max).

### What Breaks Under Security, Distribution & OS Updates (Verified on macOS 26.6.2)
* **App Sandbox (`com.apple.security.app-sandbox = true`):**
  * Verified in `/System/Library/Sandbox/Profiles/appsandbox-common.sb:447-467` (`ane-client`): sandboxed apps may look up `"com.apple.appleneuralengine"` and open `"H11ANEInDirectPathClient"` / `"H1xANELoadBalancerDirectPathClient"`, **but `"com.apple.appleneuralengine.private"` is explicitly blocked unless holding Apple's private entitlement `com.apple.appleneuralengine.private.allow`**.
  * Verified via `codesign -d --entitlements - /usr/libexec/aned`: only `aned` (a `platform-application` with `com.apple.ane.iokit-user-access`, `com.apple.ANECompilerService.allow`, `com.apple.rootless.storage.ane_model_cache`) opens `H11ANEInUserClient` (`com.apple.aned.sb:41-44`). Third-party sandboxed processes cannot invoke `com.apple.aneuserd` or private `aned` endpoints, nor freely write/patch compiled `.hwx` weight blobs on disk for Orion-style delta compilation.
* **Hardened Runtime & Entitlements:**
  * Claiming any private Apple entitlement (`com.apple.appleneuralengine.private.allow`, `com.apple.ane.iokit-user-access`) in a third-party Developer ID binary causes **AMFI (`amfid`) to `SIGKILL` the process at launch** on stock SIP-enabled macOS (impossible to provision without disabling SIP/AMFI).
  * Hardened Runtime (`codesign --options runtime`) without restricted entitlements allows `dlopen`/`NSClassFromString` against system dyld-shared-cache private frameworks in **unsandboxed** Developer ID apps, **but** blocks JIT/unsigned memory and any DYLD workarounds.
* **Mac App Store vs. Developer ID Notarization:**
  * **Mac App Store:** **Hard rejection** under Guideline 2.5.1 (static symbol/selector/string review catches `AppleNeuralEngine.framework`, `_ANEClient`, `_ANEInMemoryModel`).
  * **Developer ID Notarization (`notarytool`):** Does not routinely fail pure `NSClassFromString` reflection if Hardened Runtime + valid Developer ID signing are intact, **but remains completely unsupported** and fragile.
* **OS Updates & Driver/Compiler Limits (macOS 15 -> 26):**
  * **Zero ABI stability:** Private selectors, `_ANEInMemoryModel` descriptors, MIL IR syntax, and E5 binary layout change across macOS point releases and HAL drivers (`AppleH11ANEInterface.kext`, `AppleH16ANEInterface.kext`, `AppleT8132/T8140/T8150/T6030/T6041/T6050ANEHAL.kext` present on macOS 26.6.2).
  * **~119 Compilation Limit per Process (`Orion`, `arXiv:2603.06728`):** The private ANE compiler/driver stack caps a single process at ~119 compilations before failing/exhausting internal state (requiring process respawn or disk weight-patching).
  * **Verdict for `owo-speak`:** Direct `_ANEClient` buys **nothing** for fixed-graph ASR (`FluidAudio`) or micro-LLM decode (`Qwen3`) because official `CoreML` (`MLProgram` + `MLState` + `IOSurface`-backed `MLMultiArray`) already uses the exact same `H11ANEInDirectPathClient` zero-copy hardware path with full App Sandbox compatibility.

---

## 3. Heterogeneous Parallelism: Parakeet (ANE) + Qwen3 (Metal GPU) vs. Both on ANE

### 3.1 Workload Physics & Empirical Benchmarks

1. **ASR on ANE (`FluidInference/FluidAudio` — Parakeet TDT 0.6B + 110M CTC Vocab Spotter):**
   * **Architecture:** `Preprocessor.mlmodelc` + `Encoder.mlmodelc` (Parakeet TDT 0.6B primary acoustic encoder) + `Parakeet CTC 110M` (`CtcKeywordSpotter`, aligned at 40 ms frames for `CustomVocabularyContext` phrase boosting) + TDT decoder/joint. Uses `MLComputeUnits.cpuAndNeuralEngine` for encoders, keeping Metal GPU **100% idle**.
   * **Footprint & Speed:** Peak encoder memory **~66 MB** (TDT 0.6B encoder only) / **~130 MB** (combined TDT + 110M CTC encoders; ~0.65–1.3 GB total active footprint incl. weights/decoder). Throughput reaches **~110×–190× RTFx** on M4 Pro for TDT 0.6B v3 (up to **359×** on M4 for v2 per Argmax) and up to **358× RTFx** for 110M CTC greedy on M4 Pro (**~96.5× RTFx** on M2). A 5–10 s dictation clip finishes in **~30–100 ms** at **~2–5 W** ANE burst.

2. **Cleanup Micro-LLM (`Qwen3-0.6B` / `Qwen3-1.7B`): Metal GPU vs. ANE (ANEMLL / Anemone):**
   * **Why ANE is structurally bottlenecked on LLM decode:** Batch=1 autoregressive decode is purely memory-bandwidth bound. Per `anemll-bench`, ANE bandwidth is **60–64 GB/s** on M1/M2/M3/M4 Base (**119–150 GB/s** on M4/M5 Pro/Max), whereas Metal GPU accesses full SoC UMA bandwidth (**68–154 GB/s** Base, **200–614 GB/s** Pro/Max). Conversely, ANE wins **prefill** (compute-bound).

| Configuration | Hardware / Engine | `Qwen3-0.6B` Decode / Prefill | `Qwen3-1.7B` 4-bit Decode | `Qwen3-8B` Ref (M3 Pro, `dhruvvakharwala.dev`) | Power / Energy (Decode) |
|---|---|---|---|---|---|
| **Metal GPU** (`MLX` / `llama.cpp` / Custom MSL) | GPU (`IOAccelerator`, `StorageModeShared`) | **~234 tok/s** decode, **~3,939 tok/s** prefill (M3 Pro MLX); Base M1–M4: **~110–250 tok/s** vanilla (**~330–675 eff. tok/s** w/ 3× PLD) | **~44–92 tok/s** (M1–M4 Base; **~132–275 eff.** w/ 3× PLD); **~122–340 tok/s** (Pro/Max) | **30.4 tok/s** (MLX 4-bit plain); **62.0 tok/s** (`mlx-dspark`) | **~15–38 W** burst (33.8 W MLX 4-bit on M3 Pro = **1.20 J/tok**); sub-second burst = low total J/utterance |
| **ANE (`ANEMLL` / `Anemone`)** | CoreML `cpuAndNeuralEngine` (LUT4/LUT6 + `MLState` + chunking) | **86.7 tok/s** decode, **4,942 tok/s** prefill (M3 Pro Anemone) | **~2–3× slower** than Metal GPU on Base/Pro (capped by 60–150 GB/s ANE BW + CoreML host loop + chunk splits) | **16.2 tok/s** (pure ANE); **45.9 tok/s** (ANE verify + GPU drafter) | **~3–17.4 W** (17.4 W whole-machine on M3 Pro = **1.10 J/tok**; hybrid ANE+GPU = **20.8 W / 0.49 J/tok**) |

### 3.2 Contention Analysis: Heterogeneous (ANE + Metal GPU) vs. Homogeneous (Both on ANE)
* **If BOTH FluidAudio ASR + ANEMLL Qwen3 run on ANE:**
  1. **No fine-grained hardware preemption / `AppleANELoadBalancer` serialization:** Concurrent ANE models share one 16-core ANE cluster (except Ultra dual-cluster) and compete via `H1xANELoadBalancerDirectPathClient` for the **~32 MB on-chip ANE SRAM**. Working-set spills cause **~30% throughput drops** (`maderix`) and unpredictable tail latency if streaming Parakeet chunks (every 320–640 ms) collide with Qwen3 prefill/decode.
  2. **10–23 Minute Cold Compilation Penalty:** ANEMLL CoreML chunked LLM graphs take **~10–23 minutes** to compile on first load on M-series Macs (and recompile on macOS/build cache invalidation), whereas quantized Metal GGUF/safetensors load in **<100–300 ms** with zero compiler wait.
  3. **Loss of Prompt Lookup Decoding (PLD) Speedup:** Dictation cleanup has 70–90% verbatim transcript overlap, yielding **2.5×–4× lossless speedup** via narrow-batch ($M = 4\text{–}17$) Metal verification; static-shape ANE CoreML graphs cannot dynamically vary batch $M$ cleanly without recompiling/padding buckets.
* **If Heterogeneous (Parakeet 0.6B + 110M CTC on ANE; Qwen3-0.6B/1.7B on Metal GPU):**
  1. **Zero Compute/SRAM Contention:** ANE and GPU are independent execution fabrics.
  2. **Minimal Unified Memory Bandwidth Contention:**
     * In **push-to-talk / post-utterance handoff**, Parakeet finishes in ~30–100 ms *before* Qwen3 begins—**0% temporal overlap**.
     * Even during **streaming chunked ASR + speculative LLM overlap**, Parakeet encoder bursts consume ~60–150 GB/s for only ~5–15 ms per 320–640 ms hop (<5% duty cycle), leaving >95% DRAM bandwidth uncontended for Metal GPU.
  3. **Optimal Energy-Delay Product:** For a ~50–150 token cleanup, Metal GPU finishes in **~150–400 ms** (with PLD) vs **~0.6–2.0 s** on ANE—keeping total energy (Joules) per dictation equal or lower while cutting release-to-paste latency well inside the `<275 ms` budget. (And on **M5**, per-core GPU Neural Accelerators boost Metal prefill/matmul >4× over M4.)

---

## 4. App Sandbox Compatibility (`com.apple.security.app-sandbox = true`, NO `network.client`) for XPC Service

Verified directly in **macOS 26.6.2** `/System/Library/Sandbox/Profiles/application.sb`, `appsandbox-common.sb`, `system.sb`, and `container.sb`:

### 4.1 Verified Access Matrix (No Network Entitlements Required)
* **CoreML + ANE: FULL ACCESS OUT OF THE BOX.**
  * `application.sb:812` unconditionally invokes `(ane-client)` (`appsandbox-common.sb:447-467`), granting every App-Sandboxed app/XPC service:
    * `mach-lookup` to `"com.apple.appleneuralengine"` (`aned` public XPC endpoint),
    * `iokit-open-user-client` for `"H11ANEInDirectPathClient"`, `"H1xANELoadBalancerDirectPathClient"`, and `"AppleVirtIONeuralEngineDeviceUserClient"`,
    * `iokit-property "ane-type"` (`container.sb:216`).
  * **Zero special ANE entitlements exist or are needed** for public `CoreML.framework`.
* **Metal GPU (`objc2-metal` / `MLX` / `llama.cpp` / CoreML GPU): FULL ACCESS OUT OF THE BOX.**
  * `application.sb:740` unconditionally invokes `(system-graphics)` (`system.sb:202-270`), granting `IOAccelerator` (Metal `AGX` GPU driver), `IOSurfaceRootUserClient` + `IOSurfaceSendRight` (zero-copy ANE<->Metal<->CPU sharing), `com.apple.cvmsServ` (`application.sb:594`), and `com.apple.MTLCompilerService` (`system.sb:23`, `container.sb:27`; `MTLCompilerService.xpc` has `ServiceType = Application`).
* **Kernel-Enforced Zero Network:**
  * Omitting `com.apple.security.network.client` and `com.apple.security.network.server` leaves `(network-client)` / `(network-server)` disabled (`application.sb:110-111`) and explicitly denies `mDNSResponder` (`application.sb:760-762`)—blocking all outbound sockets/DNS at XNU Seatbelt while leaving CoreML, ANE, `IOSurface`, and Metal 100% functional.

### 4.2 Critical App-Sandboxed XPC Quirks & Mitigations
1. **THE `com.apple.aned.read-only` Extension Trap (`appsandbox-common.sb:454-464`):**
   * When CoreML loads a `.mlmodelc` on the ANE, it issues a `"com.apple.aned.read-only"` sandbox extension token to `aned` (`com.apple.aned.sb:52`).
   * `appsandbox-common.sb:454-464` **strictly restricts** which paths an App-Sandboxed XPC service may issue `"com.apple.aned.read-only"` for:
     1. `application_bundle` (models inside `.app`),
     2. XPC container subpaths `/Documents`, `/Library`, `/tmp` (plus `application_darwin_temp_dir` / `application_darwin_cache_dir`),
     3. **App Group containers** (`com.apple.security.application-groups` -> `read-write-and-issue-extensions`, `application.sb:315` -> `appsandbox-common.sb:78`),
     4. Paths backed by an active `"com.apple.app-sandbox.read"` / `"com.apple.app-sandbox.read-write"` extension (e.g., Security-Scoped Bookmarks or parent-issued sandbox extension tokens).
   * **Quirk / Failure Mode:** If `owo-fetch` writes `.mlmodelc` bundles to `~/Library/Application Support/OwoSpeak/` (outside the XPC's container) and `owo-core.xpc` lacks an App Group or `com.apple.app-sandbox.read` extension, `aned` is denied read access -> silent ANE failure / CPU fallback!
   * **Recommended Fix:** Store models inside the **XPC service's own container** (`~/Library/Containers/<xpc-id>/Data/Library/Application Support/...` via parent `owo-ui` passing a security-scoped handle or placing downloaded models in a shared App Group `<TeamID>.group.com.<org>.owospeak`—note macOS App Groups require a provisioning profile with `<TeamID>.` prefix for App Store/Developer ID—or bundle/pass an open directory FD / security-scoped bookmark).
2. **XPC Entitlement Independence & Audio Capture:**
   * Embedded XPC services (`Contents/XPCServices/*.xpc`, `ServiceType = Application`) do **not** inherit entitlements from the host `.app`. If `owo-core.xpc` captures audio via CoreAudio/AUHAL itself, `owo-core.xpc` must explicitly declare `com.apple.security.app-sandbox = true` AND `com.apple.security.device.audio-input = true` (or `device.microphone`).
3. **Cache Persistence (`application_darwin_cache_dir` / `com.apple.e5rt`):**
   * CoreML stores compiled ANE/E5 caches (`com.apple.e5rt.e5bundlecache`) and Metal caches in the XPC service's Darwin cache/container `/Library/Caches`. Ensure the XPC process keeps `NSTemporaryDirectory()` and `NSCachesDirectory` inside its sandbox container writable, and ship **pre-compiled `.mlmodelc` bundles** (compiled offline via `xcrun coremlcompiler compile`) rather than calling `MLModel.compileModel(at:)` at runtime (which writes to `/tmp` and risks OS purge/recompilation).
4. **Hardened Runtime + XPC Security:**
   * Do **not** add `com.apple.security.cs.disable-library-validation` or `allow-unsigned-executable-memory` (neither CoreML/ANE nor precompiled `.metallib` Metal compute needs them). Precompile `.metal` -> `.metallib` at build time so `MTLCompilerService` runtime compilation isn't even needed for custom MSL shaders.

---

## Primary-Source URLs
* **Apple Developer Docs & WWDC Sessions:**
  * WWDC24 10161 (*Deploy machine learning and AI models on-device with Core ML*): https://developer.apple.com/videos/play/wwdc2024/10161/
  * WWDC24 10160 (*Bring your machine learning and AI models to Apple silicon*): https://developer.apple.com/videos/play/wwdc2024/10160/
  * WWDC25 262 (*Combine Metal 4 machine learning and graphics*) & Metal Docs: https://developer.apple.com/videos/play/wwdc2025/262/ | https://developer.apple.com/documentation/Metal
  * Apple Machine Learning Research — *Deploying Transformers on the Apple Neural Engine*: https://machinelearning.apple.com/research/neural-engine-transformers
  * Apple Machine Learning Research — *On Device Llama 3.1 with Core ML*: https://machinelearning.apple.com/research/llama-coreml
  * Core ML Tools Optimization Guides (`coremltools`): https://apple.github.io/coremltools/docs-guides/source/
* **FluidAudio, ANEMLL & Anemone:**
  * `FluidInference/FluidAudio` & Benchmarks: https://github.com/FluidInference/FluidAudio | https://github.com/FluidInference/FluidAudio/blob/main/Documentation/Benchmarks.md | https://www.fluidinference.com/
  * `Anemll/Anemll` & `anemll-bench` & Hugging Face Qwen3 Models: https://github.com/Anemll/Anemll | https://github.com/Anemll/anemll-bench | https://huggingface.co/anemll/anemll-Qwen3-1.7B-LUT6-ctx100 | https://huggingface.co/anemll/anemll-Qwen-Qwen3-1.7B-ctx2048_0.3.5
  * Dhruv Vakharwala — *Anemone: LLM Inference on the Apple Neural Engine, With a GPU Drafter, Exact Output and Half the Energy*: https://www.dhruvvakharwala.dev/blog/anemone-llm-inference-apple-neural-engine
* **Reverse-Engineered / Direct ANE:**
  * `maderix/ANE` & *Inside the M4 Apple Neural Engine* (Parts 1–3): https://github.com/maderix/ANE | https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-part-1 | https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-part-2 | https://maderix.substack.com/p/inside-the-m4-apple-neural-engine-part-3
  * `mechramc/Orion` & Paper (`arXiv:2603.06728`): https://github.com/mechramc/Orion | https://arxiv.org/abs/2603.06728
* **Local System Sources Verified Directly (macOS 26.6.2 Build 25G83, M4):**
  * `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/CoreML.framework/Headers/{MLState.h,MLModel+MLState.h,MLModelConfiguration.h,MLOptimizationHints.h,MLSpecializationStrategy.h,MLComputePlan.h,MLModelAsset.h,MLMultiArray.h,MLPredictionOptions.h}`
  * `/System/Library/Sandbox/Profiles/{application.sb,appsandbox-common.sb,system.sb,container.sb,com.apple.aned.sb,com.apple.aneuserd.sb,com.apple.ANECompilerService.sb,com.apple.mtlcompilerservice.sb,com.apple.CoreMLModelSecurityService.sb}`
