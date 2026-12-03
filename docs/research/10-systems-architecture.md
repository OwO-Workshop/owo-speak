# Systems Architecture, Memory/Latency Budget, Streaming Pipeline & Open-Source Licensing Report: Local-AI Rust Wispr Flow Clone

---

## 1. Unified Memory & Latency Budgeting on 16 GB Apple Silicon

### 1.1 Hard Constraints on a 16 GB Mac Running Chrome + IDE
On Apple Silicon (`MTLDevice.hasUnifiedMemory == true`), CPU, GPU, and Neural Engine share one physical pool, but macOS enforces a GPU working-set soft ceiling (`MTLDevice.recommendedMaxWorkingSetSize`) at **~65–75% of physical RAM** (~10.6–12.0 GB on a 16 GB Mac) to keep the kernel, WindowServer, and CPU pages responsive.

* **Baseline background load (Chrome + IDE + macOS):** macOS + WindowServer (~3.0–3.5 GB) + Chrome (~3.5–5.0 GB) + VS Code/Xcode/JetBrains (~2.5–4.0 GB) = **~9.5–12.5 GB active/wired/compressed**.
* **Safe resident budget for a background dictation daemon:** **≤ 1.5 GB ideal, ≤ 2.5 GB hard ceiling**. Exceeding this forces macOS memory compression and NVMe swap thrashing, spiking tail latency from ~250 ms to >2 s.
* **Memory-bandwidth physics (decode bottleneck):** Autoregressive LLM token generation (`tg`) is memory-bandwidth bound: $\text{tok/s} \approx \frac{0.75 \times \text{BW}_{\text{peak}}}{\text{ModelSize}_{\text{GB}}}$.
  * **Base M1:** 68.25 GB/s peak (~51 GB/s effective)
  * **Base M2 / M3:** 100 GB/s peak (~75 GB/s effective)
  * **Base M4:** 120 GB/s peak (~90 GB/s effective)
  * **M1/M2 Pro:** 200 GB/s | **M3 Pro:** 150 GB/s | **M4 Pro:** 273 GB/s

### 1.2 Exact Component Footprints (Derived from Primary Configs & Benchmarks)

| Component / Model | Format / Runtime | Disk Size | Peak Runtime RAM | Notes & Exact Math |
| :--- | :--- | :--- | :--- | :--- |
| **Silero VAD v5** | ONNX (`ort`, CPU) | ~2.2 MB | **~15–25 MB** | 32 ms frames (512 samples @ 16 kHz); <1 ms/frame single-threaded |
| **Moonshine Base** (61.5M) | ONNX (`ort`, CPU/CoreML) | ~120–240 MB (int8/fp16) | **~220–350 MB** | RoPE variable-length encoder (no 30s zero-pad); MIT (English) |
| **Parakeet TDT 0.6B v2/v3** | `sherpa-onnx` / `ort` (INT8) | ~640 MB | **~0.9–1.2 GB** | FastConformer + TDT frame-skipping; ~35× RT on Apple CPU |
| **Parakeet TDT 0.6B v2/v3** | CoreML (FP16, ANE/GPU) | ~1.2 GB | **~1.3–1.6 GB** | Up to ~105× RT (FluidAudio); zero CPU contention |
| **Whisper large-v3-turbo** (809M) | `whisper.cpp` (`q5_0`, Metal) | ~574 MB | **~750–820 MB** | 5–9× RT on M1/M2, 10–15× RT on M3/M4; fixed 30s encoder window |
| **Apple `SpeechAnalyzer`** (macOS 26) | System daemon (Swift-only) | System-managed | **~20–40 MB** (app-owned) | Weights live in Apple system service (`AssetInventory`); volatile + final stream |
| **Qwen3-0.6B** | GGUF `Q4_K_M` (`llama.cpp` Metal) | ~400–485 MB | **~620–720 MB** | Weights (~450 MB) + KV (`n_ctx=1024`, Q8_0: **56 MiB**; FP16: **112 MiB**) + compute (~100 MB) |
| **Qwen3-1.7B** | GGUF `Q4_K_M` (`llama.cpp` Metal) | ~1.11–1.28 GB | **~1.35–1.55 GB** | Weights (~1.2 GB) + KV (`n_ctx=1024`, Q8_0: **56 MiB**; FP16: **112 MiB**) + compute (~120 MB) |
| **Apple `FoundationModels`** (macOS 26) | System daemon (Swift-only) | System-managed | **~10–30 MB** (app-owned) | ~3B on-device model managed by OS; 4,096-token context window; `@Generable` |

> **Exact Qwen3 KV-Cache Derivation** (from `Qwen/Qwen3-0.6B` & `Qwen/Qwen3-1.7B` `config.json`): Both share `num_hidden_layers = 28`, `num_key_value_heads = 8` (GQA), `head_dim = 128`.
> $$\text{KV/token (FP16)} = 2 \times 28 \times 8 \times 128 \times 2\text{ B} = 114,688\text{ B} = 112\text{ KiB/tok}$$
> At `n_ctx = 1024` (plenty for ~250-tok cached prompt + ~350-tok raw speech + ~350-tok rewrite): **112 MiB (FP16)** or **~56 MiB (`-ctk q8_0 -ctv q8_0`)**.

### 1.3 Concrete End-to-End Memory & Latency Budget Table (16 GB Base M1–M4)

| Architecture Profile | Stack (VAD + ASR + LLM) | Resident RAM (Active) | Idle RAM (Tiered Sleep) | Post-Release ASR (1–3s tail) | Post-Release LLM (30 tok, prompt-cached + ngram spec) | Total Release-to-Paste | Fits ≤2.5 GB w/ Chrome+IDE? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier A: Ultra-Lean Default (Recommended Cross-Platform)** | Silero VAD + Whisper-turbo `q5_0` (or Parakeet INT8) + Qwen3-0.6B `Q4_K_M` | **1.45–1.95 GB** | **~60 MB** | 40–95 ms | **70–140 ms** (M2–M4) / 110–170 ms (M1) | **140–270 ms** | **Yes (<2.0 GB)** |
| **Tier B: High-Accuracy Local (Default on M2+/Pro)** | Silero VAD + Parakeet TDT 0.6B INT8 + Qwen3-1.7B `Q4_K_M` | **2.30–2.65 GB** | **~60 MB** | 35–85 ms | **135–210 ms** (M2–M4 w/ ngram spec) / 240–340 ms (M1) | **200–330 ms** (M2–M4) | **Borderline on 16 GB** (use idle unload) |
| **Tier C: macOS 26 Native Zero-Footprint** | `SpeechDetector` + `SpeechAnalyzer` + `FoundationModels` | **~60–90 MB** (app RSS) | **~35 MB** | 25–70 ms (volatile→final) | 120–260 ms (OS-managed ~3B) | **175–350 ms** | **Yes (trivial app RSS)** |
| **Tier D: Low-RAM Fallback (8 GB Macs / Heavy Load)** | Silero VAD + Moonshine Base + Rule/SIMD cleanup (or Qwen3-0.6B on-demand) | **~320 MB** (ASR only) / **~980 MB** (+0.6B) | **~45 MB** | 30–60 ms | <1 ms (rules) / 70–140 ms (0.6B) | **45–215 ms** | **Yes (<1.0 GB)** |

*Answer to Q1:* **Yes — staying under 1.5–2.0 GB total resident RAM is cleanly achievable** using Tier A (Silero VAD + Whisper-turbo `q5_0` or Parakeet INT8 + Qwen3-0.6B `Q4_K_M` with Q8_0 KV cache) or Tier C on macOS 26. Tier B (Parakeet + Qwen3-1.7B) sits right at the ~2.4–2.6 GB edge and **requires** tiered idle unloading and memory-pressure eviction on a 16 GB machine running Chrome + IDE.

### 1.4 Resident vs. On-Demand vs. Tiered Idle Unloading Strategy
Pure resident allocation wastes 1.5–2.5 GB during the 95% of the day the user isn't dictating; pure cold loading adds 400–900 ms per keypress. Use a **3-state memory lifecycle** backed by macOS kernel primitives:

1. **State 0 — Active / Warm (`0–90 s` after last dictation):** ASR + LLM weights `mmap`'d and hot; LLM system-prompt KV prefix stays allocated (~1.5–2.0 GB RSS). Zero load delay on hotkey press.
2. **State 1 — Purgeable / Standby (`90 s – 5 min` idle, or `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` `.warning`):**
   * Release LLM KV/compute buffers, call `madvise(addr, len, MADV_DONTNEED)` on `mmap`'d GGUF/ONNX weights (note: Apple Silicon uses **16 KB pages**—align ranges accordingly), and mark Metal buffers `MTLPurgeableState.volatile` via `MTLResource.setPurgeableState(_:)`.
   * Result: macOS immediately reclaims physical RAM without swapping if Chrome/IDE needs it; if RAM is free, pages remain in the unified buffer cache and re-fault in **<50 ms**. Even from cold NVMe SSD (~3–7 GB/s on Apple Silicon), paging in a 450 MB Qwen3-0.6B GGUF takes **~90–160 ms**—which happens **in parallel while the user is speaking** (triggered on `hotkey_down`, hiding 100% of reload latency!).
3. **State 2 — Deep Sleep (`>5 min` idle, or `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` `.critical`):**
   * Drop `llama_context`/`llama_model` and ASR `ort::Session` completely. Resident daemon RSS drops to **~35–60 MB** (audio monitor + menu bar + hotkey tap).
   * On next `hotkey_down`, async loader spawns immediately on a background thread while the user speaks their first 1–3 seconds; cold load (~250–450 ms total for 0.6B + ASR) finishes **before key release**.

---

## 2. Streaming Pipeline Architecture: Beating Wispr Flow (<350 ms Release-to-Paste)

### 2.1 Baseline Target: Wispr Flow
Wispr Flow's cloud pipeline budgets **~500–700 ms** post-speech (**380–550 ms median**, ~600 ms p90): ~200 ms network/WebSocket transit + <200 ms cloud ASR (Canto) + <200 ms cloud LLM rewrite. By eliminating the ~200 ms network round-trip and overlapping both ASR and LLM prefix evaluation with live speech, a local Rust pipeline can consistently hit **150–310 ms p50** and **<350 ms p90**.

### 2.2 Pipeline Architecture (Zero-Lock Real-Time Capture → Overlapping ASR → Speculative Local LLM)

```text
[CoreAudio / cpal RT Callback] (48 kHz f32, NEVER alloc/lock)
       │ lock-free SPSC ringbuf (rtrb)
       ▼
[DSP Worker Thread] (NEON/vDSP 48k→16k FIR resample + SIMD RMS gate + Silero VAD 32ms frames)
       │ speech chunks + pause markers
       ├──────────────────────────────────────────────────────────┐
       ▼                                                          ▼
[Streaming / Progressive ASR Worker]                  [LLM Prefix Pre-Warmer]
  • While speaking: transcribe completed               • Triggered on hotkey_down!
    VAD clauses (pause ≥250ms) OR stream               • Prefills system prompt +
    80–320ms chunks (cache-aware / LocalAgreement)       custom vocab + AX app context
  • On hotkey_up: flush ONLY final 1–3s tail             into KV cache WHILE speaking!
    (~35–90 ms on Parakeet/Whisper-turbo)                        │
       │ final raw transcript (~20–60 tokens)                    ▼
       └───────────────────────► [Fast-Path Gate] ──(clean)──► [OS Paste (<15ms)]
                                       │ (needs edit)
                                       ▼
                     [Single-Pass Local LLM Rewrite]
                      • Prefill ONLY raw transcript delta (15–35 ms)
                      • Qwen3 /no_think mode (disable reasoning!)
                      • llama.cpp --spec-type ngram-simple (2–3.5× lossless speedup, 0 MB RAM)
                      • Decode ~25–40 tokens in 70–160 ms
                                       │
                                       ▼
                     [OS Clipboard + Synthetic Cmd+V / AX Insert] (~15–25 ms)
```

### 2.3 Three High-Leverage Latency Techniques

1. **Overlapping ASR While Speaking (Solves the Long-Utterance Bottleneck):**
   * *Naive batch ASR* waits for `hotkey_up`, then runs 15 s of audio → 500–1500 ms delay.
   * **Strategy A (Best for Parakeet TDT / Whisper-turbo / Moonshine): VAD-Segmented Progressive Commit.** During dictation, whenever Silero VAD detects a natural inter-clause pause (`≥250–320 ms` silence) or a max-window cap (`8–12 s`), dispatch the completed segment to ASR immediately and append it to `committed_transcript`. On `hotkey_up`, only the final trailing 1–3 seconds remain in the tail buffer → **35–90 ms** finish time regardless of whether the user spoke for 3 seconds or 60 seconds.
   * **Strategy B (True Streaming / Live Preview): Cache-Aware Transducer or LocalAgreement-2 / SimulStreaming.** For live overlay captions, run either a cache-aware streaming encoder (e.g., `sherpa-onnx` Zipformer/FastConformer with 160–320 ms chunks, zero recomputation) or UFAL's `LocalAgreement-n` / `SimulStreaming` over a sliding buffer (commit tokens that agree across 2 consecutive passes). On `macOS 26`, `SpeechAnalyzer` natively yields `volatile` and `final` `AsyncSequence` results.
2. **Pre-Warmed Prompt KV Cache + Zero-RAM N-Gram Speculative Decoding (Solves the LLM Bottleneck):**
   * **Pre-warm on `hotkey_down`:** While the user is speaking, capture active app context (bundle ID / window title / focused `AXUIElement` surrounding text), build the system prompt + user dictionary + tone rules (~200–300 tokens), and evaluate it into the `llama.cpp` KV cache (`llama_memory_seq_keep` / prefix slot). By `hotkey_up`, the static+context prefix is **already in KV memory**—post-release prompt eval processes only the 20–60 transcript tokens (**15–35 ms**).
   * **Disable Qwen3 Thinking Mode:** Explicitly pass `enable_thinking=false` (empty `<think>\n\n</think>` prefix in chat template). Leaving Qwen3 thinking enabled adds 100–400 hidden reasoning tokens and destroys the latency budget.
   * **Prompt Lookup / N-Gram Speculative Decoding (`--spec-type ngram-simple`):** Dictation polish copies **80–95%** of words verbatim from the raw transcript (only stripping fillers, fixing punctuation, applying self-corrections). `llama.cpp`'s native n-gram lookup matches trailing tokens against the input transcript and drafts $m=4\text{–}8$ tokens verified in one parallel GPU pass. This delivers **2.0×–3.5× lossless decode speedup** with **0 MB extra RAM**—cutting Qwen3-0.6B 30-token decode to **~70–130 ms** and making even Qwen3-1.7B hit **~135–210 ms** on M2/M3/M4.
   * **Clause-level speculative rewrite:** For multi-sentence dictations (>1 clause committed before release), begin rewriting committed clauses in the background while the user finishes their last sentence.
3. **Deterministic SIMD/Rule Fast-Path Bypass (<1 ms):**
   * Before invoking the LLM, a Rust fast-path classifier checks for filler tokens (`um`, `uh`, `like`, `you know`), repair phrases (`actually`, `wait no`, `scratch that`, `I mean`), formatting commands (`new line`, `bullet point`), and casing/punctuation completeness (Parakeet v2/v3 and Whisper already emit strong punctuation).
   * For short, clean utterances (e.g., `"Sounds good, see you at 3pm."`) in casual apps, bypass the LLM completely → **total release-to-paste drops to ~60–110 ms**.

### 2.4 Concrete Release-to-Paste Latency Breakdown (Target: <350 ms)

| Stage (After `hotkey_up`) | Budget (Tier A: M2–M4) | Budget (Tier A: Base M1) | Key Optimization |
| :--- | :--- | :--- | :--- |
| Audio tail drain + SIMD resample + VAD flush | 10 ms | 12 ms | Lock-free `rtrb` drain; NEON/vDSP FIR |
| ASR final tail decode (1–3 s audio) | 40–80 ms | 60–95 ms | Prior clauses already transcribed during speech |
| LLM prefill (20–60 transcript tokens only) | 15–25 ms | 25–35 ms | System prompt + vocab + AX context pre-warmed on `hotkey_down` |
| LLM decode (25–35 tokens, `/no_think`) | 75–135 ms | 115–175 ms | `Q4_K_M` Metal + `ngram-simple` lookup speculation (2–3×) |
| Clipboard snapshot/paste/restore or `AXUIElement` insert | 15–25 ms | 15–25 ms | Direct `AXSelectedText` where supported; fallback `NSPasteboard` + `CGEvent` Cmd+V |
| **Total Release-to-Paste (LLM Path)** | **155–275 ms** | **227–342 ms** | **Beats Wispr Flow (380–700 ms) by 2×–3×** |
| **Total Release-to-Paste (Fast-Path Bypass)** | **65–115 ms** | **87–132 ms** | **Near-instantaneous feel** |

---

## 3. Rust Workspace Architecture, FFI Strategy & Open-Source Licensing

### 3.1 Clean Cargo Workspace Crate Boundaries
Use a Cargo workspace (`resolver = "2"`) with strict unidirectional dependencies so core DSP/pipeline logic stays 100% pure Rust, testable headless, and cross-platform:

```text
owo-speak/
├── Cargo.toml                  # workspace root (MIT OR Apache-2.0)
├── crates/
│   ├── owo-core/               # Domain types, TranscriptSegment, PipelineEvents, Config, Error types (no I/O)
│   ├── owo-audio-dsp/          # cpal capture, rtrb lock-free SPSC ringbuf, SIMD NEON/vDSP/rubato 48k→16k, RMS/AGC
│   ├── owo-vad/                # VadEngine trait + Silero VAD (ort) + energy/WebRTC fallback
│   ├── owo-asr/                # AsrEngine / StreamingAsr traits + feature-gated backends:
│   │                           #   parakeet-ort (parakeet-rs/ort), whisper-cpp (whisper-rs),
│   │                           #   moonshine-ort, apple-speech (macOS 26 Swift bridge)
│   ├── owo-llm/                # TextRewriter trait + deterministic rule fast-path + feature-gated backends:
│   │                           #   llama-cpp (llama-cpp-2 w/ Metal + ngram-simple + KV prefix),
│   │                           #   apple-fm (macOS 26 FoundationModels Swift bridge), openai-compat (optional BYOK)
│   ├── owo-pipeline/           # State machine (Idle/Recording/Flushing/Rewriting/Pasting), progressive clause commit,
│   │                           #   memory pressure coordinator (State 0/1/2), model downloader + SHA-256 verifier
│   ├── owo-os/                 # OsIntegration trait (global hotkey, active app + AX text context, text injection,
│   │                           #   memory pressure listener, overlay HUD) + macos/linux/windows modules
│   ├── owo-apple-swift/        # TINY optional Swift staticlib bridge (ONLY for macOS 26 Swift-only APIs)
│   ├── owo-eval/               # Offline benchmark & eval harness: WER/CER, filler-removal F1, hallucination rate,
│   │                           #   p50/p95/p99 release-to-paste latency, peak RSS profiler
│   └── owo-app/                # Thin daemon/CLI + native tray/HUD entrypoint wiring traits together
```

**Core Trait Seams:**
* `trait AsrBackend: Send + Sync` — `transcribe_segment(&mut self, pcm_16k: &[f32], prompt: &str) -> Result<Transcript>` plus optional `StreamingAsrSession` (`push_audio`, `poll_partial`, `finalize`).
* `trait CleanupBackend: Send + Sync` — `warm_context(&mut self, ctx: &AppContext) -> Result<()>` (called on `hotkey_down`) + `rewrite(&mut self, raw: &str, ctx: &AppContext) -> Result<String>`.
* `trait OsBridge: Send + Sync` — `register_hotkey`, `focused_context() -> AppContext`, `inject_text(&str)`, `subscribe_memory_pressure(cb)`.

### 3.2 FFI Strategy: Pure Rust + `objc2` + C/C++ vs. Tiny Optional Swift Bridge

| Integration Surface | Recommended FFI Mechanism | Why |
| :--- | :--- | :--- |
| **macOS AppKit / Foundation / Metal / CoreGraphics / AXUIElement / GCD** | **Pure Rust + `objc2`** (`objc2`, `objc2-foundation`, `objc2-app-kit`, `objc2-metal`, `objc2-core-graphics`) + raw C `extern "C"` for `ApplicationServices` (`AXUIElement`) & `libdispatch` (`dispatch_source_create`) | Zero Swift runtime overhead, single `cargo build`, memory-safe Objective-C bindings, MIT/Apache-2.0/Zlib licensed. |
| **ONNX Runtime, `llama.cpp`, `whisper.cpp`** | **Rust C/C++ FFI crates** (`ort`, `llama-cpp-2`, `whisper-rs`, `parakeet-rs`) | Mature C-ABI bindings, Metal/CoreML execution providers compiled via Cargo features, no Python runtime. |
| **macOS 26 `SpeechAnalyzer` & `FoundationModels`** | **Tiny optional Swift staticlib bridge (`@_cdecl`)** gated behind `--features apple-native-26` | **Crucial fact:** Apple designed `SpeechAnalyzer` and `FoundationModels` as **strictly Swift-only** frameworks (Swift concurrency / `AsyncSequence` / value types, **no Objective-C headers or selectors**). `objc2` cannot call them directly. |

**How to keep the Swift bridge clean and optional:**
* Keep `owo-apple-swift` under ~200 LOC of Swift exposing 4–6 flat C-ABI functions via `@_cdecl("owo_speech_start")`, `@_cdecl("owo_fm_rewrite")`, etc. (simpler and lighter than `swift-bridge` codegen when the surface is tiny).
* Compile via `build.rs` invoking `swiftc -emit-library -static` **only** on `target_os = "macos"` when `feature = "apple-native-26"` is enabled, with runtime `@available(macOS 26, *)` guards so the binary still runs cleanly on macOS 14/15 and builds with zero Swift toolchain on Linux/Windows.

### 3.3 Open-Source Licensing Compatibility & Pitfall Audit

#### A. Code & Rust Crate Licenses (Safe for `MIT OR Apache-2.0` Dual-License)
All recommended crates are permissive OSI-approved (zero GPL/AGPL contamination):
* `cpal` (**Apache-2.0**), `rtrb` (**MIT OR Apache-2.0**), `rubato` (**MIT**), `ort` (**MIT OR Apache-2.0**; ONNX Runtime C++ is **MIT**), `llama-cpp-2` (**MIT OR Apache-2.0**; `llama.cpp` is **MIT**), `whisper-rs` (**Unlicense**; `whisper.cpp` is **MIT**), `parakeet-rs` (**MIT OR Apache-2.0**), `transcribe-rs` (**MIT**), `objc2` family (**Zlib OR Apache-2.0 OR MIT**), `sherpa-onnx` (**Apache-2.0** — *note: avoid deprecated `sherpa-rs`, bind `sherpa-onnx` C-API directly or use `ort`/`parakeet-rs`*).
* **Watch out for:** GPL/LGPL audio DSP traps like `fftw` (GPL) or `libsamplerate` (BSD-2-Clause since 0.2.x, previously GPL—verify version if ever used; prefer pure-Rust `rubato` + Apple `Accelerate/vDSP`).

#### B. Model Weight Licenses — Critical Open-Source Pitfalls!

| Model | License | OSI Open Source / Commercial Safe? | Pitfalls & Compliance Requirements |
| :--- | :--- | :--- | :--- |
| **Qwen3-0.6B / 1.7B** (`Qwen/Qwen3-*`) | **Apache-2.0** | **Yes (Gold Standard)** | Explicit patent grant, unrestricted commercial use, redistributable, requires NOTICE/license text. |
| **OpenAI Whisper large-v3-turbo** | **MIT** | **Yes (Gold Standard)** | Fully permissive, minimal attribution. |
| **Silero VAD** | **MIT** | **Yes (Gold Standard)** | Fully permissive. |
| **Moonshine (English & v2 streaming)** | **MIT** | **Yes (English)** | *Pitfall:* Legacy non-English Moonshine checkpoints carried restrictive community terms—pin English/MIT checkpoints only. |
| **NVIDIA Parakeet TDT 0.6B v2 & v3** | **CC-BY-4.0** | **Commercial OK (with caveats)** | Permissive & commercial-friendly, **requires explicit NVIDIA attribution + license link + change notice**. Caveat: CC-BY-4.0 lacks an explicit software patent grant. |
| **NVIDIA Nemotron Speech Streaming 0.6B** | **NVIDIA Open Model License** | **Commercial OK, NOT OSI** | Custom vendor agreement (unlike Parakeet's CC-BY-4.0). Do not bundle; let users opt in. |
| **Google Gemma 2 / 3** | **Gemma Terms of Use** | **NO (Non-OSI Trap!)** | **Avoid as default.** Imposes Acceptable Use Policy (AUP) + mandatory contractual **downstream flow-down** to all users if you distribute derivatives/weights. |
| **Meta Llama 3.2 (1B/3B)** | **Llama 3.2 Community License** | **NO (Non-OSI Trap!)** | **Avoid as default.** 700M MAU ceiling, restrictive AUP, mandatory `"Built with Meta Llama"` UI branding & `"Llama"` prefix naming rules. |

**Distribution Rule for Clean Open-Source Compliance:**
1. License the entire Rust repo **`MIT OR Apache-2.0`**.
2. **Never commit or statically bundle model weights** in the repo or release binaries. Ship a declarative `models.toml` manifest (URL, SHA-256, exact SPDX/license URL, attribution string) that downloads models on first run with explicit license acceptance.
3. Make **100% Apache-2.0 / MIT / CC-BY-4.0** models (`Silero VAD` + `Whisper-turbo` or `Parakeet TDT 0.6B v2/v3` + `Qwen3-0.6B/1.7B`) the default out-of-the-box stack; keep non-OSI models (Gemma/Llama/Nemotron) strictly optional user-supplied GGUF/ONNX paths.

---

## 4. Phased Implementation Roadmap

### Phase 0 — Eval Harness & Measurement Baseline (Week 1)
* Stand up Cargo workspace + `owo-eval` CLI before building UI.
* Curate a 50–100 clip test suite (short commands, 30 s ramblings, heavy filler/self-corrections, code/camelCase identifiers, noisy mic).
* Measure baseline WER/CER, filler-removal F1, p50/p95/p99 release-to-paste latency, and peak RSS (`vmmap` / `proc_pid_rusage`) on a 16 GB Apple Silicon Mac alongside Chrome + IDE.

### Phase 1 — Real-Time Audio, VAD & Progressive Streaming ASR (Weeks 2–3)
* Implement `owo-audio-dsp` (`cpal` + `rtrb` SPSC ringbuf + SIMD 48k→16k resampler) and `owo-vad` (`Silero VAD` via `ort`).
* Implement `owo-asr` with `Parakeet TDT 0.6B INT8` (`ort`/`parakeet-rs`) and `Whisper large-v3-turbo q5_0` (`whisper-rs` Metal).
* Build VAD-segmented progressive clause commit in `owo-pipeline`.
* **Exit Gate:** Release-to-raw-transcript latency **<100 ms p90** on 3 s–45 s utterances; RSS **<1.2 GB**.

### Phase 2 — Sub-200 ms Local LLM Rewrite & Memory Lifecycle (Weeks 4–5)
* Implement `owo-llm` with deterministic rule fast-path + `llama-cpp-2` (Metal) running `Qwen3-0.6B Q4_K_M` (default) and `Qwen3-1.7B Q4_K_M` (high-accuracy).
* Wire **prefix KV pre-warming on `hotkey_down`**, Qwen3 `/no_think` template, Q8_0 KV cache, and `--spec-type ngram-simple` lookup speculative decoding.
* Implement 3-state memory lifecycle (`Active` → `Purgeable/MADV_DONTNEED` → `Deep Sleep`) hooked to `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`.
* **Exit Gate:** End-to-end release-to-text **<300 ms p50 / <350 ms p90**; active RSS **<2.0 GB** (Tier A), idle RSS **<60 MB**.

### Phase 3 — Native macOS OS Integration & Optional macOS 26 Bridge (Weeks 6–7)
* Implement `owo-os` (`objc2` + `AXUIElement` context reader + global push-to-talk hotkey + clipboard-preserving paste / direct AX insertion + minimal HUD overlay).
* Add `owo-apple-swift` behind `--features apple-native-26` bridging `SpeechAnalyzer` + `FoundationModels` for zero-footprint native mode on macOS 26+.
* Build first-run model manager with SHA-256 verification and SPDX/CC-BY-4.0 attribution display.
* **Exit Gate:** Full Wispr-style push-to-talk workflow across Slack, VS Code, Chrome, Terminal; zero clipboard clobbering.

### Phase 4 — Cross-Platform Parity & Custom Dictionary/Personalization (Weeks 8+)
* Add Linux (`evdev`/Wayland portal + `wl-clipboard`/`xdotool`) and Windows (`SendInput`/UI Automation) `OsBridge` backends.
* Add personal vocabulary injection (into both ASR biasing/hotwords and pre-warmed LLM system prompt) and per-app style profiles (code vs. Slack vs. email).

---

## 5. Primary-Source References

* **Apple Unified Memory & Metal:**
  * `MTLDevice.recommendedMaxWorkingSetSize`: https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize
  * `MTLDevice.hasUnifiedMemory`: https://developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory
  * `MTLResource.setPurgeableState(_:)`: https://developer.apple.com/documentation/metal/mtlresource/setpurgeablestate(_:)
  * `DispatchSource.makeMemoryPressureSource`: https://developer.apple.com/documentation/dispatch/dispatchsource/makememorypressuresource(eventmask:queue:)
* **Apple On-Device AI (macOS 26, Swift-Only):**
  * Speech framework (`SpeechAnalyzer` / `SpeechTranscriber`): https://developer.apple.com/documentation/speech/speechanalyzer
  * `FoundationModels` framework: https://developer.apple.com/documentation/foundationmodels
* **Models & Licenses (Primary Model Cards / Agreements):**
  * NVIDIA Parakeet TDT 0.6B v2 (CC-BY-4.0): https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
  * NVIDIA Parakeet TDT 0.6B v3 (CC-BY-4.0): https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
  * NVIDIA Nemotron Speech Streaming 0.6B (NVIDIA Open Model License): https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b | https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
  * OpenAI Whisper large-v3-turbo (MIT): https://huggingface.co/openai/whisper-large-v3-turbo
  * Moonshine ASR (MIT for English/v2): https://github.com/usefulsensors/moonshine | https://arxiv.org/abs/2410.15608
  * Silero VAD (MIT): https://github.com/snakers4/silero-vad
  * Qwen3-0.6B & Qwen3-1.7B (Apache-2.0): https://huggingface.co/Qwen/Qwen3-0.6B | https://huggingface.co/Qwen/Qwen3-1.7B
  * Open Source Initiative (OSI Open Source AI Definition): https://opensource.org/ai/open-source-ai-definition
  * Gemma Terms of Use: https://ai.google.dev/gemma/terms
  * Meta Llama 3.2 Community License: https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE
* **Runtimes, Streaming Algorithms & Rust Crates:**
  * `llama.cpp` (Metal, KV cache, `--spec-type ngram-simple`): https://github.com/ggml-org/llama.cpp
  * `whisper.cpp` (Metal / `q5_0`): https://github.com/ggml-org/whisper.cpp
  * `sherpa-onnx` (Apache-2.0): https://github.com/k2-fsa/sherpa-onnx
  * `whisper_streaming` (LocalAgreement) & `SimulStreaming`: https://github.com/ufal/whisper_streaming | https://github.com/ufal/SimulStreaming
  * Rust FFI & Audio crates: `objc2` (https://github.com/madsmtm/objc2), `ort` (https://crates.io/crates/ort), `llama-cpp-2` (https://crates.io/crates/llama-cpp-2), `whisper-rs` (https://crates.io/crates/whisper-rs), `parakeet-rs` (https://github.com/altunenes/parakeet-rs), `transcribe-rs` (https://github.com/cjpais/transcribe-rs), `cpal` (https://crates.io/crates/cpal), `rtrb` (https://crates.io/crates/rtrb), `rubato` (https://crates.io/crates/rubato), `swift-bridge` (https://github.com/chinedufn/swift-bridge)
  * Wispr Flow latency/architecture context: https://www.baseten.co/blog/ (Wispr Flow serving) & https://wisprflow.ai/
