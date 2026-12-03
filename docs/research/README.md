# owo-speak Research Index

> **Platform Mandate (Locked):** The entire **`owo`** product line targets **M-series Apple Silicon (`aarch64-apple-darwin`, macOS 15/26+) ONLY**. Zero cross-platform abstractions (`cpal`, `arboard`, `enigo`, Tauri/Electron, ONNX CPU fallbacks, x86_64, Linux, Windows).

Fourteen primary-source technical reports (10 foundational + 4 M-series Apple Silicon hardware deep dives) evaluating how to build a 100% local, open-source, provably safe Wispr Flow replacement exploiting Apple Silicon's **CPU (NEON/AMX/vDSP) + Apple Neural Engine (CoreML ANE) + Metal GPU (hand-rolled MSL)** in heterogeneous parallelism over Unified Memory.

## Core Platform & Hardware Deep Dives (M-Series Only)

| # | Track | Report | Key Takeaways |
|---|---|---|---|
| 11 | M-Series Native Audio, DSP & macOS 26 Shell | [11-apple-silicon-native-stack.md](./11-apple-silicon-native-stack.md) | Direct `objc2-core-audio` AUHAL (`kAudioDevicePropertyIOThreadOSWorkgroup`, AirPods A2DP protection, `mHostTime`), `vDSP` + `BNNSGraph` (`_v2` ABI link-names!), `NSGlassEffectView` Liquid Glass + 120 Hz `CAMetalDisplayLink`, `libxpc` Team-ID auth; **~2–6 MB binary / ~8–22 MB idle RAM / ~0.01–0.05 W idle** |
| 12 | Hand-Rolled Metal Shaders & Metal 4 | [12-metal-gpu-msl.md](./12-metal-gpu-msl.md) | Metal 3.2 baseline (M1–M4) + optional Metal 4 (`MTLTensor`/`mpp::tensor_ops`) fast path for M5 `Apple10`; zero-copy `StorageModeShared` & `IOSurface`; high-ROI MSL shaders (Q4/Q8 GEMV, fused decode ops, GQA SDPA, PLD batch verify, 120 Hz SDF pill); `build.rs` `.metallib` + Xcode 26 `MetalToolchain` check |
| 13 | Custom Pure-Rust + MSL `Qwen3` Engine | [13-custom-rust-metal-engine.md](./13-custom-rust-metal-engine.md) | **11 MSL kernels** (~1,150–1,450 LOC) + Rust host = **~2,850–3,850 LOC total** (MLX-layout 4-bit `safetensors`); beats `llama.cpp` by 15–35% on 0.6B (145 vs 336 dispatches/tok); eliminates C++ `llama.cpp` GGUF CVEs (CVE-2026-27940/33298); build behind `CleanupBackend` trait (v0.x prototype → v1.0 crown jewel) |
| 14 | Apple Neural Engine (ANE) & Sandbox Proof | [14-apple-ane-deep-dive.md](./14-apple-ane-deep-dive.md) | Verified directly on macOS 26.6.2 Seatbelt profiles: zero-network App-Sandboxed XPC has **full ANE + Metal access**; catch `com.apple.aned.read-only` path restriction; heterogeneous **Parakeet on ANE + Qwen3 on Metal GPU** destroys homogeneous ANE; skip private `_ANEClient` |
| 15 | Core Audio Process Taps (Meeting Mode) | [15-coreaudio-meeting-tap.md](./15-coreaudio-meeting-tap.md) | Zero Screen Recording permission (`kTCCServiceAudioCapture` only), dual-channel `Ch0 (Me)` + `Ch1 (Others)` synced by `mHostTime`, Seatbelt-verified `xpc_shmem` zero-copy ring to zero-net `owo-core.xpc`, 1 shared Parakeet ANE instance (<1.8% duty cycle) + optional Sortformer diarizer |

## Foundational Product, UX, Security & Evaluation Reports

| # | Track | Report | Key Takeaways |
|---|---|---|---|
| 1 | Wispr Flow Teardown & Privacy | [01-wispr-flow-analysis.md](./01-wispr-flow-analysis.md) | 6 UX pillars, p99 < 700 ms cloud budget, Canto-2 Entity-GRPO, 2025 screenshot/ban incident, opt-in-by-default training, Electron overhead |
| 2 | Open-Source & Local Prior Art | [02-prior-art.md](./02-prior-art.md) | Handy, VoiceInk, Whispering, OpenWhispr, Hex v2, Voxtype, Hyprwhspr, Superwhisper (`s1-mini`), Spokenly; 6 clear open gaps |
| 3 | Local ASR Models & Runtimes | [03-local-asr.md](./03-local-asr.md) | Parakeet TDT 0.6B v2/v3 (6.05% WER, 110–359× RT), FluidAudio CoreML ANE + 110M CTC spotter, Moonshine v2, Whisper-turbo, Apple `SpeechAnalyzer` gotchas |
| 4 | Local LLM Cleanup Agent | [04-local-llm-agent.md](./04-local-llm-agent.md) | `superwhisper/s1-mini` & `Qwen3-0.6B/1.7B` LoRA, KV prefix caching, Prompt Lookup Decoding (2.5–4× lossless speedup, 0 RAM), 7-layer anti-chatbot defense |
| 5 | Rust + Assembly / SIMD Audio DSP | [05-rust-audio-simd.md](./05-rust-audio-simd.md) | Skip inline `asm!`; 31-tap 3:1 FIR (0.31 ms delay) via `vDSP_desamp`/NEON; `rtrb` 500 ms pre-roll; `earshot` pure-Rust VAD (~10 µs); AirPods HFP trap |
| 6 | OS Integration (macOS Primary) | [06-os-integration.md](./06-os-integration.md) | `objc2` stack, `CGEventTap` `Fn`/Globe gotchas, screenshot-free `AXUIElement` context, layout-aware transient `NSPasteboard`+Cmd+V, native `NSPanel` HUD |
| 7 | Smart Dictation UX & Context | [07-dictation-ux-context.md](./07-dictation-ux-context.md) | Dual-layer personal dictionary (FluidAudio CTC spotter + Double Metaphone/SymSpell phonetic RAG), local code/symbol indexing, two-phase sentinel snippets, Command Mode, per-app profiles |
| 8 | Security, Privacy & Zero-Trust | [08-security-privacy.md](./08-security-privacy.md) | 3-process privilege split (`owo-ui` + App-Sandboxed zero-network `owo-core.xpc` + ephemeral `owo-fetch`), `cargo-deny`/`cargo-auditable`/SLSA, `zeroize`/`mlock`, indirect prompt-injection defense |
| 9 | Eval Harness & Wispr-Parity Benchmarks | [09-evaluation-benchmarking.md](./09-evaluation-benchmarking.md) | Dual-layer eval suite (Text + Audio), ZER/AMEND/B-WER/False-Slip, 3 zero-tolerance safety gates (Anti-Chatbot, Silence Hallucination, Prompt Injection), 60-min Apple Silicon soak test |
| 10 | Systems Architecture, 16 GB Budget & Roadmap | [10-systems-architecture.md](./10-systems-architecture.md) | 1.5–2.0 GB active / ~60 MB idle 3-state RAM lifecycle, <275 ms release-to-paste streaming pipeline, Cargo workspace crate layout, OSI model license audit |
