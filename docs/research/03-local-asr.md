# Local Speech-to-Text (ASR) Models & Rust Inference Runtimes (2025–2026)

## Executive Summary (Apple Silicon + Rust Dictation)
- **Best Accuracy + Speed Overall (5–15s utterances):** **NVIDIA Parakeet TDT 0.6B v2** (English, **6.05% Open ASR avg WER**) or **v3** (25 European languages, **6.34% EN WER**). On Apple Silicon (M2–M4), quantized ONNX (`transcribe-rs` / `parakeet-rs` / `sherpa-onnx` on CPU/CoreML) or native CoreML/ANE (`FluidAudio` via Swift FFI) finishes a 10s clip in **~30–100 ms** (~100×–300× real-time) in ~0.7–1.5 GB RAM—dramatically outpacing Whisper on both WER and speed.
- **Best True Low-Latency Streaming (Bounded TTFT):** **Moonshine v2 Streaming** (`moonshine-streaming-small` 123M / `medium` 245M, arXiv:2602.12241, **6.65% WER** at ~258 ms TTFT) for ultra-lightweight edge streaming, or **Kyutai STT 1B** (`kyutai/stt-1b-en_fr`, 500 ms delay, native Rust/Candle via `moshi`, built-in semantic VAD) for conversational agents.
- **Best Broad Multilingual (99+ langs) or Translation:** **Whisper `large-v3-turbo`** (809M, **~7.75% EN WER**, ~550–780 MB RAM at `Q5_0`, ~60–80 ms/sec audio on M4 via `whisper-rs` Metal/CoreML). For English-only Whisper pipelines, **`distil-large-v3.5`** (756M, **~7.21% WER**, ~1.5× faster than Turbo).
- **Best Zero-Bundle Native macOS 26 Option:** **Apple `SpeechAnalyzer` (`SpeechTranscriber` / `DictationTranscriber`)** (~70–100× real-time on M4, zero app binary bloat), but accuracy trails Parakeet/Whisper-large (**14.0% WER** on `earnings22` vs **11.7%** for Parakeet v2) and **`AnalysisContext.contextualStrings` only hooks into `DictationTranscriber`**, silently no-oping on `SpeechTranscriber`.
- **Best Native Hotword / Custom Vocabulary Biasing on Apple Silicon:**
  1. **Swift FFI → `FluidAudio`** (`CustomVocabularyContext` dual-encoder Parakeet TDT 0.6B + Parakeet 110M CTC Keyword Spotter — batch mode only, supports phonetic aliases).
  2. **Apple `DictationTranscriber`** (`AnalysisContext.contextualStrings`, ≤100 short terms; or `SFSpeechLanguageModel`).
  3. **`whisper-rs` `initial_prompt`** (works well for 5–15s single-chunk dictation, but capped at 224 tokens, forgets after 30s, and risks hallucinations).
  4. **`sherpa-onnx` `modified_beam_search` + `hotwords_file`** (requires `bpe.vocab`; currently has known stability caveats with TDT vs rock-solid `greedy_search`).

---

## 1. Master Model Comparison (2025–2026)

*Metrics: Open ASR Leaderboard English average WER where available (lower is better). RTFx = audio seconds per 1 compute second (higher is faster); RTF = compute/audio (lower is faster). Latency estimates for 5–15s utterances on Apple Silicon (M2–M4) unless noted.*

| Model | Params / Langs | WER (Benchmark) | Apple Silicon Speed (5–15s clip) | Footprint (Disk / Active RAM) | Streaming Mode | Native Hotword / Vocab Biasing |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Parakeet TDT 0.6B v2** (`nvidia/parakeet-tdt-0.6b-v2`) | ~618M / EN | **6.05%** Open ASR avg (LS-other 3.19%) | **110×–300× RT** (~30–100 ms; 359× SF on M4 via Argmax CoreML) | INT8: ~650 MB / ~1.0–1.3 GB; FP16: ~1.3 GB / ~2.0 GB | Offline / VAD-chunked (up to 24m single pass); streaming sibling: **Parakeet Realtime EOU 120M** (80–160 ms) | **Yes (runtime-dependent):** NeMo GPU-PB (`boosting_tree`), FluidAudio CTC spotter (`CustomVocabularyContext`), `sherpa-onnx` `modified_beam_search` (caveats w/ TDT) |
| **Parakeet TDT 0.6B v3** (`nvidia/parakeet-tdt-0.6b-v3`) | ~618M / 25 EU langs (auto-LID) | **6.34%** Open ASR EN avg | **110×–300× RT** (~30–100 ms on M2–M4 Pro) | INT8: ~650 MB / ~1.0–1.3 GB; FP16: ~1.3 GB / ~2.0 GB | Offline / VAD-chunked (up to 24m full attention); FluidAudio chunked streaming (320/640 ms) | Same as v2 (note: phrases must match model capitalization/PnC) |
| **Whisper large-v3-turbo** (`openai/whisper-large-v3-turbo`) | 809M / 99 langs | **~7.75%** Open ASR avg (7.30% short-form OOD) | **5×–15× RT** (~0.5–1.5s for 10s clip via `whisper.cpp` Metal/CoreML `Q5_0`; 60–80 ms/s on M4 Max) | `Q5_0`: ~550–780 MB; FP16: ~1.6 GB | Chunked / VAD (30s fixed window; full-encoder attention) | **Prompt-based only:** `initial_prompt` (hard 224-token cap; applies only to first 30s chunk; hallucination risk) |
| **Distil-Whisper large-v3.5** (`distil-whisper/distil-large-v3.5`) | 756M / EN | **~7.21%** Open ASR avg (7.08% short-form OOD; 11.39% long-form) | **~1.46× faster than Turbo** (~8×–22× RT; ~0.4–1.0s for 10s clip) | `Q5_0`: ~500 MB; FP16: ~1.5 GB | Chunked / VAD (also usable as speculative draft for `large-v3`) | Same `initial_prompt` caveats as Whisper |
| **Moonshine v1** (`tiny` / `base`) | 27M / 61M / EN | Beats `whisper-tiny.en` / `base.en` | **~5× less compute than Whisper** on short clips (~50–150 ms CPU) | ~50–120 MB INT8 / ~150–300 MB RAM | Non-streaming variable-length (no 30s padding) | None natively (decoder prompt hacks not standard) |
| **Moonshine v2 Streaming** (`tiny` / `small` / `medium`, arXiv:2602.12241) | 34M / 123M / 245M / EN | **12.00% / 7.84% / 6.65%** Open ASR avg | **Bounded TTFT:** ~50 ms (tiny), ~148 ms (small), ~258 ms (medium) | ~40–260 MB (`q8_0`) / ~150–600 MB RAM | **True streaming:** Ergodic sliding-window encoder (50 Hz waveform frontend, no abs pos embeddings) | None natively |
| **SenseVoiceSmall** (`FunAudioLLM/SenseVoiceSmall`) | 234M / ZH, YUE, EN, JA, KO (+ LID/SER/AED) | **3.13%–3.45%** LS test-clean; SOTA ZH/YUE | **~70 ms per 10s audio** (GPU/ANE); ~20× RT on CPU (~500 ms for 10s) | INT8 ONNX: ~230 MB / ~570–730 MB active RAM | Non-autoregressive single-pass (SAN-M + CTC); pair w/ FSMN-VAD for live segments | **No native runtime hotwords** (requires FunASR fine-tuning) |
| **Canary-1B-v2** (`nvidia/canary-1b-v2`) | ~1B / 25 EU langs (ASR + AST) | **7.15%** Open ASR EN avg; 8.40% FLEURS-25 | **~7.5× RTFx** (significantly slower than Parakeet TDT due to AR Transformer decoder) | ~1.0–2.0 GB | Offline / chunked | NeMo prompt/decoder biasing (no fast TDT path) |
| **Canary-Qwen-2.5B** (`nvidia/canary-qwen-2.5b`) | 2.5B / EN (SALM) | **5.63%** Open ASR avg (#1 SOTA English) | GPU RTFx ~418 (batched); heavy on local Mac CPU/RAM (~3–5 GB FP16/Q4) | ~1.5–5.0 GB | Offline / chunked | **LLM promptable** (Qwen decoder natively accepts contextual/domain prompts) |
| **Kyutai STT** (`stt-1b-en_fr` / `stt-2.6b-en`) | 1B (EN/FR) / 2.6B (EN) | `2.6b`: **~6.4%** WER (competitive w/ offline) | Real-time streaming on Apple Silicon via Candle Metal / MLX (`Q4`/`Q8`) | 1B: ~0.7–2 GB; 2.6B: ~1.8–5 GB | **True streaming:** Delayed Streams Modeling (DSM) + Mimi 12.5 Hz codec; **0.5s** delay (`1B` w/ semantic VAD) or **2.5s** (`2.6B`) | None natively (decoder-only LM without built-in hotword FST) |
| **Kyutai Hibiki** (`kyutai/hibiki-2b`) | ~2B / FR/ES/DE/PT → EN | Simultaneous S2ST / S2TT | Real-time streaming (12.5 Hz Mimi codec; Rust/Candle & MLX) | ~1.5–4 GB | **True streaming** simultaneous translation | None |
| **Apple macOS 26 `SpeechAnalyzer`** (`SpeechTranscriber` / `DictationTranscriber`) | Proprietary on-device (ANE) / Apple locales | **14.0%** WER on `earnings22` (between `whisper-base.en` 15.2% & `small.en` 12.8%; Parakeet v2 is 11.7%) | **70×–100×+ RT** on M4 (~100–150 ms for 10s); instant progressive streaming | **0 MB in app bundle** (OS-managed via `AssetInventory`) | **True streaming** (`progressiveLongDictation`: fast volatile tokens + finalized revisions) | **`DictationTranscriber`:** `AnalysisContext.contextualStrings` (≤100 short 1–2 word hints) & `SFSpeechLanguageModel`. **`SpeechTranscriber`:** `contextualStrings` is a **known no-op** |

---

## 2. Key Model Deep Dives & Gotchas

### NVIDIA Parakeet TDT 0.6B (v2 & v3)
- **Architecture:** XL FastConformer encoder + Token-and-Duration Transducer (TDT) decoder. TDT predicts both token and frame duration skip, eliminating most blank emissions and giving huge speedups over RNN-T and autoregressive Transformers.
- **v2 vs v3:** `v2` is English-only (6.05% WER); `v3` expands to 25 European languages with automatic LID (6.34% EN WER). Both include native punctuation, capitalization, word-level timestamps, and single-pass audio up to 24 minutes.
- **Streaming:** Base 0.6B TDT models are offline/chunked. For true sub-200 ms streaming, NVIDIA provides **Parakeet Realtime EOU 120M** (emits an End-of-Utterance token at 80–160 ms chunks), and FluidAudio exports chunked-attention CoreML variants (320 ms / 640 ms lookahead).
- **Custom Vocabulary:** In NeMo, GPU-PB (`boosting_tree`) performs shallow-fusion prefix-tree boosting (terms must be pre-capitalized to match PnC). On macOS, **FluidAudio** implements NeMo's CTC Word Spotter by running a lightweight **Parakeet 110M CTC encoder** alongside TDT 0.6B at aligned 40 ms frames (`CustomVocabularyContext`, with alias arrays like `macOS` ← `["Mac OS", "Macos"]`)—batch mode only.

### Moonshine v1 & v2 Streaming (Useful Sensors)
- **v1 (`arXiv:2410.15608`):** Variable-length RoPE encoder-decoder; eliminates Whisper's mandatory 30s zero-padding, giving ~5× compute savings on short 5–10s dictation utterances.
- **v2 (`arXiv:2602.12241`, Feb 2026):** Introduces an **ergodic streaming encoder** with bounded sliding-window self-attention (no absolute positional embeddings in the encoder; positional info injected by a downstream adapter before a causal decoder) + 50 Hz raw-waveform frontend (no mel-spectrogram). Achieves **6.65% Open ASR WER** at just 245M params (`moonshine-streaming-medium`) with bounded ~258 ms TTFT independent of utterance length.

### Whisper `large-v3-turbo` & `distil-large-v3.5`
- **Trade-offs:** `large-v3-turbo` prunes the decoder from 32→4 layers (809M params, keeps 99-language support; 7.75% Open ASR avg WER). `distil-large-v3.5` (756M, English-only) is ~1.46× faster and slightly more accurate on short-form (<30s) speech (7.08% vs 7.30% OOD), though ~1.1% worse on long-form.
- **`initial_prompt` Biasing Limits:** Hard-capped at **224 tokens** (half of the 448-token decoder context). Only applies to the first 30s window unless manually re-injected per chunk. Dumping raw comma-separated jargon triggers hallucinations/loops; natural prose sentences work best.

### Kyutai STT & Hibiki
- **Delayed Streams Modeling (DSM):** Decoder-only Transformer consuming **Mimi** neural audio codec frames (12.5 Hz) and emitting aligned text tokens with fixed structural delay (`stt-1b-en_fr`: 0.5s delay + built-in **semantic VAD** predicting sentence completion rather than silence; `stt-2.6b-en`: 2.5s delay, ~6.4% WER).
- **Rust-Native:** Official production runtime (`kyutai-labs/moshi`) is written in **Rust using `candle`** (with CUDA & Metal support, plus MLX ports).

### Apple macOS 26 `SpeechAnalyzer` / `SpeechTranscriber`
- Replaces legacy `SFSpeechRecognizer` with a modular Swift concurrency pipeline (`SpeechAnalyzer` + `SpeechTranscriber` / `DictationTranscriber` / `SpeechDetector`) backed by OS-managed `AssetInventory` models running on ANE.
- **Critical Caveat:** Per Argmax benchmarks on M4 Mac mini (`earnings22`), `SpeechTranscriber` hits **14.0% WER at 70× Speed Factor**—faster than `whisper-small.en` (12.8% WER, 35× SF) but well behind `parakeet-v2` (11.7% WER, 359× SF). Furthermore, **`AnalysisContext.contextualStrings` is wired to `DictationTranscriber`**, not `SpeechTranscriber`.

---

## 3. Rust-Callable Inference Runtimes on Apple Silicon

| Runtime / Crate | Repo / Crate | Hardware Backends (macOS) | Supported ASR Models | Hotwords / Streaming | Production Trade-offs & Apple Silicon Gotchas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`transcribe-rs`** | `cjpais/transcribe-rs` (crates.io) | ONNX (`ort`: CPU, `ort-coreml`, WebGPU) + `whisper.cpp` (Metal) | Parakeet, Canary, Moonshine, SenseVoice, GigaAM, Cohere, Whisper | Chunked/offline (`SpeechModel` trait); Whisper `initial_prompt` | **Best batteries-included multi-engine Rust crate** (powers Handy). Unified trait lets you hot-swap Parakeet/Moonshine/Whisper/SenseVoice cleanly. |
| **`parakeet-rs`** | `altunenes/parakeet-rs` (crates.io) | `ort` (CPU, `ort-coreml`) + pure-Rust `burn` backend | Parakeet (TDT, CTC, Unified), Nemotron, diarization | Word/token timestamps; chunked/streaming variants | Specialized, very fast Rust Parakeet wrapper (~150–300× RT on M2–M4 Pro; ~16 ms on short dictation clips). |
| **`whisper-rs`** | `tazz4843/whisper-rs` (Codeberg / crates.io) | `whisper.cpp`: **Metal** (GPU) + **CoreML** (encoder on ANE/GPU) + Accelerate CPU | All GGML Whisper models (`large-v3-turbo`, `distil-large-v3.5`, quant `Q5_0`/`Q8_0`) | `initial_prompt`; VAD/sliding-window streaming | Mature, battle-tested C++ FFI. CoreML encoder cuts TTFT on M-series, but requires shipping `.mlmodelc` alongside `.bin` weights. |
| **`sherpa-onnx`** *(official)* | `k2-fsa/sherpa-onnx` (`sherpa-onnx` on crates.io; **replaces deprecated `sherpa-rs`**) | ONNX Runtime CPU + CoreML EP | Parakeet TDT (`nemo_transducer`), SenseVoice, Whisper, Moonshine, Zipformer, FireRedASR, VAD | **Native hotwords** (`modified_beam_search` + `bpe.vocab`); online streaming Zipformer + VAD-chunked offline | Official upstream Rust bindings supersede `thewh1teagle/sherpa-rs`. Broadest model + VAD + diarization toolkit. Caveat: `modified_beam_search` hotwords with Parakeet TDT can suffer empty/hallucinated outputs compared to `greedy_search`. |
| **`ort`** | `pykeio/ort` (crates.io) | CPU (Accelerate/NEON) + `CoreMLExecutionProvider` (MLProgram -> ANE/GPU) | Any ONNX ASR model (custom pipelines) | DIY decoder loop (full control over beam search / FST hotwords) | **Major CoreML EP Trap:** Variable-length audio causes dynamic shapes → CoreML EP recompiles, partitions graphs, and silently falls back to CPU (`VerifyEachNodeIsAssignedToAnEp`). Fix by padding to fixed shapes (`onlyAllowStaticInputShapes` + `MLProgram`) or running INT8 on multi-threaded Apple Silicon CPU (often faster & simpler for 5–15s clips). |
| **`candle`** | `huggingface/candle` (`candle-core`, `candle-transformers`) | Pure Rust CPU (Accelerate) + native **Metal** backend | Whisper, **Kyutai STT / Moshi / Hibiki** (`kyutai-labs/moshi`) | Native streaming for Kyutai DSM; no CoreML/ANE | Zero C++/ONNX dependencies, single-binary Rust. No ANE access (Metal GPU only); lacks official Parakeet TDT implementation. |
| **`mlx-rs`** | `oxideai/mlx-rs` (crates.io) | Native Apple **MLX** (Metal GPU + Unified Memory, lazy eval) | Whisper (e.g. `vona-mlx-whisper`), community audio ports (`rMLX`) | Matches MLX models; fewer turnkey Rust ASR crates than Python `mlx-audio`/`parakeet-mlx` | Great raw Apple Silicon GPU throughput & unified memory efficiency, but Rust ASR ecosystem is thinner than Python MLX or `ort`/`transcribe-rs`. |
| **Swift FFI → `FluidAudio` / `SpeechAnalyzer`** | `FluidInference/FluidAudio` (SwiftPM); Apple `Speech` framework; `speech` crate (`v0.9+`) | Native **CoreML on ANE** (lowest power/thermals, highest RTF) | Parakeet TDT v2/v3, Parakeet EOU, CTC spotter (`FluidAudio`); Apple `SpeechTranscriber` / `DictationTranscriber` | **True ANE streaming** + **FluidAudio CTC custom vocab** + **Apple `contextualStrings`** | Best ANE efficiency & vocabulary biasing on macOS. Bridge to Rust via thin Swift static library exporting C ABI (`@_cdecl`), `swift-bridge`, or `uniffi`. Requires bridging Swift `async/await` & macOS 26 availability checks for `SpeechAnalyzer`. |

---

## 4. Architectural Guidance for a Local Dictation Engine (Rust + macOS)
1. **Default Cross-Platform Pure-Rust Engine:** Use **`transcribe-rs`** (or **`parakeet-rs`** / **`ort`** directly) running **`nvidia/parakeet-tdt-0.6b-v2` (EN)** or **`v3` (multilingual)** in **INT8 ONNX on Apple Silicon CPU** (or statically padded CoreML EP). Avoid unpadded dynamic-shape CoreML EP in `ort`. Pair with **`whisper-rs`** (`large-v3-turbo` `Q5_0` Metal) only if 99-language coverage is required.
2. **Lowest-Latency Live Streaming UI:** Run **`moonshine-streaming-small` or `medium`** (via `ort`/ONNX) for sub-250 ms live interim tokens, optionally finalizing with Parakeet TDT or FluidAudio on end-of-utterance.
3. **macOS-First Maximum ANE Speed + Custom Vocabulary:** Expose a thin Swift C-ABI (`@_cdecl`) bridge to **`FluidAudio`** (Parakeet TDT v3 CoreML + 110M CTC Keyword Spotter for `CustomVocabularyContext`), with optional zero-download fallback to macOS 26 **`DictationTranscriber`** (not `SpeechTranscriber`, if `contextualStrings` is needed).

---

## 5. Primary Source URLs

### Leaderboards, Papers & Benchmarks
- **Hugging Face Open ASR Leaderboard:** https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- **Moonshine v1 Paper (arXiv:2410.15608):** https://arxiv.org/abs/2410.15608
- **Moonshine v2 Streaming Paper (arXiv:2602.12241):** https://arxiv.org/abs/2602.12241
- **Argmax Benchmark (Apple SpeechAnalyzer vs WhisperKit vs Parakeet v2 on M4):** https://www.argmaxinc.com/blog/apple-and-argmax
- **Kyutai STT / Delayed Streams Modeling:** https://kyutai.org/next/stt

### Model Cards & Official Docs
- **NVIDIA Parakeet TDT 0.6B v2:** https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2
- **NVIDIA Parakeet TDT 0.6B v3:** https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- **NVIDIA Canary-1B-v2:** https://huggingface.co/nvidia/canary-1b-v2
- **NVIDIA Canary-Qwen-2.5B:** https://huggingface.co/nvidia/canary-qwen-2.5b
- **NVIDIA NeMo ASR Phrase Boosting (GPU-PB / NGPU-LM):** https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_language_modeling_and_customization.html
- **OpenAI Whisper large-v3-turbo:** https://huggingface.co/openai/whisper-large-v3-turbo
- **Distil-Whisper large-v3.5:** https://huggingface.co/distil-whisper/distil-large-v3.5
- **Useful Sensors / Moonshine GitHub & HF:** https://github.com/moonshine-ai/moonshine | https://huggingface.co/UsefulSensors
- **FunAudioLLM SenseVoiceSmall:** https://huggingface.co/FunAudioLLM/SenseVoiceSmall | https://github.com/FunAudioLLM/SenseVoice
- **Kyutai STT & Hibiki:** https://huggingface.co/kyutai/stt-1b-en_fr | https://huggingface.co/kyutai/stt-2.6b-en | https://github.com/kyutai-labs/delayed-streams-modeling | https://github.com/kyutai-labs/hibiki
- **Apple SpeechAnalyzer & AnalysisContext Docs:** https://developer.apple.com/documentation/speech/speechanalyzer | https://developer.apple.com/documentation/speech/speechtranscriber

### Rust Crates & Swift/CoreML Runtimes
- **`transcribe-rs`:** https://github.com/cjpais/transcribe-rs | https://crates.io/crates/transcribe-rs
- **`parakeet-rs`:** https://github.com/altunenes/parakeet-rs | https://crates.io/crates/parakeet-rs
- **`whisper-rs`:** https://crates.io/crates/whisper-rs | https://github.com/ggerganov/whisper.cpp
- **`sherpa-onnx` (official Rust crate) & deprecated `sherpa-rs`:** https://crates.io/crates/sherpa-onnx | https://github.com/k2-fsa/sherpa-onnx | https://github.com/thewh1teagle/sherpa-rs
- **`ort` (ONNX Runtime Rust) & CoreML EP Docs:** https://github.com/pykeio/ort | https://crates.io/crates/ort | https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- **`candle` & `moshi` (Rust/Candle):** https://github.com/huggingface/candle | https://github.com/kyutai-labs/moshi
- **`mlx-rs`:** https://github.com/oxideai/mlx-rs | https://crates.io/crates/mlx-rs
- **`FluidAudio` (Swift CoreML Parakeet + CTC Custom Vocab):** https://github.com/FluidInference/FluidAudio | https://huggingface.co/FluidInference
