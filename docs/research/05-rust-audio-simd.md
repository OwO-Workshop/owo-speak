# Rust + Assembly / SIMD Audio Capture & DSP Pipeline for a Sub-50ms Local Dictation Daemon

## Executive Verdict

- **Inline `asm!` (`core::arch::asm!`) buys almost nothing in a local dictation daemon.** 95–99% of compute time lives in neural ASR inference (`ggml` Metal/CoreML/AMX/NEON/AVX2 kernels) and neural VAD/denoising (`ort` MLAS/XNNPACK or `earshot` SIMD). All non-ML audio DSP combined (deinterleave, format conversion, 48→16 kHz resampling, RMS/peak metering, incremental STFT/Mel) takes **< 0.2 ms per 10 ms audio frame** on Apple Silicon and modern x86_64.
- **Where manual SIMD (`core::arch` intrinsics or `wide`/`pulp`/`fearless_simd`) *does* earn its keep:** three small, surgical hot paths where LLVM auto-vectorization leaves cycles on the table or where avoiding a block-based library saves **algorithmic latency** (milliseconds, not microseconds):
  1. Single-pass audio-callback **stereo→mono deinterleave + `i16`/`f32` conversion + RMS/peak** (NEON `vld2q_*` hardware deinterleave).
  2. A **31–47 tap polyphase decimate-by-3 FIR** for the dominant 48 kHz → 16 kHz case (**~0.3–0.5 ms group delay** vs. `rubato::FftFixedIn`'s 10–21 ms block delay), falling back to `rubato::SincFixedIn` for 44.1/96 kHz.
  3. **Incremental streaming Mel spectrogram** (10 ms hops via `vDSP`/NEON/`realfft`) rather than recomputing full 30 s buffers—an algorithmic win first, SIMD second.
- **Recommended Capture + DSP Stack (macOS-first, cross-platform clean):**
  - **Capture:** `cpal` v0.17+ (`BufferSize::Fixed(128)` or `256` on AUHAL — **never** `VoiceProcessingIO`), dropping to `coreaudio-rs` directly only if you need raw `kAudioHardwarePropertyDefaultInputDevice` hot-swap listeners or exact `mHostTime` control.
  - **RT Handoff + Pre-roll:** `rtrb` (v0.4.1) or `ringbuf` (v0.4.7) wait-free SPSC from CoreAudio IOProc → worker thread, feeding a single-threaded 300–500 ms rolling pre-roll buffer (`[f32; 8000]` = 32 KB @ 16 kHz mono). **Never hold Bluetooth AirPods warm** (destroys A2DP into mono HFP).
  - **VAD:** **`pykeio/earshot`** (pure Rust, `#![no_std]`, minGRU, 16 ms frames, ~10 µs/frame with built-in NEON/AVX2/AVX-512, zero ONNX dep) or **Silero VAD v5** via `ort` **strictly on CPU EP with `with_intra_threads(1)`** (~0.2–0.3 ms/32 ms chunk; CoreML EP is 5–10× slower due to dispatch overhead). Avoid **TEN VAD** if you need strict OSI open-source licensing (Apache 2.0 + anti-competition clause).
  - **Denoising:** **Bypass by default** for modern ASR (Whisper/Parakeet/Moonshine); optionally gate **`nnnoiseless`** (10 ms causal latency) on low-SNR inputs or VAD-only sidechain. **Do not** put `DeepFilterNet` (20–40 ms algorithmic latency) inline in a sub-50ms budget.

---

## 1. Honest Engineering Assessment: Assembly & SIMD vs. Existing Kernels

### 1.1 Where Time Actually Goes (Latency Budget for a Sub-50ms Pipeline)

In a streaming dictation daemon, **latency has two distinct components**: *algorithmic/framing delay* (waiting for samples to arrive) and *compute time* (CPU/GPU/ANE execution). Hand-written assembly only shrinks *compute time*—it cannot shrink algorithmic framing delay.

| Pipeline Stage | Algorithmic / Framing Delay | Typical Compute Time (Apple Silicon M1–M3) | Already Hardware-Saturated By | Custom SIMD / `asm!` ROI |
|---|---|---|---|---|
| **CoreAudio HAL Capture** (`128` frames @ 48 kHz) | **2.67 ms** (5.33 ms @ `256`) | < 5 µs (IOProc callback) | CoreAudio HAL DMA | **Negligible** (callback is memory-bandwidth / memcpy bound) |
| **Callback Format / Mono Mix / Peak** | **0 ms** | ~0.5–3 µs / 128 frames | LLVM autovec (mostly); NEON `vld2q` misses occasionally | **Tiny** (~1–2 µs saved; only worth it for clean single-pass `vld2q`) |
| **Wait-Free SPSC Handoff** (`rtrb`/`ringbuf`) | **0 ms** | < 0.5 µs / chunk | Lock-free atomics + cache-line padding | **None** |
| **Resampling 48 kHz → 16 kHz** | **0.3–1.3 ms** (FIR/Sinc) or **10–21 ms** (`FftFixedIn`) | ~5–40 µs / 10 ms audio | `rubato` (`core::arch` NEON/SSE/AVX sinc; `rustfft` SIMD) | **Medium** *only* for a custom 3:1 FIR to cut algorithmic delay to <0.5 ms |
| **VAD** (`earshot` / Silero v5 / TEN) | **16 ms** (`earshot`) / **32 ms** (Silero) / **10–16 ms** (TEN) | **10 µs** (`earshot`) / **200–300 µs** (Silero CPU) | `earshot` hand-written NEON/AVX2/AVX-512; `ort` MLAS/XNNPACK | **None** (already saturated) |
| **Log-Mel Spectrogram** (25 ms win / 10 ms hop) | **0 ms** incremental (overlapped) | **~3–7 ms for an entire 11 s clip** (~5–15 µs/hop) | `whisper.cpp` (`vDSP`/NEON/AVX), `realfft` | **Low** (make it incremental first; call `vDSP`/`realfft`) |
| **ASR Encode + Decode** (e.g., Whisper `base.en` / streaming encoder) | Model chunk stride | **~91 ms encode + ~116 ms decode** (`whisper.cpp` M2 Pro `base.en` full 11 s clip) | `ggml` (Metal GPU, CoreML ANE, Accelerate `cblas_sgemm`/AMX, NEON/dotprod/AVX2/AVX-512) | **Negative** (reimplementing `ggml`/Metal/ANE in `asm!` will lose badly) |

*Evidence anchor:* Standard `whisper.cpp` profiling (`whisper_print_timings`) on Apple M2 Pro (`base.en`, 11 s `jfk.wav`) reports `mel time = 5.23 ms` vs. `encode time = 91.63 ms` + `batchd time = 116.78 ms` (`total = 363.38 ms`). Even full-clip Mel extraction is ~1.4% of runtime.

### 1.2 Why Existing Backends Already Saturate Hardware
- **`ggml` (`ggml-org/ggml`, `whisper.cpp`):** Uses hand-tuned architecture-specific SIMD kernels in `ggml-cpu` (ARM NEON + dotprod/i8mm/SME, x86 AVX/AVX2/AVX-512) for quantized matmul (`Q4_0`, `Q5_K`, `Q8_0`, `F16`), delegates `F32` GEMM to Apple **Accelerate** (`cblas_sgemm`, which drives Apple's undocumented **AMX** matrix coprocessor on M-series CPUs), and offloads full transformer layers to **Metal (GPU)** and **CoreML (Apple Neural Engine)** with zero runtime heap allocations.
- **`Accelerate` / `vDSP`:** Apple's native vector DSP library (`vDSP_fft_zrip`, `vDSP_hann_window`, dot products, biquads) is tuned per Apple Silicon microarchitecture.
- **`rubato`:** Implements manual `core::arch` SIMD (SSE, AVX, ARM NEON) with multi-accumulator dot-product loops in its `sinc_interpolator` module, and uses `realfft`/`rustfft` (which runtime-dispatches SSE4.1/AVX/NEON FFT butterflies) for FFT resampling.
- **`ort` (ONNX Runtime):** Uses Microsoft's **MLAS** (hand-written assembly/intrinsics GEMM/Conv for NEON/AVX2/AVX-512) and XNNPACK on CPU.

### 1.3 Where Hand-Written SIMD (`core::arch`) vs. Inline `asm!` Actually Belongs

| Technique | Verdict | Concrete Guidance |
|---|---|---|
| **Inline `asm!` (`core::arch::asm!`)** | **Skip** | No justified use case in a dictation daemon. Only beats intrinsics for micro-architectural quirks (e.g., undocumented Apple AMX instructions—fragile and non-portable) or giant hand-scheduled GEMM kernels (already in `ggml`/MLAS). Breaks LTO/inlining and doubles maintenance burden across `aarch64` + `x86_64`. |
| **`core::arch` Intrinsics (`aarch64` NEON / `x86_64` AVX2)** | **Surgical use only (≤ 200 LOC)** | Justified in exactly two small DSP primitives if you want zero-dep ultra-low-latency audio ingestion: (1) single-pass stereo→mono deinterleave (`vld2q_f32` / `vld2q_s16`) + RMS/peak metering in the capture callback; (2) a 31–47 tap 48→16 kHz decimate-by-3 FIR (`vfmaq_f32` / `_mm256_fmadd_ps`). Guard with `#[target_feature(enable = "...")]` + runtime `is_x86_feature_detected!` / `is_aarch64_feature_detected!` (on Apple Silicon `aarch64`, NEON is guaranteed baseline). |
| **Portable Stable SIMD (`wide`, `pulp`, `fearless_simd`)** | **Preferred over raw `core::arch`** | **`core::simd` (`std::simd`) remains nightly-only in 2026** (blocked by const-generic vector-width arithmetic). On stable Rust, **`fearless_simd`** or **`pulp`** (auto-multiversioning across SSE2/AVX2/AVX-512/NEON) or **`wide`** (fixed-width `f32x4`/`f32x8`) give 95%+ of hand-intrinsic speed with a single portable codebase and minimal `unsafe`. |
| **Compiler Auto-Vectorization (`-C target-cpu=native` or `algebraic_add`)** | **Default for everything else** | Straight, slice-indexed Rust loops (`chunks_exact(4)`/`chunks_exact(8)`) for gain, soft-clipping, DC-blocking biquad, Hann window multiplication, and `i16→f32` scaling auto-vectorize cleanly under LLVM when bounds checks are hoisted. |

---

## 2. Real-Time Lock-Free Audio Capture in Rust (macOS & Cross-Platform)

### 2.1 `cpal` (v0.17.x) vs. `coreaudio-rs` (AUHAL)

`cpal` uses `coreaudio-rs` internally as its macOS backend, so **both run inside the exact same high-priority CoreAudio HAL IOProc thread** with equivalent hot-path cost once configured.

| Dimension | `cpal` (v0.17.x) | `coreaudio-rs` (Direct AUHAL) |
|---|---|---|
| **Cross-platform** | CoreAudio, WASAPI, ALSA, PipeWire/JACK, AAudio | macOS / iOS only |
| **Buffer Size Control** | `BufferSize::Fixed(128)` / `Fixed(256)` + `StreamTrait::buffer_size()` (added in v0.17) to verify granted size | Direct `kAudioDevicePropertyBufferFrameSize` + `kAudioUnitProperty_MaximumFramesPerSlice` |
| **Timestamps** | Overhauled in v0.17 to reflect true hardware delivery time (`InputCallbackInfo::timestamp()`) | Direct raw `AudioTimeStamp::mHostTime` (zero abstraction, easier to debug A/V offset bugs) |
| **Device Hot-Swap & Route Changes** | Basic enumeration; must poll or pair with OS notifications to detect default mic swap seamlessly | Direct CoreAudio `AudioObjectAddPropertyListener` for `kAudioHardwarePropertyDefaultInputDevice`, sample-rate changes, and Bluetooth connect/disconnect |
| **Setup Complexity** | ~30 LOC | ~250–400 LOC (ASBD negotiation, scope/element setup, input callback render loop) |

**Recommendation:** Start with **`cpal` v0.17+** for cross-platform portability and low boilerplate, and add a tiny `#[cfg(target_os = "macos")]` listener using `coreaudio-sys` / `coreaudio-rs` **only** to react instantaneously to `kAudioHardwarePropertyDefaultInputDevice` changes (hot-plugging USB mics or AirPods). Drop fully to `coreaudio-rs` only if you hit a `cpal` device-routing limitation (as CamillaDSP did).

### 2.2 Critical macOS CoreAudio Pitfalls

1. **Never use `kAudioUnitSubType_VoiceProcessingIO` for dictation.**
   - Always use standard AUHAL (`kAudioUnitSubType_HALOutput`, which `cpal` uses by default).
   - `VoiceProcessingIO` enables OS echo cancellation/AGC/NS, which: (a) forces simultaneous input+output graph buffers (extra latency), (b) triggers macOS system audio **ducking**, (c) degrades AirPods to HFP, and (d) aggressively alters spectral shape (often hurting neural ASR accuracy).
2. **`BufferSize::Fixed(n)` is a hardware request with process-global state.**
   - CoreAudio may round `n` to hardware-supported frame counts (typically powers of 2: 64, 128, 256, 512). Always verify the granted size via `stream.buffer_size()`.
   - Known macOS/CPAL quirk: once a stream sets `BufferSize::Fixed(n)` on a device, subsequent `BufferSize::Default` streams in the same process may inherit `n`. Always set `BufferSize` explicitly.
   - **Sweet spot for dictation:** `128` frames @ 48 kHz (**2.67 ms**) or `256` frames (**5.33 ms**). Going to `64` frames (1.33 ms) doubles interrupt wakeups with minimal gain toward a 50 ms budget and increases xrun risk under heavy ASR GPU/CPU bursts.
3. **Hard RT rules inside the CoreAudio callback:** Zero heap allocations (`Vec`, `String`, `Box`), zero `Mutex`/`RwLock`, zero syscalls/logging (`println!`/`tracing`), and **never drop the last `Arc` reference** on the audio thread (deallocation hits the system allocator).

### 2.3 Lock-Free Ring Buffers: `rtrb` vs. `ringbuf`

Both are wait-free, cache-line-padded SPSC ring buffers suitable for the CoreAudio IOProc → DSP worker boundary.

| Feature | `rtrb` (`v0.4.1`) | `ringbuf` (`v0.4.7`) |
|---|---|---|
| **Backing Storage** | Heap-allocated (`Arc` shared by `Producer`/`Consumer`) | Flexible: `HeapRb<T>` (heap) or `StaticRb<T, N>` (const-generic stack/static, zero heap) |
| **Block / Audio Chunk API** | `write_chunk(n)` / `read_chunk(n)` returning mutable/immutable split slices (zero-copy writes directly into ring memory) | `push_slice(&[f32])` / `pop_slice(&mut [f32])`, plus `vacant_slices_mut` / `occupied_slices` |
| **Real-Time Drop Safety** | Keep a handle or shut down/stop the audio stream *before* dropping `Consumer` so the IOProc thread never executes `Arc` deallocation | Same rule for `HeapRb`; `StaticRb` avoids heap deallocation entirely |
| **Performance** | Sub-nanosecond atomic index updates; throughput bound by L1/L2 cache coherence | Effectively identical |

**Recommendation:** Either is production-grade. **`rtrb`** has the cleanest audio-centric slice-chunk API (`write_chunk_uninit` lets you write deinterleaved mono samples directly into the ring without an intermediate stack array); **`ringbuf`** wins if you want `StaticRb<f32, 4096>` or `push_slice` ergonomics.

### 2.4 Zero-Clipped-First-Syllable Architecture (300–500 ms Pre-Roll) & macOS Privacy/Bluetooth Tradeoffs

**Two-Tier Buffer Pattern (Never Overwrite Inside the SPSC):**
Do **not** try to build an overwriting pre-roll ring directly on the lock-free SPSC (which breaks SPSC invariants). Instead:
1. **Tier 1 — RT Transfer SPSC (`rtrb` / `ringbuf`, ~4096–8192 `f32` samples = ~85–170 ms @ 48 kHz):** CoreAudio callback pushes mono `f32` samples and sets an atomic wake/event or notifies a low-jitter worker (polling on a 2–5 ms timer or `condvar`/`mach_semaphore`—*never* lock a mutex on the audio thread; use a lock-free `AtomicBool` + short sleep or `rtrb` + `parking` only on the consumer side).
2. **Tier 2 — Worker-Owned Rolling Pre-Roll Ring (`[f32; 8000]` = 500 ms @ 16 kHz mono = 32 KB):** The DSP worker continuously drains Tier 1, resamples 48→16 kHz, and writes into a plain single-threaded circular pre-roll buffer. When Push-to-Talk (PTT) fires or VAD triggers speech onset, the daemon immediately snapshots the last **300–500 ms** of already-resampled 16 kHz audio and prepends it to the utterance. **Result: 0 ms capture wake latency, zero clipped plosives/first syllables.**

**The Two macOS Hardware Traps You Must Design Around:**
1. **The Orange Microphone Indicator Dot (macOS Monterey+):** Keeping an active CoreAudio input stream permanently open lights the hardware-enforced **orange mic privacy dot** in the menu bar continuously.
   - *Design fix:* Offer two modes: **Always-Warm (default for PTT/VAD speed, 0 ms wake, 300–500 ms pre-roll)** and **On-Demand / Privacy Mode** (starts `AUHAL` only on hotkey press; built-in Mac mic wakes in ~20–60 ms, no persistent orange dot).
2. **The Bluetooth / AirPods A2DP → HFP Trap:** Opening an input stream on Bluetooth headphones forces macOS `bluetoothd` to tear down stereo **A2DP** and switch to mono, low-bitrate **HFP/SCO**.
   - Keeping AirPods "always-warm" permanently ruins the user's music/system audio.
   - Opening AirPods on demand (`AudioOutputUnitStart`) incurs a **1–3 second Bluetooth profile handshake stall**, completely destroying a sub-50ms target and clipping entire sentences.
   - *Design fix:* Inspect the CoreAudio transport type (`kAudioDevicePropertyTransportType`). If the default input is `kAudioDeviceTransportTypeBluetooth` / `BluetoothLE`, **do not hold it open**—default to automatically pinning dictation capture to the **built-in MacBook/Studio Display mic or wired USB mic** (preserving AirPods A2DP output with instant wake), with an explicit user override if they truly want the Bluetooth mic.

---

## 3. Local Low-Latency VAD, Resampling & Optional Denoising in Rust

### 3.1 VAD Comparison Matrix

| VAD Engine | Crate / Repo | Native Frame Size (@ 16 kHz) | Compute / Frame (CPU) | Footprint & Runtime Deps | Noise Accuracy & Endpointing | Licensing / Gotchas |
|---|---|---|---|---|---|---|
| **Earshot** *(Top Pick)* | [`pykeio/earshot`](https://github.com/pykeio/earshot) | **16 ms** (256 samples) | **~10 µs** (~20,000× RT) | Tens of KB; **pure Rust**, `#![no_std]`, zero ONNX/C deps; built-in SSE2/AVX2/AVX-512/NEON | Neural (minGRU); strong down to ~3 dB SNR; tight 16 ms granularity | Strictly requires 16 kHz / 256-sample frames |
| **Silero VAD v5** *(Battle-Tested Fallback)* | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) via [`ort`](https://docs.rs/ort), [`voice_activity_detector`](https://docs.rs/voice_activity_detector), [`silero-vad-rust`](https://github.com/sheldonix/silero-vad-rust), or [`silero-vad-crs`](https://crates.io/crates/silero-vad-crs) | **32 ms** (512 samples; 256 @ 8 kHz) | **~200–300 µs** (CPU single-thread) | ~2 MB ONNX + ONNX Runtime (`ort`), or zero-ORT C-port via `silero-vad-crs` (NEON/AVX2) | Gold-standard accuracy; slight trailing lag on speech→silence due to 32 ms window + recurrent context | **Must run on CPU EP (`with_intra_threads(1)`)**; non-native chunk sizes degrade ROC-AUC sharply |
| **TEN VAD** | [`TEN-framework/ten-vad`](https://github.com/TEN-framework/ten-vad) | **10 ms / 16 ms** (160 / 256 samples) | **~150 µs** (~0.015 RTF) | ~306 KB binary / ONNX + C API (macOS ARM64 supported) | Excellent frame-level precision & sharper speech→silence drops than Silero | **License caveat:** Apache 2.0 **with additional anti-competition restrictions** (prohibits competing terminal/mobile deployments; not OSI open-source) |
| **WebRTC VAD** | [`webrtc-vad`](https://crates.io/crates/webrtc-vad) (`libfvad` C FFI) | **10 / 20 / 30 ms** | **~1 µs** | Tiny C library | Classic GMM; **poor noise resilience** (false triggers on keyboards, fans, music) | Largely superseded by `earshot` |

#### Critical `ort` Execution Provider Trap (Apple Silicon)
If you use Silero VAD via `pykeio/ort`, **do not enable the CoreML Execution Provider for VAD**:
- Silero VAD is ~2 MB (~260k params) running sequentially on 32 ms stateful chunks; it fits completely inside CPU L1/L2 cache (**~0.2–0.3 ms** on 1 CPU thread).
- CoreML EP incurs **1.5–3.0+ ms** of fixed host↔ANE/GPU buffer-marshaling and scheduling overhead *per 32 ms chunk*—making it **5–10× slower** than CPU for streaming VAD.
- Always configure: `Session::builder()?.with_intra_threads(1)?` (multi-threading a 200 µs graph adds synchronization overhead).

### 3.2 SIMD Resampling to 16 kHz Mono (`rubato` vs. Custom 3:1 FIR)

- **`rubato` (v5.1.0, `HEnquist/rubato`)** is the standard Rust resampling crate and already includes hand-written `core::arch` SIMD (NEON/SSE/AVX) in `sinc_interpolator` plus SIMD FFT via `realfft`/`rustfft`.
- **Avoid `FftFixedIn` with large chunks in a sub-50ms pipeline:** `FftFixedIn` imposes a structural block latency equal to its input chunk size (`1024` samples @ 48 kHz = **21.3 ms**—nearly half your entire budget—plus tail flushing). Even at `480` samples (10 ms), FFT overlap-add adds latency.
- **Prefer `SincFixedIn` (general case) or a custom 3:1 FIR (48→16 kHz fast path):**
  - `rubato::SincFixedIn` with a modest `sinc_len` (e.g., `64` or `128`, `SincInterpolationType::Linear` or `Cubic`, `WindowFunction::BlackmanHarris2`) has an `output_delay()` of only **~0.67–1.33 ms** @ 48 kHz, runs on hand-tuned NEON/AVX intrinsics, and handles 44.1 kHz / 48 kHz / 96 kHz cleanly.
  - **Best latency/simplicity win for 48 kHz → 16 kHz (exact 3:1 integer decimation, which covers >90% of macOS built-in/USB mics):** A **31-tap or 47-tap linear-phase low-pass FIR** (cutoff ~7.2 kHz, stopband ≥ 60 dB at 8 kHz) evaluated only every 3rd input sample has **0.31–0.48 ms group delay**, zero chunk buffering, and executes in **< 5 µs per 10 ms frame** in ~40 lines of NEON/AVX2 or `wide`/`fearless_simd`. Fall back to `rubato::SincFixedIn` whenever hardware rate ≠ 48 kHz (e.g., 44.1 kHz).

### 3.3 Local Denoising: `nnnoiseless` vs. `DeepFilterNet`

| Engine | Crate / Repo | Native Rate & Frame | Algorithmic Latency | CPU Cost | Verdict for Sub-50ms Dictation |
|---|---|---|---|---|---|
| **`nnnoiseless`** (RNNoise pure-Rust port) | [`jneem/nnnoiseless`](https://github.com/jneem/nnnoiseless) (`v0.5.2`) | 48 kHz, 480 samples (10 ms) | **10 ms** (strictly causal, 0 ms lookahead) | Very low (~0.1× RT; <1 ms/frame) | **Viable optional toggle** (low-SNR environments or VAD sidechain only) |
| **`DeepFilterNet` (DF2/DF3)** | [`Rikorose/DeepFilterNet`](https://github.com/Rikorose/DeepFilterNet) (`tract` pure-Rust runtime) | 48 kHz, 20 ms win / 10 ms hop | **20–40 ms** (20 ms base + up to 20 ms 2-frame lookahead) | Low-moderate (<1 ms/frame compute on modern CPU, ~0.2–0.8× RT on weak cores) | **Too much algorithmic latency** for a sub-50ms inline streaming budget (eats 40–80% of budget before ASR starts); use only for noisy-office optional mode or offline cleanup |

**Important ASR Engineering Note:** Modern neural ASR encoders (Whisper, Parakeet, Moonshine) are trained on diverse noisy speech; feeding them RNNoise-processed audio frequently **increases WER** on clean/moderately clean microphones by suppressing soft fricatives (`s`, `f`, `th`) or introducing musical-noise artifacts. **Default to NO neural denoiser on the ASR audio path** (at most a zero-latency 2nd-order 80 Hz high-pass biquad to strip desk rumble/AC hum). If noisy environments cause VAD false positives, run `nnnoiseless` on a **VAD-only sidechain** while sending the clean raw 16 kHz audio to ASR.

---

## 4. Recommended Sub-50ms Pipeline Architecture

```text
[CoreAudio AUHAL via cpal v0.17]  (48 kHz, Fixed(128) = 2.67 ms, NO VoiceProcessingIO)
        │  IOProc RT thread (<5 µs): single-pass NEON/wide stereo→mono + f32 + peak/RMS
        ▼
[rtrb v0.4.1 / ringbuf v0.4.7]    (wait-free SPSC, 4096 f32s, zero alloc/lock)
        │
        ▼  DSP Worker Thread
[80 Hz High-Pass Biquad]          (0 ms latency, <1 µs)
        │
[48→16 kHz Resampler]             (Custom 31-tap 3:1 FIR = 0.31 ms delay;
        │                          fallback: rubato::SincFixedIn for 44.1/96 kHz)
        ├──► [Rolling Pre-Roll Ring: 500 ms @ 16 kHz mono = 32 KB]
        │         └── on PTT / VAD onset: prepend 300–500 ms (zero clipped first syllable)
        │
        ├──► [VAD: pykeio/earshot] (16 ms frames, ~10 µs, pure Rust SIMD;
        │                           or Silero v5 via ort CPU EP intra_threads=1)
        │
        ▼
[ASR Engine: ggml Metal/CoreML/AMX or streaming ONNX]  (95%+ of total compute budget)
```

**Pre-ASR Audio Pipeline Total Algorithmic + Compute Overhead:**
- Capture (`128` frames @ 48 kHz): **2.67 ms**
- Resample (3:1 FIR): **~0.35 ms**
- Callback + SPSC + HPF + Resample compute: **< 0.05 ms**
- **Total audio capture → 16 kHz PCM ready for ASR:** **~3.1 ms** (leaving ~47 ms of a 50 ms budget for streaming VAD/ASR chunking and inference—where `earshot` adds 16 ms frame granularity / 0.01 ms compute if VAD-gated, or **0 ms** if PTT-triggered with pre-roll).

---

## Primary Sources

- **Rust `core::arch` SIMD intrinsics:** https://doc.rust-lang.org/core/arch/index.html
- **Rust Reference — Inline Assembly (`asm!`):** https://doc.rust-lang.org/reference/inline-assembly.html
- **Rust Reference — `#[target_feature]`:** https://doc.rust-lang.org/reference/attributes/codegen.html#the-target_feature-attribute
- **Apple Accelerate / vDSP:** https://developer.apple.com/documentation/accelerate/vdsp
- **Apple CoreAudio `kAudioDevicePropertyBufferFrameSize`:** https://developer.apple.com/documentation/coreaudio/kaudiodevicepropertybufferframesize
- **Apple AudioToolbox `kAudioUnitSubType_VoiceProcessingIO`:** https://developer.apple.com/documentation/audiotoolbox/kaudiounitsubtype_voiceprocessingio
- **ggml / whisper.cpp:** https://github.com/ggml-org/whisper.cpp · https://github.com/ggml-org/ggml
- **cpal (v0.17.x):** https://github.com/RustAudio/cpal · https://docs.rs/cpal
- **coreaudio-rs:** https://github.com/RustAudio/coreaudio-rs · https://docs.rs/coreaudio-rs
- **rtrb (v0.4.1):** https://docs.rs/rtrb
- **ringbuf (v0.4.7):** https://docs.rs/ringbuf
- **rubato (v5.1.0):** https://github.com/HEnquist/rubato · https://docs.rs/rubato
- **ort (ONNX Runtime Rust bindings):** https://github.com/pykeio/ort · https://docs.rs/ort
- **Earshot (pure Rust SIMD minGRU VAD):** https://github.com/pykeio/earshot
- **Silero VAD & Rust wrappers:** https://github.com/snakers4/silero-vad · https://github.com/nkeenan38/voice_activity_detector · https://github.com/sheldonix/silero-vad-rust · https://crates.io/crates/silero-vad-crs
- **TEN VAD:** https://github.com/TEN-framework/ten-vad
- **WebRTC VAD (`libfvad` wrapper):** https://crates.io/crates/webrtc-vad
- **nnnoiseless (v0.5.2, RNNoise Rust port):** https://github.com/jneem/nnnoiseless · https://docs.rs/nnnoiseless
- **DeepFilterNet:** https://github.com/Rikorose/DeepFilterNet
