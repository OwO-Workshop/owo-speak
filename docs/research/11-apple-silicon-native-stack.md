# 100% M-Series Apple Silicon-Only Native Audio, DSP, & macOS 26 Stack in Rust

> **Scope:** Pure `aarch64-apple-darwin` (Apple Silicon M1–M4+, macOS 26 Tahoe) stack in Rust—dropping all cross-platform abstractions (`cpal`, `arboard`, `enigo`, Tauri/`WKWebView`, ONNX CPU fallbacks).  
> **Primary-Source Verification:** Apple Developer Documentation, WWDC24/WWDC25 sessions, `docs.rs` (`objc2-*`, `apple-accelerate`), upstream repos (`coreaudio-rs`, `earshot`), plus direct inspection of local macOS 26.6.2 / Xcode SDK headers (`NSGlassEffectView.h`, `bnns_graph.h`, `CAMetalDisplayLink.h`, `AudioHardware.h`, `xpc/connection.h`).

---

## 1. Direct CoreAudio AUHAL (`objc2-core-audio` + `objc2-audio-toolbox`) vs. `cpal`

### Ecosystem Shift: Skip `coreaudio-rs` & `coreaudio-sys` Too
- **`RustAudio/coreaudio-rs` is in low/maintenance-only mode** and has migrated internally onto `objc2`. Its own README explicitly directs developers: *"If you just want direct access to the Core Audio APIs, use the appropriate crates of the objc2 project."*
- **Recommended Rust CoreAudio layer:** Use **`objc2-core-audio`**, **`objc2-audio-toolbox`**, and **`objc2-core-audio-types`** directly (actively maintained, sound Apple-header-generated bindings, zero `bindgen` Xcode breakage).

### Exact M-Series-Only Benefits Over `cpal`

| Capability | `cpal` (v0.17.x) | Direct AUHAL (`objc2-core-audio` + `objc2-audio-toolbox`) |
|---|---|---|
| **Hot-Swap & Route Listeners** | No native push events; requires polling or tacking on sidecar CoreAudio FFI anyway. | Direct **`AudioObjectAddPropertyListener` / `AudioObjectAddPropertyListenerBlock`** on `kAudioObjectSystemObject` (`kAudioHardwarePropertyDefaultInputDevice`, `kAudioHardwarePropertyDevices`) and active `AudioDeviceID` (`kAudioDevicePropertyNominalSampleRate`, `kAudioDevicePropertyBufferFrameSize`, `kAudioDevicePropertyDeviceIsAlive`). Push tiny events over a lock-free channel to rebuild AUHAL cleanly off the RT thread. |
| **Bluetooth A2DP → HFP Protection** | Blind to transport type; opening AirPods mic collapses stereo A2DP to mono HFP and stalls 1–3 s on SCO handshake. | Direct query of **`kAudioDevicePropertyTransportType`**: detect `kAudioDeviceTransportTypeBluetooth` (`'blue'`) and `kAudioDeviceTransportTypeBluetoothLE` (`'blea'`). Automatically pin dictation capture to `kAudioDeviceTransportTypeBuiltIn` / `USB` when AirPods are default so A2DP playback stays intact and wake stays <50 ms. |
| **Hardware Clock & `mHostTime` Sync** | Abstracts `AudioTimeStamp` into `StreamInstant`; historically prone to buffer-offset / latency double-counting bugs across CoreAudio versions. | Raw **`AudioTimeStamp::mHostTime`** (`UInt64`, Mach absolute time when `kAudioTimeStampHostTimeValid` is set). Lives in the exact same clock domain as `CGEvent` hotkey timestamps (`mach_absolute_time()`) and `CAMetalDisplayLinkUpdate::targetPresentationTimestamp` (`CACurrentMediaTime()`), giving sub-millisecond PTT-to-sample alignment and glitch-free waveform sync. |
| **Apple Silicon P-Core / E-Core RT Scheduling** | Cannot expose the HAL I/O thread workgroup. | Query **`kAudioDevicePropertyIOThreadOSWorkgroup`** (`'oswg'`, `AudioHardware.h:1027`) from the capture `AudioDeviceID` and call **`os_workgroup_join()`** on auxiliary DSP/VAD worker threads. Tells XNU's heterogeneous scheduler to co-schedule workers with `coreaudiod`'s P-core real-time deadline instead of stranding them on E-cores under thermal load. |
| **Audio Unit Topology** | Hardcoded AUHAL wrapper; process-global `BufferSize::Fixed(n)` state quirk. | Explicit **`kAudioUnitSubType_HALOutput`** setup (`kAudioOutputUnitProperty_EnableIO` input=1, output=0; `kAudioUnitProperty_MaximumFramesPerSlice`), guaranteeing **`kAudioUnitSubType_VoiceProcessingIO` is never instantiated** (avoiding system audio ducking, AEC coloration, and extra graph buffering). |

> **Implementation note:** CoreAudio property listeners execute on arbitrary `coreaudiod` HAL threads; never mutate/reinitialize an AUHAL instance synchronously inside the listener callback—emit a message to a dedicated audio-supervisor thread to stop, tear down, and recreate the unit.

---

## 2. Apple Accelerate `vDSP` & `BNNSGraph` (macOS 15 → macOS 26)

### 2.1 `vDSP` Audio Frontend (Zero External DSP Crates)
Apple's `Accelerate.framework` (`vDSP`) ships per-M-generation tuned NEON/AMX kernels in the OS dyld shared cache (0 bytes added to binary):
- **48 kHz → 16 kHz decimation:** `vDSP_desamp` (single-pass FIR antialiasing + decimate-by-3; ~0.3–0.5 ms group delay vs. 10–21 ms for block FFT resamplers).
- **Incremental STFT / Log-Mel:** `vDSP_hann_window` + `vDSP_vmul` + `vDSP_fft_zrip` (in-place real split-complex radix-2 FFT) + `vDSP_zvmags` + `vDSP_vdbcon`.
- **120 Hz HUD metering:** `vDSP_rmsqv` (vectorized RMS) and `vDSP_maxmgv` (peak magnitude) directly on the ring-buffer drain.
- **Rust access:** Use **`apple-accelerate`** (`v0.4`, `features = ["raw-ffi"]` when needed) or ~40 lines of `#[link(name = "Accelerate", kind = "framework")] extern "C"`.

### 2.2 `BNNSGraph` Zero-Allocation Real-Time Execution (`bnns_graph.h`)
Introduced in **macOS 15 (Sequoia)** (WWDC24 Session 10211) and extended in **macOS 26 (Tahoe)** with **`BNNSGraphBuilder`** (WWDC25 Session 276), `BNNSGraph` compiles CoreML `.mlmodelc` packages (or Swift-authored graphs) into fused whole-graph CPU IR targeting **Apple AMX + NEON** with hard real-time guarantees:

1. **Ahead-of-time graph compilation + zero-RAM-copy persistence:**
   - `BNNSGraphCompileOptionsMakeDefault()`
   - `BNNSGraphCompileOptionsSetTargetSingleThread(opts, true)` — **mandatory for audio RT threads** (prevents GCD thread-pool fan-out / priority inversion).
   - `BNNSGraphCompileOptionsSetOptimizationPreference(opts, BNNSGraphOptimizationPreferencePerformance)` — moves weight repacking, layer fusion, and copy elision to compile time.
   - `BNNSGraphCompileOptionsSetOutputPath` / `SetOutputFD` — emits compiled IR directly to disk so subsequent launches `mmap()` it read-only (zero recompile cost, clean evictable pages).
   - `BNNSGraphCompileFromFile(mlmodelc_path, func, opts) -> bnns_graph_t`.
2. **Native Streaming State Ring Buffers (macOS 15.0 / 15.4+):**
   - `BNNSGraphContextMakeStreaming(graph, func, init_count, init_states)` automatically allocates and advances internal ring-buffer memory for CoreML `state` tensors on models compiled with `BNNSOption` `StateMode=Streaming` (plus `BNNSGraphContextSetStreamingAdvanceCount` added in macOS 15.4 for dynamic frame strides)—tailor-made for streaming causal audio encoders, RNNs, and neural denoisers.
3. **Hard Zero-Heap-Allocation Contract (`bnns_graph.h:705-741`):**
   - Query exact scratch size once via `BNNSGraphContextGetWorkspaceSize(ctx, func)`.
   - Pre-allocate **one 16 KiB page-aligned** workspace buffer (`posix_memalign(&ptr, 16384, ws_size)` on Apple Silicon) and caller-owned output buffers.
   - Call `BNNSGraphContextExecute(ctx, func, arg_count, args, ws_size, workspace)` — **guaranteed zero `malloc`/locks** as long as shapes are statically bounded and outputs are pre-allocated. (For dynamic-shape edge cases, `BNNSGraphContextSetWorkspaceAllocationCallback` / `SetOutputAllocationCallback` lets you supply a lock-free pre-allocated arena.)
4. **macOS 26 Enhancement (`BNNSGraphBuilder`, WWDC25 Session 276):**
   - Pure Swift DSL (`BNNSGraph.makeContext { builder in ... }`) that compiles custom DSP/audio-frontend/small-ML graphs directly to the same zero-allocation BNNSGraph IR **without** Python/`coremltools`/`.mlmodelc` pipelines. Callable from Rust via a tiny `@_cdecl` Swift shim.

> **CRITICAL RUST FFI GOTCHA (verified in macOS SDK `bnns_graph.h`):**  
> Eight core C functions use Clang `__asm__` symbol redirection to `_v2` ABIs! Hand-written `extern "C"` blocks in Rust **must** annotate `#[link_name = "..."]` (or generate via `bindgen` / use `apple-accelerate`):
> - `BNNSGraphCompileFromFile` → `#[link_name = "BNNSGraphCompileFromFile_v2"]`
> - `BNNSGraphContextDestroy` → `#[link_name = "BNNSGraphContextDestroy_v2"]`
> - `BNNSGraphContextSetDynamicShapes` → `#[link_name = "BNNSGraphContextSetDynamicShapes_v2"]`
> - `BNNSGraphContextSetBatchSize` → `#[link_name = "BNNSGraphContextSetBatchSize_v2"]`
> - `BNNSGraphContextExecute` → `#[link_name = "BNNSGraphContextExecute_v2"]`
> - `BNNSGraphContextGetWorkspaceSize` → `#[link_name = "BNNSGraphContextGetWorkspaceSize_v2"]`
> - `BNNSGraphContextSetWorkspaceAllocationCallback` → `#[link_name = "BNNSGraphContextSetWorkspaceAllocationCallback_v2"]`
> - `BNNSGraphContextSetOutputAllocationCallback` → `#[link_name = "BNNSGraphContextSetOutputAllocationCallback_v2"]`

### 2.3 Comparison: `earshot` vs. `BNNSGraph` (AMX/NEON) vs. CoreML ANE

| Dimension | `earshot` (Pure Rust minGRU) | `BNNSGraph` (CPU AMX + NEON) | CoreML ANE (Neural Engine) |
|---|---|---|---|
| **Best Role** | **Primary streaming VAD** | **Small streaming neural DSP / custom encoders / Silero-class `.mlmodelc` VAD or denoiser** | **Heavy ASR encoder/transducer** (Parakeet TDT, Whisper Tiny/Base/Distil) |
| **Hardware Unit** | CPU NEON (tiny, fits in L1 cache) | CPU P/E-core NEON + **AMX** coprocessor | Dedicated standalone **ANE** MAC array |
| **Compute Latency / Frame** | **~10 µs** per 16 ms frame (~20,000× RT; RTF ~0.00005) | **~50–250 µs** per 16–32 ms frame (zero IPC/dispatch overhead) | **~1–3 ms+ dispatch floor** (Mach IPC + IOSurface / ANE driver wakeup makes tiny 16–32 ms VAD models 5–10× *slower* than CPU!) |
| **Real-Time Audio Thread Safe?** | **Yes** (`#![no_std]`, zero alloc, ~8 KiB state) | **Yes** (explicitly engineered for Logic Pro / AUv3 RT threads; zero alloc with page-aligned workspace) | **No** (async XPC/IOKit kernel dispatch, non-deterministic wakeup) |
| **Runtime Footprint** | **<100 KiB** binary, ~8 KiB RAM | **0 bytes** runtime in binary (`Accelerate.framework` in dyld cache); `mmap` IR | **0 bytes** runtime (`CoreML.framework`); ANE compiler cache on disk |
| **Power Draw (Active)** | **Negligible (<50 mW)** (sub-0.1% duty cycle on 1 E-core) | **Low (~0.2–1.5 W)** for small audio models; **~5–15 W** if saturating P-core AMX continuously | **Very Low (~2–5 W active)** for large sustained ML graphs (vs. 15–35 W GPU / 15–50 W CPU) |
| **Verdict** | **Keep `earshot` for VAD**—nothing beats 10 µs / 8 KiB / pure Rust. | **Use `BNNSGraph`** whenever you add a neural denoiser, speaker-embedder, endpointer, or custom `.mlmodelc` audio frontend—completely eliminates `ort` (ONNX Runtime). | **Use CoreML ANE** strictly for the coarse-grained ASR model (chunked/utterance inference), never for 16 ms VAD ticks. |

---

## 3. Pure Apple Silicon `objc2` + Tiny Swift (`@_cdecl`) App Shell (macOS 26)

### 3.1 Pure-Apple Crate Map (Replacing All Cross-Platform Crates)

| Dropped Abstraction | Native M-Series Rust Replacement | Exact APIs |
|---|---|---|
| `cpal` | `objc2-core-audio` + `objc2-audio-toolbox` + `objc2-core-audio-types` | `AudioObjectAddPropertyListener`, `kAudioDevicePropertyTransportType`, `kAudioDevicePropertyIOThreadOSWorkgroup`, AUHAL (`kAudioUnitSubType_HALOutput`), `AudioTimeStamp::mHostTime` |
| `ort` (ONNX CPU/VAD) | `earshot` + `apple-accelerate` (`vDSP` + `BNNSGraph`) | `vDSP_desamp`, `vDSP_fft_zrip`, `vDSP_rmsqv`, `BNNSGraphContextExecute` |
| Tauri / `WKWebView` | `objc2-app-kit` + `objc2-metal` + `objc2-quartz-core` | `NSPanel`, `NSGlassEffectView`, `NSGlassEffectContainerView`, `CAMetalLayer`, `CAMetalDisplayLink` |
| `arboard` | `objc2-app-kit` (`NSPasteboard`) | Full multi-UTI `NSPasteboardItem` snapshot/restore, `org.nspasteboard.TransientType` + `AutoGeneratedType`, macOS 15.4+/26 `accessBehavior` |
| `enigo` / `rdev` | `objc2-core-graphics` + Carbon HIToolbox (`UCKeyTranslate`) | `CGEventTapCreate` (hold-to-talk `Fn`/modifier), `CGEventSourceCreate(Private)` + layout-aware `Cmd+V` |
| Context / App Hooks | `objc2-app-kit` (`NSWorkspace`) + `objc2-application-services` (`AXUIElement`) | `frontmostApplication()`, `AXUIElementSetMessagingTimeout(0.25)`, `kAXStringForRangeParameterizedAttribute`, `AXSecureTextField` guard |
| Socket/HTTP/Tauri IPC | C **`libxpc`** (daemon ↔ UI/helper) or `objc2-foundation` (`NSXPCConnection`) | `xpc_connection_create_mach_service`, `xpc_connection_set_peer_team_identity_requirement` |

### 3.2 macOS 26 Liquid Glass HUD Pill (`NSGlassEffectView`)
Verified directly from `AppKit.framework/Headers/NSGlassEffectView.h` (and bound in **`objc2-app-kit`** `struct NSGlassEffectView` / `NSGlassEffectContainerView`):
- **Window shell:** Non-activating floating `NSPanel` (`NSWindowStyleMask::Borderless | NonactivatingPanel`, `NSFloatingWindowLevel` / `NSStatusWindowLevel`, `isOpaque = false`, `backgroundColor = NSColor::clearColor()`, `collectionBehavior = CanJoinAllSpaces | FullScreenAuxiliary`).
- **Glass pill view (`API_AVAILABLE(macos(26.0))`):**
  - `glass.setCornerRadius(pill_height / 2.0)` (true pill curvature—no manual `CALayer` mask hacks).
  - `glass.setStyle(NSGlassEffectViewStyle::Regular)` (or `Clear` for minimal HUD translucency).
  - `glass.setTintColor(Some(&accent))` (can animate state: idle/listening/transcribing/error).
  - `glass.setContentView(Some(&metal_waveform_view))` — **SDK requirement:** `NSGlassEffectView` *only* guarantees z-order/compositing inside `contentView`; never attach arbitrary subviews directly to the glass view.
  - Use **`NSGlassEffectContainerView`** (`contentView` + `spacing: CGFloat`) if splitting the HUD into adjacent morphing pills (e.g., mic pill + live-mode pill) so WindowServer batches them in a single glass pass.
- **SDK Availability Trap Verified in Headers:** `NSGlassEffectView.effectIsInteractive` is marked **`API_AVAILABLE(macos(27.0))`** in Apple's header—do **not** invoke `setEffectIsInteractive:` unconditionally on macOS 26.x or it will throw `unrecognized selector`.

### 3.3 120 Hz ProMotion Metal Waveform (`CAMetalDisplayLink`)
Prefer **`CAMetalDisplayLink`** (`objc2-quartz-core`, macOS 14.0+, `CAMetalDisplayLink.h`) over generic `NSView::displayLink(target:selector:)` (`CADisplayLink`) for Metal-backed views:
- **Zero `nextDrawable()` stalls:** `metalDisplayLink:needsUpdate:` delivers a pre-acquired `CAMetalDrawable` alongside exact `targetTimestamp` and `targetPresentationTimestamp`.
- **Adaptive ProMotion power gating:**
  - Recording active: `preferredFrameRateRange = CAFrameRateRange { minimum: 60.0, maximum: 120.0, preferred: 120.0 }`, `preferredFrameLatency = 1.0` (fits comfortably inside the 8.33 ms 120 Hz frame budget; a 64-bar procedural SDF waveform shader takes <0.15 ms on an M-series GPU).
  - HUD hidden / idle: **`setPaused(true)`** → **0 Hz wakeups, 0 mW GPU draw**.
- **Display migration:** Automatically tracks refresh-rate transitions when moving between a 120 Hz Liquid Retina ProMotion display and an external 60 Hz monitor.

### 3.4 XPC Architecture: C `libxpc` vs. `NSXPCConnection`
If splitting the app into a privileged/persistent background audio+ASR daemon (`launchd` LaunchAgent) and a lightweight HUD/MenuBar UI process:
- **C `libxpc` (`<xpc/xpc.h>`, part of `libSystem`):** **Preferred in Rust.** Zero ObjC protocol/proxy boilerplate; passes zero-copy `xpc_data_t` / `xpc_shmem_t` (IOSurface/shared memory for audio/waveform rings) and dictionaries (`xpc_dictionary_t`).
  - **Kernel-enforced zero-trust peer auth** (verified in `xpc/connection.h`): call **`xpc_connection_set_peer_team_identity_requirement(conn, Some("com.yourorg.app"))`** (`macos(14.4+)`) or **`xpc_connection_set_peer_code_signing_requirement(conn, req)`** (`macos(12.0+)`) *once* before `xpc_connection_activate(conn)`. Unauthorized local processes are rejected by the kernel before userland handlers ever run.
  - Rust crates: `rama-net-apple-xpc` or ~80 LOC direct `#[link(name = "System")] extern "C"` bindings.
- **`NSXPCConnection` (`objc2-foundation`):** Use only if communicating with a Swift/ObjC XPC service that exposes an `@objc protocol` (`NSXPCInterface`).

### 3.5 Tiny Swift (`@_cdecl`) Bridge Pattern
Keep **95%+ of the app in pure Rust + `objc2`**, and reserve a tiny static Swift shim (~100–300 LOC) strictly for **Swift-only Apple APIs** that have no C/ObjC entry points (e.g., macOS 26 **`BNNSGraphBuilder`**, macOS 26 `SpeechAnalyzer` if desired as a fallback, or SwiftUI Settings window):
1. Export flat C-ABI functions with `@_cdecl("owo_...")` in `swift/Bridge.swift`.
2. In Cargo's `build.rs`, compile with:
   ```sh
   swiftc -O -parse-as-library -emit-library -static \
     -target arm64-apple-macos26.0 \
     -o "$OUT_DIR/libowo_swift.a" swift/Bridge.swift
   ```
3. Emit `cargo:rustc-link-search=native=$OUT_DIR`, `cargo:rustc-link-lib=static=owo_swift`, and `cargo:rustc-link-search=native=/usr/lib/swift` (plus `-Wl,-rpath,/usr/lib/swift`).
4. **Runtime overhead:** Because Swift's runtime (`libswiftCore.dylib`, `libswift_Concurrency.dylib`) lives inside macOS's dyld shared cache, the static Swift shim adds only **~50–150 KB** to the Mach-O binary and **0 bundled dylibs**.

---

## 4. Footprint, Idle RAM, & Power Draw (Watts): M-Series Native Rust vs. Tauri vs. Electron

> **Measurement caveat:** On macOS, measuring a Tauri app's main process alone under-reports RAM because `WKWebView` offloads DOM/JS/compositing into out-of-process XPC helpers (`com.apple.WebKit.WebContent`, `com.apple.WebKit.GPU`, `com.apple.WebKit.Networking`). True daemon cost must sum the entire process tree (`footprint` / `vmmap` / Activity Monitor physical footprint) and measure SoC rails via `sudo powermetrics -i 1000 -s cpu_power,gpu_power,ane_power -a`.

### 4.1 Architecture Comparison (Excluding ASR Model Weights)

| Metric | M-Series Native Rust (`objc2` + Metal + `Accelerate` + CoreML ANE) | Tauri v2 (`WKWebView` + Rust Backend) | Electron (Chromium + Node.js) |
|---|---|---|---|
| **App Bundle / Binary Size** | **~2–6 MB** (`aarch64`-only Mach-O, LTO + strip; `Accelerate`/`Metal`/`CoreML`/`AppKit`/`Swift` all in macOS dyld shared cache) | **~8–18 MB** (Rust binary + bundled JS/CSS assets; reuses system WebKit) | **~150–280 MB** uncompressed (bundled Chromium + V8 + Node.js) |
| **Process Count (Idle)** | **1** (or 2 if XPC-split daemon + HUD) | **3–4** (app + `WebKit.WebContent` + `WebKit.GPU` + `WebKit.Networking`) | **5–8** (main + GPU + network + renderer + utility) |
| **Idle Physical RAM (Total Tree)** | **~8–22 MB** (daemon idle ~4–10 MB; AppKit/Metal HUD ~10–15 MB) | **~60–140 MB** total across main (~25–40 MB) + `WebKit.*` XPC helpers (~35–100 MB, depending on JS framework/canvas) | **~180–400+ MB** total across Chromium/Node processes |
| **Idle Power Draw (HUD Hidden, Mic Closed)** | **~0.01–0.05 W** (0 Hz `CAMetalDisplayLink` paused; pure `CFRunLoop`/`dispatch` sleep, ~0–2 wakeups/s) | **~0.08–0.3 W** (WebKit helper timers + IPC keepalives; drops lower if webview destroyed when hidden) | **~0.5–1.5 W** (Chromium compositor + Node event loop wakeups) |
| **Active 120 Hz HUD Waveform Power** | **~0.15–0.4 W** (`CAMetalDisplayLink` + tiny Metal SDF pass directly over WindowServer `NSGlassEffectView`) | **~0.8–2.0 W** (120 Hz `requestAnimationFrame` + JS→DOM/Canvas2D/WebGL + WebKit IPC + backdrop-filter compositing) | **~2.0–4.5 W** (Chromium 120 Hz compositor + GPU process + V8 GC) |
| **Active Audio + VAD Power (Always-Warm)** | **~0.1–0.25 W** (AUHAL 256-frame DMA + `vDSP` + `earshot` ~10 µs/frame on E-core) | Same audio backend if Rust, plus WebKit IPC overhead streaming meter levels | Higher (WebAudio/IPC bridge or native addon + JS serialization) |
| **Active ASR Inference Power (`powermetrics`)** | **ANE (CoreML Parakeet TDT / Whisper Base): ~2–5 W** burst (short duty cycle → ~0.3–1.0 W avg during dictation)  <br>**Metal GPU (`ggml`/large models): ~15–35 W** burst (very short duration) | Same *if* CoreML/Metal in Rust; **~15–50 W** if falling back to ONNX CPU P-cores | Same *if* native helper; **~20–50 W** on WASM/CPU fallback |

### 4.2 Bottom-Line Architectural Takeaway
Dropping cross-platform abstractions for an **M-series + macOS 26-only** build buys four concrete, non-cosmetic wins:
1. **3–10× lower idle RAM & 4–8× lower 120 Hz HUD wattage** by replacing `WKWebView` (`WebKit.WebContent` + CSS `backdrop-filter` + JS canvas) with **`NSGlassEffectView` + `CAMetalDisplayLink`**.
2. **Zero ONNX Runtime / zero C++ ML runtime bloat** by pairing **`earshot`** (10 µs pure-Rust VAD) + **`Accelerate` `vDSP`/`BNNSGraph`** (zero-alloc AMX/NEON audio frontend) + **CoreML ANE** (2–5 W ASR inference).
3. **Bulletproof macOS audio & Bluetooth behavior** via direct **`objc2-core-audio`** (`kAudioDevicePropertyTransportType`, `AudioObjectAddPropertyListener`, `kAudioDevicePropertyIOThreadOSWorkgroup`, raw `mHostTime`).
4. **First-class macOS 26 UX & security** (`NSGlassEffectView` Liquid Glass, `NSPasteboard` rich-type + `accessBehavior`, `libxpc` kernel-verified Team ID peer auth) inside a **~2–6 MB** `aarch64` binary.

---

## Primary-Source References

- **CoreAudio / AUHAL / Workgroups:**
  - Apple Developer Docs — `AudioObjectAddPropertyListener`: https://developer.apple.com/documentation/coreaudio/1422472-audioobjectaddpropertylistener
  - Apple Developer Docs — `kAudioDevicePropertyTransportType`: https://developer.apple.com/documentation/coreaudio/kaudiodevicepropertytransporttype
  - Apple Developer Docs — `kAudioDevicePropertyIOThreadOSWorkgroup`: https://developer.apple.com/documentation/coreaudio/kaudiodevicepropertyiothreadosworkgroup
  - Apple Developer Docs — `AudioTimeStamp`: https://developer.apple.com/documentation/coreaudiotypes/audiotimestamp
  - `RustAudio/coreaudio-rs` (maintenance notice → `objc2`): https://github.com/RustAudio/coreaudio-rs
  - `objc2-core-audio` & `objc2-audio-toolbox`: https://docs.rs/objc2-core-audio/latest/objc2_core_audio/ and https://docs.rs/objc2-audio-toolbox/latest/objc2_audio_toolbox/
- **Accelerate `vDSP` & `BNNSGraph`:**
  - WWDC24 Session 10211 (*Support real-time ML inference on the CPU*): https://developer.apple.com/videos/play/wwdc2024/10211/
  - WWDC25 Session 276 (*What's new in BNNS Graph* — `BNNSGraphBuilder`): https://developer.apple.com/videos/play/wwdc2025/276/
  - Apple Developer Docs — `BNNSGraph` / `BNNSGraphCompileFromFile`: https://developer.apple.com/documentation/accelerate/bnnsgraphcompilefromfile(_:_:_:)
  - Apple Developer Docs — `vDSP` (`vDSP_desamp`, `vDSP_fft_zrip`, `vDSP_hann_window`, `vDSP_rmsqv`): https://developer.apple.com/documentation/accelerate/vdsp
  - Local macOS SDK Header verified: `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers/BNNS/bnns_graph.h`
  - `apple-accelerate` Rust crate: https://docs.rs/apple-accelerate
  - `pykeio/earshot` VAD crate: https://github.com/pykeio/earshot
- **macOS 26 `NSGlassEffectView`, Metal 120 Hz, `objc2`, & XPC:**
  - Apple Developer Docs — `NSGlassEffectView` & `NSGlassEffectContainerView`: https://developer.apple.com/documentation/appkit/nsglasseffectview and https://developer.apple.com/documentation/appkit/nsglasseffectcontainerview
  - Local macOS SDK Header verified: `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/AppKit.framework/Headers/NSGlassEffectView.h`
  - `objc2-app-kit` (`NSGlassEffectView`, `NSWorkspace`, `NSPasteboard`): https://docs.rs/objc2-app-kit/latest/objc2_app_kit/struct.NSGlassEffectView.html
  - Apple Developer Docs — `CAMetalDisplayLink`: https://developer.apple.com/documentation/quartzcore/cametaldisplaylink
  - `objc2-quartz-core` (`CAMetalDisplayLink`): https://docs.rs/objc2-quartz-core/latest/objc2_quartz_core/struct.CAMetalDisplayLink.html
  - `objc2-metal` & `objc2-application-services`: https://docs.rs/objc2-metal/latest/objc2_metal/ and https://docs.rs/objc2-application-services/latest/objc2_application_services/
  - Apple Developer Docs — `xpc_connection_set_peer_code_signing_requirement`: https://developer.apple.com/documentation/xpc/3821922-xpc_connection_set_peer_code_sig
  - Local macOS SDK Header verified: `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/usr/include/xpc/connection.h`
