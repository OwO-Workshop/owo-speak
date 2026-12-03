# Core Audio Process Taps (`macOS 14.2–26`) in Rust (`objc2-core-audio`) for Local Dual-Channel Meeting Transcription

> **Verification Basis:** Direct inspection of local **macOS 26.6.2 (Build 25G83)** `MacOSX.sdk` (27.2) headers (`AudioHardwareTapping.h`, `CATapDescription.h`, `AudioHardware.h`, `xpc/xpc.h`), Seatbelt sandbox profiles (`/System/Library/Sandbox/Profiles/application.sb`, `appsandbox-common.sb`, `container.sb`, `com.apple.audio.coreaudiod.sb`), Apple Developer Documentation, `docs.rs/objc2-core-audio` (`0.3.2`), `insidegui/AudioCap`, and `FluidInference/FluidAudio`.

---

## 1. Exact TCC Permissions Required (No Screen Recording, No Virtual Drivers)

| Surface | Info.plist Key | TCC Service (`tccd`) | System Settings Location | Notes & Gotchas |
|---|---|---|---|---|
| **System / App Audio Tap (`Ch1: Others`)** | **`NSAudioCaptureUsageDescription`** *(must exist verbatim in `.app/Contents/Info.plist`; verify via `plutil -p`)* | **`kTCCServiceAudioCapture`** (`com.apple.tccd.system`, verified in `com.apple.audio.coreaudiod.sb:156`) | *Privacy & Security → Screen & System Audio Recording →* **System Audio Recording Only** *(separate lower section)* | **Does NOT grant or require Screen Recording (`kTCCServiceScreenCapture`)** and avoids ScreenCaptureKit dummy video frames. Resettable via `tccutil reset AudioCapture <bundle_id>`. |
| **Local Microphone (`Ch0: Me`)** | **`NSMicrophoneUsageDescription`** | **`kTCCServiceMicrophone`** | *Privacy & Security → Microphone* | Standard `AVCaptureDevice` / AUHAL permission; requires `com.apple.security.device.audio-input` (Hardened Runtime) and/or `com.apple.security.device.microphone` (App Sandbox). |

**Critical Primary-Source Gotchas:**
1. **No Public Preflight API (Verified in macOS 26.6.2 SDK):** Across `CoreAudio`, `AVFAudio`, `AVFoundation`, and `ScreenCaptureKit` headers in `MacOSX.sdk`, Apple still exposes **no public authorization-status API** for `kTCCServiceAudioCapture`. You either trigger consent organically on first tap/aggregate-device start, or (unsandboxed Developer ID only, private SPI — used by `insidegui/AudioCap`) `dlsym` `TCCAccessPreflight("kTCCServiceAudioCapture", NULL)` from `TCC.framework`.
2. **The Silent-Zero Trap:** When `kTCCServiceAudioCapture` is denied (or `NSAudioCaptureUsageDescription` is missing), `AudioHardwareCreateProcessTap`, `AudioHardwareCreateAggregateDevice`, and `AudioDeviceStart` **still return `noErr` (`0`)** — `coreaudiod` simply delivers **all-zero float buffers** to your IOProc. Detect sustained zero RMS while any tapped process reports `kAudioProcessPropertyIsRunningOutput == 1` (`AudioHardware.h:1978`) to surface a permission-denied prompt.
3. **macOS 15+ Re-Confirmation UX:** While Core Audio Process Taps avoid full Screen Recording privileges and window-picker prompts, macOS 15+ periodically re-confirms background audio/screen capture consents under the *Screen & System Audio Recording* umbrella — keep capture strictly user-initiated (explicit "Start Meeting" toggle + visible menu-bar indicator).

---

## 2. Exact CoreAudio Setup in Rust (`objc2-core-audio`)

**Cargo Crate & Features:** `objc2-core-audio` (`0.3.2`, features = `["AudioHardware", "objc2"]`) exposes `CATapDescription`, `CATapMuteBehavior`, `AudioHardwareCreateProcessTap`, `AudioHardwareDestroyProcessTap`, `AudioHardwareCreateAggregateDevice`, and HAL IOProc APIs (`docs.rs/objc2-core-audio`).

### 2.1 `CATapDescription` Modes (Verified in `CATapDescription.h:45-188`)
* **Mode A — Global System Tap Excluding Own Process (Recommended Default):**
  * Translate `getpid()` to its CoreAudio process object via `kAudioHardwarePropertyTranslatePIDToProcessObject` (`'id2p'`, `AudioHardware.h:634`).
  * Initialize with **`initMonoGlobalTapButExcludeProcesses:`** (`CATapDescription.h:83`) — **prefer mono over stereo** for ASR since Parakeet consumes 16 kHz mono (zero redundant downmix) — or `initStereoGlobalTapButExcludeProcesses:` (`CATapDescription.h:66`) if stereo recording is wanted.
  * Set:
    * `privateTap = true` (`setPrivate:YES`, `CATapDescription.h:160` — hides tap from other processes)
    * `muteBehavior = CATapMuteBehavior::CATapUnmuted` (`= 0`, `CATapDescription.h:31` — user still hears meeting)
    * `name` / `UUID` (`CATapDescription.h:117, 123`)
  * *Why default to Global-Exclude-Self:* Meeting apps like Chrome/Google Meet, Slack, Discord, and Electron-based clients emit audio from separate helper sub-processes (`Google Chrome Helper`, renderer PIDs) that spawn/respawn dynamically; global tap excluding self (plus optional user exclusions like Spotify/Music) captures every meeting app automatically with zero dropped audio.
* **Mode B — Per-App Meeting Tap (Zoom / Chrome / Discord / Slack / Teams):**
  * **macOS 14.2–15:** Enumerate `kAudioHardwarePropertyProcessObjectList` (`'prs#'`, `AudioHardware.h:633`), inspect `kAudioProcessPropertyBundleID` (`'pbid'`) and `kAudioProcessPropertyIsRunningOutput` (`'piro'`, `AudioHardware.h:1974-1978`), pass matching process `AudioObjectID`s to `initMonoMixdownOfProcesses:` / `initStereoMixdownOfProcesses:` (`CATapDescription.h:56, 74`). Listen for `kAudioHardwarePropertyProcessObjectList` changes and hot-update the tap via `AudioObjectSetPropertyData(..., kAudioTapPropertyDescription)` (`AudioHardware.h:2021`).
  * **macOS 26.0+ Native Upgrade (Verified in `CATapDescription.h:135-167`):**
    * `bundleIDs: NSArray<NSString*>*` (`API_AVAILABLE(macos(26.0))`) — target apps directly by bundle ID without manual PID translation.
    * `processRestoreEnabled: BOOL` (`API_AVAILABLE(macos(26.0))`) — CoreAudio persists tapped bundle IDs when apps exit and auto-reattaches them on relaunch. *(Still include Chromium/Electron helper bundle IDs if using per-app mode.)*

### 2.2 Tap Creation → Private Aggregate Device → HAL IOProc (`AudioHardwareTapping.h:42-54`, `AudioHardware.h:666-681, 1556-1641, 1856-1896`)
1. **Create Tap:** `AudioHardwareCreateProcessTap(Some(&desc), &mut tap_id)` (`macos(14.2)`). Query `kAudioTapPropertyUID` (`'tuid'`) and `kAudioTapPropertyFormat` (`'tfmt'`, `AudioStreamBasicDescription`, typically 48 kHz Float32).
2. **Create Tap-Only Private Aggregate Device:** Call `AudioHardwareCreateAggregateDevice(dict, &mut agg_dev_id)` with `CFDictionary` keys:
   * `kAudioAggregateDeviceNameKey` (`"name"`) & `kAudioAggregateDeviceUIDKey` (`"uid"`): unique UUID string
   * `kAudioAggregateDeviceIsPrivateKey` (`"private"`): `1` *(invisible in Audio MIDI Setup / System Settings; auto-cleaned on exit)*
   * `kAudioAggregateDeviceIsStackedKey` (`"stacked"`): `0`
   * `kAudioAggregateDeviceTapAutoStartKey` (`"tapautostart"`): **`0`** *(set `0` so IOProc runs immediately from `t=0` for clean clock alignment; `1` waits until a tapped process emits audio and requires `private = 1`, `AudioHardware.h:1630-1640`)*
   * `kAudioAggregateDeviceTapListKey` (`"taps"`): `CFArray` containing one sub-tap `CFDictionary`:
     * `kAudioSubTapUIDKey` (`"uid"`): tap UID string
     * `kAudioSubTapDriftCompensationKey` (`"drift"`): `1`
     * `kAudioSubTapDriftCompensationQualityKey` (`"drift quality"`): `kAudioAggregateDriftCompensationHighQuality` (`0x60`, `AudioHardware.h:1709`)
3. **Read PCM:** Register a raw HAL IOProc directly on `agg_dev_id` via `AudioDeviceCreateIOProcID` (no AUHAL wrapper needed) → `AudioDeviceStart(agg_dev_id, io_proc_id)`. Read `inInputData` (`*const AudioBufferList`) + `inInputTime.mHostTime` on the RT thread, push into a lock-free SPSC ring (`rtrb`). Teardown in reverse order: `AudioDeviceStop` → `AudioDeviceDestroyIOProcID` → `AudioHardwareDestroyAggregateDevice` → `AudioHardwareDestroyProcessTap`.

### 2.3 Crucial Topology Rule: Two Independent Streams (NOT One Combined Mic+Tap Aggregate Device)
**Do NOT put the physical mic (`kAudioAggregateDeviceSubDeviceListKey`) and the process tap (`kAudioAggregateDeviceTapListKey`) inside a single Aggregate Device.** Run:
* **`Ch0 (Me)`:** Existing `objc2-core-audio` AUHAL (`kAudioUnitSubType_HALOutput`) with `kAudioDevicePropertyTransportType` AirPods A2DP guard (`11-apple-silicon-native-stack.md`).
* **`Ch1 (Others)`:** Tap-only private Aggregate Device HAL IOProc.

**Why separate streams win:**
1. **AirPods A2DP Preservation:** Combining a Bluetooth headset mic/output with a tap in one aggregate device triggers HFP/SCO collapse, clock-drift clicks, and `HALS_OverloadMessage`.
2. **Independent Hot-Swap:** Unplugging a USB mic or switching headphones mid-meeting rebuilds `Ch0` cleanly via `kAudioHardwarePropertyDefaultInputDevice` without dropping `Ch1` system capture.
3. **Exact Hardware Time Sync:** Both callbacks provide **`AudioTimeStamp.mHostTime`** in the exact same monotonic Apple Silicon Mach clock domain (`mach_absolute_time()`), giving sub-millisecond `Me`/`Others` timeline interleaving without coupling hardware sample clocks.

---

## 3. App Sandbox Compatibility (Verified Directly in macOS 26.6.2 `/System/Library/Sandbox/Profiles/*.sb`)

### 3.1 Seatbelt Profile Audit (Exact Line Citations)
1. **No "system-audio-capture" entitlement exists in Seatbelt:** Searching all `(entitlement ...)` clauses across `/System/Library/Sandbox/Profiles/application.sb` and `appsandbox-common.sb` yields **only** `com.apple.security.device.audio-input` and `com.apple.security.device.microphone` (`application.sb:333-334, 805-807`). `com.apple.security.system-audio-capture` is a **myth** — it does not appear anywhere in macOS 26.6.2 sandbox profiles.
2. **Seatbelt DOES NOT block CoreAudio HAL or `AudioIO` SHM in an App-Sandboxed zero-network XPC service:**
   * `application.sb:700` unconditionally invokes `(coreaudio-services)` (`appsandbox-common.sb:566-575`), granting `mach-lookup` to `"com.apple.audio.audiohald"`, `"com.apple.audio.coreaudiod"`, `"com.apple.audio.AudioSession"`, `"com.apple.audio.AudioComponentRegistrar"`, `"com.apple.audio.AudioComponentPrefs"`, `"com.apple.audioanalyticsd"`.
   * `application.sb:823-825` (and `container.sb:874-876`) unconditionally grant `(allow ipc-posix-shm-read* ipc-posix-shm-write-data (ipc-posix-name-prefix "AudioIO"))` — the exact POSIX shared-memory transport `coreaudiod` uses for HAL IOProcs.
   * `application.sb:671-672` unconditionally grants `mach-lookup` to `"com.apple.tccd"` and `"com.apple.tccd.system"`.
   * `appsandbox-common.sb:382-392` (`appsandbox-process-common`) denies generic cross-process `process-info*` (`proc_pidinfo` inspection of foreign PIDs), **but** `AudioHardwareCreateProcessTap` / `kAudioHardwarePropertyProcessObjectList` / `CATapDescription.bundleIDs` talk to `coreaudiod` over Mach IPC (and `coreaudiod` itself holds `SYS_csops`, `process-codesigning-status*`, and `com.apple.tccd.system` in `com.apple.audio.coreaudiod.sb:92-96, 156`).
   * Local mic (`Ch0`) inside sandbox requires `com.apple.security.device.audio-input = true` (or `device.microphone`) to unlock `(audio-input)` (`application.sb:805-807` → `appsandbox-common.sb:502-513`).

### 3.2 Where the Real Catch Lives: TCC Responsible-Process Attribution (Not Seatbelt)
Even though Seatbelt permits the underlying HAL Mach/SHM syscalls inside `owo-core.xpc`, calling `AudioHardwareCreateProcessTap` from a headless App-Sandboxed XPC service carries **two practical hazards**:
1. **Fragile TCC Prompt Forwarding & Silent Zeros:** `coreaudiod` verifies `kTCCServiceAudioCapture` via `com.apple.tccd.system` against the client's audit token / `launchd` responsible process. While an embedded `Contents/XPCServices/owo-core.xpc` (`ServiceType = Application`) normally inherits `owo-ui.app` as responsible process, headless XPC helpers frequently fail to trigger the interactive macOS TCC consent sheet reliably across signed/debug builds — silently producing all-zero tap buffers.
2. **Meeting App Discovery & UX:** `owo-ui` (unsandboxed, foreground UI) already has `NSWorkspace` access to inspect running meeting apps (for auto-detection / per-app tap picker) and owns the permission onboarding UI.

### 3.3 Recommended Architecture: Tap in `owo-ui` → Zero-Copy `xpc_shmem` Ring → App-Sandboxed Zero-Network `owo-core.xpc`
* **Primary Recommendation (`owo-ui` captures, `owo-core.xpc` computes):**
  * `owo-ui` (unsandboxed, **zero network crates linked**, verifiable via `otool -L` / `nm`) creates and owns the Process Tap (`Ch1`) + AUHAL mic (`Ch0`) — guaranteeing clean `kTCCServiceAudioCapture` / `kTCCServiceMicrophone` attribution against `owo-ui.app/Contents/Info.plist` and clean `NSWorkspace` meeting-app detection.
  * **Zero-Copy PCM Streaming via `libxpc` Shared Memory (Verified in `MacOSX.sdk/usr/include/xpc/xpc.h:1076-1143`):**
    1. `owo-ui` allocates a page-aligned SPSC ring buffer via **`mmap(..., PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0)`** *(critical SDK constraint at `xpc/xpc.h:1093`: never pass `malloc()` memory to `xpc_shmem_create`)*.
    2. `owo-ui` boxes it once with `xpc_shmem_create(ptr, len)` and sends it in a session-start `xpc_dictionary_t` over our Team-ID-pinned `libxpc` connection (`xpc_connection_set_peer_team_identity_requirement`).
    3. `owo-core.xpc` maps it once with `xpc_shmem_map(xshmem, &mapped_ptr)` (unmaps with `munmap` on teardown).
    4. **Tiny Footprint:** Two 2-second 16 kHz mono `f32` rings (`Ch0` + `Ch1`) = **256 KB total** (`2 × 32,000 × 4 B`) with atomic head/tail indices and `mHostTime` metadata headers; `owo-ui` decimates 48→16 kHz with `vDSP_desamp` before writing (or passes raw 48 kHz = 768 KB) and zeroizes on session end.
  * `owo-core.xpc` stays **100% App-Sandboxed, kernel-blocked from all network syscalls**, with full ANE + Metal access (`14-apple-ane-deep-dive.md`), running VAD, Parakeet TDT 0.6B, and optional diarization.
* **Alternative (If "unsandboxed `owo-ui` never touches PCM" is a hard invariant):** Seatbelt *does* allow Option B (putting the tap inside `owo-core.xpc` with `NSAudioCaptureUsageDescription` in `owo-ui.app/Contents/Info.plist`), **provided** you run an early macOS 26.6.2 signed-bundle prototype to verify `tccd.system` responsible-process inheritance — and still have `owo-ui` trigger initial consent UX if `Ch1` reads all zeros.

---

## 4. Dual-Channel Meeting Transcription Pipeline on Apple Silicon ANE

### 4.1 Architecture: One Shared Parakeet TDT 0.6B ANE Instance Serves Both Channels
* **Never load two copies of Parakeet TDT 0.6B** (~1.0–1.3 GB each would double RAM and thrash ANE SRAM).
* Per `03-local-asr.md` and `14-apple-ane-deep-dive.md`, **Parakeet TDT 0.6B v2/v3** (CoreML `MLProgram`, `MLComputeUnits.cpuAndNeuralEngine`) executes at **110×–359× real-time** (~30–90 ms per 10 s speech segment) in **~1.0–1.3 GB RAM (INT8)** and **~2–5 W burst**.
* Even at **100% continuous simultaneous speech on both `Ch0` (`Me`) and `Ch1` (`Others`)** (2× real-time audio), combined ANE duty cycle is only **~0.6%–1.8%**!

**End-to-End Flow (Raw Clean Transcripts, Zero LLM Required):**
```text
Ch0 (Me: AUHAL Mic)    ─▶ vDSP_desamp (48→16k mono) ─▶ earshot VAD (10 µs) ─▶ Utterance + mHostTime ─┐
                                 ▲                                                                     ├─▶ Serial ANE Queue
                           [Optional Speaker-Bleed                                                     │   1× Parakeet TDT 0.6B
                            Echo Gate if Built-In Speakers]                                            │   (word timestamps + PnC)
                                 │                                                                     │          │
Ch1 (Others: CoreAudio ─▶ vDSP_desamp (48→16k mono) ─▶ earshot VAD (10 µs) ─▶ Utterance + mHostTime ─┘          ▼
     Process Tap)               │                                                                      Chronological Merge
                                └─▶ [Optional Ch1-Only Diarizer on ANE:                                (by mHostTime)
                                     Sortformer (~120× RT) or PyAnnote+WeSpeaker (~60× RT)] ─────────▶ [00:12.4] Me: ...
                                                                                                       [00:14.1] Speaker 1: ...
```

### 4.2 Speaker-Bleed Guard (When User Uses Laptop Speakers Without Headphones)
* When `Ch0`'s output device is headphones/AirPods, channel isolation is physically perfect (0% bleed).
* When output is built-in MacBook speakers (`kAudioDeviceTransportTypeBuiltIn`), `Ch1` leaks into `Ch0` by ~15–60 ms. **Do not** switch AUHAL to `VoiceProcessingIO` (which ducks system audio and colors voice); instead apply a lightweight **delay-aligned cross-correlation / NLMS echo gate** (`vDSP_conv` over 10–80 ms lag) on `Ch0` vs `Ch1`, plus a transcript-level duplicate-span guard (±500 ms identical text between `Ch0` and `Ch1` attributed to `Ch1`).

### 4.3 Optional `Ch1`-Only Speaker Diarization (FluidAudio CoreML ANE)
Because `Ch0` is always `Me`, diarization runs **strictly on `Ch1` (`Others`)** — halving compute and giving Sortformer's 4-slot cap coverage for **5 total meeting speakers** (`Me` + 4 remote callers):

| Diarizer (CoreML ANE) | Architecture & HF Repo | Speed (M-Series ANE) | Size / RAM | Speaker Limit | Best Fit | License |
|---|---|---|---|---|---|---|
| **FluidAudio Streaming Sortformer** | End-to-end FastConformer + Transformer (`FluidInference/diar-streaming-sortformer-coreml`) | **~120×–126× RTFx** (~480 ms incremental updates) | ~253 MB `.mlpackage` (~65 MB quantized/compiled slices); ~200–350 MB RAM | **4 remote slots** (5 total w/ `Me`) | Real-time streaming `Speaker 1..4`, strong overlap/crosstalk handling | **CC-BY-4.0** (SDK Apache-2.0) |
| **FluidAudio PyAnnote + WeSpeaker** | `pyannote_segmentation.mlmodelc` (~5.8 MB) + WeSpeaker embeddings + clustering (`FluidInference/speaker-diarization-coreml`) | **~60× RTFx** (RTF ~0.017 on M1; faster on M3/M4) | Smallest disk/RAM (~100–200 MB active) | **Unbounded (`N` callers)** | Large calls (>4 remote speakers) or post-chunk alignment onto Parakeet word timestamps | **CC-BY-4.0** (SDK Apache-2.0) |

* **Alignment:** Parakeet TDT emits native **word-level timestamps** (via duration tokens) + punctuation/capitalization. Intersect each `Ch1` word span `[w_start, w_end]` with the diarizer's speaker activity timeline (majority overlap) to label `Speaker 1..N` with zero LLM post-processing.
* **Total Meeting-Mode Resource Budget (16 GB Apple Silicon):**
  * **Active RAM:** **~1.2–1.65 GB** (1× Parakeet TDT 0.6B INT8 ~1.0–1.3 GB + optional diarizer ~150–350 MB + <5 MB DSP/`xpc_shmem` rings; **0 MB LLM**).
  * **Compute & Power:** **<3% ANE duty cycle** (0% Metal GPU contention), **~0.2–0.5 W** average incremental power during an hour-long meeting.
  * **Modularity:** Ship diarization weights as optional on-demand downloads via `owo-fetch` (preserving CC-BY-4.0 attribution and keeping default dictation lean).

---

## Primary Sources Cited
1. **Local macOS 26.6.2 (25G83) `MacOSX.sdk` (27.2):** `CoreAudio.framework/Headers/AudioHardwareTapping.h:42-54`, `CATapDescription.h:30-188` (`bundleIDs`, `processRestoreEnabled` `macos(26.0)`), `AudioHardware.h:586-637, 666-681, 1556-1641, 1856-2023`, `usr/include/xpc/xpc.h:1076-1143`.
2. **Local macOS 26.6.2 Seatbelt Profiles:** `/System/Library/Sandbox/Profiles/application.sb:333-334, 671-672, 700, 805-808, 823-825`, `appsandbox-common.sb:382-392, 502-526, 566-575`, `container.sb:874-876`, `com.apple.audio.coreaudiod.sb:92-96, 154-157`.
3. **Apple Developer Documentation:** *Capturing system audio with Core Audio taps* (`developer.apple.com/documentation/coreaudio/capturing_system_audio_with_core_audio_taps`), `CATapDescription`, `AudioHardwareCreateProcessTap`.
4. **Rust & Reference Implementations:** `docs.rs/objc2-core-audio` (`0.3.2`), `github.com/insidegui/AudioCap`, `github.com/FluidInference/FluidAudio`, `huggingface.co/FluidInference/diar-streaming-sortformer-coreml`, `huggingface.co/FluidInference/speaker-diarization-coreml`.
