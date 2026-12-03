# `owo-audio`

Apple Silicon-native (`aarch64-apple-darwin`) real-time audio capture, DSP, pre-roll buffering,
local VAD, and 120 Hz HUD metering for **OwO Speak**.

## Seams (`PROG-036`, `PROG-038`)

| Seam | Real implementation | Purpose |
|---|---|---|
| `AudioHardwareBackend` | `CoreAudioHardware` | Enumerates CoreAudio input devices, transport types, and default input ID |
| `CaptureFactory` / `CaptureStream` | `AuhalCaptureFactory` / `AuhalStream` | Opens direct `kAudioUnitSubType_HALOutput` (never `VoiceProcessingIO`) with `mHostTime` & listeners |
| `WorkgroupOps` | `MachWorkgroupOps` | Queries `kAudioDevicePropertyIOThreadOSWorkgroup` and joins via RAII `os_workgroup_join` / `os_workgroup_leave` |
| `VadEngine` | `EarshotVad`, `EnergySpectralVad` | Streaming 16 kHz mono (16 ms / 256-sample) local voice activity detection |
| `HostTimeBase` | `HostTimeBase::system()` | Mach monotonic `mHostTime` <-> sample-offset interpolation |

## Non-Negotiable Guarantees

- **Zero networking crates** (enforced by workspace `deny.toml` and `./scripts/ci.sh`).
- **Zero `cpal`, `coreaudio-rs`, or `VoiceProcessingIO`** (protects AirPods stereo A2DP and avoids macOS system audio ducking).
- **RAM-only audio hygiene:** fixed-capacity `Zeroizing<Box<[f32; 8000]>>` 500 ms Pre-Roll Ring and `Zeroizing` DSP staging buffers; zero disk writes.
- **Benchmark-gated `Accelerate` (`vDSP`):** `vDSP_desamp`, `vDSP_rmsqv`, and `vDSP_maxmgv` keep in-tree safe Rust references, equivalence tests, and `benches/dsp_bench.rs`.
