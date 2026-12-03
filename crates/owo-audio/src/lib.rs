//! Apple Silicon-native CoreAudio AUHAL capture, DSP, pre-roll ring, VAD,
//! and 120 Hz HUD metering pipeline for OwO Speak.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
compile_error!("owo-audio targets Apple Silicon macOS (aarch64-apple-darwin) exclusively.");

/// Direct CoreAudio AUHAL capture (`kAudioUnitSubType_HALOutput`), `mHostTime`, and listeners.
pub mod auhal;
/// Validated audio configuration, lifecycle modes, and Bluetooth/A2DP guard policy.
pub mod config;
/// CoreAudio device enumeration, Bluetooth/AirPods A2DP guard, and lock-free route event bus.
pub mod device;
/// 80 Hz HPF biquad, 31-tap 48 -> 16 kHz `vDSP_desamp` FIR + safe reference, and fallback resampler.
pub mod dsp;
/// Typed domain errors for `owo-audio`.
pub mod error;
/// Lock-free 120 Hz `OwO Pill` HUD meter ring and `vDSP_rmsqv` / `vDSP_maxmgv` kernels.
pub mod meter;
/// Off-RT `DspWorker` and `AudioSupervisor` wiring capture, DSP, pre-roll, VAD, and HUD metering.
pub mod pipeline;
/// Two-tier wait-free `rtrb` SPSC handoff and 500 ms `Zeroizing` Pre-Roll Ring.
pub mod preroll;
/// Low-latency local VAD (`VadEngine` trait, `EarshotVad`, and `EnergySpectralVad` fallback).
pub mod vad;
/// Apple Silicon P-core Mach HAL I/O RT workgroup RAII join guard.
pub mod workgroup;

pub use auhal::{
    AUHAL_INPUT_BUS, AUHAL_OUTPUT_BUS, AuhalCaptureFactory, AuhalStream, CaptureFactory,
    CaptureStream, GrantedHardwareFormat, auhal_component_description, extract_host_time,
};
pub use config::{
    AudioConfig, BluetoothPolicy, CaptureMode, DEFAULT_MAX_FRAMES_PER_SLICE,
    DEFAULT_METER_RING_CAPACITY, DEFAULT_TRANSFER_RING_CAPACITY, FAST_PATH_INPUT_RATE_HZ,
    MAX_INPUT_SAMPLE_RATE_HZ, MAX_METER_RING_CAPACITY, MAX_TRANSFER_RING_CAPACITY,
    MIN_INPUT_SAMPLE_RATE_HZ, MIN_METER_RING_CAPACITY, MIN_TRANSFER_RING_CAPACITY,
    RequestedBufferFrames, TARGET_SAMPLE_RATE_HZ,
};
pub use device::{
    AudioDeviceInfo, AudioHardwareBackend, CoreAudioHardware, DeviceSelection,
    DeviceSelectionReason, RouteEvent, RouteEventBus, TransportType, select_input_device,
};
pub use dsp::{
    AudioResampler, DECIMATION_FACTOR_3TO1, Decimator3To1, FIR_31_COEFFS,
    FIR_31_GROUP_DELAY_SAMPLES_48K, FIR_31_TAP_LEN, HIGH_PASS_CUTOFF_HZ, HighPassBiquad,
    WindowedSincResampler, desamp_3to1_output_len, desamp_3to1_safe, desamp_3to1_vdsp,
};
pub use error::{AudioError, AudioResult};
pub use meter::{
    HUD_BAND_COUNT, MeterAnalyzer, MeterConsumer, MeterFrame, MeterProducer, MeterRing, MeterStats,
    peak_magnitude_safe, peak_magnitude_vdsp, rms_safe, rms_vdsp,
};
pub use pipeline::{
    ActivePipelineSession, AudioSupervisor, DspStepReport, DspWorker, RouteHandlingOutcome,
    uses_fast_path_48k,
};
pub use preroll::{
    AudioTransferConsumer, AudioTransferProducer, AudioTransferRing, HostTimeAnchor, HostTimeBase,
    PRE_ROLL_CAPACITY_SAMPLES, PRE_ROLL_MAX_MS, PRE_ROLL_MIN_MS, PreRollRing, PreRollSnapshot,
    TransferStats,
};
pub use vad::{
    DEFAULT_VAD_THRESHOLD, EarshotVad, EnergySpectralVad, VAD_FRAME_SAMPLES, VadDecision, VadEngine,
};
pub use workgroup::{
    MachWorkgroupOps, WorkgroupJoinGuard, WorkgroupOps, WorkgroupStatus, WorkgroupUnavailableReason,
};
